"""
APS Terminal Ballistics Lab — Taichi Native CUDA GPU 3D MLS-MPM Core
====================================================================
Hardware probes and the 100%-VRAM `TaichiMPMCore` GPU hydrocode engine
extracted verbatim from `mpm_solver_gpu.py`.
"""

import math
import os
import subprocess
import warnings

warnings.filterwarnings("ignore", category=SyntaxWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

from material_models_3d import (
    MAT_PARAMS, JWL_PARAMS,
    MAT_RHA, MAT_TUNGSTEN, MAT_AL, MAT_EXPLOSIVE, MAT_SOFT_STEEL, MAT_COPPER,
    MAT_FUZE, MAT_DU, MAT_CERAMIC, MAT_PROJECTILE_STEEL, MAT_RUBBER, MAT_TITANIUM,
    MAT_FHA, MAT_WC, MAT_KEVLAR, MAT_AL_FOAM, MAT_TEXTOLITE, MAT_CHA, MAT_HHS,
    MAT_CONCRETE, MAT_GOLD, MAT_SAND, MAT_WATER, MAT_FABRIC, MAT_JELLY,
    MAT_GLASS, MAT_LEAD, MAT_BONE, MAT_WOOD, MAT_ICE,
    FUZE_CONTACT, FUZE_INERTIAL_DECEL, FUZE_CRUSH, FUZE_TIME_DELAY,
    LINER_CONE, HESH_PLASTIC_HE, SACRIFICIAL_JACKET, THIN_WINDSCREEN,
)

from version import APP_VERSION

__version__ = APP_VERSION
__module_version__ = "9.14.0"


# Probe NVIDIA GPU hardware name via nvidia-smi
GPU_DEVICE_NAME = "NVIDIA CUDA GPU"
try:
    _smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        stderr=subprocess.DEVNULL, timeout=2.0
    ).decode("utf-8", errors="ignore").strip().splitlines()
    if _smi:
        GPU_DEVICE_NAME = _smi[0].strip()
except Exception:
    pass

# Probe Taichi CUDA GPU availability (Primary Native CUDA 3D MPM Engine)
TAICHI_CUDA_AVAILABLE = False
_TAICHI_CACHE_DIR = os.path.join(
    os.environ.get("LOCALAPPDATA", os.path.expanduser("~")),
    "aps_taichi_cache"
)
_TAICHI_INIT_DONE = False
try:
    os.makedirs(_TAICHI_CACHE_DIR, exist_ok=True)
    # Clear any stale lock left by an aborted previous run so offline cache never stalls
    _stale_lock = os.path.join(_TAICHI_CACHE_DIR, "ticache", "ticache.lock")
    if os.path.exists(_stale_lock):
        try:
            os.remove(_stale_lock)
        except OSError:
            pass
    import taichi as ti
    ti.init(
        arch=ti.cuda,
        default_fp=ti.f32,
        fast_math=True,
        offline_cache=True,
        offline_cache_file_path=_TAICHI_CACHE_DIR,
        log_level=ti.WARN,
    )
    TAICHI_CUDA_AVAILABLE = True
    _TAICHI_INIT_DONE = True
except Exception:
    TAICHI_CUDA_AVAILABLE = False

# Probe Numba CUDA GPU availability
NUMBA_CUDA_AVAILABLE = False
try:
    from numba import cuda
    NUMBA_CUDA_AVAILABLE = cuda.is_available() and len(cuda.gpus) > 0
except Exception:
    NUMBA_CUDA_AVAILABLE = False

# Probe PyTorch CUDA availability
TORCH_CUDA_AVAILABLE = False
try:
    import torch
    TORCH_CUDA_AVAILABLE = torch.cuda.is_available() and torch.cuda.device_count() > 0
except Exception:
    TORCH_CUDA_AVAILABLE = False


def is_gpu_available():
    """Returns True if an NVIDIA CUDA GPU engine (Taichi CUDA, Numba CUDA, or PyTorch CUDA) is active."""
    return TAICHI_CUDA_AVAILABLE or NUMBA_CUDA_AVAILABLE or TORCH_CUDA_AVAILABLE


def get_gpu_device_name():
    """Returns the detected NVIDIA GPU model and VRAM string."""
    return GPU_DEVICE_NAME if is_gpu_available() else "Multi-Core CPU (Numba JIT)"


# ---------------------------------------------------------------------------
# Taichi Native CUDA 3D MLS-MPM Hardware Accelerated Engine (RTX 4070 SUPER)
# ---------------------------------------------------------------------------
if TAICHI_CUDA_AVAILABLE:
    @ti.data_oriented
    class TaichiMPMCore:
        """
        Hardware-accelerated 3D MLS-MPM engine running 100% in NVIDIA GPU VRAM
        via Taichi Lang CUDA PTX compilation. Zero per-substep PCIe host-device
        transfers.
        """
        def __init__(self, n_particles, nx, ny, nz, lx, ly, lz, dx, n_mats, proj_start):
            global _TAICHI_INIT_DONE
            if not _TAICHI_INIT_DONE:
                ti.init(
                    arch=ti.cuda,
                    default_fp=ti.f32,
                    fast_math=True,
                    offline_cache=True,
                    offline_cache_file_path=_TAICHI_CACHE_DIR,
                    log_level=ti.WARN,
                )
                _TAICHI_INIT_DONE = True
            self.n_particles = int(n_particles)
            self.nx = int(nx)
            self.ny = int(ny)
            self.nz = int(nz)
            self.lx = float(lx)
            self.ly = float(ly)
            self.lz = float(lz)
            self.dx = float(dx)
            self.inv_dx = float(1.0 / dx)
            self.proj_start = int(proj_start)

            # Particle state fields in GPU VRAM
            self.pos = ti.field(dtype=ti.f32, shape=(self.n_particles, 3))
            self.vel = ti.field(dtype=ti.f32, shape=(self.n_particles, 3))
            self.C = ti.field(dtype=ti.f32, shape=(self.n_particles, 3, 3))
            self.stress = ti.field(dtype=ti.f32, shape=(self.n_particles, 3, 3))
            self.pressure = ti.field(dtype=ti.f32, shape=self.n_particles)
            self.damage = ti.field(dtype=ti.f32, shape=self.n_particles)
            self.temp = ti.field(dtype=ti.f32, shape=self.n_particles)
            self.ep_pl = ti.field(dtype=ti.f32, shape=self.n_particles)
            self.rho = ti.field(dtype=ti.f32, shape=self.n_particles)
            self.stress_eff = ti.field(dtype=ti.f32, shape=self.n_particles)
            self.J_rel = ti.field(dtype=ti.f32, shape=self.n_particles)
            self.volume = ti.field(dtype=ti.f32, shape=self.n_particles)
            self.mass = ti.field(dtype=ti.f32, shape=self.n_particles)

            self.mat_id = ti.field(dtype=ti.i32, shape=self.n_particles)
            self.is_fixed = ti.field(dtype=ti.i32, shape=self.n_particles)
            self.is_proj = ti.field(dtype=ti.i32, shape=self.n_particles)
            self.fuze_mode = ti.field(dtype=ti.i32, shape=self.n_particles)
            self.fuze_delay = ti.field(dtype=ti.f32, shape=self.n_particles)
            self.is_triggered = ti.field(dtype=ti.i32, shape=self.n_particles)
            self.detonation_timer = ti.field(dtype=ti.f32, shape=self.n_particles)
            self.is_detonated = ti.field(dtype=ti.i32, shape=self.n_particles)
            self.flaw_factor = ti.field(dtype=ti.f32, shape=self.n_particles)
            self.ox_fuel = ti.field(dtype=ti.f32, shape=self.n_particles)
            self.he_yield = ti.field(dtype=ti.f32, shape=self.n_particles)

            # Eulerian 3D background grid in GPU VRAM (6-Field Bardenhagen: Target t, Core c, Sacrificial s, ERA e, Fractured f, Alt Target t2)
            self.grid_m_t = ti.field(dtype=ti.f32, shape=(self.nx, self.ny, self.nz))
            self.grid_m_t2 = ti.field(dtype=ti.f32, shape=(self.nx, self.ny, self.nz)) # V9.9.0 Field 5: Alternating multi-plate contact
            self.grid_m_c = ti.field(dtype=ti.f32, shape=(self.nx, self.ny, self.nz))
            self.grid_m_s = ti.field(dtype=ti.f32, shape=(self.nx, self.ny, self.nz))
            self.grid_m_e = ti.field(dtype=ti.f32, shape=(self.nx, self.ny, self.nz))  # V8.24 Field 3: ERA / Reactive Flyer
            self.grid_m_f = ti.field(dtype=ti.f32, shape=(self.nx, self.ny, self.nz))  # V9.1.2 Field 4: Fractured Debris / Crack Decoupling
            self.grid_psi_t = ti.field(dtype=ti.f32, shape=(self.nx, self.ny, self.nz))
            self.grid_psi_t2 = ti.field(dtype=ti.f32, shape=(self.nx, self.ny, self.nz))
            self.grid_rho_c = ti.field(dtype=ti.f32, shape=(self.nx, self.ny, self.nz))
            self.grid_era_det = ti.field(dtype=ti.i32, shape=(self.nx, self.ny, self.nz))
            self.grid_T = ti.field(dtype=ti.f32, shape=(self.nx, self.ny, self.nz))
            self.grid_v_t = ti.field(dtype=ti.f32, shape=(self.nx, self.ny, self.nz, 3))
            self.grid_v_t2 = ti.field(dtype=ti.f32, shape=(self.nx, self.ny, self.nz, 3))
            self.grid_v_c = ti.field(dtype=ti.f32, shape=(self.nx, self.ny, self.nz, 3))
            self.grid_v_s = ti.field(dtype=ti.f32, shape=(self.nx, self.ny, self.nz, 3))
            self.grid_v_e = ti.field(dtype=ti.f32, shape=(self.nx, self.ny, self.nz, 3))  # V8.24 Field 3 velocity
            self.grid_v_f = ti.field(dtype=ti.f32, shape=(self.nx, self.ny, self.nz, 3))  # V9.1.2 Field 4 velocity
            # V8.19 Active 4x4x4 Block Bitmask + V9.11 2x2x2 Sparse Sub-Block Launch
            self.bx = (self.nx + 3) // 4
            self.by = (self.ny + 3) // 4
            self.bz = (self.nz + 3) // 4
            self.bx2 = (self.nx + 1) // 2
            self.by2 = (self.ny + 1) // 2
            self.bz2 = (self.nz + 1) // 2
            self.block_active = ti.field(dtype=ti.i32, shape=(self.bx, self.by, self.bz))
            # On-GPU Telemetry Reduction Buffers (V_pen_sum, V_pen_cnt, V_max, D_max, T_max, P_max, KE, Mom_X, E_th_kJ, E_el_kJ, Mass_kg)
            self.tel_stats = ti.field(dtype=ti.f32, shape=11)

            # Constitutive lookup tables in GPU VRAM
            self.mat_params = ti.field(dtype=ti.f32, shape=(n_mats, 10))
            self.mat_eos = ti.field(dtype=ti.f32, shape=(n_mats, 4))
            self.mat_damage = ti.field(dtype=ti.f32, shape=(n_mats, 5))
            self.spall = ti.field(dtype=ti.f32, shape=n_mats)
            self.rubble_friction = ti.field(dtype=ti.f32, shape=n_mats)
            self.mat_pyro = ti.field(dtype=ti.f32, shape=(n_mats, 4))
            self.jwl_params = ti.field(dtype=ti.f32, shape=6)
            self.proj_axes = ti.field(dtype=ti.f32, shape=(32, 6))
            self.proj_impacted = ti.field(dtype=ti.i32, shape=(32,))
            self.proj_body_cnt = ti.field(dtype=ti.i32, shape=(32,))
            self.proj_det_flag = ti.field(dtype=ti.i32, shape=(32,))
            # V9.11 Mechanical Inertia Setback Striker Config & State per Projectile
            # [0]=a_preload [m/s^2], [1]=dv_arm [m/s], [2]=v_ax_prev [m/s], [3]=a_ema [m/s^2], [4]=setback_accum [m/s], [5]=fuze_sens_mm
            self.proj_fuze_cfg = ti.field(dtype=ti.f32, shape=(32, 6))
            self.proj_vax_sum = ti.field(dtype=ti.f32, shape=(32,))
            self.proj_mass_sum = ti.field(dtype=ti.f32, shape=(32,))

        @ti.kernel
        def reset_grid(self, use_era: ti.i32, use_cap: ti.i32, use_t2: ti.i32):
            # V9.2.0 Active-Block Sparse Clear + Dynamic Unused-Field Skip
            for bi, bj, bk in self.block_active:
                if self.block_active[bi, bj, bk] == 1:
                    self.block_active[bi, bj, bk] = 0
                    i0 = bi * 4
                    j0 = bj * 4
                    k0 = bk * 4
                    for di in range(4):
                        i = i0 + di
                        if i < self.nx:
                            for dj in range(4):
                                j = j0 + dj
                                if j < self.ny:
                                    for dk in range(4):
                                        k = k0 + dk
                                        if k < self.nz:
                                            self.grid_m_t[i, j, k] = 0.0
                                            self.grid_m_c[i, j, k] = 0.0
                                            self.grid_m_f[i, j, k] = 0.0
                                            self.grid_psi_t[i, j, k] = 0.0
                                            self.grid_rho_c[i, j, k] = 0.0
                                            self.grid_T[i, j, k] = 0.0
                                            self.grid_v_t[i, j, k, 0] = 0.0
                                            self.grid_v_t[i, j, k, 1] = 0.0
                                            self.grid_v_t[i, j, k, 2] = 0.0
                                            self.grid_v_c[i, j, k, 0] = 0.0
                                            self.grid_v_c[i, j, k, 1] = 0.0
                                            self.grid_v_c[i, j, k, 2] = 0.0
                                            self.grid_v_f[i, j, k, 0] = 0.0
                                            self.grid_v_f[i, j, k, 1] = 0.0
                                            self.grid_v_f[i, j, k, 2] = 0.0
                                            if use_t2 != 0:
                                                self.grid_m_t2[i, j, k] = 0.0
                                                self.grid_psi_t2[i, j, k] = 0.0
                                                self.grid_v_t2[i, j, k, 0] = 0.0
                                                self.grid_v_t2[i, j, k, 1] = 0.0
                                                self.grid_v_t2[i, j, k, 2] = 0.0
                                            if use_cap != 0:
                                                self.grid_m_s[i, j, k] = 0.0
                                                self.grid_v_s[i, j, k, 0] = 0.0
                                                self.grid_v_s[i, j, k, 1] = 0.0
                                                self.grid_v_s[i, j, k, 2] = 0.0
                                            if use_era != 0:
                                                self.grid_m_e[i, j, k] = 0.0
                                                self.grid_era_det[i, j, k] = 0
                                                self.grid_v_e[i, j, k, 0] = 0.0
                                                self.grid_v_e[i, j, k, 1] = 0.0
                                                self.grid_v_e[i, j, k, 2] = 0.0

        @ti.kernel
        def p2g(self, dt: ti.f32, heat_v2: ti.i32):
            inv_dx = self.inv_dx
            dx = self.dx
            inv_dx_sq4 = 4.0 * inv_dx * inv_dx

            for p in range(self.n_particles):
                m_p = self.mass[p]
                if m_p > 0.0:
                    vol_p = self.volume[p]
                    p_val = self.pressure[p]
                    v_x = self.vel[p, 0]
                    v_y = self.vel[p, 1]
                    v_z = self.vel[p, 2]
                    is_p = self.is_proj[p]
                    f_m = self.fuze_mode[p]
                    m_grid_mul = 1.0
                    # V9.14 6-Field Contact + Projectile Crack-Seam Decoupling (Field 4 breaks B-spline hoop coupling!)
                    mid_p = self.mat_id[p]
                    is_proj_frac_f = (
                        is_p > 0 and self.damage[p] >= 0.92
                        and (mid_p == MAT_PROJECTILE_STEEL or mid_p == MAT_SOFT_STEEL)
                        and f_m != 4 and f_m != 7 and f_m != 8
                    )
                    is_frac_f = (is_p == 0 and (f_m & 256) == 0 and mid_p != MAT_EXPLOSIVE and mid_p != MAT_WATER and self.damage[p] >= 0.92) or is_proj_frac_f
                    is_small_aphe_early = (f_m == FUZE_TIME_DELAY and self.he_yield[p] > 1.15 and self.J_rel[p] < 4.5)
                    is_det_gas_s = (heat_v2 == 0 and is_p > 0 and mid_p == MAT_EXPLOSIVE and self.is_detonated[p] == 1 and f_m != HESH_PLASTIC_HE and not is_small_aphe_early)
                    field_id = (4 if is_frac_f else (3 if (f_m & 256) != 0 else (5 if (f_m & 512) != 0 else 0))) if is_p == 0 else (4 if is_proj_frac_f else (2 if (f_m == 7 or f_m == 8 or is_det_gas_s) else 1))
                    psi_p = ti.min(1.0, self.damage[p] + 0.8 * self.ep_pl[p]) if (field_id == 0 or field_id == 3 or field_id == 5) else 0.0
                    rho_c_p = (m_p / ti.max(1e-12, vol_p)) if field_id == 1 else 0.0
                    # Per-plate bitmask (low 8 bits = plate_id) so detonation wave stays isolated inside struck ERA brick!
                    era_det_bit = (1 << (ti.max(0, (f_m & 255) - 1) & 30)) if (is_p == 0 and self.mat_id[p] == MAT_EXPLOSIVE and self.is_detonated[p] == 1) else 0

                    px_n = self.pos[p, 0] * inv_dx + 3.0
                    py_n = self.pos[p, 1] * inv_dx + 3.0
                    pz_n = self.pos[p, 2] * inv_dx + 3.0

                    b_x = int(ti.floor(px_n - 0.5))
                    b_y = int(ti.floor(py_n - 0.5))
                    b_z = int(ti.floor(pz_n - 0.5))

                    fx_0 = px_n - float(b_x)
                    fy_0 = py_n - float(b_y)
                    fz_0 = pz_n - float(b_z)

                    w_x = ti.Vector([
                        0.5 * (1.5 - fx_0) ** 2,
                        0.75 - (fx_0 - 1.0) ** 2,
                        0.5 * (fx_0 - 0.5) ** 2
                    ])
                    w_y = ti.Vector([
                        0.5 * (1.5 - fy_0) ** 2,
                        0.75 - (fy_0 - 1.0) ** 2,
                        0.5 * (fy_0 - 0.5) ** 2
                    ])
                    w_z = ti.Vector([
                        0.5 * (1.5 - fz_0) ** 2,
                        0.75 - (fz_0 - 1.0) ** 2,
                        0.5 * (fz_0 - 0.5) ** 2
                    ])

                    dpx = ti.Vector([(-fx_0) * dx, (1.0 - fx_0) * dx, (2.0 - fx_0) * dx])
                    dpy = ti.Vector([(-fy_0) * dx, (1.0 - fy_0) * dx, (2.0 - fy_0) * dx])
                    dpz = ti.Vector([(-fz_0) * dx, (1.0 - fz_0) * dx, (2.0 - fz_0) * dx])

                    s00 = -p_val + self.stress[p, 0, 0]
                    s01 = self.stress[p, 0, 1]
                    s02 = self.stress[p, 0, 2]
                    s10 = self.stress[p, 1, 0]
                    s11 = -p_val + self.stress[p, 1, 1]
                    s12 = self.stress[p, 1, 2]
                    s20 = self.stress[p, 2, 0]
                    s21 = self.stress[p, 2, 1]
                    s22 = -p_val + self.stress[p, 2, 2]

                    coef = -dt * inv_dx_sq4 * vol_p

                    a00 = m_p * self.C[p, 0, 0] + coef * s00
                    a01 = m_p * self.C[p, 0, 1] + coef * s01
                    a02 = m_p * self.C[p, 0, 2] + coef * s02
                    a10 = m_p * self.C[p, 1, 0] + coef * s10
                    a11 = m_p * self.C[p, 1, 1] + coef * s11
                    a12 = m_p * self.C[p, 1, 2] + coef * s12
                    a20 = m_p * self.C[p, 2, 0] + coef * s20
                    a21 = m_p * self.C[p, 2, 1] + coef * s21
                    a22 = m_p * self.C[p, 2, 2] + coef * s22

                    # V9.11 Hoist active 4x4x4 block marking outside the 27-iteration stencil loop (1-8 writes vs 27!)
                    bx0 = ti.max(0, b_x) >> 2
                    bx1 = ti.min(self.nx - 1, b_x + 2) >> 2
                    by0 = ti.max(0, b_y) >> 2
                    by1 = ti.min(self.ny - 1, b_y + 2) >> 2
                    bz0 = ti.max(0, b_z) >> 2
                    bz1 = ti.min(self.nz - 1, b_z + 2) >> 2
                    for bxi in range(bx0, bx1 + 1):
                        for byi in range(by0, by1 + 1):
                            for bzi in range(bz0, bz1 + 1):
                                self.block_active[bxi, byi, bzi] = 1

                    for i in range(3):
                        gx = b_x + i
                        if 0 <= gx < self.nx:
                            wi = w_x[i]
                            dx_i = dpx[i]
                            for j in range(3):
                                gy = b_y + j
                                if 0 <= gy < self.ny:
                                    wij = wi * w_y[j]
                                    dy_j = dpy[j]
                                    aff_xy0 = a00 * dx_i + a01 * dy_j
                                    aff_xy1 = a10 * dx_i + a11 * dy_j
                                    aff_xy2 = a20 * dx_i + a21 * dy_j
                                    for k in range(3):
                                        gz = b_z + k
                                        if 0 <= gz < self.nz:
                                            w_tot = wij * w_z[k]
                                            dz_k = dpz[k]
                                            aff_x = aff_xy0 + a02 * dz_k
                                            aff_y = aff_xy1 + a12 * dz_k
                                            aff_z = aff_xy2 + a22 * dz_k

                                            inc_m = w_tot * m_p
                                            inc_m_grid = inc_m * m_grid_mul
                                            mom_x = w_tot * (m_p * v_x + aff_x)
                                            mom_y = w_tot * (m_p * v_y + aff_y)
                                            mom_z = w_tot * (m_p * v_z + aff_z)

                                            ti.atomic_add(self.grid_T[gx, gy, gz], inc_m_grid * self.temp[p])

                                            if field_id == 0:
                                                ti.atomic_add(self.grid_m_t[gx, gy, gz], inc_m_grid)
                                                ti.atomic_add(self.grid_psi_t[gx, gy, gz], inc_m * psi_p)
                                                if era_det_bit != 0:
                                                    ti.atomic_or(self.grid_era_det[gx, gy, gz], era_det_bit)
                                                ti.atomic_add(self.grid_v_t[gx, gy, gz, 0], mom_x)
                                                ti.atomic_add(self.grid_v_t[gx, gy, gz, 1], mom_y)
                                                ti.atomic_add(self.grid_v_t[gx, gy, gz, 2], mom_z)
                                            elif field_id == 5:
                                                ti.atomic_add(self.grid_m_t2[gx, gy, gz], inc_m_grid)
                                                ti.atomic_add(self.grid_psi_t2[gx, gy, gz], inc_m * psi_p)
                                                if era_det_bit != 0:
                                                    ti.atomic_or(self.grid_era_det[gx, gy, gz], era_det_bit)
                                                ti.atomic_add(self.grid_v_t2[gx, gy, gz, 0], mom_x)
                                                ti.atomic_add(self.grid_v_t2[gx, gy, gz, 1], mom_y)
                                                ti.atomic_add(self.grid_v_t2[gx, gy, gz, 2], mom_z)
                                            elif field_id == 1:
                                                ti.atomic_add(self.grid_m_c[gx, gy, gz], inc_m)
                                                ti.atomic_add(self.grid_rho_c[gx, gy, gz], inc_m * rho_c_p)
                                                ti.atomic_add(self.grid_v_c[gx, gy, gz, 0], mom_x)
                                                ti.atomic_add(self.grid_v_c[gx, gy, gz, 1], mom_y)
                                                ti.atomic_add(self.grid_v_c[gx, gy, gz, 2], mom_z)
                                            elif field_id == 3:
                                                ti.atomic_add(self.grid_m_e[gx, gy, gz], inc_m_grid)
                                                if era_det_bit != 0:
                                                    ti.atomic_or(self.grid_era_det[gx, gy, gz], era_det_bit)
                                                ti.atomic_add(self.grid_v_e[gx, gy, gz, 0], mom_x)
                                                ti.atomic_add(self.grid_v_e[gx, gy, gz, 1], mom_y)
                                                ti.atomic_add(self.grid_v_e[gx, gy, gz, 2], mom_z)
                                            elif field_id == 4:
                                                ti.atomic_add(self.grid_m_f[gx, gy, gz], inc_m_grid)
                                                ti.atomic_add(self.grid_v_f[gx, gy, gz, 0], mom_x)
                                                ti.atomic_add(self.grid_v_f[gx, gy, gz, 1], mom_y)
                                                ti.atomic_add(self.grid_v_f[gx, gy, gz, 2], mom_z)
                                            else:
                                                ti.atomic_add(self.grid_m_s[gx, gy, gz], inc_m)
                                                ti.atomic_add(self.grid_v_s[gx, gy, gz, 0], mom_x)
                                                ti.atomic_add(self.grid_v_s[gx, gy, gz, 1], mom_y)
                                                ti.atomic_add(self.grid_v_s[gx, gy, gz, 2], mom_z)

        @ti.func
        def _resolve_pair_contact(self, mA: ti.f32, mB: ti.f32, vA, vB, grad_n, mu: ti.f32, rho_B: ti.f32, psi_lock: ti.f32):
            vA_out = vA
            vB_out = vB
            g_norm = ti.sqrt(grad_n[0] * grad_n[0] + grad_n[1] * grad_n[1] + grad_n[2] * grad_n[2])
            if g_norm > 1e-12:
                n_c = grad_n / g_norm
                dv = vB - vA
                v_rel_n = dv[0] * n_c[0] + dv[1] * n_c[1] + dv[2] * n_c[2]
                if v_rel_n < 0.0:
                    p_dyn_n = 0.5 * rho_B * (v_rel_n * v_rel_n)
                    hydro_bite = 0.0
                    bite_lock = 0.0
                    if rho_B > 12000.0:
                        # Dense DU/WHA APFSDS: unchanged V8.17 hydrodynamic crater bite + high-obliquity rod gate
                        h_lin = ti.max(0.0, ti.min(1.0, (p_dyn_n - 0.25e9) / 0.40e9))
                        hydro_bite = h_lin * h_lin * (3.0 - 2.0 * h_lin)
                        dv_mag = ti.sqrt(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2])
                        if dv_mag > 900.0:
                            cos_ob = (-v_rel_n) / dv_mag
                            ob_gate = ti.max(0.0, ti.min(1.0, (cos_ob - 0.174) / 0.085))
                            spd_gate = ti.max(0.0, ti.min(1.0, (dv_mag - 900.0) / 250.0))
                            rod_bite = ob_gate * ob_gate * (3.0 - 2.0 * ob_gate) * spd_gate
                            if rod_bite > hydro_bite:
                                hydro_bite = rod_bite
                        normal_gate = ti.max(0.0, ti.min(1.0, (-v_rel_n - 80.0) / 140.0))
                        bite_lock = ti.max(hydro_bite, psi_lock * normal_gate)
                    else:
                        # V9.13 Steel / Conventional AP: true hydrodynamic stagnation starts at higher P_dyn,n (0.90..1.80 GPa)
                        # and plastic crater-lip interlock stays partial (0.25) so 52-60 deg sloped plates don't weld v_tan = 0.
                        h_lin = ti.max(0.0, ti.min(1.0, (p_dyn_n - 0.90e9) / 0.90e9))
                        hydro_bite = h_lin * h_lin * (3.0 - 2.0 * h_lin)
                        normal_gate = ti.max(0.0, ti.min(1.0, (-v_rel_n - 140.0) / 180.0))
                        bite_lock = ti.max(hydro_bite, 0.25 * psi_lock * normal_gate)

                    inv_m_sum = 1.0 / (mA + mB)
                    imp_n = -v_rel_n * (mA * mB) * inv_m_sum
                    dvn_B = imp_n / mB
                    dvn_A = -imp_n / mA

                    v_tan = dv - v_rel_n * n_c
                    v_tan_mag = ti.sqrt(v_tan[0] * v_tan[0] + v_tan[1] * v_tan[1] + v_tan[2] * v_tan[2])

                    t_c = ti.Vector([0.0, 0.0, 0.0])
                    dvf_B = 0.0
                    dvf_A = 0.0
                    if v_tan_mag > 1e-8:
                        t_c = v_tan / v_tan_mag
                        imp_stick = v_tan_mag * (mA * mB) * inv_m_sum
                        imp_coulomb = ti.min(mu * imp_n, imp_stick)
                        imp_f = imp_coulomb + bite_lock * (imp_stick - imp_coulomb)
                        dvf_B = imp_f / mB
                        dvf_A = imp_f / mA

                    vB_out = vB + dvn_B * n_c - dvf_B * t_c
                    vA_out = vA + dvn_A * n_c + dvf_A * t_c
            return vA_out, vB_out

        @ti.kernel
        def grid_op(self, use_era: ti.i32, use_cap: ti.i32, use_t2: ti.i32):
            mu_cs = 0.015
            # V9.11.0 Sparse 2x2x2 Sub-Block 6-Field Grid Op (8x fewer threads launched vs full grid!)
            for bi2, bj2, bk2 in ti.ndrange(self.bx2, self.by2, self.bz2):
                if self.block_active[bi2 >> 1, bj2 >> 1, bk2 >> 1] == 0:
                    continue
                i0 = bi2 * 2
                j0 = bj2 * 2
                k0 = bk2 * 2
                for di in range(2):
                    i = i0 + di
                    if i < self.nx:
                        for dj in range(2):
                            j = j0 + dj
                            if j < self.ny:
                                for dk in range(2):
                                    k = k0 + dk
                                    if k < self.nz:
                                        mt = self.grid_m_t[i, j, k]
                                        mt2 = self.grid_m_t2[i, j, k] if use_t2 != 0 else 0.0
                                        mc = self.grid_m_c[i, j, k]
                                        ms = self.grid_m_s[i, j, k] if use_cap != 0 else 0.0
                                        me = self.grid_m_e[i, j, k] if use_era != 0 else 0.0
                                        mf = self.grid_m_f[i, j, k]
                                        m_node = mt + mt2 + mc + ms + me + mf
                                        if m_node > 1e-12:
                                            self.grid_T[i, j, k] = self.grid_T[i, j, k] / m_node

                                            psi_t = ti.min(1.0, self.grid_psi_t[i, j, k] / mt) if mt > 1e-12 else 0.0
                                            psi_t2 = ti.min(1.0, self.grid_psi_t2[i, j, k] / mt2) if mt2 > 1e-12 else 0.0
                                            rho_c = (self.grid_rho_c[i, j, k] / mc) if mc > 1e-12 else 7850.0
                                            psi_lock = psi_t * psi_t
                                            psi_lock2 = psi_t2 * psi_t2
                                            mu_ts = 0.28 + 1.5 * psi_lock
                                            mu_tc = 0.05 * (1.0 - 0.6 * psi_t)
                                            mu_t2s = 0.28 + 1.5 * psi_lock2
                                            mu_t2c = 0.05 * (1.0 - 0.6 * psi_t2)

                                            vt = ti.Vector([0.0, 0.0, 0.0])
                                            if mt > 1e-12:
                                                inv_mt = 1.0 / mt
                                                vt = ti.Vector([
                                                    self.grid_v_t[i, j, k, 0] * inv_mt,
                                                    self.grid_v_t[i, j, k, 1] * inv_mt,
                                                    self.grid_v_t[i, j, k, 2] * inv_mt
                                                ])

                                            vt2 = ti.Vector([0.0, 0.0, 0.0])
                                            if mt2 > 1e-12:
                                                inv_mt2 = 1.0 / mt2
                                                vt2 = ti.Vector([
                                                    self.grid_v_t2[i, j, k, 0] * inv_mt2,
                                                    self.grid_v_t2[i, j, k, 1] * inv_mt2,
                                                    self.grid_v_t2[i, j, k, 2] * inv_mt2
                                                ])

                                            vc = ti.Vector([0.0, 0.0, 0.0])
                                            if mc > 1e-12:
                                                inv_mc = 1.0 / mc
                                                vc = ti.Vector([
                                                    self.grid_v_c[i, j, k, 0] * inv_mc,
                                                    self.grid_v_c[i, j, k, 1] * inv_mc,
                                                    self.grid_v_c[i, j, k, 2] * inv_mc
                                                ])

                                            vs = ti.Vector([0.0, 0.0, 0.0])
                                            if ms > 1e-12:
                                                inv_ms = 1.0 / ms
                                                vs = ti.Vector([
                                                    self.grid_v_s[i, j, k, 0] * inv_ms,
                                                    self.grid_v_s[i, j, k, 1] * inv_ms,
                                                    self.grid_v_s[i, j, k, 2] * inv_ms
                                                ])

                                            ve = ti.Vector([0.0, 0.0, 0.0])
                                            if me > 1e-12:
                                                inv_me = 1.0 / me
                                                ve = ti.Vector([
                                                    self.grid_v_e[i, j, k, 0] * inv_me,
                                                    self.grid_v_e[i, j, k, 1] * inv_me,
                                                    self.grid_v_e[i, j, k, 2] * inv_me
                                                ])

                                            vf = ti.Vector([0.0, 0.0, 0.0])
                                            if mf > 1e-12:
                                                inv_mf = 1.0 / mf
                                                vf = ti.Vector([
                                                    self.grid_v_f[i, j, k, 0] * inv_mf,
                                                    self.grid_v_f[i, j, k, 1] * inv_mf,
                                                    self.grid_v_f[i, j, k, 2] * inv_mf
                                                ])

                                            if 1 <= i < self.nx - 1 and 1 <= j < self.ny - 1 and 1 <= k < self.nz - 1:
                                                if mt > 1e-12 and ms > 1e-12:
                                                    g_ts = ti.Vector([
                                                        (self.grid_m_s[i + 1, j, k] - self.grid_m_s[i - 1, j, k]) - (self.grid_m_t[i + 1, j, k] - self.grid_m_t[i - 1, j, k]),
                                                        (self.grid_m_s[i, j + 1, k] - self.grid_m_s[i, j - 1, k]) - (self.grid_m_t[i, j + 1, k] - self.grid_m_t[i, j - 1, k]),
                                                        (self.grid_m_s[i, j, k + 1] - self.grid_m_s[i, j, k - 1]) - (self.grid_m_t[i, j, k + 1] - self.grid_m_t[i, j, k - 1])
                                                    ])
                                                    vt, vs = self._resolve_pair_contact(mt, ms, vt, vs, g_ts, mu_ts, 2700.0, psi_lock)

                                                if mc > 1e-12 and ms > 1e-12:
                                                    g_cs = ti.Vector([
                                                        (self.grid_m_c[i + 1, j, k] - self.grid_m_c[i - 1, j, k]) - (self.grid_m_s[i + 1, j, k] - self.grid_m_s[i - 1, j, k]),
                                                        (self.grid_m_c[i, j + 1, k] - self.grid_m_c[i, j - 1, k]) - (self.grid_m_s[i, j + 1, k] - self.grid_m_s[i, j - 1, k]),
                                                        (self.grid_m_c[i, j, k + 1] - self.grid_m_c[i, j, k - 1]) - (self.grid_m_s[i, j, k + 1] - self.grid_m_s[i, j, k - 1])
                                                    ])
                                                    vs, vc = self._resolve_pair_contact(ms, mc, vs, vc, g_cs, mu_cs, 0.0, 0.0)

                                                if mt > 1e-12 and mc > 1e-12:
                                                    g_tc = ti.Vector([
                                                        (self.grid_m_c[i + 1, j, k] - self.grid_m_c[i - 1, j, k]) - (self.grid_m_t[i + 1, j, k] - self.grid_m_t[i - 1, j, k]),
                                                        (self.grid_m_c[i, j + 1, k] - self.grid_m_c[i, j - 1, k]) - (self.grid_m_t[i, j + 1, k] - self.grid_m_t[i, j - 1, k]),
                                                        (self.grid_m_c[i, j, k + 1] - self.grid_m_c[i, j, k - 1]) - (self.grid_m_t[i, j, k + 1] - self.grid_m_t[i, j, k - 1])
                                                    ])
                                                    vt, vc = self._resolve_pair_contact(mt, mc, vt, vc, g_tc, mu_tc, rho_c, psi_lock)

                                                if mt > 1e-12 and ms > 1e-12 and mc > 1e-12:
                                                    g_ts2 = ti.Vector([
                                                        (self.grid_m_s[i + 1, j, k] - self.grid_m_s[i - 1, j, k]) - (self.grid_m_t[i + 1, j, k] - self.grid_m_t[i - 1, j, k]),
                                                        (self.grid_m_s[i, j + 1, k] - self.grid_m_s[i, j - 1, k]) - (self.grid_m_t[i, j + 1, k] - self.grid_m_t[i, j - 1, k]),
                                                        (self.grid_m_s[i, j, k + 1] - self.grid_m_s[i, j, k - 1]) - (self.grid_m_t[i, j, k + 1] - self.grid_m_t[i, j, k - 1])
                                                    ])
                                                    vt, vs = self._resolve_pair_contact(mt, ms, vt, vs, g_ts2, mu_ts, 2700.0, psi_lock)

                                                if me > 1e-12:
                                                    if mt > 1e-12:
                                                        g_te = ti.Vector([
                                                            (self.grid_m_e[i + 1, j, k] - self.grid_m_e[i - 1, j, k]) - (self.grid_m_t[i + 1, j, k] - self.grid_m_t[i - 1, j, k]),
                                                            (self.grid_m_e[i, j + 1, k] - self.grid_m_e[i, j - 1, k]) - (self.grid_m_t[i, j + 1, k] - self.grid_m_t[i, j - 1, k]),
                                                            (self.grid_m_e[i, j, k + 1] - self.grid_m_e[i, j, k - 1]) - (self.grid_m_t[i, j, k + 1] - self.grid_m_t[i, j, k - 1])
                                                        ])
                                                        vt, ve = self._resolve_pair_contact(mt, me, vt, ve, g_te, 0.15, 7850.0, 0.0)
                                                    if mc > 1e-12:
                                                        g_ec = ti.Vector([
                                                            (self.grid_m_c[i + 1, j, k] - self.grid_m_c[i - 1, j, k]) - (self.grid_m_e[i + 1, j, k] - self.grid_m_e[i - 1, j, k]),
                                                            (self.grid_m_c[i, j + 1, k] - self.grid_m_c[i, j - 1, k]) - (self.grid_m_e[i, j + 1, k] - self.grid_m_e[i, j - 1, k]),
                                                            (self.grid_m_c[i, j, k + 1] - self.grid_m_c[i, j, k - 1]) - (self.grid_m_e[i, j, k + 1] - self.grid_m_e[i, j, k - 1])
                                                        ])
                                                        ve, vc = self._resolve_pair_contact(me, mc, ve, vc, g_ec, 0.08, rho_c, psi_lock)
                                                    if ms > 1e-12:
                                                        g_es = ti.Vector([
                                                            (self.grid_m_s[i + 1, j, k] - self.grid_m_s[i - 1, j, k]) - (self.grid_m_e[i + 1, j, k] - self.grid_m_e[i - 1, j, k]),
                                                            (self.grid_m_s[i, j + 1, k] - self.grid_m_s[i, j - 1, k]) - (self.grid_m_e[i, j + 1, k] - self.grid_m_e[i, j - 1, k]),
                                                            (self.grid_m_s[i, j, k + 1] - self.grid_m_s[i, j, k - 1]) - (self.grid_m_e[i, j, k + 1] - self.grid_m_e[i, j, k - 1])
                                                        ])
                                                        ve, vs = self._resolve_pair_contact(me, ms, ve, vs, g_es, 0.18, 2700.0, 0.0)

                                                if mf > 1e-12:
                                                    if mt > 1e-12:
                                                        g_tf = ti.Vector([
                                                            (self.grid_m_f[i + 1, j, k] - self.grid_m_f[i - 1, j, k]) - (self.grid_m_t[i + 1, j, k] - self.grid_m_t[i - 1, j, k]),
                                                            (self.grid_m_f[i, j + 1, k] - self.grid_m_f[i, j - 1, k]) - (self.grid_m_t[i, j + 1, k] - self.grid_m_t[i, j - 1, k]),
                                                            (self.grid_m_f[i, j, k + 1] - self.grid_m_f[i, j, k - 1]) - (self.grid_m_t[i, j, k + 1] - self.grid_m_t[i, j, k - 1])
                                                        ])
                                                        vt, vf = self._resolve_pair_contact(mt, mf, vt, vf, g_tf, 0.20, 7850.0, 0.0)
                                                    if mc > 1e-12:
                                                        g_fc = ti.Vector([
                                                            (self.grid_m_c[i + 1, j, k] - self.grid_m_c[i - 1, j, k]) - (self.grid_m_f[i + 1, j, k] - self.grid_m_f[i - 1, j, k]),
                                                            (self.grid_m_c[i, j + 1, k] - self.grid_m_c[i, j - 1, k]) - (self.grid_m_f[i, j + 1, k] - self.grid_m_f[i, j - 1, k]),
                                                            (self.grid_m_c[i, j, k + 1] - self.grid_m_c[i, j, k - 1]) - (self.grid_m_f[i, j, k + 1] - self.grid_m_f[i, j, k - 1])
                                                        ])
                                                        vf, vc = self._resolve_pair_contact(mf, mc, vf, vc, g_fc, 0.08, rho_c, 0.0)
                                                    if ms > 1e-12:
                                                        g_fs = ti.Vector([
                                                            (self.grid_m_s[i + 1, j, k] - self.grid_m_s[i - 1, j, k]) - (self.grid_m_f[i + 1, j, k] - self.grid_m_f[i - 1, j, k]),
                                                            (self.grid_m_s[i, j + 1, k] - self.grid_m_s[i, j - 1, k]) - (self.grid_m_f[i, j + 1, k] - self.grid_m_f[i, j - 1, k]),
                                                            (self.grid_m_s[i, j, k + 1] - self.grid_m_s[i, j, k - 1]) - (self.grid_m_f[i, j, k + 1] - self.grid_m_f[i, j, k - 1])
                                                        ])
                                                        vf, vs = self._resolve_pair_contact(mf, ms, vf, vs, g_fs, 0.15, 2700.0, 0.0)
                                                    if me > 1e-12:
                                                        g_fe = ti.Vector([
                                                            (self.grid_m_e[i + 1, j, k] - self.grid_m_e[i - 1, j, k]) - (self.grid_m_f[i + 1, j, k] - self.grid_m_f[i - 1, j, k]),
                                                            (self.grid_m_e[i, j + 1, k] - self.grid_m_e[i, j - 1, k]) - (self.grid_m_f[i, j + 1, k] - self.grid_m_f[i, j - 1, k]),
                                                            (self.grid_m_e[i, j, k + 1] - self.grid_m_e[i, j, k - 1]) - (self.grid_m_f[i, j, k + 1] - self.grid_m_f[i, j, k - 1])
                                                        ])
                                                        vf, ve = self._resolve_pair_contact(mf, me, vf, ve, g_fe, 0.15, 7850.0, 0.0)

                                                if mt2 > 1e-12:
                                                    if mt > 1e-12:
                                                        g_tt2 = ti.Vector([
                                                            (self.grid_m_t2[i + 1, j, k] - self.grid_m_t2[i - 1, j, k]) - (self.grid_m_t[i + 1, j, k] - self.grid_m_t[i - 1, j, k]),
                                                            (self.grid_m_t2[i, j + 1, k] - self.grid_m_t2[i, j - 1, k]) - (self.grid_m_t[i, j + 1, k] - self.grid_m_t[i, j - 1, k]),
                                                            (self.grid_m_t2[i, j, k + 1] - self.grid_m_t2[i, j, k - 1]) - (self.grid_m_t[i, j, k + 1] - self.grid_m_t[i, j, k - 1])
                                                        ])
                                                        vt, vt2 = self._resolve_pair_contact(mt, mt2, vt, vt2, g_tt2, 0.22, 7850.0, 0.0)
                                                    if ms > 1e-12:
                                                        g_t2s = ti.Vector([
                                                            (self.grid_m_s[i + 1, j, k] - self.grid_m_s[i - 1, j, k]) - (self.grid_m_t2[i + 1, j, k] - self.grid_m_t2[i - 1, j, k]),
                                                            (self.grid_m_s[i, j + 1, k] - self.grid_m_s[i, j - 1, k]) - (self.grid_m_t2[i, j + 1, k] - self.grid_m_t2[i, j - 1, k]),
                                                            (self.grid_m_s[i, j, k + 1] - self.grid_m_s[i, j, k - 1]) - (self.grid_m_t2[i, j, k + 1] - self.grid_m_t2[i, j, k - 1])
                                                        ])
                                                        vt2, vs = self._resolve_pair_contact(mt2, ms, vt2, vs, g_t2s, mu_t2s, 2700.0, psi_lock2)
                                                    if mc > 1e-12:
                                                        g_t2c = ti.Vector([
                                                            (self.grid_m_c[i + 1, j, k] - self.grid_m_c[i - 1, j, k]) - (self.grid_m_t2[i + 1, j, k] - self.grid_m_t2[i - 1, j, k]),
                                                            (self.grid_m_c[i, j + 1, k] - self.grid_m_c[i, j - 1, k]) - (self.grid_m_t2[i, j + 1, k] - self.grid_m_t2[i, j - 1, k]),
                                                            (self.grid_m_c[i, j, k + 1] - self.grid_m_c[i, j, k - 1]) - (self.grid_m_t2[i, j, k + 1] - self.grid_m_t2[i, j, k - 1])
                                                        ])
                                                        vt2, vc = self._resolve_pair_contact(mt2, mc, vt2, vc, g_t2c, mu_t2c, rho_c, psi_lock2)
                                                    if ms > 1e-12 and mc > 1e-12:
                                                        g_t2s2 = ti.Vector([
                                                            (self.grid_m_s[i + 1, j, k] - self.grid_m_s[i - 1, j, k]) - (self.grid_m_t2[i + 1, j, k] - self.grid_m_t2[i - 1, j, k]),
                                                            (self.grid_m_s[i, j + 1, k] - self.grid_m_s[i, j - 1, k]) - (self.grid_m_t2[i, j + 1, k] - self.grid_m_t2[i, j - 1, k]),
                                                            (self.grid_m_s[i, j, k + 1] - self.grid_m_s[i, j, k - 1]) - (self.grid_m_t2[i, j, k + 1] - self.grid_m_t2[i, j, k - 1])
                                                        ])
                                                        vt2, vs = self._resolve_pair_contact(mt2, ms, vt2, vs, g_t2s2, mu_t2s, 2700.0, psi_lock2)
                                                    if me > 1e-12:
                                                        g_t2e = ti.Vector([
                                                            (self.grid_m_e[i + 1, j, k] - self.grid_m_e[i - 1, j, k]) - (self.grid_m_t2[i + 1, j, k] - self.grid_m_t2[i - 1, j, k]),
                                                            (self.grid_m_e[i, j + 1, k] - self.grid_m_e[i, j - 1, k]) - (self.grid_m_t2[i, j + 1, k] - self.grid_m_t2[i, j - 1, k]),
                                                            (self.grid_m_e[i, j, k + 1] - self.grid_m_e[i, j, k - 1]) - (self.grid_m_t2[i, j, k + 1] - self.grid_m_t2[i, j, k - 1])
                                                        ])
                                                        vt2, ve = self._resolve_pair_contact(mt2, me, vt2, ve, g_t2e, 0.15, 7850.0, 0.0)
                                                    if mf > 1e-12:
                                                        g_t2f = ti.Vector([
                                                            (self.grid_m_f[i + 1, j, k] - self.grid_m_f[i - 1, j, k]) - (self.grid_m_t2[i + 1, j, k] - self.grid_m_t2[i - 1, j, k]),
                                                            (self.grid_m_f[i, j + 1, k] - self.grid_m_f[i, j - 1, k]) - (self.grid_m_t2[i, j + 1, k] - self.grid_m_t2[i, j - 1, k]),
                                                            (self.grid_m_f[i, j, k + 1] - self.grid_m_f[i, j, k - 1]) - (self.grid_m_t2[i, j, k + 1] - self.grid_m_t2[i, j, k - 1])
                                                        ])
                                                        vt2, vf = self._resolve_pair_contact(mt2, mf, vt2, vf, g_t2f, 0.20, 7850.0, 0.0)

                                            self.grid_v_t[i, j, k, 0] = vt[0]
                                            self.grid_v_t[i, j, k, 1] = vt[1]
                                            self.grid_v_t[i, j, k, 2] = vt[2]
                                            if use_t2 != 0:
                                                self.grid_v_t2[i, j, k, 0] = vt2[0]
                                                self.grid_v_t2[i, j, k, 1] = vt2[1]
                                                self.grid_v_t2[i, j, k, 2] = vt2[2]
                                            self.grid_v_c[i, j, k, 0] = vc[0]
                                            self.grid_v_c[i, j, k, 1] = vc[1]
                                            self.grid_v_c[i, j, k, 2] = vc[2]
                                            if use_cap != 0:
                                                self.grid_v_s[i, j, k, 0] = vs[0]
                                                self.grid_v_s[i, j, k, 1] = vs[1]
                                                self.grid_v_s[i, j, k, 2] = vs[2]
                                            if use_era != 0:
                                                self.grid_v_e[i, j, k, 0] = ve[0]
                                                self.grid_v_e[i, j, k, 1] = ve[1]
                                                self.grid_v_e[i, j, k, 2] = ve[2]
                                            self.grid_v_f[i, j, k, 0] = vf[0]
                                            self.grid_v_f[i, j, k, 1] = vf[1]
                                            self.grid_v_f[i, j, k, 2] = vf[2]

        @ti.kernel
        def compute_telemetry(self):
            """On-GPU frame telemetry + energy/mass ledger (zero CPU NumPy reduction stall!)."""
            for idx in range(11):
                self.tel_stats[idx] = 0.0
            for p in range(self.n_particles):
                m_p = self.mass[p]
                if m_p > 0.0:
                    vx = self.vel[p, 0]
                    vy = self.vel[p, 1]
                    vz = self.vel[p, 2]
                    v2 = vx * vx + vy * vy + vz * vz
                    vmag = ti.sqrt(v2)
                    if self.is_proj[p] > 0:
                        ti.atomic_add(self.tel_stats[0], vmag)
                        ti.atomic_add(self.tel_stats[1], 1.0)
                    ti.atomic_max(self.tel_stats[2], vmag)
                    ti.atomic_max(self.tel_stats[3], self.damage[p])
                    ti.atomic_max(self.tel_stats[4], self.temp[p])
                    ti.atomic_max(self.tel_stats[5], self.pressure[p])
                    ti.atomic_add(self.tel_stats[6], 0.5 * m_p * v2)
                    ti.atomic_add(self.tel_stats[7], m_p * vx)
                    # V9.2.0 On-GPU thermal energy (kJ), elastic strain energy (kJ) & active mass (kg)
                    mid = self.mat_id[p]
                    cp = self.mat_params[mid, 7]
                    rho0 = ti.max(100.0, self.mat_params[mid, 8])
                    G_m = ti.max(1e8, self.mat_params[mid, 9])
                    c0 = ti.max(500.0, self.mat_eos[mid, 0])
                    K_m = rho0 * c0 * c0
                    vol_p = m_p / rho0
                    p_gpa = self.pressure[p] * 1e-9
                    s_gpa = self.stress_eff[p] * 1e-9
                    # Compute in GPa^2 * 1e18 / Pa -> 1e15 kJ-safe scaling (no float32 overflow!)
                    e_el_p = vol_p * ((p_gpa * p_gpa) / (2.0 * (K_m * 1e-9)) + (s_gpa * s_gpa) / (6.0 * (G_m * 1e-9))) * 1e6
                    e_th_p = m_p * cp * ti.max(0.0, self.temp[p] - 298.0) * 1e-3
                    ti.atomic_add(self.tel_stats[8], e_th_p)
                    ti.atomic_add(self.tel_stats[9], e_el_p)
                    ti.atomic_add(self.tel_stats[10], m_p)

        @ti.kernel
        def handle_explosives(self, dt: ti.f32, heat_v2: ti.i32):
            h2 = (2.35 * self.dx) ** 2
            # 0. V9.11 Authentic Mechanical Inertia Setback Striker Integrator (APHE/APHECBC base fuzes)
            for k in range(32):
                self.proj_vax_sum[k] = 0.0
                self.proj_mass_sum[k] = 0.0
                self.proj_impacted[k] = 0
                self.proj_body_cnt[k] = 0
                self.proj_det_flag[k] = 0
            for i in range(self.proj_start, self.n_particles):
                if self.mass[i] > 0.0 and self.mat_id[i] == MAT_EXPLOSIVE and self.is_detonated[i] == 1 and self.fuze_mode[i] != HESH_PLASTIC_HE:
                    pid_e = self.is_proj[i]
                    if 0 < pid_e < 32:
                        self.proj_det_flag[pid_e] = 1
                if self.mass[i] > 0.0 and self.mat_id[i] == MAT_PROJECTILE_STEEL:
                    fm = self.fuze_mode[i]
                    if fm != SACRIFICIAL_JACKET and fm != THIN_WINDSCREEN and self.damage[i] < 0.85:
                        pid_i = self.is_proj[i]
                        if 0 < pid_i < 32:
                            ax = self.proj_axes[pid_i, 0]
                            ay = self.proj_axes[pid_i, 1]
                            az = self.proj_axes[pid_i, 2]
                            v_ax_i = self.vel[i, 0] * ax + self.vel[i, 1] * ay + self.vel[i, 2] * az
                            ti.atomic_add(self.proj_vax_sum[pid_i], self.mass[i] * v_ax_i)
                            ti.atomic_add(self.proj_mass_sum[pid_i], self.mass[i])
                elif self.mass[i] > 0.0 and self.mat_id[i] == MAT_FUZE and self.fuze_mode[i] == 3:
                    pid_f = self.is_proj[i]
                    if 0 < pid_f < 32:
                        ti.atomic_add(self.proj_body_cnt[pid_f], 1)
                        if self.damage[i] > 0.85:
                            ti.atomic_add(self.proj_impacted[pid_f], 1)

            for k in range(1, 32):
                m_tot = self.proj_mass_sum[k]
                if m_tot > 1e-9:
                    v_curr = self.proj_vax_sum[k] / m_tot
                    v_prev = self.proj_fuze_cfg[k, 2]
                    if v_prev < -1.0e8:
                        self.proj_fuze_cfg[k, 2] = v_curr
                        self.proj_fuze_cfg[k, 3] = 0.0
                        self.proj_fuze_cfg[k, 4] = 0.0
                    else:
                        a_raw = ti.max(0.0, (v_prev - v_curr) / ti.max(1e-9, dt))
                        alpha = ti.min(1.0, dt / 5.0e-6)
                        a_ema = (1.0 - alpha) * self.proj_fuze_cfg[k, 3] + alpha * a_raw
                        self.proj_fuze_cfg[k, 2] = v_curr
                        self.proj_fuze_cfg[k, 3] = a_ema
                        a_pre = self.proj_fuze_cfg[k, 0]
                        accum = self.proj_fuze_cfg[k, 4]
                        if a_ema > a_pre:
                            accum = accum + (a_ema - a_pre) * dt
                        elif a_ema < 0.5 * a_pre:
                            accum = ti.max(0.0, accum - 2.5e4 * dt)
                        self.proj_fuze_cfg[k, 4] = accum

            # 1. Multi-Mode Fuze Trigger Phase
            for i in range(self.proj_start, self.n_particles):
                if self.mat_id[i] == MAT_FUZE and self.is_triggered[i] == 0 and self.mass[i] > 0.0:
                    fmode = self.fuze_mode[i]
                    if fmode == 9:  # Inert rear pyrotechnic tracer plug (visual only)
                        continue
                    p_val = self.pressure[i]
                    dmg = self.damage[i]
                    eps = self.ep_pl[i]
                    pid_i = self.is_proj[i]

                    triggered = 0
                    if fmode == 0:  # FUZE_CONTACT
                        if p_val > 5.0e8 or dmg > 0.25 or eps > 0.15:
                            triggered = 1
                    elif fmode == 1:  # FUZE_INERTIAL_DECEL
                        if dmg > 0.20 or eps > 0.12 or p_val > 8.0e8:
                            triggered = 1
                    elif fmode == 2:  # FUZE_CRUSH
                        if eps > 0.25 or dmg > 0.35:
                            triggered = 1
                    elif fmode == 3:  # FUZE_TIME_DELAY: Authentic mechanical inertia setback striker
                        setback_armed = 0
                        if 0 < pid_i < 32:
                            if self.proj_fuze_cfg[pid_i, 4] >= self.proj_fuze_cfg[pid_i, 1]:
                                setback_armed = 1
                        if setback_armed == 1 or dmg > 0.45 or eps > 0.25:
                            triggered = 1

                    if triggered == 1:
                        self.is_triggered[i] = 1
                        self.detonation_timer[i] = self.fuze_delay[i]
                        pid_i = self.is_proj[i]
                        for j in range(self.proj_start, self.n_particles):
                            if self.mat_id[j] == MAT_FUZE and self.is_proj[j] == pid_i and self.is_triggered[j] == 0 and self.mass[j] > 0.0:
                                self.is_triggered[j] = 1
                                self.detonation_timer[j] = self.fuze_delay[j]

            # 2. Sequential Detonation & Contiguous Wave Propagation
            for i in range(self.proj_start, self.n_particles):
                if self.is_triggered[i] == 1 and self.is_detonated[i] == 0 and self.mass[i] > 0.0:
                    mid = self.mat_id[i]
                    if mid == MAT_FUZE:
                        fmode = self.fuze_mode[i]
                        # V9.12 Assembly-level Fuze Failure (>50% of base fuze shattered before delay expires -> DUD_SHATTERED)
                        pid_d = self.is_proj[i]
                        if fmode == 3 and self.detonation_timer[i] > dt and 0 < pid_d < 32 and self.proj_body_cnt[pid_d] > 0 and (2 * self.proj_impacted[pid_d] > self.proj_body_cnt[pid_d]):
                            self.is_triggered[i] = -1
                            continue
                        self.detonation_timer[i] -= dt
                        if self.detonation_timer[i] <= 0.0:
                            self.is_detonated[i] = 1
                            pid_i = self.is_proj[i]
                            if fmode == 1 or fmode == 5:
                                for j in range(self.proj_start, self.n_particles):
                                    if self.mat_id[j] == MAT_EXPLOSIVE and self.is_proj[j] == pid_i and self.is_triggered[j] == 0 and self.mass[j] > 0.0:
                                        self.is_triggered[j] = 1
                                        self.detonation_timer[j] = 0.0
                            else:
                                for j in range(self.proj_start, self.n_particles):
                                    if self.mat_id[j] == MAT_EXPLOSIVE and self.is_proj[j] == pid_i and self.is_triggered[j] == 0 and self.mass[j] > 0.0:
                                        dx_p = self.pos[j, 0] - self.pos[i, 0]
                                        dy_p = self.pos[j, 1] - self.pos[i, 1]
                                        dz_p = self.pos[j, 2] - self.pos[i, 2]
                                        d2 = dx_p * dx_p + dy_p * dy_p + dz_p * dz_p
                                        if d2 <= h2:
                                            self.is_triggered[j] = 1
                                            self.detonation_timer[j] = ti.sqrt(d2) / 7400.0

                    elif mid == MAT_EXPLOSIVE:
                        self.detonation_timer[i] -= dt
                        if self.detonation_timer[i] <= 0.0:
                            self.is_detonated[i] = 1
                            self.temp[i] = ti.min(4500.0, self.temp[i] + 3500.0)
                            self.damage[i] = 1.0
                            pid_i = self.is_proj[i]
                            if 0 < pid_i < 32 and self.fuze_mode[i] != HESH_PLASTIC_HE:
                                self.proj_det_flag[pid_i] = 1

                            ax = self.proj_axes[pid_i, 0]
                            ay = self.proj_axes[pid_i, 1]
                            az = self.proj_axes[pid_i, 2]
                            cx = self.proj_axes[pid_i, 3]
                            cy = self.proj_axes[pid_i, 4]
                            cz = self.proj_axes[pid_i, 5]

                            for j in range(self.proj_start, self.n_particles):
                                if self.is_proj[j] == pid_i and self.mass[j] > 0.0:
                                    if self.mat_id[j] == MAT_EXPLOSIVE and self.is_triggered[j] == 0:
                                        dx_p = self.pos[j, 0] - self.pos[i, 0]
                                        dy_p = self.pos[j, 1] - self.pos[i, 1]
                                        dz_p = self.pos[j, 2] - self.pos[i, 2]
                                        d2 = dx_p * dx_p + dy_p * dy_p + dz_p * dz_p
                                        if d2 <= h2:
                                            self.is_triggered[j] = 1
                                            self.detonation_timer[j] = ti.sqrt(d2) / 7400.0
                                    elif self.fuze_mode[j] == 4 and self.is_triggered[j] == 0:  # LINER_CONE shocked once
                                        dx_p = self.pos[j, 0] - self.pos[i, 0]
                                        dy_p = self.pos[j, 1] - self.pos[i, 1]
                                        dz_p = self.pos[j, 2] - self.pos[i, 2]
                                        if dx_p * dx_p + dy_p * dy_p + dz_p * dz_p <= h2:
                                            old_trig = ti.atomic_max(self.is_triggered[j], 1)
                                            if old_trig == 0:
                                                if self.temp[j] < 1150.0:
                                                    self.temp[j] = 1150.0
                                                self.damage[j] = 0.20

                                                if heat_v2 == 0:
                                                    rx = self.pos[j, 0] - cx
                                                    ry = self.pos[j, 1] - cy
                                                    rz = self.pos[j, 2] - cz
                                                    proj_len = rx * ax + ry * ay + rz * az
                                                    r_perp_x = rx - proj_len * ax
                                                    r_perp_y = ry - proj_len * ay
                                                    r_perp_z = rz - proj_len * az
                                                    r_perp = ti.sqrt(r_perp_x * r_perp_x + r_perp_y * r_perp_y + r_perp_z * r_perp_z)

                                                    cone_prog = ti.min(1.0, ti.max(0.0, self.fuze_delay[j]))
                                                    v_collapse = 2650.0 * (1.0 - 0.30 * cone_prog)
                                                    v_axial_tay = 1150.0 * (1.0 - 0.35 * cone_prog)
                                                    if r_perp > 1e-6:
                                                        inv_r = 1.0 / r_perp
                                                        ti.atomic_add(self.vel[j, 0], -v_collapse * (r_perp_x * inv_r) + v_axial_tay * ax)
                                                        ti.atomic_add(self.vel[j, 1], -v_collapse * (r_perp_y * inv_r) + v_axial_tay * ay)
                                                        ti.atomic_add(self.vel[j, 2], -v_collapse * (r_perp_z * inv_r) + v_axial_tay * az)
                                                    else:
                                                        ti.atomic_add(self.vel[j, 0], (v_collapse + v_axial_tay) * ax)
                                                        ti.atomic_add(self.vel[j, 1], (v_collapse + v_axial_tay) * ay)
                                                        ti.atomic_add(self.vel[j, 2], (v_collapse + v_axial_tay) * az)

            # 3. Birkhoff-MacDougall-Pugh-Taylor (BMPT) 3D Axisymmetric Stagnation & Jet Formation (v1 only; v2 is pure JWL-driven)
            r_stag = 2.20 * self.dx
            if heat_v2 == 0:
                for i in range(self.proj_start, self.n_particles):
                    if self.fuze_mode[i] == 4 and self.is_triggered[i] >= 1 and self.mass[i] > 0.0:
                        pid_i = self.is_proj[i]
                        ax = self.proj_axes[pid_i, 0]
                        ay = self.proj_axes[pid_i, 1]
                        az = self.proj_axes[pid_i, 2]
                        cx = self.proj_axes[pid_i, 3]
                        cy = self.proj_axes[pid_i, 4]
                        cz = self.proj_axes[pid_i, 5]

                        rx = self.pos[i, 0] - cx
                        ry = self.pos[i, 1] - cy
                        rz = self.pos[i, 2] - cz
                        proj_len = rx * ax + ry * ay + rz * az
                        r_perp_x = rx - proj_len * ax
                        r_perp_y = ry - proj_len * ay
                        r_perp_z = rz - proj_len * az
                        r_perp = ti.sqrt(r_perp_x * r_perp_x + r_perp_y * r_perp_y + r_perp_z * r_perp_z)

                        gx_j = ti.min(self.nx - 1, ti.max(0, int(self.pos[i, 0] * self.inv_dx + 3.0)))
                        gy_j = ti.min(self.ny - 1, ti.max(0, int(self.pos[i, 1] * self.inv_dx + 3.0)))
                        gz_j = ti.min(self.nz - 1, ti.max(0, int(self.pos[i, 2] * self.inv_dx + 3.0)))
                        in_free_air = (self.grid_m_t[gx_j, gy_j, gz_j] <= 1e-12 and self.grid_m_t2[gx_j, gy_j, gz_j] <= 1e-12 and self.grid_m_e[gx_j, gy_j, gz_j] <= 1e-12)

                        if self.is_detonated[i] == 0:
                            if r_perp <= r_stag:
                                self.is_detonated[i] = 1
                                cone_prog = ti.min(1.0, ti.max(0.0, self.fuze_delay[i]))
                                # V9.2.6 Preset-scaled BMPT tip-to-slug velocity gradient (Panzerfaust 0.72x / RPG 0.88x / HEAT-FS 1.0x)
                                v_scale_j = ti.max(0.50, ti.min(1.25, self.he_yield[i]))
                                v_jet = (8000.0 - 6000.0 * (cone_prog ** 0.78)) * v_scale_j
                                self.vel[i, 0] = v_jet * ax
                                self.vel[i, 1] = v_jet * ay
                                self.vel[i, 2] = v_jet * az
                                self.temp[i] = ti.min(1320.0, ti.max(self.temp[i], 1220.0))
                                self.damage[i] = 0.22
                            elif r_perp > 1e-6 and in_free_air and self.pressure[i] < 3.0e9:
                                inv_r = 1.0 / r_perp
                                v_rad = self.vel[i, 0] * (r_perp_x * inv_r) + self.vel[i, 1] * (r_perp_y * inv_r) + self.vel[i, 2] * (r_perp_z * inv_r)
                                if v_rad > -2200.0:
                                    dv_in = ti.min(450.0, -2200.0 - v_rad)
                                    self.vel[i, 0] += dv_in * (r_perp_x * inv_r)
                                    self.vel[i, 1] += dv_in * (r_perp_y * inv_r)
                                    self.vel[i, 2] += dv_in * (r_perp_z * inv_r)
                        else:
                            # V9.1.2/V9.2.6 Free-flight collimation ONLY: released immediately on armor or ERA contact!
                            if in_free_air and self.pressure[i] < 2.5e9:
                                v_ax = self.vel[i, 0] * ax + self.vel[i, 1] * ay + self.vel[i, 2] * az
                                v_tx = self.vel[i, 0] - v_ax * ax
                                v_ty = self.vel[i, 1] - v_ax * ay
                                v_tz = self.vel[i, 2] - v_ax * az
                                self.vel[i, 0] = v_ax * ax + 0.15 * v_tx
                                self.vel[i, 1] = v_ax * ay + 0.15 * v_ty
                                self.vel[i, 2] = v_ax * az + 0.15 * v_tz

        @ti.kernel
        def g2p_and_constitutive(self, dt: ti.f32, smoke_mode: ti.i32, heat_v2: ti.i32):
            inv_dx = self.inv_dx
            dx = self.dx
            inv_dx_sq4 = 4.0 * inv_dx * inv_dx
            c_limit = 0.20 / ti.max(1e-9, dt)
            tr_limit = 0.15 / ti.max(1e-9, dt)

            for p in range(self.n_particles):
                if self.mass[p] > 0.0:
                    is_p = self.is_proj[p]
                    f_m_p = self.fuze_mode[p]
                    mid_p0 = self.mat_id[p]
                    is_proj_frac_f = (
                        is_p > 0 and self.damage[p] >= 0.92
                        and (mid_p0 == MAT_PROJECTILE_STEEL or mid_p0 == MAT_SOFT_STEEL)
                        and f_m_p != 4 and f_m_p != 7 and f_m_p != 8
                    )
                    is_frac_f = (is_p == 0 and (f_m_p & 256) == 0 and mid_p0 != MAT_EXPLOSIVE and mid_p0 != MAT_WATER and self.damage[p] >= 0.92) or is_proj_frac_f
                    is_small_aphe_early = (f_m_p == FUZE_TIME_DELAY and self.he_yield[p] > 1.15 and self.J_rel[p] < 4.5)
                    is_det_gas_s = (heat_v2 == 0 and is_p > 0 and mid_p0 == MAT_EXPLOSIVE and self.is_detonated[p] == 1 and f_m_p != HESH_PLASTIC_HE and not is_small_aphe_early)
                    field_id = (4 if is_frac_f else (3 if (f_m_p & 256) != 0 else (5 if (f_m_p & 512) != 0 else 0))) if is_p == 0 else (4 if is_proj_frac_f else (2 if (f_m_p == 7 or f_m_p == 8 or is_det_gas_s) else 1))
                    px_n = self.pos[p, 0] * inv_dx + 3.0
                    py_n = self.pos[p, 1] * inv_dx + 3.0
                    pz_n = self.pos[p, 2] * inv_dx + 3.0

                    b_x = int(ti.floor(px_n - 0.5))
                    b_y = int(ti.floor(py_n - 0.5))
                    b_z = int(ti.floor(pz_n - 0.5))

                    fx_0 = px_n - float(b_x)
                    fy_0 = py_n - float(b_y)
                    fz_0 = pz_n - float(b_z)

                    w_x = ti.Vector([
                        0.5 * (1.5 - fx_0) ** 2,
                        0.75 - (fx_0 - 1.0) ** 2,
                        0.5 * (fx_0 - 0.5) ** 2
                    ])
                    w_y = ti.Vector([
                        0.5 * (1.5 - fy_0) ** 2,
                        0.75 - (fy_0 - 1.0) ** 2,
                        0.5 * (fy_0 - 0.5) ** 2
                    ])
                    w_z = ti.Vector([
                        0.5 * (1.5 - fz_0) ** 2,
                        0.75 - (fz_0 - 1.0) ** 2,
                        0.5 * (fz_0 - 0.5) ** 2
                    ])

                    dpx = ti.Vector([(-fx_0) * dx, (1.0 - fx_0) * dx, (2.0 - fx_0) * dx])
                    dpy = ti.Vector([(-fy_0) * dx, (1.0 - fy_0) * dx, (2.0 - fy_0) * dx])
                    dpz = ti.Vector([(-fz_0) * dx, (1.0 - fz_0) * dx, (2.0 - fz_0) * dx])

                    new_vx = 0.0
                    new_vy = 0.0
                    new_vz = 0.0

                    c00 = 0.0; c01 = 0.0; c02 = 0.0
                    c10 = 0.0; c11 = 0.0; c12 = 0.0
                    c20 = 0.0; c21 = 0.0; c22 = 0.0

                    for i in ti.static(range(3)):
                        gx = b_x + i
                        if 0 <= gx < self.nx:
                            wi = w_x[i]
                            dx_i = dpx[i]
                            for j in ti.static(range(3)):
                                gy = b_y + j
                                if 0 <= gy < self.ny:
                                    wij = wi * w_y[j]
                                    dy_j = dpy[j]
                                    for k in ti.static(range(3)):
                                        gz = b_z + k
                                        if 0 <= gz < self.nz:
                                            w_tot = wij * w_z[k]
                                            dz_k = dpz[k]
                                            gv_x = self.grid_v_t[gx, gy, gz, 0]
                                            gv_y = self.grid_v_t[gx, gy, gz, 1]
                                            gv_z = self.grid_v_t[gx, gy, gz, 2]
                                            if field_id == 1:
                                                gv_x = self.grid_v_c[gx, gy, gz, 0]
                                                gv_y = self.grid_v_c[gx, gy, gz, 1]
                                                gv_z = self.grid_v_c[gx, gy, gz, 2]
                                            elif field_id == 2:
                                                gv_x = self.grid_v_s[gx, gy, gz, 0]
                                                gv_y = self.grid_v_s[gx, gy, gz, 1]
                                                gv_z = self.grid_v_s[gx, gy, gz, 2]
                                            elif field_id == 3:
                                                gv_x = self.grid_v_e[gx, gy, gz, 0]
                                                gv_y = self.grid_v_e[gx, gy, gz, 1]
                                                gv_z = self.grid_v_e[gx, gy, gz, 2]
                                            elif field_id == 4:
                                                gv_x = self.grid_v_f[gx, gy, gz, 0]
                                                gv_y = self.grid_v_f[gx, gy, gz, 1]
                                                gv_z = self.grid_v_f[gx, gy, gz, 2]
                                            elif field_id == 5:
                                                gv_x = self.grid_v_t2[gx, gy, gz, 0]
                                                gv_y = self.grid_v_t2[gx, gy, gz, 1]
                                                gv_z = self.grid_v_t2[gx, gy, gz, 2]

                                            new_vx += w_tot * gv_x
                                            new_vy += w_tot * gv_y
                                            new_vz += w_tot * gv_z

                                            term = inv_dx_sq4 * w_tot
                                            c00 += term * gv_x * dx_i
                                            c01 += term * gv_x * dy_j
                                            c02 += term * gv_x * dz_k
                                            c10 += term * gv_y * dx_i
                                            c11 += term * gv_y * dy_j
                                            c12 += term * gv_y * dz_k
                                            c20 += term * gv_z * dx_i
                                            c21 += term * gv_z * dy_j
                                            c22 += term * gv_z * dz_k

                    c00 = ti.min(c_limit, ti.max(-c_limit, c00))
                    c01 = ti.min(c_limit, ti.max(-c_limit, c01))
                    c02 = ti.min(c_limit, ti.max(-c_limit, c02))
                    c10 = ti.min(c_limit, ti.max(-c_limit, c10))
                    c11 = ti.min(c_limit, ti.max(-c_limit, c11))
                    c12 = ti.min(c_limit, ti.max(-c_limit, c12))
                    c20 = ti.min(c_limit, ti.max(-c_limit, c20))
                    c21 = ti.min(c_limit, ti.max(-c_limit, c21))
                    c22 = ti.min(c_limit, ti.max(-c_limit, c22))

                    # Strain rate tensor D and Spin tensor W
                    d00 = c00; d11 = c11; d22 = c22
                    d01 = 0.5 * (c01 + c10)
                    d02 = 0.5 * (c02 + c20)
                    d12 = 0.5 * (c12 + c21)

                    w01 = 0.5 * (c01 - c10)
                    w02 = 0.5 * (c02 - c20)
                    w12 = 0.5 * (c12 - c21)

                    tr_d = ti.min(tr_limit, ti.max(-tr_limit, d00 + d11 + d22))
                    d_dev00 = d00 - tr_d / 3.0
                    d_dev11 = d11 - tr_d / 3.0
                    d_dev22 = d22 - tr_d / 3.0

                    mid = self.mat_id[p]
                    rho0 = self.mat_params[mid, 8]

                    # Phase 0: Exact Exponential 3D Relative Volume (Jacobian) Kinematics (V8.23)
                    j_old = self.J_rel[p]
                    j_new = ti.min(25.0, ti.max(0.15, j_old * ti.exp(ti.min(0.35, ti.max(-0.35, dt * tr_d)))))
                    self.J_rel[p] = j_new

                    rho_p = rho0 / j_new
                    self.rho[p] = rho_p
                    self.volume[p] = self.mass[p] / rho_p

                    eta = 1.0 - j_new

                    A_val = self.mat_params[mid, 0]
                    B_val = self.mat_params[mid, 1]
                    n_exp = self.mat_params[mid, 2]
                    C_rate = self.mat_params[mid, 3]
                    m_temp = self.mat_params[mid, 4]
                    Tr = self.mat_params[mid, 5]
                    Tm = self.mat_params[mid, 6]
                    Cp = self.mat_params[mid, 7]
                    G_mod = self.mat_params[mid, 9]

                    C0 = self.mat_eos[mid, 0]
                    S_coef = self.mat_eos[mid, 1]
                    gamma0 = self.mat_eos[mid, 2]
                    T_vapor = self.mat_eos[mid, 3]

                    # Phase 1: 3D Mie-Gruneisen Shock EOS & JWL
                    p_val = 0.0
                    if mid == MAT_EXPLOSIVE and self.is_detonated[p] == 1:
                        A_jwl = self.jwl_params[0]
                        B_jwl = self.jwl_params[1]
                        R1 = self.jwl_params[2]
                        R2 = self.jwl_params[3]
                        omega = self.jwl_params[4]
                        E0 = self.jwl_params[5]

                        V_rel = ti.max(0.25, j_new)
                        term1 = A_jwl * (1.0 - omega / (R1 * V_rel)) * ti.exp(-R1 * V_rel)
                        term2 = B_jwl * (1.0 - omega / (R2 * V_rel)) * ti.exp(-R2 * V_rel)
                        term3 = (omega * E0) / V_rel
                        vent_fade = 1.0
                        if self.fuze_mode[p] != HESH_PLASTIC_HE:
                            term3 = (omega * E0) / (V_rel ** (1.0 + omega))
                            if self.is_proj[p] > 0:
                                vent_fade = ti.max(0.0, ti.min(1.0, (14.0 - j_new) / 6.0))
                        y_scale = ti.max(0.05, ti.min(4.0, self.he_yield[p]))
                        jwl_cap = 18.0e9 if self.is_proj[p] == 0 else ti.min(90.0e9, 45.0e9 * ti.max(1.0, y_scale))
                        p_val = ti.min(jwl_cap, ti.max(0.0, (term1 + term2 + term3) * y_scale * vent_fade))
                    else:
                        if eta > 0.0:
                            # V8.23 Exact Mie-Gruneisen Shock Hugoniot EOS using mu = 1/J - 1
                            mu_raw = (1.0 / j_new) - 1.0
                            max_mu = 0.65 / ti.max(0.35, S_coef - 1.0)
                            mu_c = ti.min(max_mu, mu_raw)
                            denom = ti.max(0.22, 1.0 - (S_coef - 1.0) * mu_c)
                            P_comp = rho0 * (C0 ** 2) * mu_c * (1.0 + (1.0 - 0.5 * gamma0) * mu_c) / (denom * denom)
                            T_curr_eos = ti.min(5500.0, self.temp[p])
                            if T_curr_eos > Tr and self.damage[p] < 1.0 and mu_c > 0.005:
                                P_comp += ti.min(3.5e9, 0.25 * gamma0 * rho_p * Cp * (T_curr_eos - Tr) * (1.0 - self.damage[p]))
                            p_val = ti.min(120.0e9, ti.max(0.0, P_comp))
                            if mid == MAT_AL_FOAM and j_new > 0.35:
                                p_plateau = 22.0e6 + 65.0e6 * ti.max(0.0, 1.0 - j_new)
                                p_val = ti.min(p_val, p_plateau)
                        else:
                            K_mat = rho0 * (C0 ** 2)
                            p_tensile = K_mat * ti.max(-0.15, eta)
                            p_val = p_tensile * ((1.0 - self.damage[p]) ** 2)
                            if self.temp[p] >= T_vapor or self.damage[p] >= 1.0:
                                p_val = 0.0

                    # V9.12 Richard's-Rule latent heat of fusion arrest across the melting mushy zone
                    Cp_eff = Cp
                    T_now_cp = self.temp[p]
                    if mid == MAT_ICE:
                        if 271.15 <= T_now_cp <= 275.15:
                            Cp_eff = Cp + 83500.0
                    elif Tm > 450.0 and mid != MAT_EXPLOSIVE and mid != MAT_WATER and mid != MAT_JELLY:
                        if ti.abs(T_now_cp - Tm) <= 25.0:
                            Cp_eff = Cp + (0.35 * Cp * Tm) / 50.0

                    # Phase 2: 3D von Neumann-Richtmyer Shock Bulk Viscosity
                    if tr_d < 0.0 and eta > 0.0 and not (mid == MAT_EXPLOSIVE and self.is_detonated[p] == 1):
                        q_bulk = ti.min(4.0e9, rho_p * (0.25 * (dx * dx) * (tr_d * tr_d) - 0.04 * dx * C0 * tr_d))
                        p_val += q_bulk
                        dT_q = ti.min(180.0, (q_bulk * ti.abs(tr_d) * dt) / (rho0 * Cp_eff + 1e-6))
                        self.temp[p] = ti.min(5500.0, self.temp[p] + dT_q)

                    # V9.12 Grüneisen adiabatic compression/expansion temperature coupling (intact/lightly-damaged solids)
                    if not (mid == MAT_EXPLOSIVE and self.is_detonated[p] == 1) and self.damage[p] < 0.92 and j_new < 1.35:
                        dT_grun = ti.min(80.0, ti.max(-40.0, -gamma0 * self.temp[p] * tr_d * dt))
                        t_floor = 258.0 if mid == MAT_ICE else 298.0
                        self.temp[p] = ti.min(5500.0, ti.max(t_floor, self.temp[p] + dT_grun))

                    self.pressure[p] = p_val

                    # V9.1.0 ERA 5-State Machine: INTACT (0) | DEAD_PRESSED (-1) | TRIGGERED (1,0) | DETONATING (1,1) | SPENT (1,2)
                    if mid == MAT_EXPLOSIVE and self.is_proj[p] == 0:
                        if self.is_detonated[p] == 1:
                            if j_new > 8.0:
                                self.is_detonated[p] = 2  # SPENT vented gas
                                self.pressure[p] = 0.0
                                p_val = 0.0
                        elif self.is_detonated[p] == 2:
                            self.pressure[p] = 0.0
                            p_val = 0.0
                            self.temp[p] = ti.max(350.0, self.temp[p] - 1.5e6 * dt)
                        elif self.is_detonated[p] == 0:
                            cx = ti.min(self.nx - 1, ti.max(0, b_x + 1))
                            cy = ti.min(self.ny - 1, ti.max(0, b_y + 1))
                            cz = ti.min(self.nz - 1, ti.max(0, b_z + 1))
                            proj_m_near = 0.0
                            proj_v_max = 0.0
                            for di in ti.static(range(-1, 2)):
                                gi = ti.min(self.nx - 1, ti.max(0, cx + di))
                                for dj in ti.static(range(-1, 2)):
                                    gj = ti.min(self.ny - 1, ti.max(0, cy + dj))
                                    for dk in ti.static(range(-1, 2)):
                                        gk = ti.min(self.nz - 1, ti.max(0, cz + dk))
                                        mc = self.grid_m_c[gi, gj, gk]
                                        ms = self.grid_m_s[gi, gj, gk]
                                        proj_m_near += mc + ms
                                        if mc > 1e-12:
                                            vc = ti.sqrt(self.grid_v_c[gi, gj, gk, 0]**2 + self.grid_v_c[gi, gj, gk, 1]**2 + self.grid_v_c[gi, gj, gk, 2]**2)
                                            if vc > proj_v_max:
                                                proj_v_max = vc
                                        if ms > 1e-12:
                                            vs = ti.sqrt(self.grid_v_s[gi, gj, gk, 0]**2 + self.grid_v_s[gi, gj, gk, 1]**2 + self.grid_v_s[gi, gj, gk, 2]**2)
                                            if vs > proj_v_max:
                                                proj_v_max = vs
                            # Dead-pressing: low-velocity crush desensitizes ERA unless shocked >16 GPa
                            if self.is_triggered[p] == 0 and proj_v_max < 650.0 and p_val < 4.0e9 and (self.damage[p] > 0.55 or self.ep_pl[p] > 0.45):
                                self.is_triggered[p] = -1  # DEAD_PRESSED
                            if self.is_triggered[p] == -1:
                                if p_val > 16.0e9:
                                    self.is_triggered[p] = 1
                                    self.is_detonated[p] = 1
                                    self.temp[p] = ti.max(self.temp[p], 3600.0)
                                    self.damage[p] = 1.0
                            else:
                                direct_hit = (proj_m_near > 1e-12) and (proj_v_max > 850.0) and (p_val > 0.5e9 or self.ep_pl[p] > 0.10 or self.damage[p] > 0.18)
                                if direct_hit or p_val > 14.0e9:
                                    self.is_triggered[p] = 1
                                    self.is_detonated[p] = 1
                                    self.temp[p] = ti.max(self.temp[p], 3600.0)
                                    self.damage[p] = 1.0
                                elif self.is_triggered[p] == 0:
                                    my_era_bit = 1 << (ti.max(0, (self.fuze_mode[p] & 255) - 1) & 30)
                                    if (self.grid_era_det[cx, cy, cz] & my_era_bit) != 0:
                                        self.is_triggered[p] = 1
                                        self.detonation_timer[p] = dx / 7800.0  # D_CJ = 7,800 m/s
                                else:
                                    self.detonation_timer[p] -= dt
                                    if self.detonation_timer[p] <= 0.0:
                                        self.is_detonated[p] = 1
                                        self.temp[p] = ti.max(self.temp[p], 3600.0)
                                        self.damage[p] = 1.0

                    # JH-2 Ceramic Confined Dilatational Bulking Pressure
                    if mid == MAT_CERAMIC and eta > -0.02 and self.damage[p] > 0.05:
                        p_bulk_cer = ti.min(1.8e9, 0.35 * self.damage[p] * (1.0 - 0.5 * self.damage[p]) * A_val)
                        p_val += p_bulk_cer
                        self.pressure[p] = p_val

                    # Hyperelastic Mooney-Rivlin / Gent Shear Stiffening for NERA Elastomer (MAT_RUBBER)
                    G_eff = G_mod
                    if mid == MAT_RUBBER and eta > 0.0:
                        G_eff = ti.min(1.2e9, G_mod * (1.0 + 6.0 * eta + 25.0 * eta * eta))

                    # Phase 3: 3D Second-Order Midpoint Jaumann Objective Deviatoric Stress Rate
                    s00_old = self.stress[p, 0, 0]
                    s11_old = self.stress[p, 1, 1]
                    s22_old = self.stress[p, 2, 2]
                    s01_old = self.stress[p, 0, 1]
                    s02_old = self.stress[p, 0, 2]
                    s12_old = self.stress[p, 1, 2]

                    rot00_0 = 2.0 * (w01 * s01_old + w02 * s02_old)
                    rot11_0 = 2.0 * (-w01 * s01_old + w12 * s12_old)
                    rot22_0 = 2.0 * (-w02 * s02_old - w12 * s12_old)
                    rot01_0 = w01 * (s11_old - s00_old) + w02 * s12_old + w12 * s02_old
                    rot02_0 = w02 * (s22_old - s00_old) + w01 * s12_old - w12 * s01_old
                    rot12_0 = w12 * (s22_old - s11_old) - w01 * s02_old - w02 * s01_old

                    hdt = 0.5 * dt
                    s00_m = s00_old + hdt * rot00_0
                    s11_m = s11_old + hdt * rot11_0
                    s22_m = s22_old + hdt * rot22_0
                    s01_m = s01_old + hdt * rot01_0
                    s02_m = s02_old + hdt * rot02_0
                    s12_m = s12_old + hdt * rot12_0

                    rot00 = 2.0 * (w01 * s01_m + w02 * s02_m)
                    rot11 = 2.0 * (-w01 * s01_m + w12 * s12_m)
                    rot22 = 2.0 * (-w02 * s02_m - w12 * s12_m)
                    rot01 = w01 * (s11_m - s00_m) + w02 * s12_m + w12 * s02_m
                    rot02 = w02 * (s22_m - s00_m) + w01 * s12_m - w12 * s01_m
                    rot12 = w12 * (s22_m - s11_m) - w01 * s02_m - w02 * s01_m

                    s00_trial = s00_old + dt * (2.0 * G_eff * d_dev00 + rot00)
                    s11_trial = s11_old + dt * (2.0 * G_eff * d_dev11 + rot11)
                    s22_trial = s22_old + dt * (2.0 * G_eff * d_dev22 + rot22)
                    s01_trial = s01_old + dt * (2.0 * G_eff * d01 + rot01)
                    s02_trial = s02_old + dt * (2.0 * G_eff * d02 + rot02)
                    s12_trial = s12_old + dt * (2.0 * G_eff * d12 + rot12)

                    s_sq = (s00_trial ** 2 + s11_trial ** 2 + s22_trial ** 2 +
                            2.0 * (s01_trial ** 2 + s02_trial ** 2 + s12_trial ** 2))
                    s_eff = ti.sqrt(ti.max(0.0, 1.5 * s_sq))

                    # Phase 4: Johnson-Cook Constitutive Law & Capped Mohr-Coulomb Rubble
                    d_dev_sq = (d_dev00 ** 2 + d_dev11 ** 2 + d_dev22 ** 2 +
                                2.0 * (d01 ** 2 + d02 ** 2 + d12 ** 2))
                    eps_dot_eff = ti.sqrt((2.0 / 3.0) * d_dev_sq)
                    rate_factor = 1.0 + C_rate * ti.log(1.0 + ti.max(0.0, eps_dot_eff))

                    T_curr = self.temp[p]
                    T_star = ti.min(1.0, ti.max(0.0, (T_curr - Tr) / (Tm - Tr + 1e-6)))
                    thermal_softening = ti.max(0.0, 1.0 - (T_star ** m_temp))
                    if T_curr >= Tm:
                        thermal_softening = 0.0

                    ep_hard = ti.min(1.5, ti.max(1e-8, self.ep_pl[p]))
                    flow_stress = (A_val + B_val * (ep_hard ** n_exp)) * rate_factor * thermal_softening

                    # Material-specific hardening, JH-2 ceramic pressure strength, NERA rebound, & DU shear banding:
                    if mid == MAT_DU and T_star > 0.35 and eps_dot_eff > 300.0 and self.ep_pl[p] > 0.45:
                        flow_stress *= ti.max(0.25, 1.0 - 1.5 * T_star)
                    elif mid == MAT_TUNGSTEN:
                        flow_stress *= (1.0 + 0.10 * ti.min(2.0, self.ep_pl[p]))
                    elif mid == MAT_CERAMIC and p_val > 0.0:
                        p_star_cer = p_val / 5.9e9
                        flow_stress = ti.min(9.5e9, flow_stress * (1.0 + 1.45 * (p_star_cer ** 0.65)))
                        if self.damage[p] < 0.25 and p_val > 2.5e9:
                            flow_stress = ti.min(10.5e9, flow_stress + 0.32 * (p_val - 2.5e9) * (1.0 - 4.0 * self.damage[p]))
                    elif mid == MAT_RUBBER and p_val > 0.0:
                        flow_stress = ti.max(flow_stress, ti.min(0.45e9, 0.25 * p_val))
                    elif mid == MAT_TEXTOLITE and p_val > 0.0:
                        flow_stress = ti.min(1.2e9, flow_stress + 0.18 * p_val * (1.0 - 0.6 * self.damage[p]))
                    elif mid == MAT_KEVLAR:
                        if p_val > 0.0:
                            flow_stress = ti.min(flow_stress, 180.0e6)
                        else:
                            flow_stress = ti.max(flow_stress, 1.20e9 * (1.0 - 0.5 * self.damage[p]))
                    elif mid == MAT_CONCRETE and p_val > 0.0:
                        flow_stress = ti.min(240.0e6, flow_stress + 0.45 * p_val * (1.0 - 0.65 * self.damage[p]))
                    elif mid == MAT_SAND and p_val > 0.0:
                        flow_stress = ti.min(45.0e6, flow_stress + 0.35 * p_val)
                    elif mid == MAT_FABRIC:
                        if p_val > 0.0:
                            flow_stress = ti.min(flow_stress, 5.0e6)
                        else:
                            flow_stress = ti.max(flow_stress, 45.0e6 * (1.0 - 0.6 * self.damage[p]))
                    elif mid == MAT_GLASS and p_val > 0.0:
                        p_star_gl = p_val / 2.5e9
                        flow_stress = ti.min(2.2e9, flow_stress * (1.0 + 0.85 * (p_star_gl ** 0.65))) * (1.0 - 0.80 * self.damage[p])
                    elif mid == MAT_BONE and p_val > 0.0:
                        flow_stress = ti.min(135.0e6, flow_stress + 0.14 * p_val * (1.0 - 0.75 * self.damage[p]))
                    elif mid == MAT_WOOD and p_val > 0.0:
                        flow_stress = ti.min(140.0e6, flow_stress + 0.12 * p_val)

                    # V9.14 Physical dt-scaled thermal smoothing (capped below 0.85*Tm so 4500 K HE gas never boils adjacent steel/copper!)
                    if mid != MAT_EXPLOSIVE and mid != MAT_ICE:
                        t_gx = ti.min(self.nx - 1, ti.max(0, b_x + 1))
                        t_gy = ti.min(self.ny - 1, ti.max(0, b_y + 1))
                        t_gz = ti.min(self.nz - 1, ti.max(0, b_z + 1))
                        t_node = self.grid_T[t_gx, t_gy, t_gz]
                        if t_node > 290.0:
                            if t_node < self.temp[p]:
                                self.temp[p] = ti.min(5500.0, ti.max(298.0, self.temp[p] + 0.012 * (t_node - self.temp[p])))
                            else:
                                t_target = ti.min(t_node, 0.85 * Tm)
                                if t_target > self.temp[p]:
                                    t_blend = ti.min(0.004, 15.0 * dt)
                                    self.temp[p] = ti.min(5500.0, ti.max(298.0, self.temp[p] + t_blend * (t_target - self.temp[p])))

                    if self.is_proj[p] == 0 and (mid == MAT_RHA or mid == MAT_FHA or mid == MAT_CHA or mid == MAT_HHS or mid == MAT_SOFT_STEEL or mid == MAT_AL or mid == MAT_TITANIUM):
                        if (p_val > 1.8e9 or (p_val > 0.0 and self.ep_pl[p] > 0.04)) and eps_dot_eff > 400.0:
                            p_gate = ti.max(0.0, ti.min(1.0, (p_val - 1.5e9) / 3.0e9))
                            s_gate = ti.max(0.0, ti.min(1.0, (self.ep_pl[p] - 0.03) / 0.18)) if p_val > 0.0 else 0.0
                            asb_drive = ti.max(p_gate, s_gate)
                            asb_rate = ti.max(0.0, ti.min(1.0, (eps_dot_eff - 400.0) / 2500.0))
                            flow_stress /= (1.0 + (dx / 0.0023) * asb_drive * asb_rate)

                    dmg = self.damage[p]
                    # Projectile structural integrity: preserve residual cohesion under compression
                    res_factor = 0.0
                    if self.is_proj[p] > 0 and (mid == MAT_PROJECTILE_STEEL or mid == MAT_TUNGSTEN or mid == MAT_DU or mid == MAT_FHA):
                        res_factor = 0.35 if p_val > 0.0 else (0.15 if dmg < 0.90 else 0.0)
                    elif self.is_proj[p] > 0 and mid == MAT_WC:
                        res_factor = 0.14 if p_val > 0.0 else 0.0
                    if f_m_p == 8:
                        flow_stress *= 0.20
                    cohesion = flow_stress * ti.max(res_factor, 1.0 - dmg)

                    mu_f = self.rubble_friction[mid]
                    rubble_cap = 0.12 * flow_stress
                    if mid == MAT_CERAMIC:
                        rubble_cap = 0.32 * flow_stress
                    elif mid == MAT_CONCRETE:
                        rubble_cap = 95.0e6
                    elif mid == MAT_SAND:
                        rubble_cap = 35.0e6
                    elif mid == MAT_WATER:
                        rubble_cap = 0.0
                    elif mid == MAT_EXPLOSIVE or mid == MAT_FUZE or mid == MAT_RUBBER:
                        rubble_cap = 0.02 * flow_stress
                    elif mid == MAT_RHA or mid == MAT_CHA or mid == MAT_HHS or mid == MAT_FHA or mid == MAT_SOFT_STEEL:
                        rubble_cap = 0.08 * flow_stress

                    sigma_rubble = ti.min(rubble_cap, mu_f * ti.max(0.0, p_val))
                    yield_stress = cohesion + dmg * sigma_rubble

                    s00_new = s00_trial; s11_new = s11_trial; s22_new = s22_trial
                    s01_new = s01_trial; s02_new = s02_trial; s12_new = s12_trial
                    deps_p = 0.0

                    if s_eff > yield_stress and yield_stress > 1e3:
                        scale = yield_stress / (s_eff + 1e-6)
                        s00_new = s00_trial * scale
                        s11_new = s11_trial * scale
                        s22_new = s22_trial * scale
                        s01_new = s01_trial * scale
                        s02_new = s02_trial * scale
                        s12_new = s12_trial * scale

                        deps_p = (s_eff - yield_stress) / (3.0 * G_eff + 1e-6)
                        self.ep_pl[p] += deps_p
                        self.stress_eff[p] = yield_stress

                        dT = (0.90 * yield_stress * deps_p) / (rho0 * Cp_eff + 1e-6)
                        self.temp[p] = ti.min(5500.0, self.temp[p] + dT)
                    elif yield_stress <= 1e3:
                        s00_new = 0.0; s11_new = 0.0; s22_new = 0.0
                        s01_new = 0.0; s02_new = 0.0; s12_new = 0.0
                        deps_p = s_eff / (3.0 * G_eff + 1e-6)
                        self.ep_pl[p] += deps_p
                        self.stress_eff[p] = 0.0
                    else:
                        self.stress_eff[p] = s_eff

                    # Phase 5: Full 5-Parameter Johnson-Cook Dynamic Triaxial Damage & Spallation
                    D1 = self.mat_damage[mid, 0]
                    D2 = self.mat_damage[mid, 1]
                    D3 = self.mat_damage[mid, 2]
                    D4 = self.mat_damage[mid, 3]
                    D5 = self.mat_damage[mid, 4]

                    sigma_star = ti.min(2.5, ti.max(-1.5, -p_val / ti.max(yield_stress, 1e6)))

                    # Bridgman high-pressure ductility expansion under compressive shock (p_val > 0)
                    bridgman_factor = 1.0
                    if p_val > 0.0 and yield_stress > 1e6:
                        if mid == MAT_WC:
                            bridgman_factor = 1.0 + 0.6 * ti.min(5.0, p_val / yield_stress)
                        elif mid == MAT_PROJECTILE_STEEL and p_val < 0.95 * s_eff:
                            bridgman_factor = 1.0 + 1.8 * ti.min(8.0, p_val / yield_stress)
                        else:
                            bridgman_factor = 1.0 + 3.5 * ti.min(15.0, p_val / yield_stress)

                    rate_dmg = ti.max(0.5, 1.0 + D4 * ti.log(1.0 + ti.max(0.0, eps_dot_eff)))
                    temp_dmg = ti.max(0.5, 1.0 + D5 * T_star)
                    eps_f = (D1 + D2 * ti.exp(D3 * sigma_star)) * rate_dmg * temp_dmg * bridgman_factor

                    is_det_shell = (is_p > 0 and is_p < 32 and self.proj_det_flag[is_p] != 0)
                    ff_p = self.flaw_factor[p]
                    eps_f_max = 1.25
                    if mid == MAT_CERAMIC:
                        eps_f_max = 0.12
                    elif mid == MAT_COPPER:
                        eps_f_max = 2.00
                    elif mid == MAT_EXPLOSIVE or mid == MAT_FUZE:
                        eps_f_max = 0.05
                    elif mid == MAT_RUBBER:
                        eps_f_max = 2.50
                    elif mid == MAT_TUNGSTEN:
                        eps_f_max = 2.00
                    elif mid == MAT_WC:
                        eps_f_max = 0.35
                    elif mid == MAT_PROJECTILE_STEEL:
                        if is_det_shell and ff_p < 0.65 and p_val < 0.5 * yield_stress:
                            eps_f_max = ti.max(0.05, 0.22 * ti.exp(-1.8 * sigma_star))
                        else:
                            eps_f_max = 0.75
                    elif mid == MAT_CONCRETE:
                        eps_f_max = 0.04
                    elif mid == MAT_SAND:
                        eps_f_max = 0.06
                    elif mid == MAT_GOLD:
                        eps_f_max = 1.60
                    elif mid == MAT_FABRIC:
                        eps_f_max = 0.35
                    elif mid == MAT_JELLY:
                        eps_f_max = 0.55
                    elif mid == MAT_GLASS:
                        eps_f_max = 0.025
                    elif mid == MAT_LEAD:
                        eps_f_max = 2.20
                    elif mid == MAT_BONE:
                        eps_f_max = 0.035
                    elif mid == MAT_WOOD:
                        eps_f_max = 0.28
                    elif mid == MAT_ICE:
                        eps_f_max = 0.02
                    elif mid == MAT_RHA:
                        if p_val < 0.0:
                            eps_f_max = ti.max(0.14, 0.45 * ti.exp(-2.2 * sigma_star))
                        else:
                            eps_f_max = 0.55
                    elif mid == MAT_CHA:
                        if p_val < 0.0:
                            eps_f_max = ti.max(0.09, 0.32 * ti.exp(-2.4 * sigma_star))
                        else:
                            eps_f_max = 0.42
                    elif mid == MAT_HHS or mid == MAT_FHA:
                        if p_val < 0.0:
                            eps_f_max = ti.max(0.07, 0.26 * ti.exp(-2.6 * sigma_star))
                        else:
                            eps_f_max = 0.36
                    elif mid == MAT_SOFT_STEEL:
                        if p_val < 0.0:
                            eps_f_max = ti.max(0.22, 0.55 * ti.exp(-1.8 * sigma_star))
                        else:
                            eps_f_max = 0.70

                    eps_f = ti.min(eps_f_max, ti.max(0.005, eps_f))
                    if mid == MAT_COPPER and is_p > 0:
                        eps_f = ti.max(eps_f, 1.40)
                    if f_m_p == 8:
                        eps_f = ti.min(eps_f, 0.04)

                    if mid == MAT_DU and T_star > 0.35:
                        eps_f = ti.max(0.05, eps_f * 0.25)

                    # V9.14 Multi-mode crack-band localization: intact staves/Cu calm, weak-seam localization on armor petals/chunks
                    is_intact_stave = (is_det_shell and mid == MAT_PROJECTILE_STEEL and ff_p >= 0.65)
                    is_proj_cu = (self.is_proj[p] > 0 and mid == MAT_COPPER)
                    is_ductile_armor = (is_p == 0 and (mid == MAT_RHA or mid == MAT_SOFT_STEEL))
                    is_brittle_armor = (is_p == 0 and (mid == MAT_CHA or mid == MAT_HHS or mid == MAT_FHA))
                    is_armor_steel = (is_ductile_armor or is_brittle_armor)
                    if is_armor_steel and p_val < 0.0 and ff_p >= 0.90:
                        eps_f = ti.min(0.65, eps_f * 1.35)
                    eps_f = ti.max(0.005, eps_f * ff_p)
                    crack_loc = 1.0
                    dmg_cur = self.damage[p]
                    if is_intact_stave or is_proj_cu:
                        crack_loc = 1.0
                    elif is_armor_steel:
                        if p_val < 0.0:
                            if ff_p < 0.78:
                                crack_loc = 4.2 if dmg_cur > 0.40 else (2.4 if dmg_cur > 0.20 else 1.0)
                            else:
                                crack_loc = 1.0
                        else:
                            crack_loc = 1.8 if (dmg_cur > 0.60 and ff_p < 0.80) else 1.0
                    elif p_val < 0.0:
                        crack_loc = 4.2 if dmg_cur > 0.40 else (2.4 if dmg_cur > 0.20 else 1.0)
                    else:
                        crack_loc = 2.6 if dmg_cur > 0.55 else 1.0

                    can_grow_void = (
                        (p_val < 1.2 * yield_stress)
                        or (self.ep_pl[p] > 0.45 and mid == MAT_RHA)
                        or (self.ep_pl[p] > 0.35 and (mid == MAT_CHA or mid == MAT_HHS or mid == MAT_FHA))
                        or (self.ep_pl[p] > 0.60 and mid == MAT_SOFT_STEEL)
                        or (self.ep_pl[p] > 1.25 and mid != MAT_TUNGSTEN and mid != MAT_DU)
                        or (mid == MAT_DU and T_star > 0.45 and self.ep_pl[p] > 0.65)
                        or (mid == MAT_PROJECTILE_STEEL and p_val < 0.95 * s_eff and s_eff > 2.35e9)
                    )
                    if is_det_shell and mid == MAT_PROJECTILE_STEEL:
                        if ff_p >= 0.65:
                            if p_val > 0.45 * yield_stress:
                                can_grow_void = False
                            elif (-p_val + 0.667 * s_eff) > 0.85 * yield_stress:
                                can_grow_void = True
                        else:
                            if p_val > 1.1 * yield_stress:
                                can_grow_void = False
                            elif (-p_val + 0.85 * s_eff) > 0.72 * yield_stress:
                                can_grow_void = True
                    if is_ductile_armor:
                        if p_val > 2.2 * s_eff and p_val > 1.15 * yield_stress:
                            can_grow_void = False
                    elif is_brittle_armor:
                        if p_val > 2.4 * s_eff and p_val > 1.15 * yield_stress and ff_p >= 0.78:
                            can_grow_void = False
                    if mid == MAT_WC and p_val > 0.35 * yield_stress:
                        can_grow_void = False
                    # V9.12 Two-Stage Bažant Crack-Band Mesh-Convergent Fracture (nucleation <= 0.10 stays mesh-independent)
                    bazant_rate = 1.0
                    if self.is_proj[p] == 0 and self.damage[p] > 0.10 and mid != MAT_WATER and mid != MAT_JELLY and mid != MAT_EXPLOSIVE and mid != MAT_RUBBER:
                        bazant_rate = ti.min(2.20, ti.max(0.50, dx / 0.0075))
                    if deps_p > 0.0 and can_grow_void:
                        self.damage[p] += (deps_p / eps_f) * crack_loc * bazant_rate

                    P_spall = self.spall[mid] * ff_p
                    P_peak = 1.35 * P_spall
                    if p_val < -P_peak:
                        overstress = (-p_val - P_peak) / ti.max(1e6, P_peak)
                        spall_rate = ti.min(8.0e5, 3.0e5 * (1.0 + overstress * overstress)) * crack_loc
                        if is_det_shell and mid == MAT_PROJECTILE_STEEL:
                            spall_rate *= 0.75 if ff_p < 0.70 else 0.05
                        elif self.is_proj[p] > 0 and mid == MAT_COPPER:
                            spall_rate *= 0.05
                        elif self.is_proj[p] > 0 and (mid == MAT_TUNGSTEN or mid == MAT_DU or mid == MAT_PROJECTILE_STEEL):
                            spall_rate *= 0.05
                        elif self.is_proj[p] > 0 and (mid == MAT_WC or mid == MAT_LEAD):
                            spall_rate *= 0.10
                        self.damage[p] += spall_rate * dt

                    # V8.16 Multi-Metal Pyrophoric Ignition & Aerosolization (DU ember flash, Ti white-hot sparks, Al spall-flash)
                    t_ign = self.mat_pyro[mid, 0]
                    if t_ign > 0.0 and self.ox_fuel[p] > 0.0 and self.damage[p] >= 0.90 and self.temp[p] >= t_ign and j_new >= 1.15:
                        t_cap = self.mat_pyro[mid, 1]
                        h_rate = self.mat_pyro[mid, 2]
                        p_aero = self.mat_pyro[mid, 3]
                        burn_df = ti.min(self.ox_fuel[p], dt / 9.0e-5)
                        self.ox_fuel[p] -= burn_df
                        if self.temp[p] < t_cap:
                            self.temp[p] = ti.min(t_cap, self.temp[p] + h_rate * dt)
                        p_pyro = p_aero * (0.25 + 0.75 * self.ox_fuel[p]) / ti.max(1.0, j_new)
                        if p_pyro > self.pressure[p]:
                            self.pressure[p] = p_pyro

                    # V8.16 True Hypervelocity Metal Vaporisation (strictly gated at T > T_vapor, smooth ramp)
                    if self.temp[p] >= T_vapor and mid != MAT_WATER and mid != MAT_JELLY and mid != MAT_ICE:
                        self.damage[p] = 1.0
                        p_vap = ti.min(4.0e9, 0.15 * rho_p * Cp * ti.max(0.0, self.temp[p] - T_vapor) / ti.max(1.0, j_new))
                        if p_vap > self.pressure[p]:
                            self.pressure[p] = p_vap
                        s00_new = 0.0; s11_new = 0.0; s22_new = 0.0
                        s01_new = 0.0; s02_new = 0.0; s12_new = 0.0
                        self.stress_eff[p] = 0.0
                    if self.damage[p] > 1.0:
                        self.damage[p] = 1.0

                    # Optional Hull-Mounted Rim (is_fixed >= 25): exempt artificial mounting border from premature snapping
                    if self.is_fixed[p] >= 25:
                        self.damage[p] = 0.0

                    if self.damage[p] >= 1.0:
                        if self.pressure[p] < 0.0:
                            self.pressure[p] = 0.0
                        if sigma_rubble <= 1e3:
                            s00_new = 0.0; s11_new = 0.0; s22_new = 0.0
                            s01_new = 0.0; s02_new = 0.0; s12_new = 0.0
                            self.stress_eff[p] = 0.0

                    # V9.1.1 Inviscid Cavitation Fluid Branch (MAT_WATER):
                    # Zero deviatoric shear stress, instant tensile cavitation (p >= 0), no solid damage.
                    if mid == MAT_WATER:
                        if self.pressure[p] < 0.0:
                            self.pressure[p] = 0.0
                        s00_new = 0.0; s11_new = 0.0; s22_new = 0.0
                        s01_new = 0.0; s02_new = 0.0; s12_new = 0.0
                        self.stress_eff[p] = 0.0
                        self.damage[p] = 0.0
                    elif mid == MAT_JELLY:
                        # Authentic 10% ballistic gelatin cavitation cutoff (-1.2 MPa): allows massive temporary cavity expansion!
                        if self.pressure[p] < -1.2e6:
                            self.pressure[p] = -1.2e6
                    elif mid == MAT_ICE:
                        # Shock pressure-melting at 273.15 K -> inviscid meltwater slush; brittle tensile cap when frozen
                        if self.temp[p] >= 273.15:
                            if self.pressure[p] < 0.0:
                                self.pressure[p] = 0.0
                            s00_new = 0.0; s11_new = 0.0; s22_new = 0.0
                            s01_new = 0.0; s02_new = 0.0; s12_new = 0.0
                            self.stress_eff[p] = 0.0
                            self.damage[p] = 1.0
                        elif self.pressure[p] < -3.0e6:
                            self.pressure[p] = -3.0e6

                    # Phase 6: Optional Gradual Hull-Impedance Rim (active only when is_fixed > 0)
                    if self.is_fixed[p] > 0:
                        w_rim = ti.cast(self.is_fixed[p], ti.f32) * 0.01
                        rim_keep = ti.exp(-45000.0 * w_rim * w_rim * dt)
                        new_vx *= rim_keep
                        new_vy *= rim_keep
                        new_vz *= rim_keep

                    # Detonated gas expansion drag & zero shear
                    if mid == MAT_EXPLOSIVE and self.is_detonated[p] == 1:
                        s00_new = 0.0; s11_new = 0.0; s22_new = 0.0
                        s01_new = 0.0; s02_new = 0.0; s12_new = 0.0
                        self.stress_eff[p] = 0.0
                        if smoke_mode != 0 and j_new > 4.5:
                            # V9.2.1 Optional HE Smoke Plume Mode: late-stage atmospheric air drag,
                            # radiative/convective fireball cooling (3800 K -> 420 K), and gentle thermal buoyancy.
                            # Strictly gated to expanded gas (J > 4.5, well past the 20-45 GPa shockwave) so HESH/HE impact is untouched.
                            gas_drag = ti.exp(-6500.0 * dt)
                            new_vx *= gas_drag
                            new_vy = new_vy * gas_drag + 280.0 * dt
                            new_vz *= gas_drag
                            self.temp[p] = ti.max(420.0, self.temp[p] - 8.5e6 * dt)
                        elif j_new > 2.5:
                            gas_drag = ti.exp(-600.0 * dt)
                            new_vx *= gas_drag
                            new_vy *= gas_drag
                            new_vz *= gas_drag

                    # V9.2.6 Momentum-Conserving Shaped Charge Jet (v1 free-flight blend only; disabled in v2)
                    if heat_v2 == 0 and self.fuze_mode[p] == 4:
                        if self.is_detonated[p] == 0 and self.is_triggered[p] == 1 and p_val < 2.0e9:
                            new_vx = 0.65 * new_vx + 0.35 * self.vel[p, 0]
                            new_vy = 0.65 * new_vy + 0.35 * self.vel[p, 1]
                            new_vz = 0.65 * new_vz + 0.35 * self.vel[p, 2]

                    # (V8.10) Sub-calibre core_keep velocity blend removed: 3-field Bardenhagen
                    # contact naturally decouples core / carrier / armor with exact deflection.

                    v_sq = new_vx * new_vx + new_vy * new_vy + new_vz * new_vz
                    if v_sq > 10000.0 * 10000.0:
                        v_scale = 10000.0 / ti.sqrt(v_sq)
                        new_vx *= v_scale
                        new_vy *= v_scale
                        new_vz *= v_scale

                    new_px = self.pos[p, 0] + dt * new_vx
                    new_py = self.pos[p, 1] + dt * new_vy
                    new_pz = self.pos[p, 2] + dt * new_vz

                    # Open Void Scene Boundary: remove any particle that exits [0, L]
                    if new_px < 0.0 or new_px > self.lx or new_py < 0.0 or new_py > self.ly or new_pz < 0.0 or new_pz > self.lz:
                        self.mass[p] = 0.0
                        self.volume[p] = 0.0
                        self.vel[p, 0] = 0.0; self.vel[p, 1] = 0.0; self.vel[p, 2] = 0.0
                        self.pressure[p] = 0.0
                        self.stress_eff[p] = 0.0
                        for a in ti.static(range(3)):
                            for b in ti.static(range(3)):
                                self.C[p, a, b] = 0.0
                                self.stress[p, a, b] = 0.0
                    else:
                        self.pos[p, 0] = new_px
                        self.pos[p, 1] = new_py
                        self.pos[p, 2] = new_pz

                        self.vel[p, 0] = new_vx
                        self.vel[p, 1] = new_vy
                        self.vel[p, 2] = new_vz

                        self.C[p, 0, 0] = c00; self.C[p, 0, 1] = c01; self.C[p, 0, 2] = c02
                        self.C[p, 1, 0] = c10; self.C[p, 1, 1] = c11; self.C[p, 1, 2] = c12
                        self.C[p, 2, 0] = c20; self.C[p, 2, 1] = c21; self.C[p, 2, 2] = c22

                        self.stress[p, 0, 0] = s00_new
                        self.stress[p, 1, 1] = s11_new
                        self.stress[p, 2, 2] = s22_new
                        self.stress[p, 0, 1] = s01_new
                        self.stress[p, 1, 0] = s01_new
                        self.stress[p, 0, 2] = s02_new
                        self.stress[p, 2, 0] = s02_new
                        self.stress[p, 1, 2] = s12_new
                        self.stress[p, 2, 1] = s12_new


else:
    TaichiMPMCore = None
