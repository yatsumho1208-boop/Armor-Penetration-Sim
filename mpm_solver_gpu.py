"""
APS Terminal Ballistics Lab V8.0 - High-Fidelity 3D MLS-MPM Hydrocode Solver
=============================================================================
High-performance 3D Moving Least Squares Material Point Method (MLS-MPM)
hydrocode engine. Features:
1. Complete Johnson-Cook viscoplasticity (strain-rate hardening & thermal softening)
2. Taylor-Quinney adiabatic heat generation on plastic yield
3. Full 3D Jaumann objective stress rate tensor with rotational invariance
4. Johnson-Cook dynamic triaxial damage accumulation & ductile void failure
5. Continuum dynamic tensile spallation under reflected shock rarefaction
6. Depleted Uranium (DU) self-sharpening adiabatic shear localization
7. Multi-Mode fuzes (Contact, Inertial deceleration, Crush, Time-Delay)
8. Contiguous high-explosive detonation wave propagation
9. Jones-Wilkins-Lee (JWL) explosive equation of state expansion
10. Munroe-Neumann 3D shaped charge copper liner superplastic heating, Gurney
    inward collapse, and hypervelocity hydrodynamic axial jet formation
11. 3D von Neumann-Richtmyer shock bulk viscosity for physical shock dissipation
12. Structural hull impedance boundary absorption replacing 2D global damping
13. Multi-Core CPU Parallelization via Numba JIT (fastmath + prange) & GPU probe

Engineered for extreme physics fidelity matching and surpassing V7 2D standards.
"""

import math
import os
import subprocess
import time
import warnings
warnings.filterwarnings("ignore", category=SyntaxWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import numba as nb

from material_models_3d import (
    MAT_PARAMS, MAT_EOS_PARAMS, JWL_PARAMS, MAT_SPALL_STRENGTH, MAT_DAMAGE_PARAMS,
    MAT_RUBBLE_FRICTION, MAT_PYRO_PARAMS, MAT_WEIBULL_PARAMS,
    MAT_RHA, MAT_TUNGSTEN, MAT_AL, MAT_EXPLOSIVE, MAT_SOFT_STEEL, MAT_COPPER,
    MAT_FUZE, MAT_DU, MAT_CERAMIC, MAT_PROJECTILE_STEEL, MAT_RUBBER, MAT_TITANIUM,
    MAT_FHA, MAT_WC, MAT_KEVLAR, MAT_AL_FOAM, MAT_TEXTOLITE, MAT_CHA, MAT_HHS,
    MAT_CONCRETE, MAT_GOLD, MAT_SAND, MAT_WATER, MAT_FABRIC, MAT_JELLY,
    MAT_GLASS, MAT_LEAD, MAT_BONE, MAT_WOOD, MAT_ICE, DENSITY_MAP,
    FUZE_CONTACT, FUZE_INERTIAL_DECEL, FUZE_CRUSH, FUZE_TIME_DELAY,
    LINER_CONE, HESH_PLASTIC_HE, SUBCALIBRE_CORE, SACRIFICIAL_JACKET, THIN_WINDSCREEN
)

from version import APP_VERSION

__version__ = APP_VERSION
__module_version__ = "9.12.0"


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
# Numba JIT-Compiled High-Speed Physics Kernels (Runs at native C speed)
# ---------------------------------------------------------------------------

@nb.njit(fastmath=True, cache=True)
def _p2g_build_slabs_and_bbox(pos, mass, inv_dx, nx, ny, nz, slab_ids, order, slab_counts, slab_offsets):
    """
    O(N) counting bucket sort partitioning active particles into X-slabs of width 4 cells
    for race-free 2-pass Red-Black parallel P2G, while simultaneously computing the exact
    active 3D grid bounding box (gx_min..gx_max, gy_min..gy_max, gz_min..gz_max).
    """
    n_particles = pos.shape[0]
    n_slabs = slab_counts.shape[0]
    for s in range(n_slabs):
        slab_counts[s] = 0

    gx_min = nx - 1
    gx_max = 0
    gy_min = ny - 1
    gy_max = 0
    gz_min = nz - 1
    gz_max = 0

    for p in range(n_particles):
        if mass[p] <= 0.0:
            slab_ids[p] = -1
            continue
        bx = int(math.floor(pos[p, 0] * inv_dx + 2.5))
        by = int(math.floor(pos[p, 1] * inv_dx + 2.5))
        bz = int(math.floor(pos[p, 2] * inv_dx + 2.5))

        if bx < gx_min:
            gx_min = bx
        if bx + 2 > gx_max:
            gx_max = bx + 2
        if by < gy_min:
            gy_min = by
        if by + 2 > gy_max:
            gy_max = by + 2
        if bz < gz_min:
            gz_min = bz
        if bz + 2 > gz_max:
            gz_max = bz + 2

        sid = bx >> 2
        if sid < 0:
            sid = 0
        elif sid >= n_slabs:
            sid = n_slabs - 1
        slab_ids[p] = sid
        slab_counts[sid] += 1

    acc = 0
    for s in range(n_slabs):
        slab_offsets[s] = acc
        acc += slab_counts[s]
    slab_offsets[n_slabs] = acc

    # Reuse slab_counts as running write cursors
    for s in range(n_slabs):
        slab_counts[s] = slab_offsets[s]

    for p in range(n_particles):
        sid = slab_ids[p]
        if sid >= 0:
            dst = slab_counts[sid]
            order[dst] = p
            slab_counts[sid] = dst + 1

    if gx_min < 0:
        gx_min = 0
    if gx_max >= nx:
        gx_max = nx - 1
    if gy_min < 0:
        gy_min = 0
    if gy_max >= ny:
        gy_max = ny - 1
    if gz_min < 0:
        gz_min = 0
    if gz_max >= nz:
        gz_max = nz - 1

    return gx_min, gx_max, gy_min, gy_max, gz_min, gz_max


@nb.njit(parallel=True, fastmath=True, cache=True)
def p2g_kernel_cpu(pos, vel, C, mass, volume, pressure, stress, damage, ep_pl, mat_id, is_fixed, is_proj, fuze_mode, is_detonated,
                   nx, ny, nz, dx, inv_dx, dt,
                   grid_m, grid_v,
                   grid_m_t, grid_m_c, grid_m_s, grid_psi_t, grid_rho_c, grid_era_det,
                   grid_v_t, grid_v_c, grid_v_s,
                   order, slab_offsets, n_slabs):
    """
    2-Pass Red-Black X-Slab Parallel Particle-to-Grid Transfer (Numba multi-core, race-free).
    Slabs have width 4 cells while B-spline stencil spans 3 cells, so even slabs (0,2,4,...)
    and odd slabs (1,3,5,...) write to 100% disjoint X-slices with zero atomic contention!
    """
    n_even = (n_slabs + 1) // 2
    n_odd = n_slabs // 2

    for parity in range(2):
        n_group = n_even if parity == 0 else n_odd
        for g_idx in nb.prange(n_group):
            sid = g_idx * 2 + parity
            p_start = slab_offsets[sid]
            p_end = slab_offsets[sid + 1]
            for idx_p in range(p_start, p_end):
                p = order[idx_p]
                m_p = mass[p]
                if m_p <= 0.0:
                    continue

                vol_p = volume[p]
                p_val = pressure[p]
                v_x = vel[p, 0]
                v_y = vel[p, 1]
                v_z = vel[p, 2]
                is_p = is_proj[p]
                f_m = fuze_mode[p]
                # Keep Eulerian mass 1.0x everywhere (eliminates rigid-brick mass-cliff guillotine cuts!)
                m_grid_mul = 1.0
                field_id = 0 if is_p == 0 else (2 if (f_m == 7 or f_m == 8) else 1)
                psi_p = min(1.0, damage[p] + 0.8 * ep_pl[p]) if field_id == 0 else 0.0
                rho_c_p = (m_p / max(1e-12, vol_p)) if field_id == 1 else 0.0
                # Per-plate bitmask (low 8 bits = plate_id) so detonation wave stays isolated inside struck ERA brick!
                era_det_bit = (1 << (max(0, (f_m & 255) - 1) & 30)) if (is_p == 0 and mat_id[p] == MAT_EXPLOSIVE and is_detonated[p] == 1) else 0

                px_n = pos[p, 0] * inv_dx + 3.0
                py_n = pos[p, 1] * inv_dx + 3.0
                pz_n = pos[p, 2] * inv_dx + 3.0

                b_x = int(math.floor(px_n - 0.5))
                b_y = int(math.floor(py_n - 0.5))
                b_z = int(math.floor(pz_n - 0.5))

                fx_0 = px_n - b_x
                fy_0 = py_n - b_y
                fz_0 = pz_n - b_z

                wx_0 = 0.5 * (1.5 - fx_0)**2
                wx_1 = 0.75 - (fx_0 - 1.0)**2
                wx_2 = 0.5 * (fx_0 - 0.5)**2

                wy_0 = 0.5 * (1.5 - fy_0)**2
                wy_1 = 0.75 - (fy_0 - 1.0)**2
                wy_2 = 0.5 * (fy_0 - 0.5)**2

                wz_0 = 0.5 * (1.5 - fz_0)**2
                wz_1 = 0.75 - (fz_0 - 1.0)**2
                wz_2 = 0.5 * (fz_0 - 0.5)**2

                s00 = -p_val + stress[p, 0, 0]
                s01 = stress[p, 0, 1]
                s02 = stress[p, 0, 2]
                s10 = stress[p, 1, 0]
                s11 = -p_val + stress[p, 1, 1]
                s12 = stress[p, 1, 2]
                s20 = stress[p, 2, 0]
                s21 = stress[p, 2, 1]
                s22 = -p_val + stress[p, 2, 2]

                coef = -dt * 4.0 * (inv_dx * inv_dx) * vol_p

                a00 = m_p * C[p, 0, 0] + coef * s00
                a01 = m_p * C[p, 0, 1] + coef * s01
                a02 = m_p * C[p, 0, 2] + coef * s02
                a10 = m_p * C[p, 1, 0] + coef * s10
                a11 = m_p * C[p, 1, 1] + coef * s11
                a12 = m_p * C[p, 1, 2] + coef * s12
                a20 = m_p * C[p, 2, 0] + coef * s20
                a21 = m_p * C[p, 2, 1] + coef * s21
                a22 = m_p * C[p, 2, 2] + coef * s22

                w_x = (wx_0, wx_1, wx_2)
                w_y = (wy_0, wy_1, wy_2)
                w_z = (wz_0, wz_1, wz_2)
                dpx = (-fx_0 * dx, (1.0 - fx_0) * dx, (2.0 - fx_0) * dx)
                dpy = (-fy_0 * dx, (1.0 - fy_0) * dx, (2.0 - fy_0) * dx)
                dpz = (-fz_0 * dx, (1.0 - fz_0) * dx, (2.0 - fz_0) * dx)

                if b_x >= 0 and b_x + 2 < nx and b_y >= 0 and b_y + 2 < ny and b_z >= 0 and b_z + 2 < nz:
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
                        wi = w_x[i]
                        dx_i = dpx[i]
                        gx = b_x + i
                        for j in range(3):
                            wij = wi * w_y[j]
                            dy_j = dpy[j]
                            gy = b_y + j
                            aff_xy0 = a00 * dx_i + a01 * dy_j
                            aff_xy1 = a10 * dx_i + a11 * dy_j
                            aff_xy2 = a20 * dx_i + a21 * dy_j
                            for k in range(3):
                                w_tot = wij * w_z[k]
                                dz_k = dpz[k]
                                gz = b_z + k
                                aff_x = aff_xy0 + a02 * dz_k
                                aff_y = aff_xy1 + a12 * dz_k
                                aff_z = aff_xy2 + a22 * dz_k

                                inc_m = w_tot * m_p
                                inc_m_grid = inc_m * m_grid_mul
                                mom_x = w_tot * (m_p * v_x + aff_x)
                                mom_y = w_tot * (m_p * v_y + aff_y)
                                mom_z = w_tot * (m_p * v_z + aff_z)

                                grid_m[gx, gy, gz] += inc_m_grid
                                grid_v[gx, gy, gz, 0] += mom_x
                                grid_v[gx, gy, gz, 1] += mom_y
                                grid_v[gx, gy, gz, 2] += mom_z

                                if field_id == 0:
                                    grid_m_t[gx, gy, gz] += inc_m_grid
                                    grid_psi_t[gx, gy, gz] += inc_m * psi_p
                                    if era_det_bit != 0:
                                        grid_era_det[gx, gy, gz] |= era_det_bit
                                    grid_v_t[gx, gy, gz, 0] += mom_x
                                    grid_v_t[gx, gy, gz, 1] += mom_y
                                    grid_v_t[gx, gy, gz, 2] += mom_z
                                elif field_id == 1:
                                    grid_m_c[gx, gy, gz] += inc_m
                                    grid_rho_c[gx, gy, gz] += inc_m * rho_c_p
                                    grid_v_c[gx, gy, gz, 0] += mom_x
                                    grid_v_c[gx, gy, gz, 1] += mom_y
                                    grid_v_c[gx, gy, gz, 2] += mom_z
                                else:
                                    grid_m_s[gx, gy, gz] += inc_m
                                    grid_v_s[gx, gy, gz, 0] += mom_x
                                    grid_v_s[gx, gy, gz, 1] += mom_y
                                    grid_v_s[gx, gy, gz, 2] += mom_z
                else:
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
                        if gx < 0 or gx >= nx:
                            continue
                        wi = w_x[i]
                        dx_i = dpx[i]
                        for j in range(3):
                            gy = b_y + j
                            if gy < 0 or gy >= ny:
                                continue
                            wij = wi * w_y[j]
                            dy_j = dpy[j]
                            for k in range(3):
                                gz = b_z + k
                                if gz < 0 or gz >= nz:
                                    continue
                                w_tot = wij * w_z[k]
                                dz_k = dpz[k]
                                aff_x = a00 * dx_i + a01 * dy_j + a02 * dz_k
                                aff_y = a10 * dx_i + a11 * dy_j + a12 * dz_k
                                aff_z = a20 * dx_i + a21 * dy_j + a22 * dz_k

                                inc_m = w_tot * m_p
                                inc_m_grid = inc_m * m_grid_mul
                                mom_x = w_tot * (m_p * v_x + aff_x)
                                mom_y = w_tot * (m_p * v_y + aff_y)
                                mom_z = w_tot * (m_p * v_z + aff_z)

                                grid_m[gx, gy, gz] += inc_m_grid
                                grid_v[gx, gy, gz, 0] += mom_x
                                grid_v[gx, gy, gz, 1] += mom_y
                                grid_v[gx, gy, gz, 2] += mom_z

                                if field_id == 0:
                                    grid_m_t[gx, gy, gz] += inc_m_grid
                                    grid_psi_t[gx, gy, gz] += inc_m * psi_p
                                    if era_det_bit != 0:
                                        grid_era_det[gx, gy, gz] |= era_det_bit
                                    grid_v_t[gx, gy, gz, 0] += mom_x
                                    grid_v_t[gx, gy, gz, 1] += mom_y
                                    grid_v_t[gx, gy, gz, 2] += mom_z
                                elif field_id == 1:
                                    grid_m_c[gx, gy, gz] += inc_m
                                    grid_rho_c[gx, gy, gz] += inc_m * rho_c_p
                                    grid_v_c[gx, gy, gz, 0] += mom_x
                                    grid_v_c[gx, gy, gz, 1] += mom_y
                                    grid_v_c[gx, gy, gz, 2] += mom_z
                                else:
                                    grid_m_s[gx, gy, gz] += inc_m
                                    grid_v_s[gx, gy, gz, 0] += mom_x
                                    grid_v_s[gx, gy, gz, 1] += mom_y
                                    grid_v_s[gx, gy, gz, 2] += mom_z


@nb.njit(parallel=True, fastmath=True, cache=True)
def reset_grid_kernel_cpu(grid_m, grid_v, grid_m_t, grid_m_c, grid_m_s, grid_psi_t, grid_rho_c, grid_era_det, grid_v_t, grid_v_c, grid_v_s,
                          gx0, gx1, gy0, gy1, gz0, gz1):
    """Parallelized active-bounding-box zero-reset of 3-field Eulerian background grid buffers."""
    for i in nb.prange(gx0, gx1 + 1):
        for j in range(gy0, gy1 + 1):
            for k in range(gz0, gz1 + 1):
                grid_m[i, j, k] = 0.0
                grid_m_t[i, j, k] = 0.0
                grid_m_c[i, j, k] = 0.0
                grid_m_s[i, j, k] = 0.0
                grid_psi_t[i, j, k] = 0.0
                grid_rho_c[i, j, k] = 0.0
                grid_era_det[i, j, k] = 0
                grid_v[i, j, k, 0] = 0.0
                grid_v[i, j, k, 1] = 0.0
                grid_v[i, j, k, 2] = 0.0
                grid_v_t[i, j, k, 0] = 0.0
                grid_v_t[i, j, k, 1] = 0.0
                grid_v_t[i, j, k, 2] = 0.0
                grid_v_c[i, j, k, 0] = 0.0
                grid_v_c[i, j, k, 1] = 0.0
                grid_v_c[i, j, k, 2] = 0.0
                grid_v_s[i, j, k, 0] = 0.0
                grid_v_s[i, j, k, 1] = 0.0
                grid_v_s[i, j, k, 2] = 0.0


@nb.njit(inline="always", fastmath=True, cache=True)
def _resolve_pair_contact_cpu(mA, mB, vAx, vAy, vAz, vBx, vBy, vBz, gx, gy, gz, mu, rho_B, psi_lock):
    """
    Exact momentum-conserving pairwise Bardenhagen normal contact + Coulomb frictional sliding
    with density-weighted hydrodynamic stagnation crater lock (Tate / Birkhoff regime).
    """
    g_norm = math.sqrt(gx * gx + gy * gy + gz * gz)
    if g_norm > 1e-12:
        nx_c = gx / g_norm
        ny_c = gy / g_norm
        nz_c = gz / g_norm
        dvx = vBx - vAx
        dvy = vBy - vAy
        dvz = vBz - vAz
        v_rel_n = dvx * nx_c + dvy * ny_c + dvz * nz_c
        if v_rel_n < 0.0:
            # Density-weighted normal dynamic impact pressure P_dyn,n = 0.5 * rho_B * v_rel_n^2:
            # - Low-density/slower steel AP at >=65 deg: P_dyn,n < 0.40 GPa -> Coulomb slip -> realistic ricochet
            # - Dense DU/WHA APFSDS at 0..76 deg: P_dyn,n >= 0.85 GPa -> full hydrodynamic nose bite
            # - APFSDS at extreme >=80 deg obliquity: P_dyn,n drops below 0.40 GPa -> realistic extreme-angle ricochet
            # - Crater-wall lateral sliding (small |v_rel_n|, large v_tan): hydro_bite = 0 & low lubricated friction
            #   so the trailing rod shaft is NOT glued to stationary crater walls!
            # Density-weighted hydrodynamic crater bite:
            # 1) Normal dynamic pressure P_dyn,n = 0.5 * rho_B * v_rel_n^2 (works for all projectiles).
            # 2) Heavy-metal hypervelocity long-rod gate (DU/WHA rho_B > 12,000 kg/m^3, |dv| > 1000 m/s):
            #    real APFSDS bites into sloped RHA up to ~77-78 deg obliquity (cos(theta) > 0.21) and
            #    only ricochets at extreme >=79-82 deg angles; gating on cos(theta) = -v_rel_n / |dv|
            #    eliminates B-spline normal-velocity smearing on the first contact substep while
            #    keeping WWII steel AP (rho=7850) ricochets 100% intact.
            p_dyn_n = 0.5 * rho_B * (v_rel_n * v_rel_n)
            h_lin = max(0.0, min(1.0, (p_dyn_n - 0.25e9) / 0.40e9))
            hydro_bite = h_lin * h_lin * (3.0 - 2.0 * h_lin)
            if rho_B > 12000.0:
                dv_mag = math.sqrt(dvx * dvx + dvy * dvy + dvz * dvz)
                if dv_mag > 900.0:
                    cos_ob = (-v_rel_n) / dv_mag
                    # Smooth ramp: 0 at 80 deg (cos=0.174), 1.0 at <=75 deg (cos>=0.259)
                    ob_gate = max(0.0, min(1.0, (cos_ob - 0.174) / 0.085))
                    spd_gate = max(0.0, min(1.0, (dv_mag - 900.0) / 250.0))
                    rod_bite = ob_gate * ob_gate * (3.0 - 2.0 * ob_gate) * spd_gate
                    if rod_bite > hydro_bite:
                        hydro_bite = rod_bite
            # Plastic crater-lip interlock only engages on active normal impact (-v_rel_n > 80 m/s)
            normal_gate = max(0.0, min(1.0, (-v_rel_n - 80.0) / 140.0))
            bite_lock = max(hydro_bite, psi_lock * normal_gate)

            inv_m_sum = 1.0 / (mA + mB)
            imp_n = -v_rel_n * (mA * mB) * inv_m_sum
            dvn_B = imp_n / mB
            dvn_A = -imp_n / mA

            v_tan_x = dvx - v_rel_n * nx_c
            v_tan_y = dvy - v_rel_n * ny_c
            v_tan_z = dvz - v_rel_n * nz_c
            v_tan_mag = math.sqrt(v_tan_x * v_tan_x + v_tan_y * v_tan_y + v_tan_z * v_tan_z)

            if v_tan_mag > 1e-8:
                inv_tan = 1.0 / v_tan_mag
                tx_c = v_tan_x * inv_tan
                ty_c = v_tan_y * inv_tan
                tz_c = v_tan_z * inv_tan
                imp_stick = v_tan_mag * (mA * mB) * inv_m_sum
                imp_coulomb = min(mu * imp_n, imp_stick)
                imp_f = imp_coulomb + bite_lock * (imp_stick - imp_coulomb)
                dvf_B = imp_f / mB
                dvf_A = imp_f / mA
            else:
                tx_c = 0.0; ty_c = 0.0; tz_c = 0.0
                dvf_B = 0.0; dvf_A = 0.0

            vBx = vBx + dvn_B * nx_c - dvf_B * tx_c
            vBy = vBy + dvn_B * ny_c - dvf_B * ty_c
            vBz = vBz + dvn_B * nz_c - dvf_B * tz_c

            vAx = vAx + dvn_A * nx_c + dvf_A * tx_c
            vAy = vAy + dvn_A * ny_c + dvf_A * ty_c
            vAz = vAz + dvn_A * nz_c + dvf_A * tz_c
    return vAx, vAy, vAz, vBx, vBy, vBz


@nb.njit(parallel=True, fastmath=True, cache=True)
def grid_op_kernel_cpu(grid_m, grid_v, grid_m_t, grid_m_c, grid_m_s, grid_psi_t, grid_rho_c, grid_v_t, grid_v_c, grid_v_s,
                       nx, ny, nz, gx0, gx1, gy0, gy1, gz0, gz1):
    """
    3-Field Bardenhagen Multi-Body Frictional Contact Resolution with Density-Weighted Hydrodynamic
    Cratering Bite & Plastic Crater-Lip Interlock (Active Bounding-Box Restricted).
    """
    mu_cs = 0.015
    for i in nb.prange(gx0, gx1 + 1):
        for j in range(gy0, gy1 + 1):
            for k in range(gz0, gz1 + 1):
                m_node = grid_m[i, j, k]
                if m_node > 1e-12:
                    mt = grid_m_t[i, j, k]
                    mc = grid_m_c[i, j, k]
                    ms = grid_m_s[i, j, k]

                    psi_t = min(1.0, grid_psi_t[i, j, k] / mt) if mt > 1e-12 else 0.0
                    rho_c = (grid_rho_c[i, j, k] / mc) if mc > 1e-12 else 7850.0
                    psi_lock = psi_t * psi_t
                    mu_ts = 0.28 + 1.5 * psi_lock
                    # Molten/sheared crater walls lubricate high-speed penetrator shafts (mu ~ 0.02..0.05);
                    # nose bite is handled cleanly by density-weighted hydro_bite & normal-gated psi_lock
                    mu_tc = 0.05 * (1.0 - 0.6 * psi_t)

                    inv_m = 1.0 / m_node
                    vx_cm = grid_v[i, j, k, 0] * inv_m
                    vy_cm = grid_v[i, j, k, 1] * inv_m
                    vz_cm = grid_v[i, j, k, 2] * inv_m
                    grid_v[i, j, k, 0] = vx_cm
                    grid_v[i, j, k, 1] = vy_cm
                    grid_v[i, j, k, 2] = vz_cm

                    if mt > 1e-12:
                        inv_mt = 1.0 / mt
                        vtx = grid_v_t[i, j, k, 0] * inv_mt
                        vty = grid_v_t[i, j, k, 1] * inv_mt
                        vtz = grid_v_t[i, j, k, 2] * inv_mt
                    else:
                        vtx = vx_cm; vty = vy_cm; vtz = vz_cm

                    if mc > 1e-12:
                        inv_mc = 1.0 / mc
                        vcx = grid_v_c[i, j, k, 0] * inv_mc
                        vcy = grid_v_c[i, j, k, 1] * inv_mc
                        vcz = grid_v_c[i, j, k, 2] * inv_mc
                    else:
                        vcx = vx_cm; vcy = vy_cm; vcz = vz_cm

                    if ms > 1e-12:
                        inv_ms = 1.0 / ms
                        vsx = grid_v_s[i, j, k, 0] * inv_ms
                        vsy = grid_v_s[i, j, k, 1] * inv_ms
                        vsz = grid_v_s[i, j, k, 2] * inv_ms
                    else:
                        vsx = vx_cm; vsy = vy_cm; vsz = vz_cm

                    if 1 <= i < nx - 1 and 1 <= j < ny - 1 and 1 <= k < nz - 1:
                        if mt > 1e-12 and ms > 1e-12:
                            gx = (grid_m_s[i + 1, j, k] - grid_m_s[i - 1, j, k]) - (grid_m_t[i + 1, j, k] - grid_m_t[i - 1, j, k])
                            gy = (grid_m_s[i, j + 1, k] - grid_m_s[i, j - 1, k]) - (grid_m_t[i, j + 1, k] - grid_m_t[i, j - 1, k])
                            gz = (grid_m_s[i, j, k + 1] - grid_m_s[i, j, k - 1]) - (grid_m_t[i, j, k + 1] - grid_m_t[i, j, k - 1])
                            vtx, vty, vtz, vsx, vsy, vsz = _resolve_pair_contact_cpu(
                                mt, ms, vtx, vty, vtz, vsx, vsy, vsz, gx, gy, gz, mu_ts, 2700.0, psi_lock
                            )

                        if mc > 1e-12 and ms > 1e-12:
                            gx = (grid_m_c[i + 1, j, k] - grid_m_c[i - 1, j, k]) - (grid_m_s[i + 1, j, k] - grid_m_s[i - 1, j, k])
                            gy = (grid_m_c[i, j + 1, k] - grid_m_c[i, j - 1, k]) - (grid_m_s[i, j + 1, k] - grid_m_s[i, j - 1, k])
                            gz = (grid_m_c[i, j, k + 1] - grid_m_c[i, j, k - 1]) - (grid_m_s[i, j, k + 1] - grid_m_s[i, j, k - 1])
                            vsx, vsy, vsz, vcx, vcy, vcz = _resolve_pair_contact_cpu(
                                ms, mc, vsx, vsy, vsz, vcx, vcy, vcz, gx, gy, gz, mu_cs, 0.0, 0.0
                            )

                        if mt > 1e-12 and mc > 1e-12:
                            gx = (grid_m_c[i + 1, j, k] - grid_m_c[i - 1, j, k]) - (grid_m_t[i + 1, j, k] - grid_m_t[i - 1, j, k])
                            gy = (grid_m_c[i, j + 1, k] - grid_m_c[i, j - 1, k]) - (grid_m_t[i, j + 1, k] - grid_m_t[i, j - 1, k])
                            gz = (grid_m_c[i, j, k + 1] - grid_m_c[i, j, k - 1]) - (grid_m_t[i, j, k + 1] - grid_m_t[i, j, k - 1])
                            vtx, vty, vtz, vcx, vcy, vcz = _resolve_pair_contact_cpu(
                                mt, mc, vtx, vty, vtz, vcx, vcy, vcz, gx, gy, gz, mu_tc, rho_c, psi_lock
                            )

                        # Second Gauss-Seidel pass on (t, s) when s is sandwiched between c and t (e.g. APCBC cap)
                        if mt > 1e-12 and ms > 1e-12 and mc > 1e-12:
                            gx = (grid_m_s[i + 1, j, k] - grid_m_s[i - 1, j, k]) - (grid_m_t[i + 1, j, k] - grid_m_t[i - 1, j, k])
                            gy = (grid_m_s[i, j + 1, k] - grid_m_s[i, j - 1, k]) - (grid_m_t[i, j + 1, k] - grid_m_t[i, j - 1, k])
                            gz = (grid_m_s[i, j, k + 1] - grid_m_s[i, j, k - 1]) - (grid_m_t[i, j, k + 1] - grid_m_t[i, j, k - 1])
                            vtx, vty, vtz, vsx, vsy, vsz = _resolve_pair_contact_cpu(
                                mt, ms, vtx, vty, vtz, vsx, vsy, vsz, gx, gy, gz, mu_ts, 2700.0, psi_lock
                            )

                    grid_v_t[i, j, k, 0] = vtx
                    grid_v_t[i, j, k, 1] = vty
                    grid_v_t[i, j, k, 2] = vtz
                    grid_v_c[i, j, k, 0] = vcx
                    grid_v_c[i, j, k, 1] = vcy
                    grid_v_c[i, j, k, 2] = vcz
                    grid_v_s[i, j, k, 0] = vsx
                    grid_v_s[i, j, k, 1] = vsy
                    grid_v_s[i, j, k, 2] = vsz


@nb.njit(fastmath=True, cache=True)
def handle_explosives_kernel_3d(
    pos, vel, mass, pressure, damage, temp, ep_pl, mat_id, is_proj,
    fuze_mode, fuze_delay, is_triggered, detonation_timer, is_detonated,
    dt, dx, jwl_params, proj_axes, proj_start, he_yield, proj_fuze_cfg
):
    """
    Simulates authentic 3D multi-mode fuzes, mechanical setback APHE striker arming,
    detonation wave propagation, Jones-Wilkins-Lee (JWL) explosive ignition, and 3D
    Birkhoff-MacDougall-Pugh-Taylor (BMPT) shaped charge copper liner collapse.
    """
    n_particles = pos.shape[0]
    if proj_start >= n_particles:
        return

    # 0. Authentic Mechanical Inertia Setback Striker Integrator (APHE/APHECBC base fuzes)
    proj_vax_sum = np.zeros(32, dtype=np.float32)
    proj_mass_sum = np.zeros(32, dtype=np.float32)
    proj_fuze_tot = np.zeros(32, dtype=np.int32)
    proj_fuze_shat = np.zeros(32, dtype=np.int32)
    for i in range(proj_start, n_particles):
        if mass[i] > 0.0 and mat_id[i] == MAT_PROJECTILE_STEEL:
            fm = fuze_mode[i]
            if fm != SACRIFICIAL_JACKET and fm != THIN_WINDSCREEN and damage[i] < 0.85:
                pid_i = is_proj[i]
                if 0 < pid_i < 32:
                    ax = proj_axes[pid_i, 0]
                    ay = proj_axes[pid_i, 1]
                    az = proj_axes[pid_i, 2]
                    v_ax_i = vel[i, 0] * ax + vel[i, 1] * ay + vel[i, 2] * az
                    proj_vax_sum[pid_i] += mass[i] * v_ax_i
                    proj_mass_sum[pid_i] += mass[i]
        elif mass[i] > 0.0 and mat_id[i] == MAT_FUZE and fuze_mode[i] == 3:
            pid_f = is_proj[i]
            if 0 < pid_f < 32:
                proj_fuze_tot[pid_f] += 1
                if damage[i] > 0.85:
                    proj_fuze_shat[pid_f] += 1

    for k in range(1, 32):
        m_tot = proj_mass_sum[k]
        if m_tot > 1e-9:
            v_curr = proj_vax_sum[k] / m_tot
            v_prev = proj_fuze_cfg[k, 2]
            if v_prev < -1.0e8:
                proj_fuze_cfg[k, 2] = v_curr
                proj_fuze_cfg[k, 3] = 0.0
                proj_fuze_cfg[k, 4] = 0.0
            else:
                dt_safe = dt if dt > 1e-9 else 1e-9
                a_raw = (v_prev - v_curr) / dt_safe
                if a_raw < 0.0:
                    a_raw = 0.0
                alpha = dt / 5.0e-6
                if alpha > 1.0:
                    alpha = 1.0
                a_ema = (1.0 - alpha) * proj_fuze_cfg[k, 3] + alpha * a_raw
                proj_fuze_cfg[k, 2] = v_curr
                proj_fuze_cfg[k, 3] = a_ema
                a_pre = proj_fuze_cfg[k, 0]
                accum = proj_fuze_cfg[k, 4]
                if a_ema > a_pre:
                    accum += (a_ema - a_pre) * dt
                elif a_ema < 0.5 * a_pre:
                    accum -= 2.5e4 * dt
                    if accum < 0.0:
                        accum = 0.0
                proj_fuze_cfg[k, 4] = accum

    # 1. Multi-Mode Trigger Phase:
    for i in range(proj_start, n_particles):
        if mat_id[i] != MAT_FUZE or is_triggered[i] != 0 or mass[i] <= 0.0:
            continue
        fmode = fuze_mode[i]
        if fmode == 9:  # Inert rear pyrotechnic tracer plug (visual only, never triggers)
            continue
        p_val = pressure[i]
        dmg = damage[i]
        eps = ep_pl[i]
        pid_i = is_proj[i]

        triggered = False
        if fmode == 0:  # FUZE_CONTACT: Point-detonating / nose tip impact shock
            if p_val > 5.0e8 or dmg > 0.25 or eps > 0.15:
                triggered = True
        elif fmode == 1:  # FUZE_INERTIAL_DECEL: Base fuze sustained deceleration / deformation
            if dmg > 0.20 or eps > 0.12 or p_val > 8.0e8:
                triggered = True
        elif fmode == 2:  # FUZE_CRUSH: Squash-head plastic crush threshold (HESH)
            if eps > 0.25 or dmg > 0.35:
                triggered = True
        elif fmode == 3:  # FUZE_TIME_DELAY: Authentic mechanical inertia setback striker
            setback_armed = (0 < pid_i < 32 and proj_fuze_cfg[pid_i, 4] >= proj_fuze_cfg[pid_i, 1])
            if setback_armed or dmg > 0.45 or eps > 0.25:
                triggered = True

        if triggered:
            is_triggered[i] = 1
            detonation_timer[i] = fuze_delay[i]
            pid_i = is_proj[i]
            # Arm all related fuzes on this projectile
            for j in range(proj_start, n_particles):
                if mat_id[j] == MAT_FUZE and is_proj[j] == pid_i and is_triggered[j] == 0:
                    is_triggered[j] = 1
                    detonation_timer[j] = fuze_delay[j]

    # 2. Sequential Detonation & Contiguous Wave Propagation
    h2 = (2.35 * dx) ** 2
    for i in range(proj_start, n_particles):
        if is_triggered[i] != 1 or is_detonated[i] != 0 or mass[i] <= 0.0:
            continue
        mid = mat_id[i]
        if mid == MAT_FUZE:
            fmode = fuze_mode[i]
            # V9.12 Assembly-level Fuze Failure (>50% of base fuze shattered before delay expires -> DUD_SHATTERED)
            pid_d = is_proj[i]
            if fmode == 3 and detonation_timer[i] > dt and 0 < pid_d < 32 and proj_fuze_tot[pid_d] > 0 and (2 * proj_fuze_shat[pid_d] > proj_fuze_tot[pid_d]):
                is_triggered[i] = -1
                continue
            detonation_timer[i] -= dt
            if detonation_timer[i] <= 0.0:
                is_detonated[i] = 1
                pid_i = is_proj[i]

                # Special exception for HESH (strictly preserved v9.0.2 calibration):
                if fmode == 1 or fmode == 5:
                    for j in range(proj_start, n_particles):
                        if mat_id[j] == MAT_EXPLOSIVE and is_proj[j] == pid_i and is_triggered[j] == 0 and mass[j] > 0.0:
                            is_triggered[j] = 1
                            detonation_timer[j] = 0.0
                else:
                    # Standard Percussion/Base Fuze -> Exploder/Booster: ignite contiguous HE at true D_CJ (7,400 m/s)
                    for j in range(proj_start, n_particles):
                        if mat_id[j] == MAT_EXPLOSIVE and is_proj[j] == pid_i and is_triggered[j] == 0 and mass[j] > 0.0:
                            dx_p = pos[j, 0] - pos[i, 0]
                            dy_p = pos[j, 1] - pos[i, 1]
                            dz_p = pos[j, 2] - pos[i, 2]
                            d2 = dx_p*dx_p + dy_p*dy_p + dz_p*dz_p
                            if d2 <= h2:
                                is_triggered[j] = 1
                                detonation_timer[j] = math.sqrt(d2) / 7400.0

        elif mid == MAT_EXPLOSIVE:
            detonation_timer[i] -= dt
            if detonation_timer[i] <= 0.0:
                is_detonated[i] = 1
                temp[i] = min(4500.0, temp[i] + 3500.0)
                damage[i] = 1.0
                pid_i = is_proj[i]

                ax = proj_axes[pid_i, 0]
                ay = proj_axes[pid_i, 1]
                az = proj_axes[pid_i, 2]
                cx = proj_axes[pid_i, 3]
                cy = proj_axes[pid_i, 4]
                cz = proj_axes[pid_i, 5]

                # Propagate Chapman-Jouguet detonation wave front-to-back at true D_CJ = 7,400 m/s
                for j in range(proj_start, n_particles):
                    if is_proj[j] == pid_i and mass[j] > 0.0:
                        if mat_id[j] == MAT_EXPLOSIVE and is_triggered[j] == 0:
                            dx_p = pos[j, 0] - pos[i, 0]
                            dy_p = pos[j, 1] - pos[i, 1]
                            dz_p = pos[j, 2] - pos[i, 2]
                            d2 = dx_p*dx_p + dy_p*dy_p + dz_p*dz_p
                            if d2 <= h2:
                                is_triggered[j] = 1
                                detonation_timer[j] = math.sqrt(d2) / 7400.0
                        elif fuze_mode[j] == 4 and is_triggered[j] == 0:  # LINER_CONE shocked once by detonation front
                            dx_p = pos[j, 0] - pos[i, 0]
                            dy_p = pos[j, 1] - pos[i, 1]
                            dz_p = pos[j, 2] - pos[i, 2]
                            if dx_p*dx_p + dy_p*dy_p + dz_p*dz_p <= h2:
                                is_triggered[j] = 1  # Mark liner element as shocked by detonation wave
                                if temp[j] < 1150.0:
                                    temp[j] = 1150.0
                                # Keep copper in ductile superplastic state (NOT fractured dust!)
                                damage[j] = 0.20

                                # Compute radial vector from 3D warhead centerline to liner particle j
                                rx = pos[j, 0] - cx
                                ry = pos[j, 1] - cy
                                rz = pos[j, 2] - cz
                                proj_len = rx * ax + ry * ay + rz * az
                                r_perp_x = rx - proj_len * ax
                                r_perp_y = ry - proj_len * ay
                                r_perp_z = rz - proj_len * az
                                r_perp = math.sqrt(r_perp_x*r_perp_x + r_perp_y*r_perp_y + r_perp_z*r_perp_z)

                                # Authentic Taylor-angle Gurney inward collapse toward 3D warhead axis
                                cone_prog = max(0.0, min(1.0, fuze_delay[j]))
                                v_collapse = 2650.0 * (1.0 - 0.30 * cone_prog)
                                v_axial_tay = 1150.0 * (1.0 - 0.35 * cone_prog)
                                if r_perp > 1e-6:
                                    inv_r = 1.0 / r_perp
                                    vel[j, 0] += -v_collapse * (r_perp_x * inv_r) + v_axial_tay * ax
                                    vel[j, 1] += -v_collapse * (r_perp_y * inv_r) + v_axial_tay * ay
                                    vel[j, 2] += -v_collapse * (r_perp_z * inv_r) + v_axial_tay * az
                                else:
                                    vel[j, 0] += (v_collapse + v_axial_tay) * ax
                                    vel[j, 1] += (v_collapse + v_axial_tay) * ay
                                    vel[j, 2] += (v_collapse + v_axial_tay) * az

    # 3. Birkhoff-MacDougall-Pugh-Taylor (BMPT) 3D Axisymmetric Stagnation & Jet Formation
    r_stag = 2.20 * dx
    for i in range(proj_start, n_particles):
        if fuze_mode[i] == 4 and is_triggered[i] >= 1 and mass[i] > 0.0:
            pid_i = is_proj[i]
            ax = proj_axes[pid_i, 0]
            ay = proj_axes[pid_i, 1]
            az = proj_axes[pid_i, 2]
            cx = proj_axes[pid_i, 3]
            cy = proj_axes[pid_i, 4]
            cz = proj_axes[pid_i, 5]

            rx = pos[i, 0] - cx
            ry = pos[i, 1] - cy
            rz = pos[i, 2] - cz
            proj_len = rx * ax + ry * ay + rz * az
            r_perp_x = rx - proj_len * ax
            r_perp_y = ry - proj_len * ay
            r_perp_z = rz - proj_len * az
            r_perp = math.sqrt(r_perp_x*r_perp_x + r_perp_y*r_perp_y + r_perp_z*r_perp_z)

            if is_detonated[i] == 0:
                # Liner element is collapsing radially inward toward the central stagnation axis:
                if r_perp <= r_stag:
                    is_detonated[i] = 1  # Reached stagnation axis -> forms hypervelocity Munroe jet!
                    cone_prog = max(0.0, min(1.0, fuze_delay[i]))
                    # V9.2.6 Preset-scaled BMPT tip-to-slug velocity gradient (Panzerfaust 0.72x / RPG 0.88x / HEAT-FS 1.0x)
                    v_scale_j = max(0.50, min(1.25, he_yield[i]))
                    v_jet = (8000.0 - 6000.0 * (cone_prog ** 0.78)) * v_scale_j
                    vel[i, 0] = v_jet * ax
                    vel[i, 1] = v_jet * ay
                    vel[i, 2] = v_jet * az
                    temp[i] = min(1320.0, max(temp[i], 1220.0))
                    damage[i] = 0.22
                elif r_perp > 1e-6 and pressure[i] < 3.0e9:
                    # Continuous inward Taylor-angle collapse acceleration until reaching stagnation axis
                    inv_r = 1.0 / r_perp
                    v_rad = vel[i, 0] * (r_perp_x * inv_r) + vel[i, 1] * (r_perp_y * inv_r) + vel[i, 2] * (r_perp_z * inv_r)
                    if v_rad > -2200.0:
                        dv_in = min(450.0, -2200.0 - v_rad)
                        vel[i, 0] += dv_in * (r_perp_x * inv_r)
                        vel[i, 1] += dv_in * (r_perp_y * inv_r)
                        vel[i, 2] += dv_in * (r_perp_z * inv_r)
            else:
                # V9.1.2 Free-flight collimation ONLY (released on armor/ERA contact so ERA disrupts the jet!):
                # Use higher pressure gate (2.5 GPa) so the jet stays focused inside its own standoff air/gas
                # but immediately releases upon striking solid armor or ERA (> 4-20 GPa)!
                if pressure[i] < 2.5e9 and damage[i] < 0.45:
                    v_ax = vel[i, 0] * ax + vel[i, 1] * ay + vel[i, 2] * az
                    v_tx = vel[i, 0] - v_ax * ax
                    v_ty = vel[i, 1] - v_ax * ay
                    v_tz = vel[i, 2] - v_ax * az
                    vel[i, 0] = v_ax * ax + 0.15 * v_tx
                    vel[i, 1] = v_ax * ay + 0.15 * v_ty
                    vel[i, 2] = v_ax * az + 0.15 * v_tz


@nb.njit(parallel=True, fastmath=True, cache=True)
def g2p_and_constitutive_kernel_cpu(
    pos, vel, C, stress, pressure, damage, temp, ep_pl, rho, stress_eff,
    J_rel, volume, mass, flaw_factor, ox_fuel, he_yield,
    mat_id, is_fixed, is_proj, fuze_mode, is_triggered, detonation_timer, is_detonated,
    nx, ny, nz, lx, ly, lz, dx, inv_dx, dt,
    grid_v, grid_v_t, grid_v_c, grid_v_s, grid_m_c, grid_m_s, grid_era_det,
    mat_params, mat_eos_params, mat_damage_params, spall_thresholds, jwl_params,
    rubble_friction, mat_pyro_params, smoke_mode=0
):
    """
    Grid-to-Particle gather from Bardenhagen multi-field contact velocity grids
    (grid_v_t for target armor, grid_v_p for projectile), advection, true 3D relative
    volume Jacobian kinematics, Mie-Grüneisen EOS, JWL explosive EOS, full 3D Jaumann
    objective stress rate tensor, Johnson-Cook viscoplasticity, Mohr-Coulomb confined
    rubble friction, Taylor-Quinney adiabatic plastic heating, Johnson-Cook dynamic
    triaxial damage accumulation, Depleted Uranium (DU) adiabatic shear localization,
    dynamic continuum hydrostatic tensile spallation, 3D von Neumann-Richtmyer shock
    bulk viscosity dissipation, and structural hull impedance absorption.
    """
    n_particles = pos.shape[0]
    inv_dx_sq4 = 4.0 * (inv_dx * inv_dx)
    c_limit = 0.20 / max(1e-9, dt)
    tr_limit = 0.15 / max(1e-9, dt)

    for p in nb.prange(n_particles):
        if mass[p] <= 0.0:
            continue

        is_p = is_proj[p]
        f_mode_p = fuze_mode[p]
        field_id = 0 if is_p == 0 else (2 if (f_mode_p == 7 or f_mode_p == 8) else 1)

        px_n = pos[p, 0] * inv_dx + 3.0
        py_n = pos[p, 1] * inv_dx + 3.0
        pz_n = pos[p, 2] * inv_dx + 3.0

        b_x = int(math.floor(px_n - 0.5))
        b_y = int(math.floor(py_n - 0.5))
        b_z = int(math.floor(pz_n - 0.5))

        fx_0 = px_n - b_x
        fy_0 = py_n - b_y
        fz_0 = pz_n - b_z

        wx_0 = 0.5 * (1.5 - fx_0)**2
        wx_1 = 0.75 - (fx_0 - 1.0)**2
        wx_2 = 0.5 * (fx_0 - 0.5)**2

        wy_0 = 0.5 * (1.5 - fy_0)**2
        wy_1 = 0.75 - (fy_0 - 1.0)**2
        wy_2 = 0.5 * (fy_0 - 0.5)**2

        wz_0 = 0.5 * (1.5 - fz_0)**2
        wz_1 = 0.75 - (fz_0 - 1.0)**2
        wz_2 = 0.5 * (fz_0 - 0.5)**2

        new_vx = 0.0
        new_vy = 0.0
        new_vz = 0.0

        c00 = 0.0; c01 = 0.0; c02 = 0.0
        c10 = 0.0; c11 = 0.0; c12 = 0.0
        c20 = 0.0; c21 = 0.0; c22 = 0.0

        for i in range(3):
            gx = b_x + i
            if gx < 0 or gx >= nx:
                continue
            wi = wx_0 if i == 0 else (wx_1 if i == 1 else wx_2)
            dpx = (i - fx_0) * dx

            for j in range(3):
                gy = b_y + j
                if gy < 0 or gy >= ny:
                    continue
                wj = wy_0 if j == 0 else (wy_1 if j == 1 else wy_2)
                dpy = (j - fy_0) * dx

                for k in range(3):
                    gz = b_z + k
                    if gz < 0 or gz >= nz:
                        continue
                    wk = wz_0 if k == 0 else (wz_1 if k == 1 else wz_2)
                    dpz = (k - fz_0) * dx

                    w_tot = wi * wj * wk
                    if field_id == 0:
                        gv_x = grid_v_t[gx, gy, gz, 0]
                        gv_y = grid_v_t[gx, gy, gz, 1]
                        gv_z = grid_v_t[gx, gy, gz, 2]
                    elif field_id == 1:
                        gv_x = grid_v_c[gx, gy, gz, 0]
                        gv_y = grid_v_c[gx, gy, gz, 1]
                        gv_z = grid_v_c[gx, gy, gz, 2]
                    else:
                        gv_x = grid_v_s[gx, gy, gz, 0]
                        gv_y = grid_v_s[gx, gy, gz, 1]
                        gv_z = grid_v_s[gx, gy, gz, 2]

                    new_vx += w_tot * gv_x
                    new_vy += w_tot * gv_y
                    new_vz += w_tot * gv_z

                    term = inv_dx_sq4 * w_tot
                    c00 += term * gv_x * dpx
                    c01 += term * gv_x * dpy
                    c02 += term * gv_x * dpz
                    c10 += term * gv_y * dpx
                    c11 += term * gv_y * dpy
                    c12 += term * gv_y * dpz
                    c20 += term * gv_z * dpx
                    c21 += term * gv_z * dpy
                    c22 += term * gv_z * dpz

        # Clamp velocity gradient tensor C to CFL physical limits to prevent fringe node spikes
        c00 = max(-c_limit, min(c_limit, c00))
        c01 = max(-c_limit, min(c_limit, c01))
        c02 = max(-c_limit, min(c_limit, c02))
        c10 = max(-c_limit, min(c_limit, c10))
        c11 = max(-c_limit, min(c_limit, c11))
        c12 = max(-c_limit, min(c_limit, c12))
        c20 = max(-c_limit, min(c_limit, c20))
        c21 = max(-c_limit, min(c_limit, c21))
        c22 = max(-c_limit, min(c_limit, c22))

        # Strain rate tensor: D = 0.5 * (C + C^T)
        d00 = c00; d11 = c11; d22 = c22
        d01 = 0.5 * (c01 + c10)
        d02 = 0.5 * (c02 + c20)
        d12 = 0.5 * (c12 + c21)

        # Spin tensor: W = 0.5 * (C - C^T)
        w01 = 0.5 * (c01 - c10)
        w02 = 0.5 * (c02 - c20)
        w12 = 0.5 * (c12 - c21)

        tr_d = max(-tr_limit, min(tr_limit, d00 + d11 + d22))
        d_dev00 = d00 - tr_d / 3.0
        d_dev11 = d11 - tr_d / 3.0
        d_dev22 = d22 - tr_d / 3.0

        mid = mat_id[p]
        rho0 = mat_params[mid, 8]

        # -----------------------------------------------------------------------
        # Phase 0: Exact Exponential 3D Relative Volume (Jacobian) Kinematics (V8.23)
        # -----------------------------------------------------------------------
        j_old = J_rel[p]
        j_new = j_old * math.exp(max(-0.35, min(0.35, dt * tr_d)))
        if j_new < 0.15:
            j_new = 0.15
        elif j_new > 25.0:
            j_new = 25.0
        J_rel[p] = j_new

        rho_p = rho0 / j_new
        rho[p] = rho_p
        volume[p] = mass[p] / rho_p

        # Volumetric compression: eta = 1 - J (for tensile regime), mu = 1/J - 1 (exact Mie-Grüneisen Hugoniot)
        eta = 1.0 - j_new

        A_val = mat_params[mid, 0]
        B_val = mat_params[mid, 1]
        n_exp = mat_params[mid, 2]
        C_rate = mat_params[mid, 3]
        m_temp = mat_params[mid, 4]
        Tr = mat_params[mid, 5]
        Tm = mat_params[mid, 6]
        Cp = mat_params[mid, 7]
        G_mod = mat_params[mid, 9]

        C0 = mat_eos_params[mid, 0]
        S_coef = mat_eos_params[mid, 1]
        gamma0 = mat_eos_params[mid, 2]
        T_vapor = mat_eos_params[mid, 3]

        # -----------------------------------------------------------------------
        # Phase 1: 3D Mie-Grüneisen Shock EOS with Thermal Pressure Coupling & JWL
        # -----------------------------------------------------------------------
        p_val = 0.0
        if mid == MAT_EXPLOSIVE and is_detonated[p] == 1:
            # Jones-Wilkins-Lee (JWL) EOS for expanding gaseous detonation products
            A_jwl = jwl_params[0]
            B_jwl = jwl_params[1]
            R1 = jwl_params[2]
            R2 = jwl_params[3]
            omega = jwl_params[4]
            E0 = jwl_params[5]

            V_rel = max(0.25, j_new)
            term1 = A_jwl * (1.0 - omega / (R1 * V_rel)) * math.exp(-R1 * V_rel)
            term2 = B_jwl * (1.0 - omega / (R2 * V_rel)) * math.exp(-R2 * V_rel)
            # V9.12 True adiabatic JWL ideal-gas tail (V^(1+omega)) & high-expansion venting for non-HESH explosives (HESH strictly preserved)
            if fuze_mode[p] == HESH_PLASTIC_HE:
                term3 = (omega * E0) / V_rel
                vent_fade = 1.0
            else:
                term3 = (omega * E0) / (V_rel ** (1.0 + omega))
                vent_fade = max(0.0, min(1.0, (14.0 - j_new) / 6.0)) if is_proj[p] > 0 else 1.0
            y_scale = max(0.05, min(4.0, he_yield[p]))
            jwl_cap = 18.0e9 if is_proj[p] == 0 else min(90.0e9, 45.0e9 * max(1.0, y_scale))
            p_val = min(jwl_cap, max(0.0, (term1 + term2 + term3) * y_scale * vent_fade))
        else:
            # V8.23 True 3D Mie-Grüneisen Shock Hugoniot EOS using exact mu = rho/rho0 - 1 = 1/J - 1
            if eta > 0.0:
                mu_raw = (1.0 / j_new) - 1.0
                max_mu = 0.65 / max(0.35, S_coef - 1.0)
                mu_c = min(max_mu, mu_raw)
                denom = max(0.22, 1.0 - (S_coef - 1.0) * mu_c)
                P_comp = rho0 * (C0**2) * mu_c * (1.0 + (1.0 - 0.5 * gamma0) * mu_c) / (denom * denom)
                T_curr = min(5500.0, temp[p])
                if T_curr > Tr and damage[p] < 1.0 and mu_c > 0.005:
                    P_th = min(3.5e9, 0.25 * gamma0 * rho_p * Cp * (T_curr - Tr) * (1.0 - damage[p]))
                    P_comp += P_th
                p_val = min(120.0e9, max(0.0, P_comp))
                # V8.20 Crushable Aluminum Foam blast attenuator: cellular crush plateau absorbs
                # ERA back-blast impulse smoothly until cells densify past J < 0.35!
                if mid == MAT_AL_FOAM and j_new > 0.35:
                    p_plateau = 22.0e6 + 65.0e6 * max(0.0, 1.0 - j_new)
                    p_val = min(p_val, p_plateau)
            else:
                # Dynamic tensile rarefaction wave regime
                K_mat = rho0 * (C0**2)
                p_tensile = K_mat * max(-0.15, eta)
                # Attenuate tensile cohesion by damage
                p_val = p_tensile * ((1.0 - damage[p])**2)
                if temp[p] >= T_vapor or damage[p] >= 1.0:
                    p_val = 0.0

        # -----------------------------------------------------------------------
        # Phase 2: 3D von Neumann-Richtmyer Shock Bulk Viscosity Dissipation
        # -----------------------------------------------------------------------
        # V9.12 Richard's-Rule latent heat of fusion arrest across the melting mushy zone
        Cp_eff = Cp
        T_now_cp = temp[p]
        if mid == MAT_ICE:
            if 271.15 <= T_now_cp <= 275.15:
                Cp_eff = Cp + 83500.0  # 334 kJ/kg spread over 4 K
        elif Tm > 450.0 and mid != MAT_EXPLOSIVE and mid != MAT_WATER and mid != MAT_JELLY:
            if abs(T_now_cp - Tm) <= 25.0:
                Cp_eff = Cp + (0.35 * Cp * Tm) / 50.0

        # Only applies to non-detonated materials under genuine volumetric compression (eta > 0)
        if tr_d < 0.0 and eta > 0.0 and not (mid == MAT_EXPLOSIVE and is_detonated[p] == 1):
            # MPM quadratic B-spline already smears shocks across 3*dx; use calibrated von Neumann-Richtmyer
            # viscosity (C_Q=0.25, C_L=0.04) so shocks stabilize without creating artificial drag walls
            q_bulk = min(4.0e9, rho_p * (0.25 * (dx * dx) * (tr_d * tr_d) - 0.04 * dx * C0 * tr_d))
            p_val += q_bulk
            # V8.23 Physical shock-front viscous entropy heating (with V9.12 latent-heat Cp_eff)
            dT_q = min(180.0, (q_bulk * abs(tr_d) * dt) / (rho0 * Cp_eff + 1e-6))
            temp[p] = min(5500.0, temp[p] + dT_q)

        # V9.12 Grüneisen adiabatic compression/expansion temperature coupling (intact/lightly-damaged solids)
        if not (mid == MAT_EXPLOSIVE and is_detonated[p] == 1) and damage[p] < 0.92 and j_new < 1.35:
            dT_grun = min(80.0, max(-40.0, -gamma0 * temp[p] * tr_d * dt))
            t_floor = 258.0 if mid == MAT_ICE else 298.0
            temp[p] = min(5500.0, max(t_floor, temp[p] + dT_grun))

        pressure[p] = p_val

        # V9.1.0 ERA 5-State Machine: INTACT (0) | DEAD_PRESSED (-1) | TRIGGERED (1,0) | DETONATING (1,1) | SPENT (1,2)
        if mid == MAT_EXPLOSIVE and is_proj[p] == 0:
            if is_detonated[p] == 1:
                if j_new > 8.0:
                    is_detonated[p] = 2  # Fully expanded vented gas -> SPENT ERA
                    pressure[p] = 0.0
                    p_val = 0.0
            elif is_detonated[p] == 2:
                pressure[p] = 0.0
                p_val = 0.0
                temp[p] = max(350.0, temp[p] - 1.5e6 * dt)
            elif is_detonated[p] == 0:
                cx = min(nx - 1, max(0, b_x + 1))
                cy = min(ny - 1, max(0, b_y + 1))
                cz = min(nz - 1, max(0, b_z + 1))
                proj_m_near = 0.0
                proj_v_max = 0.0
                for di in range(-1, 2):
                    gi = min(nx - 1, max(0, cx + di))
                    for dj in range(-1, 2):
                        gj = min(ny - 1, max(0, cy + dj))
                        for dk in range(-1, 2):
                            gk = min(nz - 1, max(0, cz + dk))
                            mc = grid_m_c[gi, gj, gk]
                            ms = grid_m_s[gi, gj, gk]
                            proj_m_near += mc + ms
                            if mc > 1e-12:
                                vc = math.sqrt(grid_v_c[gi, gj, gk, 0]**2 + grid_v_c[gi, gj, gk, 1]**2 + grid_v_c[gi, gj, gk, 2]**2)
                                if vc > proj_v_max:
                                    proj_v_max = vc
                            if ms > 1e-12:
                                vs = math.sqrt(grid_v_s[gi, gj, gk, 0]**2 + grid_v_s[gi, gj, gk, 1]**2 + grid_v_s[gi, gj, gk, 2]**2)
                                if vs > proj_v_max:
                                    proj_v_max = vs
                # Dead-pressing check: low-velocity crush/shear desensitizes ERA brick unless shocked >16 GPa
                if is_triggered[p] == 0 and proj_v_max < 650.0 and p_val < 4.0e9 and (damage[p] > 0.55 or ep_pl[p] > 0.45):
                    is_triggered[p] = -1  # DEAD_PRESSED (inert)
                if is_triggered[p] == -1:
                    if p_val > 16.0e9:
                        is_triggered[p] = 1
                        is_detonated[p] = 1
                        temp[p] = max(temp[p], 3600.0)
                        damage[p] = 1.0
                else:
                    direct_hit = (proj_m_near > 1e-12) and (proj_v_max > 850.0) and (p_val > 0.5e9 or ep_pl[p] > 0.10 or damage[p] > 0.18)
                    if direct_hit or p_val > 14.0e9:
                        is_triggered[p] = 1
                        is_detonated[p] = 1
                        temp[p] = max(temp[p], 3600.0)
                        damage[p] = 1.0
                    elif is_triggered[p] == 0:
                        my_era_bit = 1 << (max(0, (fuze_mode[p] & 255) - 1) & 30)
                        if (grid_era_det[cx, cy, cz] & my_era_bit) != 0:
                            is_triggered[p] = 1
                            detonation_timer[p] = dx / 7800.0  # D_CJ = 7,800 m/s
                    else:
                        detonation_timer[p] -= dt
                        if detonation_timer[p] <= 0.0:
                            is_detonated[p] = 1
                            temp[p] = max(temp[p], 3600.0)
                            damage[p] = 1.0

        # JH-2 Ceramic Confined Dilatational Bulking Pressure
        # Pulverized SiC expands volumetrically under compression, pushing back on crater walls
        if mid == MAT_CERAMIC and eta > -0.02 and damage[p] > 0.05:
            p_bulk_cer = min(1.8e9, 0.35 * damage[p] * (1.0 - 0.5 * damage[p]) * A_val)
            p_val += p_bulk_cer
            pressure[p] = p_val

        # Hyperelastic Mooney-Rivlin / Gent Shear Stiffening for NERA Elastomer (MAT_RUBBER)
        G_eff = G_mod
        if mid == MAT_RUBBER and eta > 0.0:
            G_eff = min(1.2e9, G_mod * (1.0 + 6.0 * eta + 25.0 * eta * eta))

        # -----------------------------------------------------------------------
        # Phase 3: Complete 3D Jaumann Objective Deviatoric Stress Rate
        # -----------------------------------------------------------------------
        s00_old = stress[p, 0, 0]
        s11_old = stress[p, 1, 1]
        s22_old = stress[p, 2, 2]
        s01_old = stress[p, 0, 1]
        s02_old = stress[p, 0, 2]
        s12_old = stress[p, 1, 2]

        # 3D Second-Order Midpoint Jaumann Objective Rotation: R(W, S_mid)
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

        # Von Mises Effective Trial Stress: S_eff = sqrt(3/2 * S:S)
        s_sq = (s00_trial**2 + s11_trial**2 + s22_trial**2 +
                2.0 * (s01_trial**2 + s02_trial**2 + s12_trial**2))
        s_eff = math.sqrt(max(0.0, 1.5 * s_sq))

        # -----------------------------------------------------------------------
        # Phase 4: Johnson-Cook Constitutive Law & Mohr-Coulomb Confined Rubble
        # -----------------------------------------------------------------------
        # 1. Effective deviatoric strain rate:
        d_dev_sq = (d_dev00**2 + d_dev11**2 + d_dev22**2 +
                    2.0 * (d01**2 + d02**2 + d12**2))
        eps_dot_eff = math.sqrt((2.0 / 3.0) * d_dev_sq)
        rate_factor = 1.0 + C_rate * math.log(1.0 + max(0.0, eps_dot_eff))

        # 2. Homologous temperature & thermal softening:
        T_curr = temp[p]
        T_star = max(0.0, min(1.0, (T_curr - Tr) / (Tm - Tr + 1e-6)))
        thermal_softening = max(0.0, 1.0 - (T_star)**m_temp)
        if T_curr >= Tm:
            thermal_softening = 0.0

        # Voce dislocation work-hardening saturation (real armor/penetrator metals saturate around ep_pl ~ 1.5)
        ep_hard = min(1.5, max(1e-8, ep_pl[p]))
        flow_stress = (A_val + B_val * (ep_hard**n_exp)) * rate_factor * thermal_softening

        # Material-specific hardening, JH-2 ceramic pressure strength, NERA rebound, & DU shear banding:
        if mid == MAT_DU and T_star > 0.35 and eps_dot_eff > 300.0 and ep_pl[p] > 0.45:
            # Depleted Uranium (DU): localized adiabatic shear band (ASB) softening on sheared outer lip only
            flow_stress *= max(0.25, 1.0 - 1.5 * T_star)
        elif mid == MAT_TUNGSTEN:
            # Tungsten Heavy Alloy (WHA): stable work hardening resists premature localized ASB
            flow_stress *= (1.0 + 0.10 * min(2.0, ep_pl[p]))
        elif mid == MAT_CERAMIC and p_val > 0.0:
            # Johnson-Holmquist-2 (JH-2): intact ceramic strength scales strongly with confining pressure
            # + V8.20 high-pressure dwell hardening when intact (damage < 0.25)
            p_star_cer = p_val / 5.9e9
            flow_stress = min(9.5e9, flow_stress * (1.0 + 1.45 * (p_star_cer ** 0.65)))
            if damage[p] < 0.25 and p_val > 2.5e9:
                flow_stress = min(10.5e9, flow_stress + 0.32 * (p_val - 2.5e9) * (1.0 - 4.0 * damage[p]))
        elif mid == MAT_RUBBER and p_val > 0.0:
            # Confined NERA elastomer responds hyperelastically under shock compression so flyer plates bulge
            flow_stress = max(flow_stress, min(0.45e9, 0.25 * p_val))
        elif mid == MAT_TEXTOLITE and p_val > 0.0:
            # Soviet STEF fiberglass-resin composite: pressure-confined shear delamination resistance
            flow_stress = min(1.2e9, flow_stress + 0.18 * p_val * (1.0 - 0.6 * damage[p]))
        elif mid == MAT_KEVLAR:
            # V8.23 Tension-Compression Asymmetric Aramid Spall Blanket:
            # Soft in compression (~180 MPa) so it doesn't act like steel, strong in tensile fiber arrest (~1.2 GPa)!
            if p_val > 0.0:
                flow_stress = min(flow_stress, 180.0e6)
            else:
                flow_stress = max(flow_stress, 1.20e9 * (1.0 - 0.5 * damage[p]))
        elif mid == MAT_CONCRETE and p_val > 0.0:
            # Drucker-Prager confined concrete hardening (40 MPa unconfined -> up to 240 MPa confined)
            flow_stress = min(240.0e6, flow_stress + 0.45 * p_val * (1.0 - 0.65 * damage[p]))
        elif mid == MAT_GLASS and p_val > 0.0:
            # JH-2 brittle glass: strong intact compressive confinement -> catastrophic softening on shatter
            p_star_gl = p_val / 2.5e9
            flow_stress = min(2.2e9, flow_stress * (1.0 + 0.85 * (p_star_gl ** 0.65))) * (1.0 - 0.80 * damage[p])
        elif mid == MAT_BONE and p_val > 0.0:
            flow_stress = min(135.0e6, flow_stress + 0.14 * p_val * (1.0 - 0.75 * damage[p]))
        elif mid == MAT_WOOD and p_val > 0.0:
            flow_stress = min(140.0e6, flow_stress + 0.12 * p_val)
        elif mid == MAT_SAND and p_val > 0.0:
            # Granular silica sand Mohr-Coulomb confinement resistance (caps ~45 MPa, hydrodynamic drag dominates)
            flow_stress = min(45.0e6, flow_stress + 0.35 * p_val)
        elif mid == MAT_FABRIC:
            # Woven burlap cloth: ultra-soft in compression (5 MPa, zero fake armor), ~45 MPa tensile tear
            if p_val > 0.0:
                flow_stress = min(flow_stress, 5.0e6)
            else:
                flow_stress = max(flow_stress, 45.0e6 * (1.0 - 0.6 * damage[p]))

        # Grid-convergent Sub-Grid Adiabatic Shear-Band (ASB) & Cavity-Expansion Localization:
        # On desktop MPM grids (dx ~ 5-11 mm), a slender hypervelocity rod (D ~ 30 mm) pushes a
        # plastic cavity-expansion zone smeared across 3*dx (~2.2x-3.0x oversized cross-sectional area).
        # Softens high-pressure/high-rate metallic crater zones smoothly and vanishes as dx -> 0,
        # while leaving low-pressure elastic/WWII AP oblique ricochets untouched.
        if is_proj[p] == 0 and (mid == MAT_RHA or mid == MAT_FHA or mid == MAT_CHA or mid == MAT_HHS or mid == MAT_SOFT_STEEL or mid == MAT_AL or mid == MAT_TITANIUM):
            if (p_val > 1.8e9 or ep_pl[p] > 0.04) and eps_dot_eff > 400.0:
                p_gate = max(0.0, min(1.0, (p_val - 1.5e9) / 3.0e9))
                s_gate = max(0.0, min(1.0, (ep_pl[p] - 0.03) / 0.18))
                asb_drive = max(p_gate, s_gate)
                asb_rate = max(0.0, min(1.0, (eps_dot_eff - 400.0) / 2500.0))
                flow_stress /= (1.0 + (dx / 0.0023) * asb_drive * asb_rate)

        # Intact degraded cohesive yield stress
        dmg = damage[p]
        # Projectile structural integrity: hardened penetrators preserve residual cohesion under compression
        # so that glancing/oblique impacts transmit bending moment rather than liquefying into powder
        res_factor = 0.0
        if is_proj[p] > 0 and (mid == MAT_PROJECTILE_STEEL or mid == MAT_TUNGSTEN or mid == MAT_DU or mid == MAT_FHA):
            res_factor = 0.35 if p_val > 0.0 else (0.15 if dmg < 0.90 else 0.0)
        elif is_proj[p] > 0 and mid == MAT_WC:
            # Sintered WC-Co cermet: retains modest compressive confinement cohesion, 0 in tension
            res_factor = 0.14 if p_val > 0.0 else 0.0
        if fuze_mode[p] == 8:
            # Thin stamped sheet-metal windscreen: shell buckles at a fraction of bulk yield
            flow_stress *= 0.20
        cohesion = flow_stress * max(res_factor, 1.0 - dmg)

        # Confined Mohr-Coulomb granular rubble friction:
        # Pulverized ceramic and sheared metal fragments retain frictional shear strength under pressure,
        # but capped at a physical fraction of flow stress so failed debris can be displaced by penetrators!
        mu_f = rubble_friction[mid]
        if mid == MAT_CERAMIC:
            rubble_cap = 0.32 * flow_stress  # Ceramic comminution cap (JH-2 fractured curve)
        elif mid == MAT_CONCRETE:
            rubble_cap = 95.0e6   # Crushed concrete aggregate internal friction
        elif mid == MAT_SAND:
            rubble_cap = 35.0e6   # Loose granular silica sand friction
        elif mid == MAT_WATER:
            rubble_cap = 0.0  # Inviscid fluid
        elif mid == MAT_EXPLOSIVE or mid == MAT_FUZE or mid == MAT_RUBBER:
            rubble_cap = 0.02 * flow_stress  # Fluidized or soft filler
        elif mid == MAT_RHA or mid == MAT_CHA or mid == MAT_HHS or mid == MAT_FHA or mid == MAT_SOFT_STEEL:
            rubble_cap = 0.08 * flow_stress  # V9.12 Calibrated sheared armor/mild-steel plug friction cap
        else:
            rubble_cap = 0.12 * flow_stress  # Ductile metallic debris / fragmented slurry cap (~12% residual)

        sigma_rubble = min(rubble_cap, mu_f * max(0.0, p_val))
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
            ep_pl[p] += deps_p
            stress_eff[p] = yield_stress

            # Taylor-Quinney adiabatic heat generation on plastic yield (with V9.12 latent-heat Cp_eff)
            dT = (0.90 * yield_stress * deps_p) / (rho0 * Cp_eff + 1e-6)
            temp[p] = min(5500.0, temp[p] + dT)
        elif yield_stress <= 1e3:
            s00_new = 0.0; s11_new = 0.0; s22_new = 0.0
            s01_new = 0.0; s02_new = 0.0; s12_new = 0.0
            deps_p = s_eff / (3.0 * G_eff + 1e-6)
            ep_pl[p] += deps_p
            stress_eff[p] = 0.0
        else:
            stress_eff[p] = s_eff

        # -----------------------------------------------------------------------
        # Phase 5: Full 5-Parameter Johnson-Cook Dynamic Triaxial Damage & Spallation
        # -----------------------------------------------------------------------
        D1 = mat_damage_params[mid, 0]
        D2 = mat_damage_params[mid, 1]
        D3 = mat_damage_params[mid, 2]
        D4 = mat_damage_params[mid, 3]
        D5 = mat_damage_params[mid, 4]

        # Triaxiality ratio sigma* = sigma_m / sigma_eq = -P / Y
        # Clamped on compressive side to prevent unphysical exponential divergence
        sigma_star = -p_val / max(yield_stress, 1e6)
        if sigma_star < -1.5:
            sigma_star = -1.5
        elif sigma_star > 2.5:
            sigma_star = 2.5

        # Bridgman high-pressure ductility expansion under compressive shock (p_val > 0)
        bridgman_factor = 1.0
        if p_val > 0.0 and yield_stress > 1e6:
            if mid == MAT_WC:
                # Sintered WC-Co cermet: weak pressure-ductility gain; still shatters under bending/shear
                bridgman_factor = 1.0 + 0.6 * min(5.0, p_val / yield_stress)
            elif mid == MAT_PROJECTILE_STEEL and p_val < 0.95 * s_eff:
                # V9.12 Calibrated martensitic AP steel compressive ductility (stays intact vs 300 HB RHA, still shatters on 650 HB FHA/ceramic)
                bridgman_factor = 1.0 + 1.8 * min(8.0, p_val / yield_stress)
            else:
                bridgman_factor = 1.0 + 3.5 * min(15.0, p_val / yield_stress)

        rate_dmg = max(0.5, 1.0 + D4 * math.log(1.0 + max(0.0, eps_dot_eff)))
        temp_dmg = max(0.5, 1.0 + D5 * T_star)
        eps_f = (D1 + D2 * math.exp(D3 * sigma_star)) * rate_dmg * temp_dmg * bridgman_factor

        # Physical upper and lower bounds on dynamic failure strain:
        if mid == MAT_CERAMIC:
            eps_f_max = 0.12   # Brittle ceramic fractures at low plastic strain
        elif mid == MAT_EXPLOSIVE or mid == MAT_FUZE:
            eps_f_max = 0.05
        elif mid == MAT_RUBBER:
            eps_f_max = 2.50   # High elongation elastomer
        elif mid == MAT_TUNGSTEN:
            eps_f_max = 2.00   # High compressive ductility for ductile WHA long-rod penetrators
        elif mid == MAT_WC:
            eps_f_max = 0.35   # Sintered WC-Co cermet: near-zero ductility, brittle under bending
        elif mid == MAT_PROJECTILE_STEEL:
            eps_f_max = 0.75   # V9.12 Calibrated hardened martensitic AP steel (~55 HRC)
        elif mid == MAT_CONCRETE:
            eps_f_max = 0.04   # Brittle concrete fracture & rear scabbing
        elif mid == MAT_SAND:
            eps_f_max = 0.06   # Fast sandbag rupture into cohesionless granular flow
        elif mid == MAT_GOLD:
            eps_f_max = 1.60   # Ultra-ductile FCC pure gold
        elif mid == MAT_FABRIC:
            eps_f_max = 0.35
        elif mid == MAT_JELLY:
            eps_f_max = 0.55   # Ballistic gelatin temporary cavity stretch then clean permanent channel
        elif mid == MAT_GLASS:
            eps_f_max = 0.025  # Ultra-brittle Hertzian shatter cones
        elif mid == MAT_LEAD:
            eps_f_max = 2.20   # Ultra-ductile heavy metal pancake/mushroom splatter
        elif mid == MAT_BONE:
            eps_f_max = 0.035  # Brittle cortical bone snap into secondary fragments
        elif mid == MAT_WOOD:
            eps_f_max = 0.28   # Fibrous hardwood crushing & splintering
        elif mid == MAT_ICE:
            eps_f_max = 0.02   # Brittle crystalline shatter
        elif mid == MAT_RHA:
            # V9.12 Quenched-and-tempered RHA: ~14-22% tensile petaling ductility (p<0) vs ~55% confined shear plugging (p>=0)
            if p_val < 0.0:
                eps_f_max = max(0.14, 0.45 * math.exp(-2.2 * sigma_star))
            else:
                eps_f_max = 0.55
        elif mid == MAT_CHA:
            # V9.12 Cast homogeneous armor: lower tensile ductility (~9-15%) & 42% shear plugging
            if p_val < 0.0:
                eps_f_max = max(0.09, 0.32 * math.exp(-2.4 * sigma_star))
            else:
                eps_f_max = 0.42
        elif mid == MAT_HHS or mid == MAT_FHA:
            # V9.12 High-hardness / face-hardened armor (500-650 HB): brittle 7-12% tensile & 36% shear plugging
            if p_val < 0.0:
                eps_f_max = max(0.07, 0.26 * math.exp(-2.6 * sigma_star))
            else:
                eps_f_max = 0.36
        elif mid == MAT_SOFT_STEEL:
            # V9.12 Mild structural steel (A36 / boilerplate): ~22-32% tensile tear vs 70% shear plugging
            if p_val < 0.0:
                eps_f_max = max(0.22, 0.55 * math.exp(-1.8 * sigma_star))
            else:
                eps_f_max = 0.70
        else:
            eps_f_max = 1.25   # Standard ductile metals (Steel, Al, Cu)

        if eps_f < 0.005:
            eps_f = 0.005
        elif eps_f > eps_f_max:
            eps_f = eps_f_max
        if fuze_mode[p] == 8:
            eps_f = min(eps_f, 0.04)  # Thin windscreen tears/shatters almost immediately

        # Depleted Uranium (DU) adiabatic shear localization (clean peripheral lip shedding)
        if mid == MAT_DU and T_star > 0.35:
            eps_f = max(0.05, eps_f * 0.25)

        # V8.16 Coherent Metal Chunk Fracture: spatially correlated Weibull toughness + narrow crack-band localization
        ff_p = flaw_factor[p]
        eps_f = max(0.005, eps_f * ff_p)
        crack_loc = 2.6 if damage[p] > 0.55 else 1.0

        # Compressive Damage Inhibition: under high hydrostatic compression (p_val > 1.2 * yield_stress),
        # tensile void nucleation is suppressed, EXCEPT when extreme localized shear strain (ep_pl > 1.25)
        # triggers adiabatic shear-band (ASB) plugging/flow in the crater wall, or on DU's sheared outer lip.
        can_grow_void = (
            (p_val < 1.2 * yield_stress)
            or (ep_pl[p] > 0.45 and mid == MAT_RHA)
            or (ep_pl[p] > 0.35 and (mid == MAT_CHA or mid == MAT_HHS or mid == MAT_FHA))
            or (ep_pl[p] > 0.60 and mid == MAT_SOFT_STEEL)
            or (ep_pl[p] > 1.25 and mid != MAT_TUNGSTEN and mid != MAT_DU)
            or (mid == MAT_DU and T_star > 0.45 and ep_pl[p] > 0.65)
            or (mid == MAT_PROJECTILE_STEEL and p_val < 0.95 * s_eff and s_eff > 2.35e9)
        )
        if mid == MAT_WC and p_val > 0.35 * yield_stress:
            can_grow_void = False
        # V9.12 Two-Stage Bažant Crack-Band Mesh-Convergent Fracture (nucleation <= 0.10 stays mesh-independent)
        bazant_rate = 1.0
        if is_proj[p] == 0 and damage[p] > 0.10 and mid != MAT_WATER and mid != MAT_JELLY and mid != MAT_EXPLOSIVE and mid != MAT_RUBBER:
            bazant_rate = min(2.20, max(0.50, dx / 0.0075))
        # No artificial damage suppression cliff (keeps material strength uniform across the entire plate)
        if deps_p > 0.0 and can_grow_void:
            damage[p] += (deps_p / eps_f) * crack_loc * bazant_rate

        # V9.0.1 Peak-Plane Dynamic Tensile Spallation (pure hydrostatic peak p < -1.35*P_spall ≈ -1.62 GPa RHA):
        # Only the narrow focal plane where the reflected rarefaction wave peaks snaps to damage=1.0,
        # keeping the steel scab behind it intact (damage < 0.3) so it detaches as a solid chunk instead of sand!
        P_spall = spall_thresholds[mid] * ff_p
        P_peak = 1.35 * P_spall
        if p_val < -P_peak:
            overstress = (-p_val - P_peak) / max(1e6, P_peak)
            spall_rate = min(8.0e5, 3.0e5 * (1.0 + overstress * overstress)) * crack_loc
            if is_proj[p] > 0 and (mid == MAT_TUNGSTEN or mid == MAT_DU or mid == MAT_PROJECTILE_STEEL):
                spall_rate *= 0.05
            elif is_proj[p] > 0 and (mid == MAT_WC or mid == MAT_LEAD):
                spall_rate *= 0.10
            damage[p] += spall_rate * dt

        # V8.16 Multi-Metal Pyrophoric Ignition & Aerosolization (DU ember flash, Ti white-hot sparks, Al spall-flash)
        # Triggers ONLY on fully fractured, hot, air-exposed (unconfined, J >= 1.15) fragments!
        t_ign = mat_pyro_params[mid, 0]
        if t_ign > 0.0 and ox_fuel[p] > 0.0 and damage[p] >= 0.90 and temp[p] >= t_ign and j_new >= 1.15:
            t_cap = mat_pyro_params[mid, 1]
            h_rate = mat_pyro_params[mid, 2]
            p_aero = mat_pyro_params[mid, 3]
            burn_df = min(ox_fuel[p], dt / 9.0e-5)
            ox_fuel[p] -= burn_df
            if temp[p] < t_cap:
                temp[p] = min(t_cap, temp[p] + h_rate * dt)
            # Gentle atmospheric combustion overpressure (never blasts intact rod apart)
            p_pyro = p_aero * (0.25 + 0.75 * ox_fuel[p]) / max(1.0, j_new)
            if p_pyro > pressure[p]:
                pressure[p] = p_pyro

        # V8.16 True Hypervelocity Metal Vaporisation (strictly gated at T > T_vapor, smooth ramp)
        if temp[p] >= T_vapor and mid != MAT_WATER and mid != MAT_JELLY and mid != MAT_ICE:
            damage[p] = 1.0
            p_vap = min(4.0e9, 0.15 * rho_p * Cp * max(0.0, temp[p] - T_vapor) / max(1.0, j_new))
            if p_vap > pressure[p]:
                pressure[p] = p_vap
            s00_new = 0.0; s11_new = 0.0; s22_new = 0.0
            s01_new = 0.0; s02_new = 0.0; s12_new = 0.0
            stress_eff[p] = 0.0
        if damage[p] > 1.0:
            damage[p] = 1.0

        # Optional Hull-Mounted Rim (is_fixed >= 25): exempt artificial mounting border from premature snapping
        if is_fixed[p] >= 25:
            damage[p] = 0.0

        if damage[p] >= 1.0:
            if pressure[p] < 0.0:
                pressure[p] = 0.0
            # Rubble shear limit under confinement
            if sigma_rubble <= 1e3:
                s00_new = 0.0; s11_new = 0.0; s22_new = 0.0
                s01_new = 0.0; s02_new = 0.0; s12_new = 0.0
                stress_eff[p] = 0.0

        # V9.1.1 Inviscid Cavitation Fluid Branch (MAT_WATER):
        # Zero deviatoric shear stress, instant tensile cavitation (p >= 0), no solid damage.
        if mid == MAT_WATER:
            if pressure[p] < 0.0:
                pressure[p] = 0.0
            s00_new = 0.0; s11_new = 0.0; s22_new = 0.0
            s01_new = 0.0; s02_new = 0.0; s12_new = 0.0
            stress_eff[p] = 0.0
            damage[p] = 0.0
        elif mid == MAT_JELLY:
            # Authentic 10% ballistic gelatin cavitation cutoff (-1.2 MPa): allows massive temporary cavity expansion!
            if pressure[p] < -1.2e6:
                pressure[p] = -1.2e6
        elif mid == MAT_ICE:
            # Shock pressure-melting at 273.15 K -> inviscid meltwater slush; brittle tensile cap when frozen
            if temp[p] >= 273.15:
                if pressure[p] < 0.0:
                    pressure[p] = 0.0
                s00_new = 0.0; s11_new = 0.0; s22_new = 0.0
                s01_new = 0.0; s02_new = 0.0; s12_new = 0.0
                stress_eff[p] = 0.0
                damage[p] = 1.0
            elif pressure[p] < -3.0e6:
                pressure[p] = -3.0e6

        # -----------------------------------------------------------------------
        # Phase 6: Optional Gradual Hull-Impedance Rim (active only when is_fixed > 0)
        # -----------------------------------------------------------------------
        # Smooth quadratic impedance absorption (1..100) on outer plate perimeter
        # transmits blast impulse into the virtual tank hull without hard-wall snapping
        # or rigid reflections, keeping center steel density & free-back-face spall 100% real.
        if is_fixed[p] > 0:
            w_rim = float(is_fixed[p]) * 0.01
            rim_keep = math.exp(-45000.0 * w_rim * w_rim * dt)
            new_vx *= rim_keep
            new_vy *= rim_keep
            new_vz *= rim_keep

        # Advect position with CFL-bounded velocity & Void Boundary Check
        if mid == MAT_EXPLOSIVE and is_detonated[p] == 1:
            s00_new = 0.0; s11_new = 0.0; s22_new = 0.0
            s01_new = 0.0; s02_new = 0.0; s12_new = 0.0
            stress_eff[p] = 0.0
            if smoke_mode != 0 and j_new > 4.5:
                # V9.2.1 Optional HE Smoke Plume Mode: late-stage atmospheric air drag,
                # radiative/convective fireball cooling (3800 K -> 420 K), and gentle thermal buoyancy.
                # Strictly gated to expanded gas (J > 4.5, well past the 20-45 GPa shockwave) so HESH/HE impact is untouched.
                gas_drag = math.exp(-6500.0 * dt)
                new_vx *= gas_drag
                new_vy = new_vy * gas_drag + 280.0 * dt
                new_vz *= gas_drag
                t_cool = temp[p] - 8.5e6 * dt
                temp[p] = 420.0 if t_cool < 420.0 else t_cool
            elif j_new > 2.5:
                gas_drag = math.exp(-600.0 * dt)
                new_vx *= gas_drag
                new_vy *= gas_drag
                new_vz *= gas_drag

        # V9.2.6 Momentum-Conserving Shaped Charge Jet:
        # Casing, hollow nose probe & detonated gas are now decoupled in Field 2, so the Field 1 copper jet
        # flies freely in air AND decelerates 100% physically inside armor/ERA (no artificial jet_keep inside target!).
        if fuze_mode[p] == 4:
            if is_detonated[p] == 0 and is_triggered[p] == 1 and p_val < 2.0e9:
                new_vx = 0.65 * new_vx + 0.35 * vel[p, 0]
                new_vy = 0.65 * new_vy + 0.35 * vel[p, 1]
                new_vz = 0.65 * new_vz + 0.35 * vel[p, 2]

        # (V8.10) The former sub-calibre "core_keep" velocity blend was removed: the 3-field
        # Bardenhagen contact now decouples core / carrier / armor, so deceleration and oblique
        # deflection of the core come purely from contact + constitutive forces.

        v_sq = new_vx * new_vx + new_vy * new_vy + new_vz * new_vz
        if v_sq > 10000.0 * 10000.0:
            v_scale = 10000.0 / math.sqrt(v_sq)
            new_vx *= v_scale
            new_vy *= v_scale
            new_vz *= v_scale

        new_px = pos[p, 0] + dt * new_vx
        new_py = pos[p, 1] + dt * new_vy
        new_pz = pos[p, 2] + dt * new_vz

        # Open Void Scene Boundary: remove any particle that exits [0, L]
        if new_px < 0.0 or new_px > lx or new_py < 0.0 or new_py > ly or new_pz < 0.0 or new_pz > lz:
            mass[p] = 0.0
            volume[p] = 0.0
            vel[p, 0] = 0.0; vel[p, 1] = 0.0; vel[p, 2] = 0.0
            pressure[p] = 0.0
            stress_eff[p] = 0.0
            for a in range(3):
                for b in range(3):
                    C[p, a, b] = 0.0
                    stress[p, a, b] = 0.0
            continue

        pos[p, 0] = new_px
        pos[p, 1] = new_py
        pos[p, 2] = new_pz

        vel[p, 0] = new_vx
        vel[p, 1] = new_vy
        vel[p, 2] = new_vz

        C[p, 0, 0] = c00; C[p, 0, 1] = c01; C[p, 0, 2] = c02
        C[p, 1, 0] = c10; C[p, 1, 1] = c11; C[p, 1, 2] = c12
        C[p, 2, 0] = c20; C[p, 2, 1] = c21; C[p, 2, 2] = c22

        stress[p, 0, 0] = s00_new
        stress[p, 1, 1] = s11_new
        stress[p, 2, 2] = s22_new
        stress[p, 0, 1] = s01_new
        stress[p, 1, 0] = s01_new
        stress[p, 0, 2] = s02_new
        stress[p, 2, 0] = s02_new
        stress[p, 1, 2] = s12_new
        stress[p, 2, 1] = s12_new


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
        def p2g(self, dt: ti.f32):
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
                    # V9.9.0 6-Field Contact: 0=Armor(even), 1=Core/Jet, 2=Cap/DetGas, 3=ERA Flyer, 4=Fractured Debris, 5=Armor(odd)
                    mid_p = self.mat_id[p]
                    is_frac_f = (is_p == 0 and (f_m & 256) == 0 and mid_p != MAT_EXPLOSIVE and mid_p != MAT_WATER and self.damage[p] >= 0.92)
                    is_det_gas_s = (is_p > 0 and mid_p == MAT_EXPLOSIVE and self.is_detonated[p] == 1 and f_m != HESH_PLASTIC_HE)
                    field_id = (4 if is_frac_f else (3 if (f_m & 256) != 0 else (5 if (f_m & 512) != 0 else 0))) if is_p == 0 else (2 if (f_m == 7 or f_m == 8 or is_det_gas_s) else 1)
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
                    h_lin = ti.max(0.0, ti.min(1.0, (p_dyn_n - 0.25e9) / 0.40e9))
                    hydro_bite = h_lin * h_lin * (3.0 - 2.0 * h_lin)
                    if rho_B > 12000.0:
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
        def handle_explosives(self, dt: ti.f32):
            h2 = (2.35 * self.dx) ** 2
            # 0. V9.11 Authentic Mechanical Inertia Setback Striker Integrator (APHE/APHECBC base fuzes)
            for k in range(32):
                self.proj_vax_sum[k] = 0.0
                self.proj_mass_sum[k] = 0.0
                self.proj_impacted[k] = 0
                self.proj_body_cnt[k] = 0
            for i in range(self.proj_start, self.n_particles):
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

            # 3. Birkhoff-MacDougall-Pugh-Taylor (BMPT) 3D Axisymmetric Stagnation & Jet Formation
            r_stag = 2.20 * self.dx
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
        def g2p_and_constitutive(self, dt: ti.f32, smoke_mode: ti.i32):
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
                    is_frac_f = (is_p == 0 and (f_m_p & 256) == 0 and mid_p0 != MAT_EXPLOSIVE and mid_p0 != MAT_WATER and self.damage[p] >= 0.92)
                    is_det_gas_s = (is_p > 0 and mid_p0 == MAT_EXPLOSIVE and self.is_detonated[p] == 1 and f_m_p != HESH_PLASTIC_HE)
                    field_id = (4 if is_frac_f else (3 if (f_m_p & 256) != 0 else (5 if (f_m_p & 512) != 0 else 0))) if is_p == 0 else (2 if (f_m_p == 7 or f_m_p == 8 or is_det_gas_s) else 1)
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

                    # V8.20 1-Pass Eulerian Grid Thermal Diffusion (smooths crater-rim thermal gradients)
                    if mid != MAT_EXPLOSIVE and mid != MAT_ICE:
                        t_gx = ti.min(self.nx - 1, ti.max(0, b_x + 1))
                        t_gy = ti.min(self.ny - 1, ti.max(0, b_y + 1))
                        t_gz = ti.min(self.nz - 1, ti.max(0, b_z + 1))
                        t_node = self.grid_T[t_gx, t_gy, t_gz]
                        if t_node > 290.0:
                            self.temp[p] = ti.min(5500.0, ti.max(298.0, self.temp[p] + 0.012 * (t_node - self.temp[p])))

                    if self.is_proj[p] == 0 and (mid == MAT_RHA or mid == MAT_FHA or mid == MAT_CHA or mid == MAT_HHS or mid == MAT_SOFT_STEEL or mid == MAT_AL or mid == MAT_TITANIUM):
                        if (p_val > 1.8e9 or self.ep_pl[p] > 0.04) and eps_dot_eff > 400.0:
                            p_gate = ti.max(0.0, ti.min(1.0, (p_val - 1.5e9) / 3.0e9))
                            s_gate = ti.max(0.0, ti.min(1.0, (self.ep_pl[p] - 0.03) / 0.18))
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

                    eps_f_max = 1.25
                    if mid == MAT_CERAMIC:
                        eps_f_max = 0.12
                    elif mid == MAT_EXPLOSIVE or mid == MAT_FUZE:
                        eps_f_max = 0.05
                    elif mid == MAT_RUBBER:
                        eps_f_max = 2.50
                    elif mid == MAT_TUNGSTEN:
                        eps_f_max = 2.00
                    elif mid == MAT_WC:
                        eps_f_max = 0.35
                    elif mid == MAT_PROJECTILE_STEEL:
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
                    if f_m_p == 8:
                        eps_f = ti.min(eps_f, 0.04)

                    if mid == MAT_DU and T_star > 0.35:
                        eps_f = ti.max(0.05, eps_f * 0.25)

                    # V8.16 Coherent Metal Chunk Fracture (Weibull flaw heterogeneity + narrow crack-band localization)
                    ff_p = self.flaw_factor[p]
                    eps_f = ti.max(0.005, eps_f * ff_p)
                    crack_loc = 2.6 if self.damage[p] > 0.55 else 1.0

                    can_grow_void = (
                        (p_val < 1.2 * yield_stress)
                        or (self.ep_pl[p] > 0.45 and mid == MAT_RHA)
                        or (self.ep_pl[p] > 0.35 and (mid == MAT_CHA or mid == MAT_HHS or mid == MAT_FHA))
                        or (self.ep_pl[p] > 0.60 and mid == MAT_SOFT_STEEL)
                        or (self.ep_pl[p] > 1.25 and mid != MAT_TUNGSTEN and mid != MAT_DU)
                        or (mid == MAT_DU and T_star > 0.45 and self.ep_pl[p] > 0.65)
                        or (mid == MAT_PROJECTILE_STEEL and p_val < 0.95 * s_eff and s_eff > 2.35e9)
                    )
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
                        if self.is_proj[p] > 0 and (mid == MAT_TUNGSTEN or mid == MAT_DU or mid == MAT_PROJECTILE_STEEL):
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

                    # V9.2.6 Momentum-Conserving Shaped Charge Jet (no artificial jet_keep inside target!)
                    if self.fuze_mode[p] == 4:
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


# ---------------------------------------------------------------------------
# Main 3D Hydrocode Solver Class
# ---------------------------------------------------------------------------
class MPMSolver3D:
    """Ultra-fast 3D MLS-MPM Solver with Taichi CUDA GPU and Numba JIT acceleration."""
    def __init__(self, domain_size=(1.8, 1.0, 0.8), grid_res=0.010, device="auto"):
        self.lx = float(domain_size[0])
        self.ly = float(domain_size[1])
        self.lz = float(domain_size[2])
        self.dx = float(grid_res)
        self.inv_dx = 1.0 / self.dx

        # 6 padding cells (3 on each side) ensure 3x3x3 B-spline stencils inside [0, L] never truncate
        self.nx = max(10, int(math.ceil(self.lx / self.dx)) + 6)
        self.ny = max(10, int(math.ceil(self.ly / self.dx)) + 6)
        self.nz = max(10, int(math.ceil(self.lz / self.dx)) + 6)

        self.use_gpu = False
        if device == "auto":
            self.use_gpu = is_gpu_available()
        elif device in ["cuda", "gpu"]:
            self.use_gpu = is_gpu_available()
            if not self.use_gpu:
                print("[WARN] CUDA requested but not found. Running on multi-core CPU.")

        self.gpu_core = None
        if self.use_gpu and TAICHI_CUDA_AVAILABLE:
            backend_desc = f"NVIDIA CUDA GPU [{GPU_DEVICE_NAME} | Taichi CUDA Engine]"
        elif self.use_gpu:
            backend_desc = f"NVIDIA CUDA GPU [{GPU_DEVICE_NAME}]"
        else:
            backend_desc = "Multi-Core CPU (Numba JIT Fastmath)"

        print(f"[MPM 3D] Domain: {self.lx:.2f} x {self.ly:.2f} x {self.lz:.2f} m | Grid: {self.nx} x {self.ny} x {self.nz} (dx = {self.dx*1000:.1f} mm)")
        print(f"[MPM 3D] Compute Engine: {backend_desc}")

        self.h_pos = []
        self.h_vel = []
        self.h_C = []
        self.h_mass = []
        self.h_volume = []
        self.h_mat_id = []
        self.h_is_fixed = []
        self.h_is_proj = []
        self.h_fuze_modes = []
        self.h_fuze_delays = []
        self.h_he_yield = []
        self.custom_mat_list = []

        self.num_particles = 0
        self.is_compiled = False
        self.time = 0.0
        self.he_smoke_mode = False
        self.microstructure_mode = False
        # V9.11 Mechanical inertia setback striker cfg/state per projectile ID (1..31)
        # [0]=a_preload [m/s^2], [1]=dv_arm [m/s], [2]=v_ax_prev, [3]=a_ema, [4]=setback_accum, [5]=fuze_sens_mm
        self.proj_fuze_cfg = np.zeros((32, 6), dtype=np.float32)
        self.proj_fuze_cfg[:, 0] = 6.5e5
        self.proj_fuze_cfg[:, 1] = 18.0
        self.proj_fuze_cfg[:, 2] = -1.0e9
        self.proj_fuze_cfg[:, 5] = 14.0

    def set_proj_fuze_sensitivity(self, proj_id: int, sensitivity_mm: float = 14.0, length_m: float = 0.31):
        """Configures authentic APHE base-fuze setback preload & impulse threshold from RHA equivalent [mm]."""
        pid = int(proj_id)
        if not (1 <= pid < 32):
            return (0.0, 0.0)
        if sensitivity_mm <= 0.0:
            a_preload = 1.0e4
            dv_arm = 1.0
            sens = 0.0
        else:
            scale_L = float(np.clip(0.31 / max(0.08, float(length_m)), 0.40, 3.0))
            sens = float(max(1.0, sensitivity_mm))
            a_preload = float(np.clip(5.5e5 * scale_L * ((sens / 14.0) ** 0.25), 2.5e5, 2.5e6))
            dv_arm = float(np.clip(18.0 * scale_L * (sens / 14.0), 6.0, 80.0))
        self.proj_fuze_cfg[pid, 0] = a_preload
        self.proj_fuze_cfg[pid, 1] = dv_arm
        self.proj_fuze_cfg[pid, 2] = -1.0e9
        self.proj_fuze_cfg[pid, 3] = 0.0
        self.proj_fuze_cfg[pid, 4] = 0.0
        self.proj_fuze_cfg[pid, 5] = sens
        if self.gpu_core is not None:
            self.gpu_core.proj_fuze_cfg.from_numpy(self.proj_fuze_cfg)
        return (a_preload, dv_arm)

    def get_max_material_wave_speed(self) -> float:
        """Returns the true maximum longitudinal P-wave speed c_L = sqrt(C0^2 + 4G/(3*rho0)) among active materials."""
        if hasattr(self, "mat_id") and self.mat_id is not None and len(self.mat_id) > 0:
            active = self.mass > 0.0 if (hasattr(self, "mass") and self.mass is not None and len(self.mass) == len(self.mat_id)) else np.ones(len(self.mat_id), dtype=bool)
            mids = np.unique(self.mat_id[active]) if np.any(active) else np.unique(self.mat_id)
        elif self.h_mat_id:
            mids = np.unique(np.concatenate(self.h_mat_id))
        else:
            return 8500.0
        mp = self.mat_params if (hasattr(self, "mat_params") and self.mat_params is not None) else MAT_PARAMS
        me = self.mat_eos if (hasattr(self, "mat_eos") and self.mat_eos is not None) else MAT_EOS_PARAMS
        c_max = 2200.0
        for m in mids:
            mid = int(m)
            if 0 <= mid < len(mp) and 0 <= mid < len(me):
                c0 = float(me[mid, 0])
                rho0 = max(100.0, float(mp[mid, 8]))
                g_mod = max(0.0, float(mp[mid, 9]))
                c_l = math.sqrt(c0 * c0 + (4.0 / 3.0) * g_mod / rho0)
                if c_l > c_max:
                    c_max = c_l
        return c_max

    def add_particles(self, pos, vel, mass, mat_ids, is_fixed=None, fuze_modes=None, fuze_delays=None, is_proj=None, he_yield_scales=None, C_init=None):
        """Appends a new cluster of particles (plate or projectile) to the solver host buffers."""
        n = len(pos)
        if n == 0:
            return

        pos = np.asarray(pos, dtype=np.float32)
        vel = np.asarray(vel, dtype=np.float32)
        mass = np.asarray(mass, dtype=np.float32)
        mat_ids = np.asarray(mat_ids, dtype=np.int32)
        fixed = np.zeros(n, dtype=np.int32) if is_fixed is None else np.asarray(is_fixed, dtype=np.int32)
        fmodes = np.zeros(n, dtype=np.int32) if fuze_modes is None else np.asarray(fuze_modes, dtype=np.int32)
        fdelays = np.zeros(n, dtype=np.float32) if fuze_delays is None else np.asarray(fuze_delays, dtype=np.float32)
        
        if is_proj is None:
            iproj = np.zeros(n, dtype=np.int32)
        elif np.isscalar(is_proj):
            iproj = np.full(n, int(is_proj), dtype=np.int32)
        else:
            iproj = np.asarray(is_proj, dtype=np.int32)

        vols = np.zeros(n, dtype=np.float32)
        for i in range(n):
            rho0 = DENSITY_MAP.get(int(mat_ids[i]), 7850.0)
            vols[i] = mass[i] / rho0

        self.h_pos.append(pos)
        self.h_vel.append(vel)
        if C_init is None:
            self.h_C.append(np.zeros((n, 3, 3), dtype=np.float32))
        else:
            c_arr = np.asarray(C_init, dtype=np.float32)
            if c_arr.shape != (n, 3, 3):
                c_arr = np.zeros((n, 3, 3), dtype=np.float32)
            self.h_C.append(c_arr)
        self.h_mass.append(mass)
        self.h_volume.append(vols)
        self.h_mat_id.append(mat_ids)
        self.h_is_fixed.append(fixed)
        self.h_is_proj.append(iproj)
        self.h_fuze_modes.append(fmodes)
        self.h_fuze_delays.append(fdelays)
        if he_yield_scales is None:
            hy = np.ones(n, dtype=np.float32)
        elif np.isscalar(he_yield_scales):
            hy = np.full(n, float(he_yield_scales), dtype=np.float32)
        else:
            hy = np.asarray(he_yield_scales, dtype=np.float32)
        self.h_he_yield.append(hy)
        self.num_particles += n

    def compile(self, upload_device=True):
        """Compiles solver arrays and initializes Eulerian grid buffers (and GPU VRAM if active)."""
        if self.num_particles == 0:
            return

        self.pos = np.vstack(self.h_pos).astype(np.float32)
        self.vel = np.vstack(self.h_vel).astype(np.float32)
        self.mass = np.concatenate(self.h_mass).astype(np.float32)
        self.volume = np.concatenate(self.h_volume).astype(np.float32)
        self.mat_id = np.concatenate(self.h_mat_id).astype(np.int32)
        self.is_fixed = np.concatenate(self.h_is_fixed).astype(np.int32)
        self.is_proj = np.concatenate(self.h_is_proj).astype(np.int32)
        self.fuze_mode = np.concatenate(self.h_fuze_modes).astype(np.int32)
        self.fuze_delay = np.concatenate(self.h_fuze_delays).astype(np.float32)
        self.he_yield = np.concatenate(self.h_he_yield).astype(np.float32)

        n = self.num_particles
        self.C = np.concatenate(self.h_C, axis=0).astype(np.float32) if self.h_C else np.zeros((n, 3, 3), dtype=np.float32)
        self.stress = np.zeros((n, 3, 3), dtype=np.float32)
        self.pressure = np.zeros(n, dtype=np.float32)
        self.damage = np.zeros(n, dtype=np.float32)
        self.temp = np.full(n, 298.0, dtype=np.float32)
        if n > 0:
            self.temp[self.mat_id == MAT_ICE] = 258.0  # -15 C frozen crystalline ice (melts at 273.15 K on shock!)
        self.ep_pl = np.zeros(n, dtype=np.float32)
        self.stress_eff = np.zeros(n, dtype=np.float32)

        self.is_triggered = np.zeros(n, dtype=np.int32)
        self.is_detonated = np.zeros(n, dtype=np.int32)
        self.detonation_timer = np.copy(self.fuze_delay)

        self.rho = np.zeros(n, dtype=np.float32)
        for i in range(n):
            self.rho[i] = DENSITY_MAP.get(int(self.mat_id[i]), 7850.0)

        # 3D relative volume Jacobian ratio J = V / V0 (initialized to 1.0)
        self.J = np.ones(n, dtype=np.float32)

        if self.custom_mat_list:
            mat_params_list = [MAT_PARAMS]
            mat_eos_list = [MAT_EOS_PARAMS]
            mat_damage_list = [MAT_DAMAGE_PARAMS]
            spall_list = [MAT_SPALL_STRENGTH]
            rubble_friction_list = [MAT_RUBBLE_FRICTION]

            for cmat in self.custom_mat_list:
                mat_params_list.append(np.array([cmat["jc"]], dtype=np.float32))
                mat_eos_list.append(np.array([cmat["eos"]], dtype=np.float32))
                mat_damage_list.append(np.array([cmat["damage"]], dtype=np.float32))
                spall_list.append(np.array([cmat["spall"]], dtype=np.float32))
                rubble_friction_list.append(np.array([cmat["friction"]], dtype=np.float32))

            self.mat_params = np.vstack(mat_params_list).astype(np.float32)
            self.mat_eos = np.vstack(mat_eos_list).astype(np.float32)
            self.mat_damage = np.vstack(mat_damage_list).astype(np.float32)
            self.spall = np.concatenate(spall_list).astype(np.float32)
            self.jwl_params = JWL_PARAMS
            self.rubble_friction = np.concatenate(rubble_friction_list).astype(np.float32)
        else:
            self.mat_params = MAT_PARAMS
            self.mat_eos = MAT_EOS_PARAMS
            self.mat_damage = MAT_DAMAGE_PARAMS
            self.spall = MAT_SPALL_STRENGTH
            self.jwl_params = JWL_PARAMS
            self.rubble_friction = MAT_RUBBLE_FRICTION

        # Compute index where projectile particles begin + explosive presence flag
        proj_indices = np.where(self.is_proj > 0)[0]
        self.proj_start = int(proj_indices[0]) if len(proj_indices) > 0 else self.num_particles
        self.has_explosives = bool(np.any(self.mat_id == MAT_EXPLOSIVE) or np.any(self.fuze_mode == 4))
        self.has_era_field = int(np.any((self.is_proj == 0) & ((self.fuze_mode & 256) != 0)))
        self.has_t2_field = int(np.any((self.is_proj == 0) & ((self.fuze_mode & 512) != 0)))
        self.has_cap_field = int(
            self.has_explosives or np.any((self.is_proj > 0) & ((self.fuze_mode == 7) | (self.fuze_mode == 8)))
        )

        self._compute_proj_axes()

        if upload_device:
            self._upload_state_to_device()
        self.is_compiled = True

    def _compute_proj_axes(self):
        """Computes 3D warhead axis vector (ax, ay, az) and centerline point (cx, cy, cz) for each projectile."""
        self.proj_axes = np.zeros((32, 6), dtype=np.float32)
        self.proj_axes[:, 0] = 1.0  # Default +X axis
        unique_pids = np.unique(self.is_proj[self.is_proj > 0])
        for pid in unique_pids:
            pid_int = int(pid)
            if 0 < pid_int < 32:
                mask = (self.is_proj == pid_int) & (self.mass > 0.0)
                if np.any(mask):
                    v_mean = np.mean(self.vel[mask], axis=0)
                    v_norm = float(np.linalg.norm(v_mean))
                    if v_norm > 1.0:
                        axis_vec = v_mean / v_norm
                    else:
                        axis_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                    liner_mask = mask & (self.fuze_mode == 4)
                    if np.any(liner_mask):
                        c_pt = np.mean(self.pos[liner_mask], axis=0)
                    else:
                        c_pt = np.mean(self.pos[mask], axis=0)
                    self.proj_axes[pid_int, 0:3] = axis_vec
                    self.proj_axes[pid_int, 3:6] = c_pt

    def _init_weibull_and_pyro(self):
        """Generates spatially correlated 3D Weibull toughness flaws (coherent metal chunks) & pyrophoric fuel."""
        n = self.num_particles
        self.mat_pyro = np.ascontiguousarray(MAT_PYRO_PARAMS, dtype=np.float32)
        if n == 0:
            self.flaw_factor = np.ones(0, dtype=np.float32)
            self.ox_fuel = np.zeros(0, dtype=np.float32)
            return

        m_clipped = np.clip(self.mat_id, 0, len(MAT_WEIBULL_PARAMS) - 1)
        spread = MAT_WEIBULL_PARAMS[m_clipped, 0]
        scale_m = np.maximum(0.008, MAT_WEIBULL_PARAMS[m_clipped, 1])

        # Smooth trilinear 3D Weibull value noise (Hermite smoothstep across 8 lattice corners):
        # preserves ~2-4 cm spatial toughness correlation for coherent metal chunks without blocky cube seams!
        def _hash_3d(cx, cy, cz):
            hv = (cx * 73856093 ^ cy * 19349663 ^ cz * 83492791) & 0x7FFFFFFF
            hv = ((hv ^ (hv >> 13)) * 1274126177) & 0x7FFFFFFF
            return ((hv & 0xFFFF).astype(np.float32) / 32767.5) - 1.0  # [-1, +1]

        gx = self.pos[:, 0] / scale_m
        # V9.5.0 Directional Wood-Grain Anisotropy: stretch Weibull correlation 3x along vertical Y grain
        # so Oak Hardwood splits into realistic elongated vertical splinters at zero GPU runtime cost.
        scale_y = np.where(self.mat_id == MAT_WOOD, scale_m * 3.0, scale_m)
        gy = self.pos[:, 1] / scale_y
        gz = self.pos[:, 2] / scale_m
        ix = np.floor(gx).astype(np.int64)
        iy = np.floor(gy).astype(np.int64)
        iz = np.floor(gz).astype(np.int64)
        fx = (gx - ix).astype(np.float32)
        fy = (gy - iy).astype(np.float32)
        fz = (gz - iz).astype(np.float32)
        # C1 Hermite smoothstep eliminates square lattice edges
        sx = fx * fx * (3.0 - 2.0 * fx)
        sy = fy * fy * (3.0 - 2.0 * fy)
        sz = fz * fz * (3.0 - 2.0 * fz)

        c000 = _hash_3d(ix,     iy,     iz    )
        c100 = _hash_3d(ix + 1, iy,     iz    )
        c010 = _hash_3d(ix,     iy + 1, iz    )
        c110 = _hash_3d(ix + 1, iy + 1, iz    )
        c001 = _hash_3d(ix,     iy,     iz + 1)
        c101 = _hash_3d(ix + 1, iy,     iz + 1)
        c011 = _hash_3d(ix,     iy + 1, iz + 1)
        c111 = _hash_3d(ix + 1, iy + 1, iz + 1)

        c00 = c000 + sx * (c100 - c000)
        c10 = c010 + sx * (c110 - c010)
        c01 = c001 + sx * (c101 - c001)
        c11 = c011 + sx * (c111 - c011)
        c0 = c00 + sy * (c10 - c00)
        c1 = c01 + sy * (c11 - c01)
        # Rescale interpolated variance (~1.7x) so Weibull toughness contrast stays authentic
        u = np.clip((c0 + sz * (c1 - c0)) * 1.7, -1.0, 1.0)
        if getattr(self, "microstructure_mode", False):
            # V9.2.3 Optional Material Microstructure: add finer 3D grain-boundary toughness octave
            # so cracks snake organically along crystal/grain clusters instead of symmetric rings.
            g2_scale = np.maximum(0.004, scale_m * 0.45)
            gx2 = self.pos[:, 0] / g2_scale + 17.3
            gy2 = self.pos[:, 1] / g2_scale + 31.7
            gz2 = self.pos[:, 2] / g2_scale + 53.1
            ix2 = np.floor(gx2).astype(np.int64)
            iy2 = np.floor(gy2).astype(np.int64)
            iz2 = np.floor(gz2).astype(np.int64)
            fx2 = (gx2 - ix2).astype(np.float32)
            fy2 = (gy2 - iy2).astype(np.float32)
            fz2 = (gz2 - iz2).astype(np.float32)
            sx2 = fx2 * fx2 * (3.0 - 2.0 * fx2)
            sy2 = fy2 * fy2 * (3.0 - 2.0 * fy2)
            sz2 = fz2 * fz2 * (3.0 - 2.0 * fz2)
            d00 = _hash_3d(ix2, iy2, iz2) + sx2 * (_hash_3d(ix2 + 1, iy2, iz2) - _hash_3d(ix2, iy2, iz2))
            d10 = _hash_3d(ix2, iy2 + 1, iz2) + sx2 * (_hash_3d(ix2 + 1, iy2 + 1, iz2) - _hash_3d(ix2, iy2 + 1, iz2))
            d01 = _hash_3d(ix2, iy2, iz2 + 1) + sx2 * (_hash_3d(ix2 + 1, iy2, iz2 + 1) - _hash_3d(ix2, iy2, iz2 + 1))
            d11 = _hash_3d(ix2, iy2 + 1, iz2 + 1) + sx2 * (_hash_3d(ix2 + 1, iy2 + 1, iz2 + 1) - _hash_3d(ix2, iy2 + 1, iz2 + 1))
            d0 = d00 + sy2 * (d10 - d00)
            d1 = d01 + sy2 * (d11 - d01)
            u_grain = np.clip((d0 + sz2 * (d1 - d0)) * 1.7, -1.0, 1.0)
            self.flaw_factor = np.clip(1.0 + spread * (u * 0.85 + u_grain * 0.55) + 0.12 * u_grain, 0.48, 1.60).astype(np.float32)
        else:
            self.flaw_factor = np.clip(1.0 + spread * u, 0.55, 1.55).astype(np.float32)

        # Pyrophoric fuel = 1.0 for DU / Titanium / Aluminum, 0.0 for non-pyrophoric materials
        self.ox_fuel = np.where(self.mat_pyro[m_clipped, 0] > 0.0, 1.0, 0.0).astype(np.float32)

    def _upload_state_to_device(self):
        """Allocates (if needed) and uploads host particle & material arrays to CUDA GPU VRAM or CPU grid."""
        proj_indices = np.where(self.is_proj > 0)[0]
        self.proj_start = int(proj_indices[0]) if len(proj_indices) > 0 else self.num_particles
        if not hasattr(self, "proj_axes") or self.proj_axes is None:
            self._compute_proj_axes()
        if not hasattr(self, "flaw_factor") or self.flaw_factor is None or len(self.flaw_factor) != self.num_particles:
            self._init_weibull_and_pyro()

        if self.use_gpu and TAICHI_CUDA_AVAILABLE:
            if (
                self.gpu_core is None
                or self.gpu_core.n_particles != self.num_particles
                or self.gpu_core.proj_start != self.proj_start
            ):
                self.gpu_core = TaichiMPMCore(
                    self.num_particles, self.nx, self.ny, self.nz,
                    self.lx, self.ly, self.lz, self.dx,
                    len(self.mat_params), self.proj_start
                )
            self.gpu_core.pos.from_numpy(self.pos)
            self.gpu_core.vel.from_numpy(self.vel)
            self.gpu_core.C.from_numpy(self.C)
            self.gpu_core.stress.from_numpy(self.stress)
            self.gpu_core.pressure.from_numpy(self.pressure)
            self.gpu_core.damage.from_numpy(self.damage)
            self.gpu_core.temp.from_numpy(self.temp)
            self.gpu_core.ep_pl.from_numpy(self.ep_pl)
            self.gpu_core.rho.from_numpy(self.rho)
            self.gpu_core.stress_eff.from_numpy(self.stress_eff)
            self.gpu_core.J_rel.from_numpy(self.J)
            self.gpu_core.volume.from_numpy(self.volume)
            self.gpu_core.mass.from_numpy(self.mass)
            self.gpu_core.flaw_factor.from_numpy(self.flaw_factor)
            self.gpu_core.ox_fuel.from_numpy(self.ox_fuel)

            self.gpu_core.mat_id.from_numpy(self.mat_id)
            self.gpu_core.is_fixed.from_numpy(self.is_fixed)
            self.gpu_core.is_proj.from_numpy(self.is_proj)
            self.gpu_core.fuze_mode.from_numpy(self.fuze_mode)
            self.gpu_core.fuze_delay.from_numpy(self.fuze_delay)
            self.gpu_core.is_triggered.from_numpy(self.is_triggered)
            self.gpu_core.detonation_timer.from_numpy(self.detonation_timer)
            self.gpu_core.is_detonated.from_numpy(self.is_detonated)
            self.gpu_core.he_yield.from_numpy(self.he_yield)

            self.gpu_core.mat_params.from_numpy(self.mat_params)
            self.gpu_core.mat_eos.from_numpy(self.mat_eos)
            self.gpu_core.mat_damage.from_numpy(self.mat_damage)
            self.gpu_core.spall.from_numpy(self.spall)
            self.gpu_core.rubble_friction.from_numpy(self.rubble_friction)
            self.gpu_core.mat_pyro.from_numpy(self.mat_pyro)
            self.gpu_core.jwl_params.from_numpy(self.jwl_params)
            self.gpu_core.proj_axes.from_numpy(self.proj_axes)
            self.gpu_core.proj_fuze_cfg.from_numpy(self.proj_fuze_cfg)
            print(f"[MPM 3D] Allocated GPU VRAM buffers for {self.num_particles:,} particles ({len(self.mat_params)} materials).")
        else:
            # Preallocate host background grid buffers for CPU path (3-Field Bardenhagen contact)
            self.grid_m = np.zeros((self.nx, self.ny, self.nz), dtype=np.float32)
            self.grid_v = np.zeros((self.nx, self.ny, self.nz, 3), dtype=np.float32)
            self.grid_m_t = np.zeros((self.nx, self.ny, self.nz), dtype=np.float32)
            self.grid_m_c = np.zeros((self.nx, self.ny, self.nz), dtype=np.float32)
            self.grid_m_s = np.zeros((self.nx, self.ny, self.nz), dtype=np.float32)
            self.grid_psi_t = np.zeros((self.nx, self.ny, self.nz), dtype=np.float32)
            self.grid_rho_c = np.zeros((self.nx, self.ny, self.nz), dtype=np.float32)
            self.grid_era_det = np.zeros((self.nx, self.ny, self.nz), dtype=np.int32)
            self.grid_v_t = np.zeros((self.nx, self.ny, self.nz, 3), dtype=np.float32)
            self.grid_v_c = np.zeros((self.nx, self.ny, self.nz, 3), dtype=np.float32)
            self.grid_v_s = np.zeros((self.nx, self.ny, self.nz, 3), dtype=np.float32)
            # Preallocated zero-alloc buffers for 2-pass Red-Black parallel P2G + active grid bbox
            self._p2g_n_slabs = max(1, (self.nx + 3) // 4)
            self._p2g_slab_ids = np.empty(self.num_particles, dtype=np.int32)
            self._p2g_order = np.empty(self.num_particles, dtype=np.int32)
            self._p2g_slab_counts = np.zeros(self._p2g_n_slabs, dtype=np.int32)
            self._p2g_slab_offsets = np.zeros(self._p2g_n_slabs + 1, dtype=np.int32)
            self._prev_bbox = (0, self.nx - 1, 0, self.ny - 1, 0, self.nz - 1)
            print(f"[MPM 3D] Compiled CPU physical buffers for {self.num_particles:,} particles ({len(self.mat_params)} materials).")

    def step(self, dt):
        """Advances physical simulation by dt using CUDA GPU VRAM kernels or CPU JIT."""
        if not self.is_compiled:
            self.compile()

        if self.num_particles == 0:
            return

        dt_f = float(dt)
        smoke_flag = 1 if getattr(self, "he_smoke_mode", False) else 0
        if self.gpu_core is not None:
            # Hardware-accelerated NVIDIA CUDA execution in GPU VRAM
            use_era = getattr(self, "has_era_field", 1)
            use_cap = getattr(self, "has_cap_field", 1)
            use_t2 = getattr(self, "has_t2_field", 0)
            self.gpu_core.reset_grid(use_era, use_cap, use_t2)
            self.gpu_core.p2g(dt_f)
            self.gpu_core.grid_op(use_era, use_cap, use_t2)
            if getattr(self, "has_explosives", True):
                self.gpu_core.handle_explosives(dt_f)
            self.gpu_core.g2p_and_constitutive(dt_f, smoke_flag)
            ti.sync()
        else:
            # Multi-Core CPU Numba JIT execution (Red-Black Parallel P2G + Active-BBox Grid Ops)
            pgx0, pgx1, pgy0, pgy1, pgz0, pgz1 = self._prev_bbox
            reset_grid_kernel_cpu(
                self.grid_m, self.grid_v,
                self.grid_m_t, self.grid_m_c, self.grid_m_s, self.grid_psi_t, self.grid_rho_c, self.grid_era_det,
                self.grid_v_t, self.grid_v_c, self.grid_v_s,
                pgx0, pgx1, pgy0, pgy1, pgz0, pgz1
            )
            gx0, gx1, gy0, gy1, gz0, gz1 = _p2g_build_slabs_and_bbox(
                self.pos, self.mass, self.inv_dx, self.nx, self.ny, self.nz,
                self._p2g_slab_ids, self._p2g_order, self._p2g_slab_counts, self._p2g_slab_offsets
            )
            self._prev_bbox = (gx0, gx1, gy0, gy1, gz0, gz1)
            p2g_kernel_cpu(
                self.pos, self.vel, self.C, self.mass, self.volume, self.pressure, self.stress,
                self.damage, self.ep_pl, self.mat_id, self.is_fixed, self.is_proj, self.fuze_mode, self.is_detonated,
                self.nx, self.ny, self.nz, self.dx, self.inv_dx, dt_f,
                self.grid_m, self.grid_v,
                self.grid_m_t, self.grid_m_c, self.grid_m_s, self.grid_psi_t, self.grid_rho_c, self.grid_era_det,
                self.grid_v_t, self.grid_v_c, self.grid_v_s,
                self._p2g_order, self._p2g_slab_offsets, self._p2g_n_slabs
            )
            grid_op_kernel_cpu(
                self.grid_m, self.grid_v,
                self.grid_m_t, self.grid_m_c, self.grid_m_s, self.grid_psi_t, self.grid_rho_c,
                self.grid_v_t, self.grid_v_c, self.grid_v_s,
                self.nx, self.ny, self.nz, gx0, gx1, gy0, gy1, gz0, gz1
            )
            handle_explosives_kernel_3d(
                self.pos, self.vel, self.mass, self.pressure, self.damage, self.temp, self.ep_pl,
                self.mat_id, self.is_proj, self.fuze_mode, self.fuze_delay,
                self.is_triggered, self.detonation_timer, self.is_detonated,
                dt_f, self.dx, self.jwl_params, self.proj_axes, self.proj_start, self.he_yield,
                self.proj_fuze_cfg
            )
            g2p_and_constitutive_kernel_cpu(
                self.pos, self.vel, self.C, self.stress, self.pressure, self.damage, self.temp,
                self.ep_pl, self.rho, self.stress_eff,
                self.J, self.volume, self.mass, self.flaw_factor, self.ox_fuel, self.he_yield,
                self.mat_id, self.is_fixed, self.is_proj,
                self.fuze_mode, self.is_triggered, self.detonation_timer, self.is_detonated,
                self.nx, self.ny, self.nz, self.lx, self.ly, self.lz, self.dx, self.inv_dx, dt_f,
                self.grid_v, self.grid_v_t, self.grid_v_c, self.grid_v_s, self.grid_m_c, self.grid_m_s, self.grid_era_det,
                self.mat_params, self.mat_eos, self.mat_damage, self.spall, self.jwl_params,
                self.rubble_friction, self.mat_pyro, smoke_flag
            )

        self.time += dt_f

    def step_n(self, dt, n_substeps: int):
        """
        V8.19 Batched Async GPU Stepping: queues all n_substeps asynchronously on CUDA
        and calls ti.sync() ONCE at the end of the frame (eliminates 65-130 PCIe sync stalls/frame!).
        """
        if not self.is_compiled:
            self.compile()
        if self.num_particles == 0 or n_substeps <= 0:
            return
        dt_f = float(dt)
        if self.gpu_core is not None:
            run_he = getattr(self, "has_explosives", True)
            use_era = getattr(self, "has_era_field", 1)
            use_cap = getattr(self, "has_cap_field", 1)
            use_t2 = getattr(self, "has_t2_field", 0)
            smoke_flag = 1 if getattr(self, "he_smoke_mode", False) else 0
            gc = self.gpu_core
            for _ in range(int(n_substeps)):
                gc.reset_grid(use_era, use_cap, use_t2)
                gc.p2g(dt_f)
                gc.grid_op(use_era, use_cap, use_t2)
                if run_he:
                    gc.handle_explosives(dt_f)
                gc.g2p_and_constitutive(dt_f, smoke_flag)
            ti.sync()
            self.time += dt_f * float(n_substeps)
        else:
            for _ in range(int(n_substeps)):
                self.step(dt_f)

    def get_telemetry_fast(self):
        """Returns (avg_pen_v, max_v, max_dmg, max_temp, max_p_gpa, ke_total_j, mom_x_ns) using on-GPU reduction when available."""
        if self.gpu_core is not None:
            self.gpu_core.compute_telemetry()
            s = self.gpu_core.tel_stats.to_numpy()
            self._last_energy_ledger = (float(s[8]), float(s[9]), float(s[10]))
            avg_pen = float(s[0] / s[1]) if s[1] > 0.5 else 0.0
            return avg_pen, float(s[2]), float(s[3]), max(298.0, float(s[4])), float(s[5]) / 1e9, float(s[6]), float(s[7])
        active = self.mass > 0.0
        if not np.any(active):
            return 0.0, 0.0, 0.0, 298.0, 0.0, 0.0, 0.0
        v2 = np.sum(self.vel[active] ** 2, axis=1)
        vmag = np.sqrt(v2)
        p_mask = self.is_proj[active] > 0
        avg_pen = float(np.mean(vmag[p_mask])) if np.any(p_mask) else 0.0
        ke_j = float(0.5 * np.sum(self.mass[active] * v2))
        mom_x = float(np.sum(self.mass[active] * self.vel[active, 0]))
        return (
            avg_pen, float(np.max(vmag)), float(np.max(self.damage[active])),
            max(298.0, float(np.max(self.temp[active]))), float(np.max(self.pressure[active])) / 1e9,
            ke_j, mom_x
        )

    def sort_particles_morton(self):
        """
        V8.19 Periodic 3D Morton Z-Order Spatial Sorting: reorders particles by 3D spatial locality
        to maximize RTX 4070 SUPER 48MB L2 cache hit rate during P2G/G2P on large (>150k) runs.
        """
        if self.num_particles < 150000:
            return
        if self.gpu_core is not None:
            self.sync_to_host(full_state=True)
        # Compute 10-bit quantized 3D Morton codes (separate target vs projectile so proj_start stays contiguous!)
        gx = np.clip((self.pos[:, 0] * self.inv_dx).astype(np.uint32), 0, 1023)
        gy = np.clip((self.pos[:, 1] * self.inv_dx).astype(np.uint32), 0, 1023)
        gz = np.clip((self.pos[:, 2] * self.inv_dx).astype(np.uint32), 0, 1023)

        def _part1by2(n):
            n = (n ^ (n << 16)) & 0x030000FF
            n = (n ^ (n << 8)) & 0x0300F00F
            n = (n ^ (n << 4)) & 0x030C30C3
            n = (n ^ (n << 2)) & 0x09249249
            return n

        morton = (_part1by2(gx) | (_part1by2(gy) << 1) | (_part1by2(gz) << 2)).astype(np.uint64)
        # Keep projectile particles (is_proj > 0) grouped after target particles so proj_start remains valid
        keys = (self.is_proj > 0).astype(np.uint64) * (np.uint64(1) << np.uint64(32)) + morton
        order = np.argsort(keys, kind="mergesort")

        for attr in (
            "pos", "vel", "C", "stress", "pressure", "damage", "temp", "ep_pl", "rho", "stress_eff",
            "J", "volume", "mass", "flaw_factor", "ox_fuel", "he_yield",
            "mat_id", "is_fixed", "is_proj", "fuze_mode", "fuze_delay",
            "is_triggered", "detonation_timer", "is_detonated"
        ):
            arr = getattr(self, attr, None)
            if arr is not None and len(arr) == self.num_particles:
                setattr(self, attr, np.ascontiguousarray(arr[order]))

        proj_indices = np.where(self.is_proj > 0)[0]
        self.proj_start = int(proj_indices[0]) if len(proj_indices) > 0 else self.num_particles
        if self.gpu_core is not None:
            self._upload_state_to_device()

    def sync_to_host(self, full_state=False):
        """Copies GPU VRAM particle arrays back to host NumPy arrays when needed for frame export or checkpointing."""
        if self.gpu_core is not None:
            ti.sync()
            self.pos = self.gpu_core.pos.to_numpy()
            self.vel = self.gpu_core.vel.to_numpy()
            self.mass = self.gpu_core.mass.to_numpy()
            self.damage = self.gpu_core.damage.to_numpy()
            self.pressure = self.gpu_core.pressure.to_numpy()
            self.stress_eff = self.gpu_core.stress_eff.to_numpy()
            self.temp = self.gpu_core.temp.to_numpy()
            self.rho = self.gpu_core.rho.to_numpy()
            self.ep_pl = self.gpu_core.ep_pl.to_numpy()
            self.is_fixed = self.gpu_core.is_fixed.to_numpy()
            self.is_detonated = self.gpu_core.is_detonated.to_numpy()
            if full_state:
                self.C = self.gpu_core.C.to_numpy()
                self.stress = self.gpu_core.stress.to_numpy()
                self.J = self.gpu_core.J_rel.to_numpy()
                self.volume = self.gpu_core.volume.to_numpy()
                self.is_triggered = self.gpu_core.is_triggered.to_numpy()
                self.detonation_timer = self.gpu_core.detonation_timer.to_numpy()
                self.proj_fuze_cfg = self.gpu_core.proj_fuze_cfg.to_numpy()

    def save_checkpoint(self, path, frame_idx=0, spacing=0.008):
        """Saves a complete solver checkpoint (.npz) so simulation can be resumed seamlessly."""
        self.sync_to_host(full_state=True)
        np.savez_compressed(
            path,
            pos=self.pos,
            vel=self.vel,
            C=self.C,
            stress=self.stress,
            pressure=self.pressure,
            damage=self.damage,
            temp=self.temp,
            ep_pl=self.ep_pl,
            rho=self.rho,
            stress_eff=self.stress_eff,
            J=self.J,
            volume=self.volume,
            mass=self.mass,
            mat_id=self.mat_id,
            is_fixed=self.is_fixed,
            is_proj=self.is_proj,
            fuze_mode=self.fuze_mode,
            fuze_delay=self.fuze_delay,
            is_triggered=self.is_triggered,
            detonation_timer=self.detonation_timer,
            is_detonated=self.is_detonated,
            proj_fuze_cfg=self.proj_fuze_cfg,
            meta=np.array([float(frame_idx), float(self.time), float(spacing), float(self.dx)], dtype=np.float64)
        )

    def try_load_checkpoint(self, ckpt_path, target_frame_idx):
        """Fast-path loader that restores full solver state directly from 'checkpoint_latest.npz' without re-spawning."""
        if not os.path.exists(ckpt_path):
            return False
        try:
            with np.load(ckpt_path) as ckpt:
                meta = ckpt["meta"]
                ckpt_frame = int(round(meta[0]))
                ckpt_dx = float(meta[3]) if len(meta) > 3 else self.dx
                if ckpt_frame != target_frame_idx or abs(ckpt_dx - self.dx) >= 1e-5:
                    return False

                self.pos = ckpt["pos"].astype(np.float32)
                self.vel = ckpt["vel"].astype(np.float32)
                self.C = ckpt["C"].astype(np.float32)
                self.stress = ckpt["stress"].astype(np.float32)
                self.pressure = ckpt["pressure"].astype(np.float32)
                self.damage = ckpt["damage"].astype(np.float32)
                self.temp = ckpt["temp"].astype(np.float32)
                self.ep_pl = ckpt["ep_pl"].astype(np.float32)
                self.rho = ckpt["rho"].astype(np.float32)
                self.stress_eff = ckpt["stress_eff"].astype(np.float32)
                self.J = ckpt["J"].astype(np.float32)
                self.volume = ckpt["volume"].astype(np.float32)
                self.mass = ckpt["mass"].astype(np.float32)
                self.mat_id = ckpt["mat_id"].astype(np.int32)
                self.is_fixed = ckpt["is_fixed"].astype(np.int32)
                self.is_proj = ckpt["is_proj"].astype(np.int32)
                self.fuze_mode = ckpt["fuze_mode"].astype(np.int32)
                self.fuze_delay = ckpt["fuze_delay"].astype(np.float32)
                self.is_triggered = ckpt["is_triggered"].astype(np.int32)
                self.detonation_timer = ckpt["detonation_timer"].astype(np.float32)
                self.is_detonated = ckpt["is_detonated"].astype(np.int32)
                if "proj_fuze_cfg" in ckpt:
                    self.proj_fuze_cfg = ckpt["proj_fuze_cfg"].astype(np.float32)
                self.num_particles = len(self.pos)
                self.he_yield = ckpt["he_yield"].astype(np.float32) if "he_yield" in ckpt else np.ones(self.num_particles, dtype=np.float32)
                self.time = float(meta[1])

                self.mat_params = MAT_PARAMS
                self.mat_eos = MAT_EOS_PARAMS
                self.mat_damage = MAT_DAMAGE_PARAMS
                self.spall = MAT_SPALL_STRENGTH
                self.jwl_params = JWL_PARAMS
                self.rubble_friction = MAT_RUBBLE_FRICTION

                self._upload_state_to_device()
                self.is_compiled = True
                print(f"[RESUME] Restored exact full hydrocode checkpoint at Frame {ckpt_frame:04d} (T = {self.time*1e6:.1f} µs, {int(np.sum(self.mass > 0)):,} active particles).")
                return True
        except Exception as e:
            print(f"[RESUME WARN] Checkpoint load fallback to frame data ({e})")
            return False

    def resume_from_log(self, log_dir, target_frame_idx, frame_path, spacing=0.008):
        """
        Restores solver state to continue simulating from the end of an existing log sequence.
        Uses exact full-state checkpoint ('checkpoint_latest.npz') if available and matching;
        otherwise reconstructs the physical solver state directly from the last logged frame file.
        """
        ckpt_path = os.path.join(log_dir, "checkpoint_latest.npz")
        if self.try_load_checkpoint(ckpt_path, target_frame_idx):
            return

        if not self.is_compiled:
            self.compile(upload_device=False)

        # Fallback: Reconstruct directly from the logged frame file (.npz / .vtk.gz / .vtk)
        from render_3d_batch import fast_parse_vtk_3d
        f_pos_raw, f_data = fast_parse_vtk_3d(frame_path)
        if f_pos_raw is None or len(f_pos_raw) == 0:
            raise RuntimeError(f"Could not parse frame file for resume: {frame_path}")

        f_pos = np.asarray(f_pos_raw, dtype=np.float32)
        n_f = len(f_pos)
        f_vel = np.asarray(f_data.get("velocity", np.zeros((n_f, 3))), dtype=np.float32)
        f_dmg = np.asarray(f_data.get("damage", np.zeros(n_f)), dtype=np.float32)
        f_mat = np.asarray(f_data.get("mat_id", np.zeros(n_f)), dtype=np.int32)
        f_pres = np.asarray(f_data.get("pressure", np.zeros(n_f)), dtype=np.float32)
        f_seff = np.asarray(f_data.get("stress_eff", np.zeros(n_f)), dtype=np.float32)
        f_temp = np.asarray(f_data.get("temperature", np.full(n_f, 298.0)), dtype=np.float32)

        if n_f == self.num_particles:
            # 1-to-1 particle correspondence with spawned setup
            self.pos = f_pos
            self.vel = f_vel
            self.damage = f_dmg
            self.mat_id = f_mat
            self.pressure = f_pres
            self.stress_eff = f_seff
            self.temp = f_temp
        else:
            # Particle count changed (e.g. out-of-bounds particles removed into open void)
            # Match stationary anchor boundary particles against initial fixed coordinates via fast 3D spatial hash
            fixed_mask_init = self.is_fixed > 0
            new_is_fixed = np.zeros(n_f, dtype=np.int32)
            if np.any(fixed_mask_init):
                inv_cell = 1.0 / max(1e-4, spacing * 0.25)
                init_fixed_pts = self.pos[fixed_mask_init]
                ijk_init = np.rint(init_fixed_pts * inv_cell).astype(np.int64)
                hash_init = ijk_init[:, 0] * 10000000000 + ijk_init[:, 1] * 100000 + ijk_init[:, 2]
                ijk_f = np.rint(f_pos * inv_cell).astype(np.int64)
                hash_f = ijk_f[:, 0] * 10000000000 + ijk_f[:, 1] * 100000 + ijk_f[:, 2]
                stationary = np.linalg.norm(f_vel, axis=1) < 1.0
                new_is_fixed[(np.isin(hash_f, hash_init)) & stationary] = 1

            # Vectorized determination of projectile particles vs plate particles
            plate_mats = list(np.unique(self.mat_id[self.is_proj == 0])) if np.any(self.is_proj == 0) else [0]
            proj_mask = (~np.isin(f_mat, plate_mats)) | np.isin(f_mat, [MAT_FUZE, MAT_EXPLOSIVE, MAT_PROJECTILE_STEEL])
            new_is_proj = proj_mask.astype(np.int32)

            # Sort so plate particles (is_proj == 0) come first and projectile particles (is_proj > 0) come at the end
            order = np.argsort(new_is_proj, kind="stable")
            self.pos = f_pos[order]
            self.vel = f_vel[order]
            self.damage = f_dmg[order]
            self.mat_id = f_mat[order]
            self.pressure = f_pres[order]
            self.stress_eff = f_seff[order]
            self.temp = f_temp[order]
            self.is_fixed = new_is_fixed[order]
            self.is_proj = new_is_proj[order]
            self.num_particles = n_f

            self.C = np.zeros((n_f, 3, 3), dtype=np.float32)
            self.stress = np.zeros((n_f, 3, 3), dtype=np.float32)
            self.ep_pl = np.clip(self.damage * 0.25, 0.0, 1.0).astype(np.float32)
            self.J = np.ones(n_f, dtype=np.float32)

            max_mid = max(int(np.max(self.mat_id)) if n_f > 0 else 0, 16) + 1
            density_lut = np.full(max_mid, 7850.0, dtype=np.float32)
            for k_mid, v_rho in DENSITY_MAP.items():
                if 0 <= int(k_mid) < max_mid:
                    density_lut[int(k_mid)] = float(v_rho)
            self.rho = density_lut[np.clip(self.mat_id, 0, max_mid - 1)]
            self.volume = np.full(n_f, spacing ** 3, dtype=np.float32)
            self.mass = (self.rho * (spacing ** 3)).astype(np.float32)

            self.fuze_mode = np.zeros(n_f, dtype=np.int32)
            self.fuze_delay = np.zeros(n_f, dtype=np.float32)
            self.is_triggered = np.zeros(n_f, dtype=np.int32)
            self.detonation_timer = np.zeros(n_f, dtype=np.float32)
            self.is_detonated = np.zeros(n_f, dtype=np.int32)

        # Reconstruct detonation state & approximate plastic strain from logged fields
        self.ep_pl = np.maximum(self.ep_pl, np.clip(self.damage * 0.20, 0.0, 1.5)).astype(np.float32)
        det_mask = (self.mat_id == MAT_EXPLOSIVE) & ((self.damage >= 0.95) | (self.temp >= 1200.0))
        self.is_detonated[det_mask] = 1
        self.is_triggered[det_mask] = 1
        self.detonation_timer[det_mask] = 0.0

        fuze_det_mask = (self.mat_id == MAT_FUZE) & ((self.damage >= 0.50) | np.any(det_mask))
        self.is_detonated[fuze_det_mask] = 1
        self.is_triggered[fuze_det_mask] = 1
        self.detonation_timer[fuze_det_mask] = 0.0

        self._upload_state_to_device()
        print(f"[RESUME] Reconstructed hydrocode state from '{os.path.basename(frame_path)}' (Frame {target_frame_idx:04d}, {self.num_particles:,} particles).")

    def get_particles(self):
        """Returns host copies of active (non-voided) particle coordinates and physical state arrays."""
        if self.gpu_core is not None:
            self.sync_to_host()
        active = self.mass > 0.0
        if np.all(active):
            return {
                "pos": self.pos,
                "vel": self.vel,
                "mat_id": self.mat_id,
                "damage": self.damage,
                "pressure": self.pressure,
                "stress_eff": self.stress_eff,
                "temperature": self.temp,
                "rho": self.rho,
                "ep_pl": self.ep_pl,
                "is_fixed": self.is_fixed,
                "is_proj": self.is_proj,
                "is_detonated": self.is_detonated
            }
        return {
            "pos": self.pos[active],
            "vel": self.vel[active],
            "mat_id": self.mat_id[active],
            "damage": self.damage[active],
            "pressure": self.pressure[active],
            "stress_eff": self.stress_eff[active],
            "temperature": self.temp[active],
            "rho": self.rho[active],
            "ep_pl": self.ep_pl[active],
            "is_fixed": self.is_fixed[active],
            "is_proj": self.is_proj[active],
            "is_detonated": self.is_detonated[active]
        }
