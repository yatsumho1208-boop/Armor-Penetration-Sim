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
__module_version__ = "9.14.0"

# Extracted CPU (Numba) and GPU (Taichi CUDA) engines — re-exported for full compatibility
from mpm_cpu_kernels import (
    _p2g_build_slabs_and_bbox,
    p2g_kernel_cpu,
    reset_grid_kernel_cpu,
    _resolve_pair_contact_cpu,
    grid_op_kernel_cpu,
    handle_explosives_kernel_3d,
    g2p_and_constitutive_kernel_cpu,
)
from mpm_gpu_core import (
    GPU_DEVICE_NAME,
    TAICHI_CUDA_AVAILABLE,
    _TAICHI_CACHE_DIR,
    NUMBA_CUDA_AVAILABLE,
    TORCH_CUDA_AVAILABLE,
    is_gpu_available,
    get_gpu_device_name,
    TaichiMPMCore,
)
if TAICHI_CUDA_AVAILABLE:
    import taichi as ti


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
        self.heat_model = "v1"
        self.proj_det_flag = np.zeros(32, dtype=np.int32)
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

        # V9.14 Armor Steel Coherent Petal/Scab/Chunk Contrast:
        # Ductile armor (RHA/Soft Steel) gets moderate contrast for clean petals;
        # Brittle/hard armor (CHA/HHS/FHA) gets stronger contrast so cracks split into discrete angular chunks.
        ductile_armor_mask = (self.is_proj == 0) & np.isin(self.mat_id, [MAT_RHA, MAT_SOFT_STEEL])
        if np.any(ductile_armor_mask):
            self.flaw_factor[ductile_armor_mask] = np.clip(
                1.0 + (spread[ductile_armor_mask] * 1.25) * u[ductile_armor_mask], 0.48, 1.72
            ).astype(np.float32)
        brittle_armor_mask = (self.is_proj == 0) & np.isin(self.mat_id, [MAT_CHA, MAT_HHS, MAT_FHA])
        if np.any(brittle_armor_mask):
            self.flaw_factor[brittle_armor_mask] = np.clip(
                1.0 + (spread[brittle_armor_mask] * 1.55) * u[brittle_armor_mask], 0.38, 1.85
            ).astype(np.float32)

        # V9.14 Cylindrical Mott Stave Flaw Field for Explosive Shells (APHE / APHECBC / SAPHECBC / HE):
        # Anisotropic toughness correlation stretched axially with deterministic longitudinal crack seams +
        # staggered transverse rings. Zero pre-cut geometry at t=0, preserves full compressive AP strength,
        # and lets expanding shells split into coherent curved steel staves with an intact nose ogive.
        if not hasattr(self, "proj_axes") or self.proj_axes is None:
            self._compute_proj_axes()
        for pid_int in range(1, 32):
            pm = (self.is_proj == pid_int) & (self.mass > 0.0)
            if not np.any(pm):
                continue
            he_m = pm & (self.mat_id == MAT_EXPLOSIVE)
            if not np.any(he_m):
                continue
            # Strictly isolate HESH and HEAT shaped charges
            if np.any(pm & ((self.fuze_mode == HESH_PLASTIC_HE) | (self.fuze_mode == LINER_CONE))):
                continue
            bm = pm & (self.mat_id == MAT_PROJECTILE_STEEL) & (self.fuze_mode != SACRIFICIAL_JACKET) & (self.fuze_mode != THIN_WINDSCREEN)
            n_bm = int(np.sum(bm))
            if n_bm < 60:
                continue

            ax = self.proj_axes[pid_int, 0:3].astype(np.float64)
            ax_n = float(np.linalg.norm(ax))
            if ax_n < 1e-6:
                continue
            ax = ax / ax_n
            c_pt = self.proj_axes[pid_int, 3:6].astype(np.float64)
            ref = np.array([0.0, 1.0, 0.0]) if abs(ax[1]) < 0.8 else np.array([0.0, 0.0, 1.0])
            e1 = np.cross(ax, ref)
            e1 /= max(1e-9, float(np.linalg.norm(e1)))
            e2 = np.cross(ax, e1)

            he_rel = self.pos[he_m].astype(np.float64) - c_pt[None, :]
            he_x = he_rel @ ax
            he_x_max = float(np.max(he_x))

            b_idx = np.where(bm)[0]
            rel = self.pos[b_idx].astype(np.float64) - c_pt[None, :]
            x_ax = rel @ ax
            p1 = rel @ e1
            p2 = rel @ e2
            r_perp = np.sqrt(p1 * p1 + p2 * p2)
            theta = np.arctan2(p2, p1)
            r_max = max(0.015, float(np.percentile(r_perp, 98)))

            # Solid nose ogive stays high-toughness coherent chunk
            nose_m = x_ax > (he_x_max + 0.012)
            if np.any(nose_m):
                ni = b_idx[nose_m]
                self.flaw_factor[ni] = np.clip(1.65 + 0.25 * u[ni], 1.45, 1.95).astype(np.float32)

            # Cylindrical casing wall: longitudinal Mott seams + staggered transverse rings
            wall_m = ~nose_m
            if np.any(wall_m):
                wi = b_idx[wall_m]
                xw = x_ax[wall_m]
                rw = np.maximum(r_perp[wall_m], 0.35 * r_max)
                th = theta[wall_m]

                # Filler-mass-ratio scaling: high-filler SAPHE-CBC/HE (f_he >= 0.055) stay 100% unchanged;
                # thick-walled low-filler APHE (f_he < 0.055, e.g. 88 mm PzGr 39) uses 6 slightly wider/weaker seams
                # and moderate stave interior toughness so small charges burst into coherent curved fragments.
                m_he = float(np.sum(self.mass[he_m]))
                m_body = float(np.sum(self.mass[bm]))
                f_he = m_he / max(1e-6, m_he + m_body)
                low_filler = float(np.clip((0.055 - f_he) / 0.040, 0.0, 1.0))

                n_mott = 6 if low_filler > 0.45 else 8
                rng = np.random.default_rng(1337 + pid_int * 97)
                base_ang = np.linspace(-np.pi, np.pi, n_mott, endpoint=False)
                jitter = rng.uniform(-0.16, 0.16, size=n_mott) * (2.0 * np.pi / n_mott)
                theta_k = base_ang + jitter
                phase_k = rng.uniform(0.0, 2.0 * np.pi, size=n_mott)
                L_ring = max(0.045, (2.3 - 0.55 * low_filler) * r_max)
                phi_ring = rng.uniform(0.0, L_ring, size=n_mott)
                L_wander = max(0.05, 3.0 * r_max)

                # Vectorized angular distance to nearest wandering longitudinal crack seam
                ang_diff = np.empty((len(wi), n_mott), dtype=np.float64)
                for kk in range(n_mott):
                    wander = 0.11 * np.sin((2.0 * np.pi * xw / L_wander) + phase_k[kk])
                    dth = th - (theta_k[kk] + wander)
                    dth = (dth + np.pi) % (2.0 * np.pi) - np.pi
                    ang_diff[:, kk] = np.abs(dth)

                k_near = np.argmin(ang_diff, axis=1)
                d_arc = ang_diff[np.arange(len(wi)), k_near] * rw
                # Staggered transverse break rings per stave
                d_ring_raw = (xw - phi_ring[k_near] + 0.5 * L_ring) % L_ring - 0.5 * L_ring
                d_ring = np.abs(d_ring_raw)

                w_seam = max((0.80 + 0.35 * low_filler) * float(self.dx), (0.075 + 0.045 * low_filler) * r_max)
                s_long = np.clip(1.0 - d_arc / w_seam, 0.0, 1.0)
                s_ring = np.clip(1.0 - d_ring / (0.85 * w_seam), 0.0, 1.0) * 0.85
                s_seam = np.maximum(s_long, s_ring)

                # Stave interior (s=0) -> 2.00..2.35 for high-filler (1.40..1.72 for low-filler APHE)
                # Seam line (s=1)      -> 0.20..0.32 for high-filler (0.11..0.20 for low-filler APHE)
                if low_filler > 0.0:
                    ff_int = np.clip((2.15 - 0.60 * low_filler) + 0.16 * u[wi], 1.40, 2.35)
                    ff_seam = np.clip((0.25 - 0.12 * low_filler) + 0.04 * u[wi], 0.11, 0.32)
                else:
                    ff_int = np.clip(2.15 + 0.18 * u[wi], 2.00, 2.35)
                    ff_seam = np.clip(0.25 + 0.05 * u[wi], 0.20, 0.32)
                self.flaw_factor[wi] = (ff_int * (1.0 - s_seam) + ff_seam * s_seam).astype(np.float32)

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
        heat_v2_flag = 1 if str(getattr(self, "heat_model", "v1")).lower() == "v2" else 0
        if self.gpu_core is not None:
            # Hardware-accelerated NVIDIA CUDA execution in GPU VRAM
            use_era = getattr(self, "has_era_field", 1)
            use_cap = getattr(self, "has_cap_field", 1)
            use_t2 = getattr(self, "has_t2_field", 0)
            self.gpu_core.reset_grid(use_era, use_cap, use_t2)
            self.gpu_core.p2g(dt_f, heat_v2_flag)
            self.gpu_core.grid_op(use_era, use_cap, use_t2)
            if getattr(self, "has_explosives", True):
                self.gpu_core.handle_explosives(dt_f, heat_v2_flag)
            self.gpu_core.g2p_and_constitutive(dt_f, smoke_flag, heat_v2_flag)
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
                self.proj_fuze_cfg, heat_v2_flag, self.proj_det_flag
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
                self.rubble_friction, self.mat_pyro, smoke_flag, heat_v2_flag, self.proj_det_flag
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
            heat_v2_flag = 1 if str(getattr(self, "heat_model", "v1")).lower() == "v2" else 0
            gc = self.gpu_core
            for _ in range(int(n_substeps)):
                gc.reset_grid(use_era, use_cap, use_t2)
                gc.p2g(dt_f, heat_v2_flag)
                gc.grid_op(use_era, use_cap, use_t2)
                if run_he:
                    gc.handle_explosives(dt_f, heat_v2_flag)
                gc.g2p_and_constitutive(dt_f, smoke_flag, heat_v2_flag)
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
