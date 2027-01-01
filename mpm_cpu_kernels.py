"""
APS Terminal Ballistics Lab — Numba JIT Multi-Core CPU 3D MLS-MPM Kernels
=========================================================================
Pure-Numba parallel CPU fallback kernels extracted verbatim from `mpm_solver_gpu.py`
for CPU-only systems (e.g., Surface Pro 5 without NVIDIA CUDA).
"""

import math
import numpy as np
import numba as nb

from material_models_3d import (
    MAT_PARAMS, MAT_EOS_PARAMS, JWL_PARAMS, MAT_DAMAGE_PARAMS, MAT_PYRO_PARAMS,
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
            hydro_bite = 0.0
            bite_lock = 0.0
            if rho_B > 12000.0:
                # Dense DU/WHA APFSDS: unchanged V8.17 hydrodynamic crater bite + high-obliquity rod gate
                h_lin = max(0.0, min(1.0, (p_dyn_n - 0.25e9) / 0.40e9))
                hydro_bite = h_lin * h_lin * (3.0 - 2.0 * h_lin)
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
            else:
                # V9.13 Steel / Conventional AP: true hydrodynamic stagnation starts at higher P_dyn,n (0.90..1.80 GPa)
                # and plastic crater-lip interlock stays partial (0.25) so 52-60 deg sloped plates don't weld v_tan = 0.
                h_lin = max(0.0, min(1.0, (p_dyn_n - 0.90e9) / 0.90e9))
                hydro_bite = h_lin * h_lin * (3.0 - 2.0 * h_lin)
                normal_gate = max(0.0, min(1.0, (-v_rel_n - 140.0) / 180.0))
                bite_lock = max(hydro_bite, 0.25 * psi_lock * normal_gate)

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
    dt, dx, jwl_params, proj_axes, proj_start, he_yield, proj_fuze_cfg, heat_v2=0, proj_det_flag=None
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
    if proj_det_flag is not None:
        for k in range(32):
            proj_det_flag[k] = 0
    for i in range(proj_start, n_particles):
        if proj_det_flag is not None and mass[i] > 0.0 and mat_id[i] == MAT_EXPLOSIVE and is_detonated[i] == 1 and fuze_mode[i] != HESH_PLASTIC_HE:
            pid_e = is_proj[i]
            if 0 < pid_e < 32:
                proj_det_flag[pid_e] = 1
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
                if proj_det_flag is not None and 0 < pid_i < 32 and fuze_mode[i] != HESH_PLASTIC_HE:
                    proj_det_flag[pid_i] = 1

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

                                if heat_v2 == 0:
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

    # 3. Birkhoff-MacDougall-Pugh-Taylor (BMPT) 3D Axisymmetric Stagnation & Jet Formation (v1 only; v2 is pure JWL-driven)
    r_stag = 2.20 * dx
    if heat_v2 == 0:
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
    rubble_friction, mat_pyro_params, smoke_mode=0, heat_v2=0, proj_det_flag=None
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
            if (p_val > 1.8e9 or (p_val > 0.0 and ep_pl[p] > 0.04)) and eps_dot_eff > 400.0:
                p_gate = max(0.0, min(1.0, (p_val - 1.5e9) / 3.0e9))
                s_gate = max(0.0, min(1.0, (ep_pl[p] - 0.03) / 0.18)) if p_val > 0.0 else 0.0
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
        is_det_shell = (proj_det_flag is not None and is_p > 0 and is_p < 32 and proj_det_flag[is_p] != 0)
        ff_p = flaw_factor[p]
        if mid == MAT_CERAMIC:
            eps_f_max = 0.12   # Brittle ceramic fractures at low plastic strain
        elif mid == MAT_COPPER:
            eps_f_max = 2.00   # V9.14 Ductile OFHC copper driving band stretching ring
        elif mid == MAT_EXPLOSIVE or mid == MAT_FUZE:
            eps_f_max = 0.05
        elif mid == MAT_RUBBER:
            eps_f_max = 2.50   # High elongation elastomer
        elif mid == MAT_TUNGSTEN:
            eps_f_max = 2.00   # High compressive ductility for ductile WHA long-rod penetrators
        elif mid == MAT_WC:
            eps_f_max = 0.35   # Sintered WC-Co cermet: near-zero ductility, brittle under bending
        elif mid == MAT_PROJECTILE_STEEL:
            if is_det_shell and ff_p < 0.65 and p_val < 0.5 * yield_stress:
                eps_f_max = max(0.05, 0.22 * math.exp(-1.8 * sigma_star))
            else:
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
        if mid == MAT_COPPER and is_p > 0:
            eps_f = max(eps_f, 1.40)
        if fuze_mode[p] == 8:
            eps_f = min(eps_f, 0.04)  # Thin windscreen tears/shatters almost immediately

        # Depleted Uranium (DU) adiabatic shear localization (clean peripheral lip shedding)
        if mid == MAT_DU and T_star > 0.35:
            eps_f = max(0.05, eps_f * 0.25)

        # V9.14 Multi-mode crack-band localization: intact staves/Cu calm, weak-seam localization on armor petals/chunks
        is_intact_stave = (is_det_shell and mid == MAT_PROJECTILE_STEEL and ff_p >= 0.65)
        is_proj_cu = (is_proj[p] > 0 and mid == MAT_COPPER)
        is_ductile_armor = (is_p == 0 and (mid == MAT_RHA or mid == MAT_SOFT_STEEL))
        is_brittle_armor = (is_p == 0 and (mid == MAT_CHA or mid == MAT_HHS or mid == MAT_FHA))
        is_armor_steel = (is_ductile_armor or is_brittle_armor)
        if is_armor_steel and p_val < 0.0 and ff_p >= 0.90:
            eps_f = min(0.65, eps_f * 1.35)
        eps_f = max(0.005, eps_f * ff_p)
        crack_loc = 1.0
        dmg_cur = damage[p]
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
            if is_det_shell and mid == MAT_PROJECTILE_STEEL:
                spall_rate *= 0.75 if ff_p < 0.70 else 0.05
            elif is_proj[p] > 0 and mid == MAT_COPPER:
                spall_rate *= 0.05
            elif is_proj[p] > 0 and (mid == MAT_TUNGSTEN or mid == MAT_DU or mid == MAT_PROJECTILE_STEEL):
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
        if heat_v2 == 0 and fuze_mode[p] == 4:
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

