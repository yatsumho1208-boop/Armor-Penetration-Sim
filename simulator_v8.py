"""
APS Terminal Ballistics Lab V8.0 - 3D Multi-Layer GPU Hydrocode Simulator
=============================================================================
Primary 3D terminal ballistics simulation executable. Simulates hypervelocity
kinetic penetrators, shaped charges, explosive blast dynamics, and multi-layer
armor interactions in full 3D space using GPU-accelerated MLS-MPM.
"""

import argparse
import os
import sys
import subprocess
import glob
import math
import json
import time
import shutil
import numpy as np

from mpm_solver_gpu import MPMSolver3D, is_gpu_available
from material_models_3d import (
    MAT_PARAMS, MAT_EOS_PARAMS,
    MAT_RHA, MAT_TUNGSTEN, MAT_AL, MAT_EXPLOSIVE, MAT_SOFT_STEEL, MAT_COPPER,
    MAT_FUZE, MAT_DU, MAT_CERAMIC, MAT_PROJECTILE_STEEL, MAT_RUBBER, MAT_TITANIUM,
    MAT_FHA, MAT_WC, MAT_KEVLAR, MAT_AL_FOAM, MAT_TEXTOLITE, MAT_CHA, MAT_HHS,
    MAT_CONCRETE, MAT_GOLD, MAT_SAND, MAT_WATER, MAT_FABRIC, MAT_JELLY,
    MAT_GLASS, MAT_LEAD, MAT_BONE, MAT_WOOD, MAT_ICE, MAT_COMPOSITE, DENSITY_MAP,
    SHELL_AP, SHELL_HE, SHELL_APHE, SHELL_APC, SHELL_APCBC, SHELL_APCR,
    SHELL_APFSDS, SHELL_HEAT, SHELL_HESH, SHELL_CUSTOM, SHELL_APCR_HOLLOW,
    SHELL_APHECBC, SHELL_HVAP, SHELL_FMJ, SHELL_JHP, SHELL_SAPHECBC, SHELL_NAME_MAP, get_default_fuze_delay, compute_apfsds_geometry,
    EXPLOSIVE_TYPES, DEFAULT_EXPLOSIVE_BY_SHELL, compute_aphe_cavity_geometry,
    eval_curved_plate_surface,
    FUZE_CONTACT, FUZE_INERTIAL_DECEL, FUZE_CRUSH, FUZE_TIME_DELAY,
    LINER_CONE, HESH_PLASTIC_HE, SUBCALIBRE_CORE, SACRIFICIAL_JACKET, THIN_WINDSCREEN
)
from data_logger_3d import DataLogger3D

from version import APP_VERSION

__version__ = APP_VERSION
__module_version__ = "9.14.2"


# ---------------------------------------------------------------------------
# Fast Pure-NumPy 3D Mesh Voxelizers (Solid Scanline Fill + Inward Shell)
# Zero Numba/SciPy DLL imports -> 100% immune to Taichi CUDA / OpenBLAS loader deadlocks!
# ---------------------------------------------------------------------------
def _voxelize_mesh_solid_numpy(wv0, wv1, wv2, x0, y0, z0, nx, ny, nz, spacing):
    """
    Pure vectorized NumPy 3D scanline ray-cast solid voxelizer.
    Fills the exact interior of any watertight closed mesh in ~0.04-0.15s with zero JIT overhead.
    """
    n_tris = len(wv0)
    if n_tris == 0 or nx <= 0 or ny <= 0 or nz <= 0:
        return np.zeros((0, 3), dtype=np.float32)

    ry_all = y0 + (np.arange(ny, dtype=np.float32) + 0.000317) * spacing
    rz_all = z0 + (np.arange(nz, dtype=np.float32) + 0.000173) * spacing
    ry_grid_all = y0 + np.arange(ny, dtype=np.float32) * spacing
    rz_grid_all = z0 + np.arange(nz, dtype=np.float32) * spacing

    ty_min = np.minimum(np.minimum(wv0[:, 1], wv1[:, 1]), wv2[:, 1])
    ty_max = np.maximum(np.maximum(wv0[:, 1], wv1[:, 1]), wv2[:, 1])
    tz_min = np.minimum(np.minimum(wv0[:, 2], wv1[:, 2]), wv2[:, 2])
    tz_max = np.maximum(np.maximum(wv0[:, 2], wv1[:, 2]), wv2[:, 2])

    inv_sp = 1.0 / float(spacing)
    hit_rays = []
    hit_xs = []

    for t in range(n_tris):
        iy0 = max(0, int(math.floor((float(ty_min[t]) - y0) * inv_sp)))
        iy1 = min(ny - 1, int(math.ceil((float(ty_max[t]) - y0) * inv_sp)))
        if iy1 < iy0:
            continue
        iz0 = max(0, int(math.floor((float(tz_min[t]) - z0) * inv_sp)))
        iz1 = min(nz - 1, int(math.ceil((float(tz_max[t]) - z0) * inv_sp)))
        if iz1 < iz0:
            continue

        v0x, v0y, v0z = float(wv0[t, 0]), float(wv0[t, 1]), float(wv0[t, 2])
        e1x, e1y, e1z = float(wv1[t, 0]) - v0x, float(wv1[t, 1]) - v0y, float(wv1[t, 2]) - v0z
        e2x, e2y, e2z = float(wv2[t, 0]) - v0x, float(wv2[t, 1]) - v0y, float(wv2[t, 2]) - v0z
        det = e1y * e2z - e1z * e2y
        if abs(det) < 1e-12:
            continue
        inv_det = 1.0 / det

        dy = ry_all[iy0:iy1 + 1, None] - v0y
        dz = rz_all[None, iz0:iz1 + 1] - v0z
        u = (dy * e2z - dz * e2y) * inv_det
        v = (e1y * dz - e1z * dy) * inv_det
        mask = (u >= 0.0) & (v >= 0.0) & ((u + v) <= 1.0)
        if not np.any(mask):
            continue
        ly_i, lz_i = np.nonzero(mask)
        u_hit = u[ly_i, lz_i]
        v_hit = v[ly_i, lz_i]
        xh = (v0x + u_hit * e1x + v_hit * e2x).astype(np.float32)
        ray_id = ((ly_i + iy0).astype(np.int64) * nz + (lz_i + iz0).astype(np.int64))
        hit_rays.append(ray_id)
        hit_xs.append(xh)

    if not hit_rays:
        return np.zeros((0, 3), dtype=np.float32)

    all_rays = np.concatenate(hit_rays)
    all_xs = np.concatenate(hit_xs)
    order = np.lexsort((all_xs, all_rays))
    all_rays = all_rays[order]
    all_xs = all_xs[order]

    # Group sorted hits by ray_id and keep complete (enter, exit) pairs
    uniq_rays, start_idx, counts = np.unique(all_rays, return_index=True, return_counts=True)
    # Build enter/exit pair indices vectorized
    n_pairs_per_ray = counts // 2
    valid_r = n_pairs_per_ray > 0
    if not np.any(valid_r):
        return np.zeros((0, 3), dtype=np.float32)
    uniq_rays = uniq_rays[valid_r]
    start_idx = start_idx[valid_r]
    n_pairs_per_ray = n_pairs_per_ray[valid_r]

    total_pairs = int(np.sum(n_pairs_per_ray))
    pair_ray = np.repeat(uniq_rays, n_pairs_per_ray)
    # Local pair index 0, 1, ... within each ray
    pair_group_starts = np.repeat(np.cumsum(n_pairs_per_ray) - n_pairs_per_ray, n_pairs_per_ray)
    local_k = np.arange(total_pairs, dtype=np.int64) - pair_group_starts
    enter_idx = np.repeat(start_idx, n_pairs_per_ray) + 2 * local_k
    exit_idx = enter_idx + 1

    ix0_arr = np.maximum(0, np.ceil((all_xs[enter_idx] - x0) * inv_sp).astype(np.int64))
    ix1_arr = np.minimum(nx - 1, np.floor((all_xs[exit_idx] - x0) * inv_sp).astype(np.int64))
    span_len = ix1_arr - ix0_arr + 1
    valid_p = span_len > 0
    if not np.any(valid_p):
        return np.zeros((0, 3), dtype=np.float32)

    pair_ray = pair_ray[valid_p]
    ix0_arr = ix0_arr[valid_p]
    span_len = span_len[valid_p]

    total_vox = int(np.sum(span_len))
    if total_vox <= 0:
        return np.zeros((0, 3), dtype=np.float32)

    # Expand intervals into flat (N, 3) float32 voxel coordinates
    vox_ray = np.repeat(pair_ray, span_len)
    vox_grp_start = np.repeat(np.cumsum(span_len) - span_len, span_len)
    vox_ix = np.repeat(ix0_arr, span_len) + (np.arange(total_vox, dtype=np.int64) - vox_grp_start)
    vox_iy = vox_ray // nz
    vox_iz = vox_ray - vox_iy * nz

    out_pos = np.empty((total_vox, 3), dtype=np.float32)
    out_pos[:, 0] = x0 + vox_ix.astype(np.float32) * float(spacing)
    out_pos[:, 1] = ry_grid_all[vox_iy]
    out_pos[:, 2] = rz_grid_all[vox_iz]
    return out_pos


def _voxelize_mesh_shell_numpy(v0, e1, e2, n_out, thk_arr, mat_arr, active_indices,
                               rot_f32, base_pt, spacing, has_bounds, margin, lx, ly, lz,
                               is_sandbag, mat_sand, mat_fabric):
    """
    Pure vectorized NumPy inward-extrusion shell voxelizer for hollow hulls, sandbags, and thin shells.
    """
    pos_chunks = []
    mat_chunks = []
    inv_step = 1.0 / (float(spacing) * 0.75)

    for idx in active_indices:
        tri_v0 = v0[idx]
        tri_e1 = e1[idx]
        tri_e2 = e2[idx]
        norm = n_out[idx]
        t = float(thk_arr[idx])
        m_id = int(mat_arr[idx])

        l1 = float(np.linalg.norm(tri_e1))
        l2 = float(np.linalg.norm(tri_e2))
        nu = max(1, int(math.ceil(l1 * inv_step)))
        nv = max(1, int(math.ceil(l2 * inv_step)))
        nd = max(1, int(round(t / float(spacing))))

        u_vals = np.linspace(0.0, 1.0, nu + 1, dtype=np.float32)
        v_vals = np.linspace(0.0, 1.0, nv + 1, dtype=np.float32)
        uu, vv = np.meshgrid(u_vals, v_vals, indexing="ij")
        m_tri = (uu + vv) <= 1.001
        u_f = uu[m_tri]
        v_f = vv[m_tri]
        if len(u_f) == 0:
            continue

        surf = tri_v0[None, :] + u_f[:, None] * tri_e1[None, :] + v_f[:, None] * tri_e2[None, :]
        depths = (np.arange(nd, dtype=np.float32) + 0.5) * (t / float(nd))
        # Broadcast (N_surf, nd, 3)
        local_pts = surf[:, None, :] - depths[None, :, None] * norm[None, None, :]
        world_pts = (local_pts.reshape(-1, 3) @ rot_f32.T) + base_pt[None, :]

        if is_sandbag and m_id == mat_sand:
            m_row = np.full(nd, m_id, dtype=np.int32)
            m_row[0] = mat_fabric
            mats = np.tile(m_row, len(u_f))
        else:
            mats = np.full(len(world_pts), m_id, dtype=np.int32)

        if has_bounds:
            in_b = (
                (world_pts[:, 0] >= margin) & (world_pts[:, 0] <= lx - margin) &
                (world_pts[:, 1] >= margin) & (world_pts[:, 1] <= ly - margin) &
                (world_pts[:, 2] >= margin) & (world_pts[:, 2] <= lz - margin)
            )
            if not np.any(in_b):
                continue
            world_pts = world_pts[in_b]
            mats = mats[in_b]

        pos_chunks.append(world_pts)
        mat_chunks.append(mats)

    if not pos_chunks:
        return np.zeros((0, 3), dtype=np.float32), np.zeros(0, dtype=np.int32)

    raw_pos = np.concatenate(pos_chunks, axis=0)
    raw_mat = np.concatenate(mat_chunks, axis=0)
    vox_ijk = np.rint(raw_pos / float(spacing)).astype(np.int64)
    vox_keys = (vox_ijk[:, 0] + 100000) * 10000000000 + (vox_ijk[:, 1] + 100000) * 100000 + (vox_ijk[:, 2] + 100000)
    _, uniq_idx = np.unique(vox_keys, return_index=True)
    return raw_pos[uniq_idx], raw_mat[uniq_idx]


# ---------------------------------------------------------------------------
# 3D Euler Coordinate Rotation Math
# ---------------------------------------------------------------------------
def rotation_matrix_3d(pitch_deg, yaw_deg, roll_deg=0.0):
    """
    Constructs a 3x3 orthonormal rotation matrix from Euler angles (in degrees).
    Pitch: rotation around Z axis (elevation/obliquity)
    Yaw: rotation around Y axis (azimuth/compound angle)
    Roll: rotation around X axis (axial rotation)
    """
    p = math.radians(pitch_deg)
    y = math.radians(yaw_deg)
    r = math.radians(roll_deg)

    # Rotation around Z (pitch)
    Rz = np.array([
        [math.cos(p), -math.sin(p), 0.0],
        [math.sin(p),  math.cos(p), 0.0],
        [0.0,          0.0,         1.0]
    ], dtype=np.float32)

    # Rotation around Y (yaw)
    Ry = np.array([
        [ math.cos(y), 0.0, math.sin(y)],
        [ 0.0,         1.0, 0.0],
        [-math.sin(y), 0.0, math.cos(y)]
    ], dtype=np.float32)

    # Rotation around X (roll)
    Rx = np.array([
        [1.0, 0.0,          0.0],
        [0.0, math.cos(r), -math.sin(r)],
        [0.0, math.sin(r),  math.cos(r)]
    ], dtype=np.float32)

    return Ry @ Rz @ Rx


def _compute_hull_rim_flags(local_y, local_z, half_h: float, half_w: float, mat_arr, rim_frac: float = 0.12):
    """
    Computes a smooth 0..100 quadratic hull-impedance rim mask on the outer perimeter (Y/Z edges)
    of an armor plate, leaving the center impact zone and free rear face at 0 (100% real steel).
    Excludes explosive layers (MAT_EXPLOSIVE) so ERA / energetic fillers remain completely free.
    """
    hh = max(1e-4, float(half_h))
    hw = max(1e-4, float(half_w))
    inner = 1.0 - rim_frac
    ey = np.clip((np.abs(local_y) / hh - inner) / max(1e-4, rim_frac), 0.0, 1.0)
    ez = np.clip((np.abs(local_z) / hw - inner) / max(1e-4, rim_frac), 0.0, 1.0)
    w = np.maximum(ey, ez)
    flags = np.rint(w * 100.0).astype(np.int32)
    if mat_arr is not None:
        flags[(mat_arr == MAT_EXPLOSIVE) | (mat_arr == MAT_WATER) | (mat_arr == MAT_SAND) | (mat_arr == MAT_FABRIC) | (mat_arr == MAT_JELLY)] = 0
    return flags


def _carve_priority_voxels(world_pts, spacing, occupied_vox_state, plate_name="", ref_pts=None):
    """
    V9.3.0 Armor Priority Boolean Voxel Carving:
    Higher-priority plates (earlier in config['plates']) claim their 3D voxels first.
    Lower-priority plates drop any particles overlapping an already-claimed voxel,
    preventing 2x-density Frame-1 pressure explosions on embedded or touching armor pieces!
    """
    pts_for_vox = ref_pts if ref_pts is not None else world_pts
    n_in = len(pts_for_vox)
    if n_in == 0 or occupied_vox_state is None:
        return np.ones(n_in, dtype=bool), 0
    vox_ijk = np.rint(np.asarray(pts_for_vox, dtype=np.float32) / max(1e-5, float(spacing))).astype(np.int64)
    keys = (vox_ijk[:, 0] + 100000) * 10000000000 + (vox_ijk[:, 1] + 100000) * 100000 + (vox_ijk[:, 2] + 100000)
    occ = occupied_vox_state[0]
    if len(occ) > 0:
        idx = np.searchsorted(occ, keys)
        in_occ = (idx < len(occ)) & (occ[np.minimum(idx, len(occ) - 1)] == keys)
        keep = ~in_occ
        carved = int(n_in - int(np.sum(keep)))
    else:
        keep = np.ones(n_in, dtype=bool)
        carved = 0
    if np.any(keep):
        occupied_vox_state[0] = np.union1d(occ, keys[keep])
    if carved > 0:
        print(f"        [ARMOR PRIORITY] Carved {carved:,} overlapping particles from '{plate_name}' (higher-priority piece owns overlap).")
    return keep, carved


# ---------------------------------------------------------------------------
# 3D Plate Generator
# ---------------------------------------------------------------------------
def create_3d_armor_plate(solver, plate_dict, spacing, target_pos=(0.9, 0.5, 0.4), plate_id=1, hull_mounted=False, microstructure=False, occupied_vox_state=None):
    """Spawns a 3D multi-layer angled armor plate into the MPM simulation."""
    base_x = target_pos[0] + plate_dict.get("x", 0.0) / 1000.0
    base_y = target_pos[1] + plate_dict.get("y", 0.0) / 1000.0
    base_z = target_pos[2] + plate_dict.get("z", 0.0) / 1000.0

    pitch = plate_dict.get("pitch", plate_dict.get("angle", 0.0))
    yaw = plate_dict.get("yaw", 0.0)
    roll = plate_dict.get("roll", 0.0)
    rot_mat = rotation_matrix_3d(pitch, yaw, roll)

    layers = plate_dict.get("layers", [{"material": "MAT_RHA", "thickness": 100.0}])
    height = plate_dict.get("height", 600.0) / 1000.0
    width = plate_dict.get("width", 500.0) / 1000.0

    total_thickness = sum(l.get("thickness", 0.0) for l in layers) / 1000.0

    nx = max(1, int(round(total_thickness / spacing)))
    ny = max(1, int(round(height / spacing)))
    nz = max(1, int(round(width / spacing)))

    def get_layer_material(x_depth_m):
        depth_mm = x_depth_m * 1000.0
        curr = 0.0
        for lyr in layers:
            thk = lyr.get("thickness", 0.0)
            prev = curr
            curr += thk
            if depth_mm <= curr + 0.01:
                mat_name = lyr.get("material", "MAT_RHA")
                if isinstance(mat_name, str):
                    mat_val = globals().get(mat_name, MAT_RHA)
                else:
                    mat_val = int(mat_name)
                # Face-hardened case check
                if lyr.get("face_hardened", False) or (mat_val == MAT_FHA):
                    case_pct = lyr.get("case_depth", 0.25)
                    if (depth_mm - prev) <= (thk * case_pct):
                        return MAT_FHA
                    return MAT_RHA
                return mat_val
        return MAT_RHA

    positions = []
    masses = []
    mat_ids = []
    fixed_flags = []

    shape_type = str(plate_dict.get("shape", plate_dict.get("type", "box"))).lower()
    mesh_file = plate_dict.get("mesh_file", None)

    # Arena domain bounds check: crop out any armor particles outside the simulation domain
    lx = getattr(solver, "lx", None)
    ly = getattr(solver, "ly", None)
    lz = getattr(solver, "lz", None)
    margin = 1.5 * spacing

    def is_in_bounds(pt):
        if lx is None:
            return True
        return (margin <= pt[0] <= lx - margin and
                margin <= pt[1] <= ly - margin and
                margin <= pt[2] <= lz - margin)

    if shape_type == "mesh" and mesh_file:
        # Voxelize imported 3D CAD mesh (.stl / .obj) into MPM particles
        t_mesh_0 = time.perf_counter()
        from mesh_utils import parse_3d_model_file
        if not os.path.exists(mesh_file):
            for d in [
                os.path.dirname(__file__),
                os.path.join(os.path.dirname(__file__), "presets"),
                os.path.join(os.path.dirname(__file__), "presets", "armor"),
                os.path.join(os.path.dirname(__file__), "models"),
                os.path.join(os.path.dirname(__file__), "..", "models"),
                os.path.join("aps_simulator", "presets"),
                os.path.join("aps_simulator", "models"),
                "models"
            ]:
                cand = os.path.join(d, os.path.basename(mesh_file))
                if os.path.exists(cand):
                    mesh_file = cand
                    break

        print(f"        [MESH] Parsing '{os.path.basename(mesh_file)}'...", flush=True)
        scale_mult = plate_dict.get("mesh_scale", None)
        align_veh = plate_dict.get("align_vehicle", None)
        full_tris, bounds = parse_3d_model_file(mesh_file, scale_multiplier=scale_mult, align_vehicle=align_veh, full_resolution=True)

        primary_m_id = get_layer_material(0.0)
        rho_primary = DENSITY_MAP.get(primary_m_id, 7850.0)
        m_particle = rho_primary * (spacing ** 3)

        thickness_mode = plate_dict.get("thickness_mode", "uniform")
        mesh_base = os.path.basename(mesh_file).lower()
        is_jagdpanther = thickness_mode == "zonal_jagdpanther" or "jagdpanther" in mesh_base
        is_is3_turret = thickness_mode == "zonal_is3_turret" or "is-3_turret" in mesh_base or "is3_turret" in mesh_base

        # Convert triangle array to numpy for vectorized geometric queries
        v0 = np.array([t[0] for t in full_tris], dtype=np.float32)
        v1 = np.array([t[1] for t in full_tris], dtype=np.float32)
        v2 = np.array([t[2] for t in full_tris], dtype=np.float32)
        v_cents = (v0 + v1 + v2) / 3.0

        e1 = v1 - v0
        e2 = v2 - v0
        n_out = np.cross(e1, e2)
        n_len = np.linalg.norm(n_out, axis=1, keepdims=True)
        valid_norm = n_len[:, 0] > 1e-8
        n_out[valid_norm] /= n_len[valid_norm]

        # Historical Zonal Armor Thickness (in meters) and Material Mapping
        # Real Jagdpanther: 80mm FHA glacis, 50mm lower glacis, 100mm Saukopf mantlet,
        #                   50mm upper sides, 40mm lower sides/rear, 25mm roof/floor.
        # Interior of fighting compartment and engine bay is authentic HOLLOW void.
        thk_arr = np.full(len(v0), total_thickness if total_thickness > 0 else 0.040, dtype=np.float32)
        mat_arr = np.full(len(v0), primary_m_id, dtype=np.int32)

        if is_jagdpanther:
            thk_arr.fill(0.040)
            mat_arr.fill(MAT_RHA)

            # Roof: normal pointing up (+Y in simulator) and height > 2.0m
            is_roof = (n_out[:, 1] > 0.6) & (v_cents[:, 1] > 2.0)
            thk_arr[is_roof] = 0.025

            # Belly Floor: normal pointing down (-Y) and height < 0.4m
            is_belly = (n_out[:, 1] < -0.6) & (v_cents[:, 1] < 0.4)
            thk_arr[is_belly] = 0.025

            # Front Upper Glacis / Casemate: normal pointing forward (-X) and X in [0.0, 2.6m], height > 1.0m
            is_glacis = (n_out[:, 0] < -0.3) & (v_cents[:, 0] >= 0.0) & (v_cents[:, 0] < 2.6) & (v_cents[:, 1] > 1.0)
            thk_arr[is_glacis] = 0.080
            mat_arr[is_glacis] = MAT_FHA  # German face-hardened E-22 armor steel

            # Lower Glacis: normal pointing forward (-X) and height <= 1.0m
            is_lower = (n_out[:, 0] < -0.3) & (v_cents[:, 1] <= 1.0)
            thk_arr[is_lower] = 0.050

            # Saukopf Mantlet Collar: X < 1.0m, height in [1.5, 2.2m], lateral |Z| < 0.5m
            is_mantlet = (v_cents[:, 0] < 1.0) & (v_cents[:, 1] >= 1.5) & (v_cents[:, 1] <= 2.2) & (np.abs(v_cents[:, 2]) < 0.5)
            thk_arr[is_mantlet] = 0.100

            # Upper Casemate Sides: lateral normal |Z| > 0.5 and height > 1.2m
            is_upper_side = (np.abs(n_out[:, 2]) > 0.5) & (v_cents[:, 1] > 1.2)
            thk_arr[is_upper_side] = 0.050
        elif is_is3_turret:
            # Extrude strictly radially INWARD toward the turret interior center so small CAD details
            # (bolts, mantlet collar flanges, grab rails, hatch rims) NEVER shoot spikes outside the STL skin!
            turret_center = np.array([0.0, 0.04, 0.0], dtype=np.float32)
            radial_out = v_cents - turret_center[None, :]
            rad_len = np.linalg.norm(radial_out, axis=1, keepdims=True)
            radial_unit = radial_out / np.maximum(rad_len, 1e-6)
            # Use smooth radial outward direction for guaranteed zero-spike inward extrusion (-n_out)
            n_out = radial_unit

            # Authentic Soviet IS-3 Cast Turret Zonal Thickness (hollow crew interior):
            # Front cheeks & mantlet: 160mm (250-280mm LOS @ 52 deg), Sides: 115mm, Rear bustle: 85mm, Roof/hatches: 35mm
            thk_arr.fill(0.115)
            mat_arr.fill(MAT_RHA)
            is_roof = (n_out[:, 1] > 0.55) | (v_cents[:, 1] > 0.21)
            is_bottom = (n_out[:, 1] < -0.55) | (v_cents[:, 1] < 0.02)
            is_front = (n_out[:, 0] < -0.28) & (~is_roof) & (~is_bottom)
            is_rear = (n_out[:, 0] > 0.35) & (~is_roof) & (~is_bottom)
            thk_arr[is_front] = 0.160
            thk_arr[is_rear] = 0.085
            thk_arr[is_roof] = 0.035
            thk_arr[is_bottom] = 0.025

        base_pt = np.array([base_x, base_y, base_z], dtype=np.float32)
        rot_f32 = np.ascontiguousarray(rot_mat, dtype=np.float32)
        is_sandbag = "sandbag" in mesh_base
        is_water_tank = "water" in mesh_base
        # Detect thick solid targets (e.g. ballistic gelatin torso): use exact scanline ray-cast fill
        # instead of inward extrusion (prevents neck/thin-section overshoot and runs 300x faster!)
        span_x_m = float(np.max(v0[:, 0]) - np.min(v0[:, 0])) if len(v0) > 0 else 0.0
        span_z_m = float(np.max(v0[:, 2]) - np.min(v0[:, 2])) if len(v0) > 0 else 0.0
        min_xz_span = min(span_x_m, span_z_m)
        use_solid_fill = (
            (not is_jagdpanther)
            and (not is_is3_turret)
            and (not is_sandbag)
            and (not is_water_tank)
            and (min_xz_span > 0.02)
            and (total_thickness >= 0.38 * min_xz_span)
        )

        pos_np = np.zeros((0, 3), dtype=np.float32)
        mat_np = np.zeros(0, dtype=np.int32)
        vox_mode_lbl = "Solid Scanline Fill (NumPy)" if use_solid_fill else "Inward Shell Extrusion (NumPy)"
        print(f"        [MESH] Voxelizing {len(v0):,} tris @ {spacing*1000.0:.2f}mm via {vox_mode_lbl}...", flush=True)

        if use_solid_fill:
            wv0 = np.ascontiguousarray((v0 @ rot_f32.T) + base_pt[None, :], dtype=np.float32)
            wv1 = np.ascontiguousarray((v1 @ rot_f32.T) + base_pt[None, :], dtype=np.float32)
            wv2 = np.ascontiguousarray((v2 @ rot_f32.T) + base_pt[None, :], dtype=np.float32)

            xmin_m = float(min(wv0[:, 0].min(), wv1[:, 0].min(), wv2[:, 0].min()))
            xmax_m = float(max(wv0[:, 0].max(), wv1[:, 0].max(), wv2[:, 0].max()))
            ymin_m = float(min(wv0[:, 1].min(), wv1[:, 1].min(), wv2[:, 1].min()))
            ymax_m = float(max(wv0[:, 1].max(), wv1[:, 1].max(), wv2[:, 1].max()))
            zmin_m = float(min(wv0[:, 2].min(), wv1[:, 2].min(), wv2[:, 2].min()))
            zmax_m = float(max(wv0[:, 2].max(), wv1[:, 2].max(), wv2[:, 2].max()))

            if lx is not None:
                xmin_m = max(xmin_m, float(margin))
                xmax_m = min(xmax_m, float(lx - margin))
                ymin_m = max(ymin_m, float(margin))
                ymax_m = min(ymax_m, float(ly - margin))
                zmin_m = max(zmin_m, float(margin))
                zmax_m = min(zmax_m, float(lz - margin))

            if xmax_m > xmin_m and ymax_m > ymin_m and zmax_m > zmin_m:
                x0_g = math.floor(xmin_m / spacing) * spacing + 0.5 * spacing
                y0_g = math.floor(ymin_m / spacing) * spacing + 0.5 * spacing
                z0_g = math.floor(zmin_m / spacing) * spacing + 0.5 * spacing
                nx_g = max(1, int(math.ceil((xmax_m - x0_g) / spacing)) + 1)
                ny_g = max(1, int(math.ceil((ymax_m - y0_g) / spacing)) + 1)
                nz_g = max(1, int(math.ceil((zmax_m - z0_g) / spacing)) + 1)

                pos_np = _voxelize_mesh_solid_numpy(
                    wv0, wv1, wv2, float(x0_g), float(y0_g), float(z0_g),
                    nx_g, ny_g, nz_g, float(spacing)
                )
                if lx is not None and len(pos_np) > 0:
                    in_b = (
                        (pos_np[:, 0] >= margin) & (pos_np[:, 0] <= lx - margin) &
                        (pos_np[:, 1] >= margin) & (pos_np[:, 1] <= ly - margin) &
                        (pos_np[:, 2] >= margin) & (pos_np[:, 2] <= lz - margin)
                    )
                    pos_np = pos_np[in_b]
                if len(layers) > 1 and len(pos_np) > 0:
                    # V9.7.0 Multi-Layer Solid STL Support (e.g. Contoured SAPI SiC + Kevlar Chest Plate):
                    # Assign layer material by depth behind each (Y, Z) ray's front entry surface!
                    local_p = (pos_np - base_pt[None, :]) @ rot_f32
                    # Approximate curved front face x_min per (Y, Z) bin cleanly via rounded (iy, iz)
                    yz_keys = np.rint(local_p[:, 1] / spacing).astype(np.int64) * 100000 + np.rint(local_p[:, 2] / spacing).astype(np.int64)
                    uniq_yz, inv_yz = np.unique(yz_keys, return_inverse=True)
                    x_min_per_ray = np.full(len(uniq_yz), 1e9, dtype=np.float32)
                    np.minimum.at(x_min_per_ray, inv_yz, local_p[:, 0])
                    depth_from_front = local_p[:, 0] - x_min_per_ray[inv_yz]
                    mat_np = np.empty(len(pos_np), dtype=np.int32)
                    cum_t = 0.0
                    mat_np.fill(int(primary_m_id))
                    for lyr_i in layers:
                        t_m = float(lyr_i.get("thickness", 10.0)) / 1000.0
                        m_name = str(lyr_i.get("material", "MAT_RHA")).upper()
                        m_id_l = int(globals().get(m_name, MAT_RHA))
                        in_l = (depth_from_front >= cum_t - 1e-5) & (depth_from_front <= cum_t + t_m + 1e-5)
                        mat_np[in_l] = m_id_l
                        cum_t += t_m
                else:
                    mat_np = np.full(len(pos_np), int(primary_m_id), dtype=np.int32)
        else:
            world_cents = base_pt[None, :] + (v_cents @ rot_f32.T)
            if lx is not None:
                active_tri_mask = (
                    (world_cents[:, 0] >= -0.25) & (world_cents[:, 0] <= lx + 0.25) &
                    (world_cents[:, 1] >= -0.25) & (world_cents[:, 1] <= ly + 0.25) &
                    (world_cents[:, 2] >= -0.25) & (world_cents[:, 2] <= lz + 0.25)
                )
                active_indices = np.where(active_tri_mask)[0].astype(np.int32)
            else:
                active_indices = np.arange(len(v0), dtype=np.int32)

            if len(active_indices) > 0:
                has_b = lx is not None
                lx_f = float(lx) if has_b else 0.0
                ly_f = float(ly) if has_b else 0.0
                lz_f = float(lz) if has_b else 0.0
                pos_np, mat_np = _voxelize_mesh_shell_numpy(
                    v0, e1, e2, n_out, thk_arr, mat_arr, active_indices,
                    rot_f32, base_pt, float(spacing), has_b, float(margin),
                    lx_f, ly_f, lz_f, is_sandbag, int(MAT_SAND), int(MAT_FABRIC)
                )

        if len(pos_np) > 0:
            print(f"        [MESH] Voxelized {len(pos_np):,} raw particles in {time.perf_counter() - t_mesh_0:.2f}s.", flush=True)
            rho_lut = np.array([DENSITY_MAP.get(m, 7850.0) for m in range(64)], dtype=np.float32)
            mass_np = rho_lut[np.clip(mat_np, 0, 63)] * float(spacing ** 3)
            fix_np = np.zeros(len(pos_np), dtype=np.int32)
            keep_p, _ = _carve_priority_voxels(pos_np, spacing, occupied_vox_state, plate_dict.get("name", "Plate"))
            pos_np = pos_np[keep_p]
            mass_np = mass_np[keep_p]
            mat_np = mat_np[keep_p]
            fix_np = fix_np[keep_p]
            if len(pos_np) > 0:
                solver.add_particles(
                    pos=pos_np,
                    vel=np.zeros((len(pos_np), 3), dtype=np.float32),
                    mass=mass_np,
                    mat_ids=mat_np,
                    is_fixed=fix_np,
                    fuze_modes=np.full(len(pos_np), int(plate_id), dtype=np.int32),
                    is_proj=0
                )
            return len(pos_np)
        return 0

    elif shape_type == "is3_full_turret_dome":
        # Full 360-degree closed Soviet IS-3 tortoise-shell cast turret with authentic variable
        # cast thickness (100% front cheeks/mantlet -> 72% sides -> 50% rear -> 20% roof)
        # and a true hollow crew compartment interior.
        ny_eff = max(ny, int(round((height + 0.55 * width) / spacing)))
        nz_eff = max(nz, int(round((math.pi * width * 1.12) / spacing)))
        surf_pts = np.zeros((ny_eff, nz_eff, 3), dtype=np.float32)
        surf_nrms = np.zeros((ny_eff, nz_eff, 3), dtype=np.float32)
        thick_scale = np.ones((ny_eff, nz_eff), dtype=np.float32)

        for j in range(ny_eff):
            u_y = ((j + 0.5) / float(ny_eff)) - 0.5
            t_y = u_y + 0.5
            # Roof taper: full wall thickness up to shoulder (t=0.70), tapering smoothly to 20% on top roof
            if t_y <= 0.68:
                roof_mul = 1.0
            else:
                sr = min(1.0, (t_y - 0.68) / 0.14)
                roof_mul = 1.0 - 0.80 * sr
            for k in range(nz_eff):
                u_z = ((k + 0.5) / float(nz_eff)) - 0.5
                p_mid, n_vec = eval_curved_plate_surface(shape_type, u_y, u_z, height, width)
                surf_pts[j, k] = p_mid
                surf_nrms[j, k] = n_vec
                c_th = math.cos(u_z * 2.0 * math.pi)
                # Front = 1.00, Sides = 0.72, Rear bustle = 0.50
                az_mul = 0.75 + 0.25 * c_th if c_th >= 0.0 else 0.75 + 0.25 * c_th
                thick_scale[j, k] = max(0.18, az_mul * roof_mul)

        # Extrude strictly inward from outer cast shell (0 -> total_thickness * thick_scale)
        depth_vals = (np.arange(nx, dtype=np.float32) + 0.5) * spacing
        mat_x = np.array([get_layer_material(float(dv)) for dv in depth_vals], dtype=np.int32)
        mass_x = np.array([DENSITY_MAP.get(int(m), 7850.0) * (spacing ** 3) for m in mat_x], dtype=np.float32)

        # Keep only layers within each point's local cast wall thickness
        valid_mask = depth_vals[:, None, None] <= (total_thickness * thick_scale[None, :, :])
        local_pts = surf_pts[None, :, :, :] + depth_vals[:, None, None, None] * surf_nrms[None, :, :, :]

        world_pts = local_pts[valid_mask] @ rot_mat.T + np.array([base_x, base_y, base_z], dtype=np.float32)
        mat_all = np.broadcast_to(mat_x[:, None, None], (nx, ny_eff, nz_eff))[valid_mask]
        mass_all = np.broadcast_to(mass_x[:, None, None], (nx, ny_eff, nz_eff))[valid_mask]
        fix_all = np.zeros(len(world_pts), dtype=np.int32)

        # Fast vectorized voxel deduplication (prevents dense overlap at roof center pole)
        if len(world_pts) > 0:
            vox_ijk = np.rint(world_pts / spacing).astype(np.int64)
            vox_keys = (vox_ijk[:, 0] + 100000) * 10000000000 + (vox_ijk[:, 1] + 100000) * 100000 + (vox_ijk[:, 2] + 100000)
            _, uniq_idx = np.unique(vox_keys, return_index=True)
            world_pts = world_pts[uniq_idx]
            mat_all = mat_all[uniq_idx]
            mass_all = mass_all[uniq_idx]
            fix_all = fix_all[uniq_idx]

        if lx is not None and len(world_pts) > 0:
            in_b = (
                (world_pts[:, 0] >= margin) & (world_pts[:, 0] <= lx - margin) &
                (world_pts[:, 1] >= margin) & (world_pts[:, 1] <= ly - margin) &
                (world_pts[:, 2] >= margin) & (world_pts[:, 2] <= lz - margin)
            )
            world_pts = world_pts[in_b]
            mat_all = mat_all[in_b]
            mass_all = mass_all[in_b]
            fix_all = fix_all[in_b]

        if len(world_pts) > 0:
            keep_p, _ = _carve_priority_voxels(world_pts, spacing, occupied_vox_state, plate_dict.get("name", "Plate"))
            world_pts = world_pts[keep_p]
            mat_all = mat_all[keep_p]
            mass_all = mass_all[keep_p]
            fix_all = fix_all[keep_p]
        if len(world_pts) > 0:
            solver.add_particles(
                pos=world_pts,
                vel=np.zeros((len(world_pts), 3), dtype=np.float32),
                mass=mass_all,
                mat_ids=mat_all,
                is_fixed=fix_all,
                fuze_modes=np.full(len(world_pts), int(plate_id), dtype=np.int32),
                is_proj=0
            )
        return len(world_pts)

    elif shape_type in (
        "tiger2_p_turret", "saukopf_mantlet", "is3_pike_nose", "is3_lower_glacis",
        "is5_pike_nose", "is5_lower_glacis", "cast_turret_dome", "is3_hull_roof"
    ):
        is_pike = shape_type in ("is3_pike_nose", "is3_lower_glacis", "is5_pike_nose", "is5_lower_glacis")
        is_inward_surface = is_pike or (shape_type == "is3_hull_roof")
        # For steep V-prow pike noses (56 deg pitch / 36 deg sweep), sample along true sloped arc length
        # to eliminate horizontal ribbing, and extrude strictly inward (0 -> total_thickness) so upper
        # and lower glacis outer faces meet at a razor-sharp, 100% watertight zero-gap prow!
        ny_eff = max(ny, int(round(height / (spacing * 0.52)))) if is_pike else ny
        nz_eff = max(nz, int(round(width / (spacing * 0.78)))) if is_pike else nz

        # Precompute surface coordinates & unit inward thickness normals across (ny_eff, nz_eff)
        surf_pts = np.zeros((ny_eff, nz_eff, 3), dtype=np.float32)
        surf_nrms = np.zeros((ny_eff, nz_eff, 3), dtype=np.float32)
        for j in range(ny_eff):
            u_y = ((j + 0.5) / float(ny_eff)) - 0.5
            for k in range(nz_eff):
                u_z = ((k + 0.5) / float(nz_eff)) - 0.5
                p_mid, n_vec = eval_curved_plate_surface(shape_type, u_y, u_z, height, width)
                surf_pts[j, k] = p_mid
                surf_nrms[j, k] = n_vec

        # Vectorized 3D extrusion across all (nx, ny_eff, nz_eff) particles
        if is_inward_surface:
            x_vals = (np.arange(nx, dtype=np.float32) + 0.5) * spacing
            mat_x = np.array([get_layer_material(float(xv)) for xv in x_vals], dtype=np.int32)
        else:
            x_vals = (-total_thickness / 2.0 + (np.arange(nx, dtype=np.float32) + 0.5) * spacing)
            mat_x = np.array([get_layer_material(float(xv + total_thickness / 2.0)) for xv in x_vals], dtype=np.int32)
        mass_x = np.array([DENSITY_MAP.get(int(m), 7850.0) * (spacing ** 3) for m in mat_x], dtype=np.float32)

        # Broadcast local_pts: (nx, ny_eff, nz_eff, 3)
        local_pts = surf_pts[None, :, :, :] + x_vals[:, None, None, None] * surf_nrms[None, :, :, :]

        # Clean 45-degree miter trim at the V-prow seam so inward thickness of upper pike nose
        # never pokes downward through the lower glacis, and lower glacis never pokes upward through upper pike!
        if shape_type in ("is3_pike_nose", "is5_pike_nose"):
            miter_mask = local_pts[:, :, :, 1] >= (-height / 2.0 - 0.5 * spacing)
        elif shape_type in ("is3_lower_glacis", "is5_lower_glacis"):
            miter_mask = local_pts[:, :, :, 1] <= (height / 2.0 + 0.5 * spacing)
        else:
            miter_mask = None

        if miter_mask is not None:
            lpts_flat = local_pts[miter_mask]
            world_pts = lpts_flat @ rot_mat.T + np.array([base_x, base_y, base_z], dtype=np.float32)
            mat_all = np.broadcast_to(mat_x[:, None, None], (nx, ny_eff, nz_eff))[miter_mask]
            mass_all = np.broadcast_to(mass_x[:, None, None], (nx, ny_eff, nz_eff))[miter_mask]
        else:
            lpts_flat = local_pts.reshape(-1, 3)
            world_pts = lpts_flat @ rot_mat.T + np.array([base_x, base_y, base_z], dtype=np.float32)
            mat_all = np.broadcast_to(mat_x[:, None, None], (nx, ny_eff, nz_eff)).reshape(-1)
            mass_all = np.broadcast_to(mass_x[:, None, None], (nx, ny_eff, nz_eff)).reshape(-1)
        if hull_mounted and len(world_pts) > 0:
            fix_all = _compute_hull_rim_flags(lpts_flat[:, 1], lpts_flat[:, 2], height * 0.5, width * 0.5, mat_all)
        else:
            fix_all = np.zeros(len(world_pts), dtype=np.int32)

        # Deduplicate voxels along the mitered center ridge for pike plates
        if is_pike and len(world_pts) > 0:
            vox_ijk = np.rint(world_pts / spacing).astype(np.int64)
            vox_keys = (vox_ijk[:, 0] + 100000) * 10000000000 + (vox_ijk[:, 1] + 100000) * 100000 + (vox_ijk[:, 2] + 100000)
            _, uniq_idx = np.unique(vox_keys, return_index=True)
            world_pts = world_pts[uniq_idx]
            mat_all = mat_all[uniq_idx]
            mass_all = mass_all[uniq_idx]
            fix_all = fix_all[uniq_idx]

        if lx is not None:
            in_b = (
                (world_pts[:, 0] >= margin) & (world_pts[:, 0] <= lx - margin) &
                (world_pts[:, 1] >= margin) & (world_pts[:, 1] <= ly - margin) &
                (world_pts[:, 2] >= margin) & (world_pts[:, 2] <= lz - margin)
            )
            world_pts = world_pts[in_b]
            mat_all = mat_all[in_b]
            mass_all = mass_all[in_b]
            fix_all = fix_all[in_b]

        if len(world_pts) > 0:
            keep_p, _ = _carve_priority_voxels(world_pts, spacing, occupied_vox_state, plate_dict.get("name", "Plate"))
            world_pts = world_pts[keep_p]
            mat_all = mat_all[keep_p]
            mass_all = mass_all[keep_p]
            fix_all = fix_all[keep_p]
        if len(world_pts) > 0:
            solver.add_particles(
                pos=world_pts,
                vel=np.zeros((len(world_pts), 3), dtype=np.float32),
                mass=mass_all,
                mat_ids=mat_all,
                is_fixed=fix_all,
                fuze_modes=np.full(len(world_pts), int(plate_id), dtype=np.int32),
                is_proj=0
            )
        return len(world_pts)

    elif shape_type in ("cylinder", "rod", "rods"):
        # Solid, hollow pipe/tube, or concentric multi-layer cylinder / rod where total_thickness IS outer radius R (diameter = 2R).
        # Optional inner_radius [mm] carves a hollow bore down the center axis (wall >= 1 particle).
        # Default axis is vertical (local Y, length = height); use pitch/yaw/roll (e.g. roll=90 deg) for horizontal bars.
        radius_m = max(spacing, total_thickness)
        inner_radius_m = max(0.0, float(plate_dict.get("inner_radius", 0.0) or 0.0) / 1000.0)
        if inner_radius_m > 1e-6:
            inner_radius_m = min(inner_radius_m, max(0.0, radius_m - spacing))
        length_m = max(spacing, height)
        nx_c = max(3, int(round((2.0 * radius_m) / spacing)) | 1)
        nz_c = nx_c
        ny_c = max(1, int(round(length_m / spacing)))

        x_vals = (np.arange(nx_c, dtype=np.float32) - (nx_c // 2)) * spacing
        z_vals = (np.arange(nz_c, dtype=np.float32) - (nz_c // 2)) * spacing
        y_vals = (np.arange(ny_c, dtype=np.float32) - (ny_c // 2)) * spacing

        gx, gy, gz = np.meshgrid(x_vals, y_vals, z_vals, indexing="ij")
        r_xz_3d = np.sqrt(gx * gx + gz * gz)
        if inner_radius_m > 1e-6:
            cyl_mask = (r_xz_3d <= (radius_m + 0.25 * spacing)) & (r_xz_3d >= (inner_radius_m - 0.15 * spacing))
        else:
            cyl_mask = r_xz_3d <= (radius_m + 0.25 * spacing)
        local_pts = np.stack((gx[cyl_mask], gy[cyl_mask], gz[cyl_mask]), axis=-1).astype(np.float32)
        r_kept = r_xz_3d[cyl_mask]
        d_from_outer = np.maximum(0.0, radius_m - r_kept) * 1000.0  # mm from outer surface inward

        # Vectorized concentric radial layer assignment (outside -> inside)
        mat_all = np.full(len(local_pts), MAT_RHA, dtype=np.int32)
        assigned = np.zeros(len(local_pts), dtype=bool)
        curr_mm = 0.0
        for lyr in layers:
            thk_mm = float(lyr.get("thickness", 0.0))
            prev_mm = curr_mm
            curr_mm += thk_mm
            sel = (~assigned) & (d_from_outer <= curr_mm + 0.01)
            if not np.any(sel):
                continue
            mat_name = lyr.get("material", "MAT_RHA")
            mat_val = globals().get(mat_name, MAT_RHA) if isinstance(mat_name, str) else int(mat_name)
            if lyr.get("face_hardened", False) or (mat_val == MAT_FHA):
                case_pct = float(lyr.get("case_depth", 0.25))
                in_case = sel & ((d_from_outer - prev_mm) <= (thk_mm * case_pct))
                mat_all[in_case] = MAT_FHA
                mat_all[sel & (~in_case)] = MAT_RHA
            else:
                mat_all[sel] = mat_val
            assigned |= sel

        # Fallback for any residual center voxel if total_thickness slightly exceeded layer sum
        if np.any(~assigned):
            last_name = layers[-1].get("material", "MAT_RHA") if layers else "MAT_RHA"
            last_mat = globals().get(last_name, MAT_RHA) if isinstance(last_name, str) else int(last_name)
            mat_all[~assigned] = last_mat

        rho_lut = np.array([DENSITY_MAP.get(int(m), 7850.0) for m in range(64)], dtype=np.float32)
        mass_all = rho_lut[np.clip(mat_all, 0, 63)] * (spacing ** 3)
        world_pts_unjit = local_pts @ rot_mat.T + np.array([base_x, base_y, base_z], dtype=np.float32)

        if microstructure and len(local_pts) > 0:
            int_mask = (
                (r_kept < (radius_m - 1.2 * spacing))
                & (np.abs(local_pts[:, 1]) < (0.5 * length_m - 1.2 * spacing))
                & (mat_all != MAT_WATER) & (mat_all != MAT_EXPLOSIVE) & (mat_all != MAT_JELLY)
            )
            if inner_radius_m > 1e-6:
                int_mask &= (r_kept > (inner_radius_m + 1.2 * spacing))
            n_int = int(np.sum(int_mask))
            if n_int > 0:
                rng = np.random.default_rng(seed=99001 + int(plate_id))
                local_pts[int_mask] += rng.uniform(-0.12 * spacing, 0.12 * spacing, size=(n_int, 3)).astype(np.float32)

        world_pts = local_pts @ rot_mat.T + np.array([base_x, base_y, base_z], dtype=np.float32)
        if hull_mounted and len(world_pts) > 0:
            fix_all = np.where(np.abs(local_pts[:, 1]) >= (0.5 * length_m - 2.5 * spacing), 100, 0).astype(np.int32)
            # Never anchor fluids or explosives
            fix_all[(mat_all == MAT_WATER) | (mat_all == MAT_EXPLOSIVE)] = 0
        else:
            fix_all = np.zeros(len(world_pts), dtype=np.int32)

        if lx is not None and len(world_pts) > 0:
            in_b = (
                (world_pts[:, 0] >= margin) & (world_pts[:, 0] <= lx - margin) &
                (world_pts[:, 1] >= margin) & (world_pts[:, 1] <= ly - margin) &
                (world_pts[:, 2] >= margin) & (world_pts[:, 2] <= lz - margin)
            )
            world_pts = world_pts[in_b]
            world_pts_unjit = world_pts_unjit[in_b]
            mat_all = mat_all[in_b]
            mass_all = mass_all[in_b]
            fix_all = fix_all[in_b]

        if len(world_pts) > 0:
            keep_p, _ = _carve_priority_voxels(world_pts, spacing, occupied_vox_state, plate_dict.get("name", "Cylinder"), ref_pts=world_pts_unjit)
            world_pts = world_pts[keep_p]
            mat_all = mat_all[keep_p]
            mass_all = mass_all[keep_p]
            fix_all = fix_all[keep_p]

        if len(world_pts) > 0:
            solver.add_particles(
                pos=world_pts,
                vel=np.zeros((len(world_pts), 3), dtype=np.float32),
                mass=mass_all,
                mat_ids=mat_all,
                is_fixed=fix_all,
                fuze_modes=np.full(len(world_pts), int(plate_id), dtype=np.int32),
                is_proj=0
            )
        return len(world_pts)

    else:
        # Vectorized 3D flat box plate generation (150x faster than Python triple loops!)
        x_vals = (-total_thickness / 2.0 + (np.arange(nx, dtype=np.float32) + 0.5) * spacing)
        y_vals = (np.arange(ny, dtype=np.float32) - (ny // 2)) * spacing
        z_vals = (np.arange(nz, dtype=np.float32) - (nz // 2)) * spacing

        mat_x = np.array([get_layer_material(float(xv + total_thickness / 2.0)) for xv in x_vals], dtype=np.int32)
        mass_x = np.array([DENSITY_MAP.get(int(m), 7850.0) * (spacing ** 3) for m in mat_x], dtype=np.float32)

        gx, gy, gz = np.meshgrid(x_vals, y_vals, z_vals, indexing="ij")
        local_pts = np.stack((gx, gy, gz), axis=-1).reshape(-1, 3)
        mat_all = np.broadcast_to(mat_x[:, None, None], (nx, ny, nz)).reshape(-1)
        mass_all = np.broadcast_to(mass_x[:, None, None], (nx, ny, nz)).reshape(-1)
        world_pts_unjit = local_pts @ rot_mat.T + np.array([base_x, base_y, base_z], dtype=np.float32)

        # V9.2.3 Optional Material Microstructure: ±12% interior-only sub-cell jitter
        # Keeps all 6 outer skin faces dead-flat & machined while breaking Cartesian lattice rows on shatter!
        if microstructure and nx >= 3 and ny >= 3 and nz >= 3:
            int_mask_3d = np.zeros((nx, ny, nz), dtype=bool)
            int_mask_3d[1:-1, 1:-1, 1:-1] = True
            int_mask = int_mask_3d.reshape(-1)
            # Exclude fluids, gel & explosives from position jitter
            int_mask &= (mat_all != MAT_WATER) & (mat_all != MAT_EXPLOSIVE) & (mat_all != MAT_JELLY)
            n_int = int(np.sum(int_mask))
            if n_int > 0:
                rng = np.random.default_rng(seed=92301 + int(plate_id))
                local_pts[int_mask] += rng.uniform(-0.12 * spacing, 0.12 * spacing, size=(n_int, 3)).astype(np.float32)

        world_pts = local_pts @ rot_mat.T + np.array([base_x, base_y, base_z], dtype=np.float32)
        if hull_mounted and len(world_pts) > 0:
            fix_all = _compute_hull_rim_flags(local_pts[:, 1], local_pts[:, 2], height * 0.5, width * 0.5, mat_all)
        else:
            fix_all = np.zeros(len(world_pts), dtype=np.int32)

        if lx is not None:
            in_b = (
                (world_pts[:, 0] >= margin) & (world_pts[:, 0] <= lx - margin) &
                (world_pts[:, 1] >= margin) & (world_pts[:, 1] <= ly - margin) &
                (world_pts[:, 2] >= margin) & (world_pts[:, 2] <= lz - margin)
            )
            world_pts = world_pts[in_b]
            world_pts_unjit = world_pts_unjit[in_b]
            mat_all = mat_all[in_b]
            mass_all = mass_all[in_b]
            fix_all = fix_all[in_b]

        if len(world_pts) > 0:
            keep_p, _ = _carve_priority_voxels(world_pts, spacing, occupied_vox_state, plate_dict.get("name", "Plate"), ref_pts=world_pts_unjit)
            world_pts = world_pts[keep_p]
            mat_all = mat_all[keep_p]
            mass_all = mass_all[keep_p]
            fix_all = fix_all[keep_p]

        if len(world_pts) > 0:
            solver.add_particles(
                pos=world_pts,
                vel=np.zeros((len(world_pts), 3), dtype=np.float32),
                mass=mass_all,
                mat_ids=mat_all,
                is_fixed=fix_all,
                fuze_modes=np.full(len(world_pts), int(plate_id), dtype=np.int32),
                is_proj=0
            )
        return len(world_pts)

    if positions:
        pos_np = np.asarray(positions, dtype=np.float32)
        mass_np = np.asarray(masses, dtype=np.float32)
        mat_np = np.asarray(mat_ids, dtype=np.int32)
        fix_np = np.asarray(fixed_flags, dtype=np.int32)
        keep_p, _ = _carve_priority_voxels(pos_np, spacing, occupied_vox_state, plate_dict.get("name", "Plate"))
        pos_np = pos_np[keep_p]
        mass_np = mass_np[keep_p]
        mat_np = mat_np[keep_p]
        fix_np = fix_np[keep_p]
        if len(pos_np) > 0:
            solver.add_particles(
                pos=pos_np,
                vel=np.zeros((len(pos_np), 3), dtype=np.float32),
                mass=mass_np,
                mat_ids=mat_np,
                is_fixed=fix_np,
                fuze_modes=np.full(len(pos_np), int(plate_id), dtype=np.int32),
                is_proj=0
            )
        return len(pos_np)
    return 0


# ---------------------------------------------------------------------------
# 3D Projectile Solid-of-Revolution Generator
# ---------------------------------------------------------------------------
def create_3d_shell_projectile(solver, proj_dict, spacing, target_pos=(0.9, 0.5, 0.4), proj_idx=0):
    """Spawns a full 3D axisymmetric / aerodynamic projectile into the simulation."""
    shell_type = proj_dict.get("type", "APFSDS")
    if isinstance(shell_type, str):
        shell_type = SHELL_NAME_MAP.get(shell_type.upper(), SHELL_APFSDS)

    speed = float(proj_dict.get("speed", 1650.0))
    pitch = float(proj_dict.get("pitch", proj_dict.get("angle", 0.0)))
    yaw = float(proj_dict.get("yaw", 0.0))
    # V9.9.0 Separate vertical attack_pitch & horizontal attack_yaw (legacy JSONs without attack_pitch keep pitch tilt behavior)
    attack_pitch_raw = proj_dict.get("attack_pitch", None)
    attack_yaw_raw = float(proj_dict.get("attack_yaw", 0.0) or 0.0)
    if attack_pitch_raw is not None:
        attack_pitch = float(attack_pitch_raw or 0.0)
        rot_mat = rotation_matrix_3d(pitch + attack_pitch, yaw + attack_yaw_raw, 0.0)
    else:
        rot_mat = rotation_matrix_3d(pitch + attack_yaw_raw, yaw, 0.0)

    # Core material selection (AUTO respects historical WHA vs DU rounds; explicit override supported)
    core_mat_key = str(proj_dict.get("core_material", "AUTO")).strip().upper()
    core_mat_lookup = {
        "MAT_DU": MAT_DU,
        "DU": MAT_DU,
        "MAT_TUNGSTEN": MAT_TUNGSTEN,
        "WHA": MAT_TUNGSTEN,
        "TUNGSTEN": MAT_TUNGSTEN,
        "MAT_WC": MAT_WC,
        "WC": MAT_WC,
        "MAT_PROJECTILE_STEEL": MAT_PROJECTILE_STEEL,
        "STEEL": MAT_PROJECTILE_STEEL,
        "MAT_LEAD": MAT_LEAD,
        "LEAD": MAT_LEAD,
        "MAT_GOLD": MAT_GOLD,
        "GOLD": MAT_GOLD,
    }
    pname_up = str(proj_dict.get("name", "")).upper()
    if core_mat_key in core_mat_lookup:
        apfsds_core_mat = core_mat_lookup[core_mat_key]
        explicit_core_mat = core_mat_lookup[core_mat_key]
    else:
        is_wha_name = any(tag in pname_up for tag in ("DM53", "DM63", "DM43", "DM33", "3BM60", "3BM42", "WHA", "TUNGSTEN", "KEW"))
        apfsds_core_mat = MAT_TUNGSTEN if is_wha_name else MAT_DU
        explicit_core_mat = None

    # Initial flight velocity vector
    p_rad = math.radians(pitch)
    y_rad = math.radians(yaw)
    v_dir = np.array([
        math.cos(p_rad) * math.cos(y_rad),
        math.sin(p_rad) * math.cos(y_rad),
        math.sin(y_rad)
    ], dtype=np.float32)
    v_vec = speed * v_dir

    calibre_mm = float(proj_dict.get("calibre", 32.0))
    calibre_m = calibre_mm / 1000.0
    radius_m = calibre_m / 2.0

    # Projectile length based on authentic ballistics proportions (from v7.2.3 blueprints):
    if shell_type == SHELL_AP:
        ld_ratio = 3.0
    elif shell_type == SHELL_HE:
        ld_ratio = 3.8
    elif shell_type == SHELL_APHE:
        ld_ratio = 3.0
    elif shell_type == SHELL_APC:
        ld_ratio = 2.6
    elif shell_type in [SHELL_APCBC, SHELL_APHECBC]:
        ld_ratio = 3.6
    elif shell_type == SHELL_SAPHECBC:
        ld_ratio = 4.8
    elif shell_type in [SHELL_APCR, SHELL_APCR_HOLLOW]:
        ld_ratio = 3.0
    elif shell_type == SHELL_HVAP:
        ld_ratio = 3.2
    elif shell_type == SHELL_APFSDS:
        ld_ratio = 22.0
    elif shell_type == SHELL_HEAT:
        ld_ratio = 3.5
    elif shell_type == SHELL_HESH:
        ld_ratio = 3.4
    elif shell_type in [SHELL_FMJ, SHELL_JHP]:
        ld_ratio = 4.2
    else:
        ld_ratio = 3.5

    if shell_type == SHELL_APFSDS:
        length_m, apfsds_dart_r, apfsds_fin_r, apfsds_hub_r = compute_apfsds_geometry(
            calibre_mm, proj_dict.get("length"), proj_dict.get("name", "")
        )
        # Ensure multi-particle cross-section across the sub-calibre long-rod penetrator
        # (at least ~9 particles across rod diameter even in Fast/Balanced/HD modes)
        p_spacing = min(spacing, max(0.0016, apfsds_dart_r / 4.2))
        outer_r = apfsds_fin_r
    elif shell_type in [SHELL_APCR, SHELL_APCR_HOLLOW, SHELL_HVAP]:
        if "length" in proj_dict:
            length_m = float(proj_dict["length"]) / 1000.0
        else:
            length_m = calibre_m * ld_ratio
        apfsds_dart_r = radius_m * 0.26
        apfsds_fin_r = radius_m * 0.65
        apfsds_hub_r = apfsds_dart_r * 1.15
        # Sub-calibre tungsten core has radius 0.44-0.48 * radius_m; refine spacing so core is >= 8-9 particles wide
        core_max_r = radius_m * (0.48 if shell_type == SHELL_HVAP else 0.44)
        p_spacing = min(spacing, max(0.0018, core_max_r / 4.2))
        outer_r = radius_m
    elif shell_type == SHELL_HEAT:
        if "length" in proj_dict:
            length_m = float(proj_dict["length"]) / 1000.0
        else:
            length_m = calibre_m * ld_ratio
        apfsds_dart_r = radius_m * 0.26
        apfsds_fin_r = radius_m * 0.65
        apfsds_hub_r = apfsds_dart_r * 1.15
        # Refine particle spacing for Munroe-Neumann conical copper liner so cone collapse is smooth and continuous
        p_spacing = min(spacing, max(0.0022, radius_m / 8.5))
        outer_r = radius_m
    elif shell_type in [SHELL_AP, SHELL_APC, SHELL_APCBC, SHELL_APHECBC, SHELL_APHE, SHELL_SAPHECBC]:
        if "length" in proj_dict:
            length_m = float(proj_dict["length"]) / 1000.0
        else:
            length_m = calibre_m * ld_ratio
        apfsds_dart_r = radius_m * 0.26
        apfsds_fin_r = radius_m * 0.65
        apfsds_hub_r = apfsds_dart_r * 1.15
        # Refine particle spacing on full-calibre AP/APC/APCBC shells so sharp ogive, soft AP cap,
        # and hollow stamped sheet-metal windscreen are cleanly resolved even on Fast/Balanced presets
        p_spacing = min(spacing, max(0.0032, radius_m / 6.5))
        outer_r = radius_m
    else:
        if "length" in proj_dict:
            length_m = float(proj_dict["length"]) / 1000.0
        else:
            length_m = calibre_m * ld_ratio
        apfsds_dart_r = radius_m * 0.26
        apfsds_fin_r = radius_m * 0.65
        apfsds_hub_r = apfsds_dart_r * 1.15
        p_spacing = spacing
        outer_r = radius_m

    base_x = target_pos[0] + proj_dict.get("x", -500.0) / 1000.0
    base_y = target_pos[1] + proj_dict.get("y", 0.0) / 1000.0
    base_z = target_pos[2] + proj_dict.get("z", 0.0) / 1000.0

    # V8.22 Per-Projectile Fire Delay (µs): shift spawn position backward along -v_dir so it arrives fire_delay_us later
    fire_delay_us = float(proj_dict.get("fire_delay_us", 0.0) or 0.0)
    if fire_delay_us > 0.0 and speed > 1.0:
        lag_m = speed * (fire_delay_us * 1e-6)
        base_x -= float(v_dir[0]) * lag_m
        base_y -= float(v_dir[1]) * lag_m
        base_z -= float(v_dir[2]) * lag_m
        print(f"        [FIRE DELAY] Staggered '{proj_dict.get('name', 'Shell')}' by +{fire_delay_us:.0f} µs ({lag_m*1000:.1f} mm trailing)")

    nx = max(1, int(round(length_m / p_spacing)))
    # Odd ny/nz guarantees an exact on-axis centerline (y_trans=0, z_trans=0) and bilateral symmetry
    ny = max(3, int(round((2.0 * outer_r) / p_spacing)) | 1)
    nz = ny
    half_ny = 0.5 * (ny - 1)
    half_nz = 0.5 * (nz - 1)

    positions = []
    velocities = []
    masses = []
    mat_ids = []
    fuze_modes = []
    fuze_delays = []

    # Authentic fuze delay initialization per shell classification (scaled by calibre & speed)
    raw_fuze = proj_dict.get("fuze_delay", proj_dict.get("aphe_delay", None))
    scaled_default = get_default_fuze_delay(shell_type, calibre_mm=calibre_mm, speed_ms=speed)
    if raw_fuze is not None and float(raw_fuze) > 0.0:
        # Automatically upgrade legacy 0.00014s or 0.00042s constant on HESH rounds to calibrated delay
        if shell_type == SHELL_HESH and (abs(float(raw_fuze) - 0.00014) < 1e-7 or abs(float(raw_fuze) - 0.00042) < 1e-7):
            default_fuze_delay = scaled_default
        else:
            default_fuze_delay = float(raw_fuze)
    else:
        default_fuze_delay = scaled_default

    apfsds_fin_angles = [m * (math.pi / 3.0) for m in range(6)]
    apfsds_fin_cs = [(math.cos(a), math.sin(a)) for a in apfsds_fin_angles]

    # V8.18: Authentic customizable APHE / HE / HESH explosive filler & cavity geometry
    _p_type_u = str(proj_dict.get("type", "AP")).strip().upper()
    he_type_key = str(proj_dict.get("he_type", DEFAULT_EXPLOSIVE_BY_SHELL.get(_p_type_u, "RDX_WAX"))).upper()
    if he_type_key not in EXPLOSIVE_TYPES:
        he_type_key = DEFAULT_EXPLOSIVE_BY_SHELL.get(_p_type_u, "RDX_WAX")
    he_spec = EXPLOSIVE_TYPES[he_type_key]
    raw_he_g = proj_dict.get("he_filler_g", None)
    aphe_cav = None
    if shell_type in (SHELL_APHECBC, SHELL_APHE, SHELL_SAPHECBC):
        aphe_cav = compute_aphe_cavity_geometry(
            calibre_mm=calibre_mm,
            length_mm=length_m * 1000.0,
            he_filler_g=raw_he_g,
            he_type=he_type_key,
            shell_type_str="APHE" if shell_type == SHELL_APHE else ("SAPHECBC" if shell_type == SHELL_SAPHECBC else "APHECBC"),
        )

    for i in range(nx):
        x_axial = i * p_spacing
        for j in range(ny):
            y_trans = (j - half_ny) * p_spacing
            for k in range(nz):
                z_trans = (k - half_nz) * p_spacing

                r = math.sqrt(y_trans**2 + z_trans**2)
                in_projectile = False
                mat_curr = MAT_PROJECTILE_STEEL
                f_mode = FUZE_CONTACT
                curr_delay = default_fuze_delay

                # =========================================================================
                # 1. APFSDS: Modern Fin-Stabilized Long-Rod Penetrator (DM53 / M829 Profile)
                # =========================================================================
                if shell_type == SHELL_APFSDS:
                    u = x_axial / max(1e-9, length_m)
                    dart_r = apfsds_dart_r
                    r_fin_tip = apfsds_fin_r
                    r_hub = apfsds_hub_r

                    # 1A. Axial body outer radius & internal core structure
                    if u <= 0.145:
                        # Rear boattail tracer housing & extruded aluminum fin collar hub
                        if u < 0.022:
                            prog = u / 0.022
                            r_body_outer = dart_r * (0.80 + 0.35 * prog)
                        elif u <= 0.120:
                            r_body_outer = r_hub
                        else:
                            prog = (u - 0.120) / 0.025
                            r_body_outer = r_hub - (r_hub - dart_r) * prog

                        if r <= r_body_outer:
                            in_projectile = True
                            if u < 0.032 and r <= dart_r * 0.46:
                                mat_curr = MAT_FUZE  # Pyrotechnic tail tracer element (inert visual)
                                curr_delay = 0.0
                            elif u >= 0.025 and r <= dart_r * 0.74:
                                mat_curr = apfsds_core_mat  # Internal penetrator rear stem
                            else:
                                mat_curr = MAT_AL    # Extruded aluminum fin collar sleeve
                        elif 0.012 <= u <= 0.138:
                            # 6 Swept Delta Stabilizing Tail Fins (60° radial spacing)
                            if u > 0.075:
                                sweep_p = (0.138 - u) / (0.138 - 0.075)
                                r_fin_env = r_hub + (r_fin_tip - r_hub) * (sweep_p ** 0.90)
                            elif u >= 0.022:
                                r_fin_env = r_fin_tip
                            else:
                                trail_p = (u - 0.012) / 0.010
                                r_fin_env = r_hub + (r_fin_tip - r_hub) * max(0.0, trail_p)

                            if r <= r_fin_env:
                                span_frac = max(0.0, min(1.0, (r - dart_r) / max(1e-6, r_fin_tip - dart_r)))
                                fin_half_thk = max(p_spacing * 0.72, dart_r * 0.15 * (1.0 - 0.25 * span_frac))
                                for cos_a, sin_a in apfsds_fin_cs:
                                    d_rad = y_trans * cos_a + z_trans * sin_a
                                    if d_rad > 0.0:
                                        d_perp = abs(-y_trans * sin_a + z_trans * cos_a)
                                        if d_perp <= fin_half_thk:
                                            in_projectile = True
                                            mat_curr = MAT_AL
                                            break

                    elif u <= 0.360:
                        # Rear smooth long-rod penetrator shaft
                        if r <= dart_r:
                            in_projectile = True
                            mat_curr = apfsds_core_mat

                    elif u <= 0.640:
                        # Central Sabot Buttress Driving Grooves & Obturator Shear Band
                        if u < 0.380:
                            ramp = (u - 0.360) / 0.020
                            r_sabot = dart_r * (1.0 + 0.13 * ramp)
                        elif u > 0.620:
                            ramp = (0.640 - u) / 0.020
                            r_sabot = dart_r * (1.0 + 0.13 * ramp)
                        elif 0.482 <= u <= 0.518:
                            r_sabot = dart_r * 1.16  # Central obturator / driving collar ring
                        else:
                            # Buttress thread serration lands
                            wave = 0.5 + 0.5 * math.sin(((u - 0.380) / 0.030) * 2.0 * math.pi)
                            r_sabot = dart_r * (1.05 + 0.09 * wave)

                        if r <= r_sabot:
                            in_projectile = True
                            # Ensure a continuous 360-deg outer collar skin (>= 1 particle thick) so core
                            # does not poke jaggedly through Cartesian axis planes on the sabot/obturator band
                            r_skin_inner = max(dart_r * 0.65, r_sabot - p_spacing * 1.15)
                            if r <= r_skin_inner:
                                mat_curr = apfsds_core_mat
                            elif 0.482 <= u <= 0.518:
                                mat_curr = MAT_COPPER  # Copper/brass obturator seal band
                            else:
                                mat_curr = MAT_AL      # Aluminum sabot buttress interface threads

                    elif u <= 0.840:
                        # Forward smooth long-rod penetrator shaft
                        if r <= dart_r:
                            in_projectile = True
                            mat_curr = apfsds_core_mat

                    elif u <= 1.000:
                        # Sleek Pointed APFSDS Conical Nose (Hardened Core + Tapered Ballistic Cap)
                        p_nose = (u - 0.840) / 0.160  # 0.0 at shoulder -> 1.0 at needle tip
                        # Smooth continuous taper all the way to a sharp needle point (r -> 0 at tip!)
                        r_outer_nose = dart_r * max(0.0, 1.0 - (p_nose ** 1.05))
                        r_core_nose = dart_r * max(0.0, 0.96 * (1.0 - (p_nose / 0.90)))

                        if r <= r_outer_nose or (p_nose >= 0.96 and r <= p_spacing * 0.55):
                            in_projectile = True
                            if u <= 0.905 and r <= r_core_nose:
                                mat_curr = apfsds_core_mat  # Forward penetrator taper
                            elif u <= 0.965 and r <= max(p_spacing * 0.65, r_core_nose):
                                mat_curr = MAT_TUNGSTEN if apfsds_core_mat == MAT_DU else apfsds_core_mat
                            else:
                                mat_curr = MAT_AL        # Sleek pointed aluminum ballistic windscreen

                    if in_projectile:
                        if mat_curr in (MAT_DU, MAT_TUNGSTEN, MAT_WC, MAT_PROJECTILE_STEEL):
                            f_mode = SUBCALIBRE_CORE
                        elif mat_curr in (MAT_AL, MAT_COPPER):
                            f_mode = SACRIFICIAL_JACKET

                # =========================================================================
                # 2. HEAT: Munroe-Neumann Conical Shaped Charge (Authentic v7.2.3 + RPG-7 / Panzerfaust Bulbous Profiles)
                # =========================================================================
                elif shell_type == SHELL_HEAT:
                    is_rpg = ("RPG" in pname_up) or ("PG-7" in pname_up) or ("PG7" in pname_up)
                    is_pzf = "PANZERFAUST" in pname_up or "PZF" in pname_up
                    if is_rpg:
                        # Iconic PG-7VL RPG-7 silhouette: narrow 40mm tail motor -> bulbous 93mm warhead -> ogive -> piezo probe
                        tail_end = length_m * 0.34
                        body_end = length_m * 0.66
                        ogive_end = length_m * 0.88
                        if x_axial < tail_end:
                            core_r = radius_m * 0.43
                        elif x_axial <= body_end:
                            u_b = (x_axial - tail_end) / max(1e-6, body_end - tail_end)
                            core_r = radius_m * (0.43 + 0.57 * min(1.0, u_b / 0.28))
                        elif x_axial <= ogive_end:
                            prog = (x_axial - body_end) / max(1e-6, ogive_end - body_end)
                            core_r = radius_m * (1.0 - 0.82 * (prog ** 1.15))
                        else:
                            core_r = radius_m * (0.20 if x_axial >= length_m * 0.95 else 0.13)
                        base_length = body_end
                        x_apex = tail_end + (body_end - tail_end) * 0.25
                        x_base = body_end * 0.96
                    elif is_pzf:
                        # Iconic Panzerfaust 60 silhouette: slender tail shaft -> oversized 149mm bulbous drum -> conical nose
                        tail_end = length_m * 0.38
                        body_end = length_m * 0.68
                        ogive_end = length_m * 0.93
                        if x_axial < tail_end:
                            core_r = radius_m * 0.22
                        elif x_axial <= body_end:
                            u_b = (x_axial - tail_end) / max(1e-6, body_end - tail_end)
                            core_r = radius_m * (0.22 + 0.78 * min(1.0, u_b / 0.22))
                        elif x_axial <= ogive_end:
                            prog = (x_axial - body_end) / max(1e-6, ogive_end - body_end)
                            core_r = radius_m * (1.0 - 0.80 * prog)
                        else:
                            core_r = radius_m * 0.22
                        base_length = body_end
                        x_apex = tail_end + (body_end - tail_end) * 0.22
                        x_base = body_end * 0.95
                    else:
                        base_length = length_m * 0.65  # Main cylindrical charge body
                        if x_axial <= base_length:
                            core_r = radius_m
                        elif x_axial <= length_m * 0.86:
                            prog = (x_axial - base_length) / (length_m * 0.86 - base_length + 1e-9)
                            core_r = radius_m * (1.0 - 0.60 * (prog**1.2))
                        else:
                            core_r = radius_m * (0.20 if x_axial >= length_m * 0.95 else 0.12)
                        x_apex = base_length * 0.20
                        x_base = base_length * 0.80

                    if r <= core_r:
                        he_rear_x = length_m * (0.34 if is_rpg else (0.38 if is_pzf else 0.0))
                        if (is_rpg or is_pzf) and x_axial < he_rear_x:
                            # Narrow rocket motor tube / tail boom (decoupled Field 2)
                            in_projectile = True
                            mat_curr = MAT_AL if is_rpg else MAT_SOFT_STEEL
                            f_mode = SACRIFICIAL_JACKET
                        else:
                            # V9.2.6 Rear confinement tamper wall sits right behind the warhead cavity (he_rear_x),
                            # and casing/collar/probe are decoupled into Field 2 (SACRIFICIAL_JACKET / THIN_WINDSCREEN)
                            # so they NEVER drag or block the forming copper jet in Field 1!
                            is_rear_casing = (x_axial < he_rear_x + max(p_spacing * 2.5, length_m * 0.03)) or (x_axial <= x_base and r > core_r * 0.84)
                            # Forward thin-walled aluminium aerodynamic windshield / standoff collar
                            is_forward_al_shell = (x_axial > x_base and x_axial <= length_m * 0.88 and r > core_r * 0.78)
                            # Hollow thin-walled standoff probe tube (open centerline so jet exits unimpeded!)
                            t_probe = max(p_spacing * 1.15, core_r * 0.32)
                            is_probe_shaft = (x_axial > length_m * 0.88 and x_axial < length_m * 0.95 and r >= core_r - t_probe)
                            is_nose_fuze = (x_axial >= length_m * 0.95)

                            if is_rear_casing:
                                in_projectile = True
                                mat_curr = MAT_PROJECTILE_STEEL
                                f_mode = SACRIFICIAL_JACKET
                            elif is_forward_al_shell or is_probe_shaft:
                                in_projectile = True
                                mat_curr = MAT_AL
                                f_mode = THIN_WINDSCREEN
                            elif is_nose_fuze:
                                in_projectile = True
                                mat_curr = MAT_FUZE
                                curr_delay = 0.0
                                f_mode = FUZE_CONTACT
                            elif x_axial < x_apex:
                                in_projectile = True
                                mat_curr = MAT_EXPLOSIVE
                            elif x_axial <= x_base:
                                cone_prog = (x_axial - x_apex) / max(1e-5, x_base - x_apex)
                                r_cone = radius_m * 0.80 * cone_prog
                                thk = max(p_spacing * 2.1, radius_m * 0.14)
                                if r > r_cone:
                                    in_projectile = True
                                    mat_curr = MAT_EXPLOSIVE
                                elif r >= max(0.0, r_cone - thk):
                                    in_projectile = True
                                    mat_curr = MAT_COPPER
                                    f_mode = LINER_CONE
                                    curr_delay = float(cone_prog)
                                else:
                                    in_projectile = False  # Hollow forward cavity inside cone for unimpeded jet focus
                            else:
                                in_projectile = False  # Hollow standoff chamber & open probe centerline!

                        # Base booster slave detonator (placed right at the rear of the HE charge,
                        # NOT at the far end of the empty RPG-7 / Panzerfaust tail boom!)
                        if in_projectile and (he_rear_x <= x_axial < he_rear_x + max(p_spacing * 3.0, length_m * 0.08)) and r < radius_m * 0.40:
                            mat_curr = MAT_FUZE
                            curr_delay = 0.0
                            f_mode = FUZE_TIME_DELAY

                # =========================================================================
                # 3. APCR & APCR_HOLLOW: Authentic German WWII PzGr 40 Waisted Spool & Tungsten Core
                # =========================================================================
                elif shell_type in [SHELL_APCR, SHELL_APCR_HOLLOW]:
                    # Authentic German WWII Panzergranate 40 (PzGr 40) Spool / Reel Silhouette:
                    if x_axial <= length_m * 0.22:
                        core_r = radius_m
                    elif x_axial <= length_m * 0.27:
                        prog = (x_axial - length_m * 0.22) / (length_m * 0.05 + 1e-9)
                        core_r = radius_m * (1.0 - 0.32 * prog)
                    elif x_axial <= length_m * 0.42:
                        core_r = radius_m * 0.68  # Narrow waist
                    elif x_axial <= length_m * 0.47:
                        prog = (x_axial - length_m * 0.42) / (length_m * 0.05 + 1e-9)
                        core_r = radius_m * (0.68 + 0.32 * prog)
                    elif x_axial <= length_m * 0.52:
                        core_r = radius_m  # Upper bourrelet
                    else:
                        tip_prog = (x_axial - length_m * 0.52) / (length_m * 0.48 + 1e-9)
                        core_r = radius_m * (1.0 - (tip_prog**1.1))

                    if r <= core_r:
                        is_base_cavity = (x_axial < length_m * 0.04 and radius_m * 0.25 < r < radius_m * 0.85)
                        if is_base_cavity:
                            in_projectile = False  # Recessed base dish cavity
                        else:
                            core_max_r = radius_m * 0.45
                            x_core_base = length_m * 0.22
                            x_core_shoulder = length_m * 0.60
                            x_core_tip = length_m * 0.84

                            is_in_subcaliber_core = False
                            if x_axial >= x_core_base and x_axial <= x_core_tip:
                                if x_axial <= x_core_shoulder:
                                    is_in_subcaliber_core = (r <= core_max_r)
                                else:
                                    c_prog = (x_axial - x_core_shoulder) / (x_core_tip - x_core_shoulder + 1e-9)
                                    r_c_tip = max(p_spacing * 1.25, core_max_r * (1.0 - 0.82 * (c_prog**1.35)))
                                    is_in_subcaliber_core = (r <= r_c_tip)

                            if is_in_subcaliber_core:
                                in_projectile = True
                                mat_curr = explicit_core_mat if explicit_core_mat is not None else MAT_WC
                                f_mode = SUBCALIBRE_CORE  # Primary penetrator core (Field c)
                            elif x_axial >= length_m * 0.08 and x_axial <= length_m * 0.18 and r > radius_m * 0.86:
                                in_projectile = True
                                mat_curr = MAT_COPPER     # Authentic copper driving band
                                f_mode = SACRIFICIAL_JACKET
                            elif x_axial > length_m * 0.52:
                                # V9.2.4 Authentic hollow thin-walled ballistic windshield (crushes cleanly on impact!)
                                t_skin = max(p_spacing * 1.15, radius_m * 0.04)
                                if r >= core_r - t_skin:
                                    in_projectile = True
                                    mat_curr = MAT_SOFT_STEEL if shell_type == SHELL_APCR_HOLLOW else MAT_AL
                                    f_mode = THIN_WINDSCREEN
                                elif x_axial <= length_m * 0.56:
                                    in_projectile = True
                                    mat_curr = MAT_AL
                                    f_mode = SACRIFICIAL_JACKET
                                else:
                                    in_projectile = False  # Authentic hollow air cavity inside ballistic nose cone!
                            elif x_axial < x_core_base and r <= radius_m * 0.22 and x_axial <= length_m * 0.14:
                                in_projectile = True
                                mat_curr = MAT_SOFT_STEEL  # Threaded base tracer plug
                                f_mode = SACRIFICIAL_JACKET
                            else:
                                in_projectile = True
                                mat_curr = MAT_AL          # Lightweight Aluminum/Elektron alloy carrier spool body
                                f_mode = SACRIFICIAL_JACKET

                # =========================================================================
                # 3B. HVAP: Authentic US WWII M93 / T4 High-Velocity Armor-Piercing
                # Full-calibre streamlined aluminum body & windshield + heavy WC penetrator core
                # =========================================================================
                elif shell_type == SHELL_HVAP:
                    if x_axial <= length_m * 0.06:
                        # Slight boattail base taper (0.90*R -> 1.00*R)
                        prog = x_axial / max(1e-9, length_m * 0.06)
                        core_r = radius_m * (0.90 + 0.10 * prog)
                    elif x_axial <= length_m * 0.48:
                        # Full-calibre cylindrical lightweight aluminum carrier body
                        core_r = radius_m
                    else:
                        # Sleek conical/ogival aluminum ballistic windshield (0.48*L -> 1.00*L)
                        tip_prog = (x_axial - length_m * 0.48) / (length_m * 0.52 + 1e-9)
                        core_r = radius_m * (1.0 - (tip_prog ** 1.12))

                    if r <= core_r:
                        core_max_r = radius_m * 0.48  # ~36.6mm (1.44 in) WC core inside 76.2mm M93 carrier
                        x_core_base = length_m * 0.16
                        x_core_shoulder = length_m * 0.62
                        x_core_tip = length_m * 0.86

                        is_in_subcaliber_core = False
                        if x_axial >= x_core_base and x_axial <= x_core_tip:
                            if x_axial <= x_core_shoulder:
                                is_in_subcaliber_core = (r <= core_max_r)
                            else:
                                c_prog = (x_axial - x_core_shoulder) / (x_core_tip - x_core_shoulder + 1e-9)
                                r_c_tip = max(p_spacing * 1.25, core_max_r * (1.0 - 0.84 * (c_prog ** 1.30)))
                                is_in_subcaliber_core = (r <= r_c_tip)

                        if is_in_subcaliber_core:
                            in_projectile = True
                            mat_curr = explicit_core_mat if explicit_core_mat is not None else MAT_WC
                            f_mode = SUBCALIBRE_CORE   # Primary penetrator core (Field c)
                        elif x_axial >= length_m * 0.08 and x_axial <= length_m * 0.18 and r > radius_m * 0.86:
                            in_projectile = True
                            mat_curr = MAT_COPPER      # Gilding-metal / copper rotating driving band
                            f_mode = SACRIFICIAL_JACKET
                        elif x_axial <= length_m * 0.14 and r <= radius_m * 0.22:
                            in_projectile = True
                            mat_curr = MAT_SOFT_STEEL  # Base tracer assembly plug (M93 HVAP-T)
                            f_mode = SACRIFICIAL_JACKET
                        elif x_axial > length_m * 0.50:
                            # V9.2.4 Authentic M93 HVAP hollow thin-walled aluminum ballistic windshield
                            # (crushes cleanly as THIN_WINDSCREEN instead of acting like a solid 520 MPa Al bumper!)
                            t_skin = max(p_spacing * 1.15, radius_m * 0.045)
                            if r >= core_r - t_skin:
                                in_projectile = True
                                mat_curr = MAT_AL
                                f_mode = THIN_WINDSCREEN
                            elif x_axial <= length_m * 0.56:
                                in_projectile = True
                                mat_curr = MAT_AL
                                f_mode = SACRIFICIAL_JACKET
                            else:
                                in_projectile = False  # Authentic hollow air chamber inside aluminum windshield!
                        else:
                            in_projectile = True
                            mat_curr = MAT_AL          # Forged aluminum carrier body around core base
                            f_mode = SACRIFICIAL_JACKET

                # =========================================================================
                # 4. APCBC: Solid Shot Armour-Piercing Capped Ballistic-Capped (v8.10)
                # =========================================================================
                elif shell_type == SHELL_APCBC:
                    if x_axial <= length_m * 0.54:
                        core_r = radius_m
                    else:
                        tip_prog = (x_axial - length_m * 0.54) / (length_m * 0.46 + 1e-9)
                        core_r = radius_m * (1.0 - (tip_prog**1.1))

                    if r <= core_r:
                        is_driving_band = (x_axial >= length_m * 0.06 and x_axial <= length_m * 0.16 and r > max(radius_m * 0.92, radius_m - p_spacing * 1.15))
                        is_tracer_plug = (x_axial >= length_m * 0.02 and x_axial <= length_m * 0.10 and r <= radius_m * 0.18)

                        # High-strength projectile steel body ogive under cap
                        x_body_ogive_start = length_m * 0.36
                        x_body_tip = length_m * 0.62
                        body_prog = max(0.0, (x_axial - x_body_ogive_start) / (x_body_tip - x_body_ogive_start + 1e-9))
                        r_body = radius_m if x_axial <= x_body_ogive_start else radius_m * math.sqrt(max(0.0, 1.0 - min(1.0, body_prog)**2))
                        is_in_steel_body = (x_axial <= x_body_tip and r <= r_body)

                        # Soft Steel Penetrative Cap (authentic ~13% L blunt-shouldered FHA cushion & slope bite)
                        x_pcap_start = length_m * 0.44
                        x_pcap_shoulder = length_m * 0.56
                        x_pcap_tip = length_m * 0.75
                        if x_axial <= x_pcap_shoulder:
                            r_pcap = radius_m
                        else:
                            pcap_prog = (x_axial - x_pcap_shoulder) / (x_pcap_tip - x_pcap_shoulder + 1e-9)
                            r_pcap = radius_m * (1.0 - 0.55 * (pcap_prog**1.3))
                        is_in_pcap = (x_axial >= x_pcap_start and x_axial <= x_pcap_tip and r <= r_pcap and not is_in_steel_body)

                        # Hollow Stamped Sheet-Steel Ballistic Windscreen (1.5mm sheet metal; shatters on contact)
                        t_bcap = max(p_spacing * 1.15, radius_m * 0.035)
                        is_bcap_skin = (x_axial > length_m * 0.54 and r >= core_r - t_bcap)

                        if is_driving_band:
                            in_projectile = True
                            mat_curr = MAT_COPPER
                            f_mode = SACRIFICIAL_JACKET
                        elif is_tracer_plug:
                            in_projectile = True
                            mat_curr = MAT_SOFT_STEEL
                            f_mode = SACRIFICIAL_JACKET
                        elif is_in_steel_body:
                            in_projectile = True
                            mat_curr = MAT_PROJECTILE_STEEL
                        elif is_in_pcap:
                            in_projectile = True
                            mat_curr = MAT_SOFT_STEEL
                            f_mode = SACRIFICIAL_JACKET
                        elif is_bcap_skin:
                            in_projectile = True
                            mat_curr = MAT_SOFT_STEEL  # Stamped mild sheet-metal ballistic windscreen
                            f_mode = THIN_WINDSCREEN
                        else:
                            in_projectile = False  # Hollow internal cavity inside windscreen!

                # =========================================================================
                # 5. APHECBC: German PzGr 39 / US M62A1 Architecture (Filler + Delay Fuze + Caps)
                # =========================================================================
                elif shell_type == SHELL_APHECBC:
                    if x_axial <= length_m * 0.54:
                        core_r = radius_m
                    else:
                        tip_prog = (x_axial - length_m * 0.54) / (length_m * 0.46 + 1e-9)
                        core_r = radius_m * (1.0 - (tip_prog**1.1))

                    if r <= core_r:
                        is_base_fuze = (x_axial >= length_m * 0.02 and x_axial <= length_m * 0.10 and r <= radius_m * 0.22)
                        if aphe_cav is not None and aphe_cav["r_cav_m"] > 0.0:
                            cav_x0 = aphe_cav["x_start_m"]
                            cav_x1 = aphe_cav["x_end_m"]
                            cav_r0 = aphe_cav["r_cav_m"]
                            cav_prog = max(0.0, (x_axial - cav_x0) / (max(1e-6, cav_x1 - cav_x0)))
                            is_explosive_cavity = (
                                (x_axial >= cav_x0) and (x_axial <= cav_x1) and
                                (r <= cav_r0 * math.sqrt(max(0.0, 1.0 - 0.85 * cav_prog)))
                            )
                        else:
                            is_explosive_cavity = False

                        is_driving_band = (x_axial >= length_m * 0.06 and x_axial <= length_m * 0.16 and r > max(radius_m * 0.92, radius_m - p_spacing * 1.15))

                        # High-strength projectile steel body ogive under cap
                        x_body_ogive_start = length_m * 0.36
                        x_body_tip = length_m * 0.62
                        body_prog = max(0.0, (x_axial - x_body_ogive_start) / (x_body_tip - x_body_ogive_start + 1e-9))
                        r_body = radius_m if x_axial <= x_body_ogive_start else radius_m * math.sqrt(max(0.0, 1.0 - min(1.0, body_prog)**2))
                        is_in_steel_body = (x_axial <= x_body_tip and r <= r_body)

                        # Soft Steel Penetrative Cap (authentic ~13% L blunt-shouldered FHA cushion & slope bite)
                        x_pcap_start = length_m * 0.44
                        x_pcap_shoulder = length_m * 0.56
                        x_pcap_tip = length_m * 0.75
                        if x_axial <= x_pcap_shoulder:
                            r_pcap = radius_m
                        else:
                            pcap_prog = (x_axial - x_pcap_shoulder) / (x_pcap_tip - x_pcap_shoulder + 1e-9)
                            r_pcap = radius_m * (1.0 - 0.55 * (pcap_prog**1.3))
                        is_in_pcap = (x_axial >= x_pcap_start and x_axial <= x_pcap_tip and r <= r_pcap and not is_in_steel_body)

                        # Hollow Stamped Sheet-Steel Ballistic Windscreen
                        t_bcap = max(p_spacing * 1.15, radius_m * 0.035)
                        is_bcap_skin = (x_axial > length_m * 0.54 and r >= core_r - t_bcap)

                        if is_base_fuze:
                            in_projectile = True
                            mat_curr = MAT_FUZE
                            f_mode = FUZE_TIME_DELAY
                            curr_delay = default_fuze_delay
                        elif is_explosive_cavity:
                            in_projectile = True
                            mat_curr = MAT_EXPLOSIVE
                            f_mode = FUZE_TIME_DELAY
                            curr_delay = default_fuze_delay
                        elif is_driving_band:
                            in_projectile = True
                            mat_curr = MAT_COPPER
                            f_mode = SACRIFICIAL_JACKET
                        elif is_in_steel_body:
                            in_projectile = True
                            mat_curr = MAT_PROJECTILE_STEEL
                        elif is_in_pcap:
                            in_projectile = True
                            mat_curr = MAT_SOFT_STEEL
                            f_mode = SACRIFICIAL_JACKET
                        elif is_bcap_skin:
                            in_projectile = True
                            mat_curr = MAT_SOFT_STEEL  # Stamped mild sheet-metal ballistic windscreen
                            f_mode = THIN_WINDSCREEN
                        else:
                            in_projectile = False  # Hollow internal chamber inside windscreen!

                # =========================================================================
                # 5b. SAPHECBC: Naval Semi-Armor-Piercing CBC (e.g. SU-100Y 130mm PB-46A)
                # =========================================================================
                elif shell_type == SHELL_SAPHECBC:
                    if x_axial <= length_m * 0.54:
                        core_r = radius_m
                    else:
                        tip_prog = (x_axial - length_m * 0.54) / (length_m * 0.46 + 1e-9)
                        core_r = radius_m * (1.0 - (tip_prog**1.1))

                    if r <= core_r:
                        is_base_fuze = (x_axial >= length_m * 0.02 and x_axial <= length_m * 0.10 and r <= radius_m * 0.22)
                        if aphe_cav is not None and aphe_cav["r_cav_m"] > 0.0:
                            cav_x0 = aphe_cav["x_start_m"]
                            cav_x1 = aphe_cav["x_end_m"]
                            cav_r0 = aphe_cav["r_cav_m"]
                            cav_prog = max(0.0, (x_axial - cav_x0) / (max(1e-6, cav_x1 - cav_x0)))
                            is_explosive_cavity = (
                                (x_axial >= cav_x0) and (x_axial <= cav_x1) and
                                (r <= cav_r0 * math.sqrt(max(0.0, 1.0 - 0.70 * cav_prog)))
                            )
                        else:
                            is_explosive_cavity = False

                        is_driving_band = (x_axial >= length_m * 0.06 and x_axial <= length_m * 0.16 and r > max(radius_m * 0.92, radius_m - p_spacing * 1.15))

                        # Thinner-walled elongated naval SAP steel body ogive under forged cap
                        x_body_ogive_start = length_m * 0.44
                        x_body_tip = length_m * 0.68
                        body_prog = max(0.0, (x_axial - x_body_ogive_start) / (x_body_tip - x_body_ogive_start + 1e-9))
                        r_body = radius_m if x_axial <= x_body_ogive_start else radius_m * math.sqrt(max(0.0, 1.0 - min(1.0, body_prog)**2))
                        is_in_steel_body = (x_axial <= x_body_tip and r <= r_body)

                        # Soft Steel Forged AP Cap
                        x_pcap_start = length_m * 0.50
                        x_pcap_shoulder = length_m * 0.60
                        x_pcap_tip = length_m * 0.78
                        if x_axial <= x_pcap_shoulder:
                            r_pcap = radius_m
                        else:
                            pcap_prog = (x_axial - x_pcap_shoulder) / (x_pcap_tip - x_pcap_shoulder + 1e-9)
                            r_pcap = radius_m * (1.0 - 0.55 * (pcap_prog**1.3))
                        is_in_pcap = (x_axial >= x_pcap_start and x_axial <= x_pcap_tip and r <= r_pcap and not is_in_steel_body)

                        # Hollow Stamped Sheet-Steel Ballistic Windscreen
                        t_bcap = max(p_spacing * 1.15, radius_m * 0.035)
                        is_bcap_skin = (x_axial > length_m * 0.54 and r >= core_r - t_bcap)

                        if is_base_fuze:
                            in_projectile = True
                            mat_curr = MAT_FUZE
                            f_mode = FUZE_TIME_DELAY
                            curr_delay = default_fuze_delay
                        elif is_explosive_cavity:
                            in_projectile = True
                            mat_curr = MAT_EXPLOSIVE
                            f_mode = FUZE_TIME_DELAY
                            curr_delay = default_fuze_delay
                        elif is_driving_band:
                            in_projectile = True
                            mat_curr = MAT_COPPER
                            f_mode = SACRIFICIAL_JACKET
                        elif is_in_steel_body:
                            in_projectile = True
                            mat_curr = MAT_PROJECTILE_STEEL
                        elif is_in_pcap:
                            in_projectile = True
                            mat_curr = MAT_SOFT_STEEL
                            f_mode = SACRIFICIAL_JACKET
                        elif is_bcap_skin:
                            in_projectile = True
                            mat_curr = MAT_SOFT_STEEL
                            f_mode = THIN_WINDSCREEN
                        else:
                            in_projectile = False

                # =========================================================================
                # 6. APC: Armour-Piercing Capped (without Ballistic Cap) (v8.10)
                # =========================================================================
                elif shell_type == SHELL_APC:
                    if x_axial <= length_m * 0.55:
                        core_r = radius_m
                    elif x_axial <= length_m * 0.75:
                        prog = (x_axial - length_m * 0.55) / (length_m * 0.20 + 1e-9)
                        core_r = radius_m * (1.0 - 0.08 * (prog**1.2))
                    else:
                        prog = (x_axial - length_m * 0.75) / (length_m * 0.25 + 1e-9)
                        core_r = radius_m * 0.92 * math.sqrt(max(0.0, 1.0 - prog**2))

                    if r <= core_r:
                        is_driving_band = (x_axial >= length_m * 0.08 and x_axial <= length_m * 0.18 and r > max(radius_m * 0.92, radius_m - p_spacing * 1.15))
                        is_tracer_plug = (x_axial >= length_m * 0.03 and x_axial <= length_m * 0.12 and r <= radius_m * 0.20)

                        x_body_ogive_start = length_m * 0.55
                        x_body_tip = length_m * 0.92
                        body_prog = max(0.0, (x_axial - x_body_ogive_start) / (x_body_tip - x_body_ogive_start + 1e-9))
                        r_body = radius_m if x_axial <= x_body_ogive_start else radius_m * math.sqrt(max(0.0, 1.0 - min(1.0, body_prog)**2))
                        is_in_steel_body = (x_axial <= x_body_tip and r <= r_body)

                        is_in_pcap = (x_axial >= length_m * 0.65 and not is_in_steel_body)

                        in_projectile = True
                        if is_driving_band:
                            mat_curr = MAT_COPPER
                            f_mode = SACRIFICIAL_JACKET
                        elif is_tracer_plug:
                            mat_curr = MAT_SOFT_STEEL
                            f_mode = SACRIFICIAL_JACKET
                        elif is_in_steel_body:
                            mat_curr = MAT_PROJECTILE_STEEL
                        elif is_in_pcap:
                            mat_curr = MAT_SOFT_STEEL
                            f_mode = SACRIFICIAL_JACKET
                        else:
                            mat_curr = MAT_PROJECTILE_STEEL

                # =========================================================================
                # 7. APHE: Standard Armour-Piercing High Explosive (v7.2.3)
                # =========================================================================
                elif shell_type == SHELL_APHE:
                    head_len = length_m * 0.45
                    body_len = length_m - head_len
                    if x_axial <= body_len:
                        core_r = radius_m
                    else:
                        dx = x_axial - body_len
                        core_r = radius_m * (1.0 - (dx / (head_len + 1e-9))**2)

                    if r <= core_r:
                        if aphe_cav is not None and aphe_cav["r_cav_m"] > 0.0:
                            cav_x0 = aphe_cav["x_start_m"]
                            cav_x1 = aphe_cav["x_end_m"]
                            cav_r0 = aphe_cav["r_cav_m"]
                            cav_prog = max(0.0, (x_axial - cav_x0) / (max(1e-6, cav_x1 - cav_x0)))
                            is_cavity = (
                                (x_axial >= cav_x0) and (x_axial <= cav_x1) and
                                (r <= cav_r0 * math.sqrt(max(0.0, 1.0 - 0.75 * cav_prog)))
                            )
                        else:
                            is_cavity = False
                        is_driving_band = (x_axial >= length_m * 0.08 and x_axial <= length_m * 0.18 and r > max(radius_m * 0.92, radius_m - p_spacing * 1.15))

                        in_projectile = True
                        if is_cavity:
                            mat_curr = MAT_EXPLOSIVE
                            f_mode = FUZE_TIME_DELAY
                            curr_delay = default_fuze_delay
                        elif is_driving_band:
                            mat_curr = MAT_COPPER
                            f_mode = SACRIFICIAL_JACKET
                        else:
                            mat_curr = MAT_PROJECTILE_STEEL

                        # V9.2.5 Guaranteed fuze-to-cavity contact across all presets (balanced -> precision)
                        if x_axial >= length_m * 0.01 and x_axial <= max(spacing * 3.0, length_m * 0.09) and r < radius_m * 0.32:
                            mat_curr = MAT_FUZE
                            f_mode = FUZE_TIME_DELAY
                            curr_delay = default_fuze_delay

                # =========================================================================
                # 8. HESH: High-Explosive Squash Head (v7.2.3)
                # =========================================================================
                elif shell_type == SHELL_HESH:
                    if x_axial <= length_m * 0.70:
                        core_r = radius_m
                    else:
                        prog = (x_axial - length_m * 0.70) / (length_m * 0.30 + 1e-9)
                        core_r = radius_m * math.sqrt(max(0.0, 1.0 - prog**2))

                    if r <= core_r:
                        in_projectile = True
                        # Authentic thin-walled sheet-steel canister (allows plastic explosive pat to squash flat)
                        t_wall = max(spacing * 1.15, radius_m * 0.08)
                        is_casing = (r > core_r - t_wall) or (x_axial >= length_m - t_wall * 1.2)
                        is_base_plug = (x_axial < max(spacing * 3.0, length_m * 0.06))

                        if is_base_plug:
                            if r < radius_m * 0.45:
                                mat_curr = MAT_FUZE
                                f_mode = FUZE_INERTIAL_DECEL
                                curr_delay = default_fuze_delay
                            else:
                                mat_curr = MAT_PROJECTILE_STEEL
                        elif is_casing:
                            mat_curr = MAT_SOFT_STEEL  # Thin ductile sheet-steel canister & nose cap
                        else:
                            mat_curr = MAT_EXPLOSIVE   # Plastic explosive filler extending into nose ogive
                            f_mode = HESH_PLASTIC_HE

                # =========================================================================
                # 9. HE: High-Explosive Fragmentation Artillery (v9.1.0 Authentic Anatomy)
                # Matches real QF HE cutaway: Nose Percussion Fuze -> Exploder/Booster ->
                # TNT/RDX Main Bursting Charge -> Copper Driving Band -> Solid Steel Base + Inert Tracer
                # =========================================================================
                elif shell_type == SHELL_HE:
                    head_len = length_m * 0.44
                    body_len = length_m - head_len
                    bt_len = length_m * 0.10
                    if x_axial < bt_len:
                        # Subtle boat-tail taper (0.88R -> 1.0R)
                        core_r = radius_m * (0.88 + 0.12 * (x_axial / (bt_len + 1e-9)))
                    elif x_axial <= body_len:
                        core_r = radius_m
                    else:
                        dx = x_axial - body_len
                        core_r = radius_m * (1.0 - 0.88 * ((dx / (head_len + 1e-9)) ** 1.85))

                    if r <= core_r:
                        in_projectile = True
                        base_thk = max(spacing * 2.0, length_m * 0.14)
                        fuze_start = length_m - head_len * 0.44
                        # 1. Nose Percussion Fuze (point-detonating impact sensor)
                        if x_axial >= fuze_start:
                            mat_curr = MAT_FUZE
                            f_mode = FUZE_CONTACT
                            curr_delay = default_fuze_delay
                        # 2. Rear inert tracer plug (visual only, f_mode = 9 inert -> never triggers!)
                        elif x_axial < length_m * 0.10 and r <= radius_m * 0.30:
                            mat_curr = MAT_FUZE
                            f_mode = 9  # Inert pyrotechnic tracer plug
                        # 3. Authentic copper driving band near rear of body
                        elif x_axial >= length_m * 0.15 and x_axial <= length_m * 0.24 and r > core_r * 0.84:
                            mat_curr = MAT_COPPER
                        # 4. Thick solid steel base & fragmentation wall vs TNT/RDX bursting cavity
                        elif x_axial < base_thk or r > core_r * 0.72:
                            mat_curr = MAT_PROJECTILE_STEEL
                        else:
                            mat_curr = MAT_EXPLOSIVE

                # =========================================================================
                # 10. FMJ / JHP: Copper-Jacketed Lead/Steel Core & Hollow-Point Bullets (V9.7.0)
                # =========================================================================
                elif shell_type in (SHELL_FMJ, SHELL_JHP):
                    # Spitzer rifle / heavy-MG boat-tail + ogive profile
                    if x_axial < length_m * 0.12:
                        bt = x_axial / max(1e-9, length_m * 0.12)
                        core_r = radius_m * (0.82 + 0.18 * bt)
                    elif x_axial <= length_m * 0.48:
                        core_r = radius_m
                    else:
                        og = (x_axial - length_m * 0.48) / max(1e-9, length_m * 0.52)
                        if shell_type == SHELL_JHP:
                            core_r = radius_m * max(0.38, 1.0 - 0.62 * (og ** 1.45))
                        else:
                            core_r = radius_m * max(0.0, 1.0 - (og ** 1.65))

                    if r <= core_r:
                        # Hollow-point conical nose cavity (expands & mushrooms dramatically in Ballistic Gel!)
                        is_hp_cav = (shell_type == SHELL_JHP) and (x_axial >= length_m * 0.72) and (r <= core_r * 0.56)
                        if not is_hp_cav:
                            in_projectile = True
                            jkt_thk = max(1.05 * p_spacing, 0.18 * radius_m)
                            is_jacket = (r >= core_r - jkt_thk) or (shell_type == SHELL_FMJ and x_axial >= length_m * 0.88)
                            if is_jacket:
                                mat_curr = MAT_COPPER
                                f_mode = SACRIFICIAL_JACKET  # Field 2: authentic copper jacket peeling/stripping!
                            else:
                                mat_curr = explicit_core_mat if explicit_core_mat is not None else MAT_LEAD
                                f_mode = SUBCALIBRE_CORE     # Field 1: primary dense core

                # =========================================================================
                # 11. AP: Standard Solid Shot Kinetic Projectile (v7.2.3)
                # =========================================================================
                else:
                    head_len = length_m * 0.45
                    body_len = length_m - head_len
                    if x_axial <= body_len:
                        core_r = radius_m
                    else:
                        dx = x_axial - body_len
                        core_r = radius_m * (1.0 - (dx / (head_len + 1e-9))**2)

                    if r <= core_r:
                        in_projectile = True
                        if x_axial >= length_m * 0.08 and x_axial <= length_m * 0.18 and r > radius_m * 0.86:
                            mat_curr = MAT_COPPER  # Authentic copper driving band
                        else:
                            mat_curr = explicit_core_mat if explicit_core_mat is not None else MAT_PROJECTILE_STEEL

                if in_projectile:
                    rho = DENSITY_MAP.get(mat_curr, 7850.0)
                    if f_mode == THIN_WINDSCREEN:
                        # Authentic ~1.5 mm stamped sheet-metal mass so hollow windscreen has realistic low inertia
                        m_p = rho * (p_spacing ** 2) * min(p_spacing, 0.0015)
                    else:
                        m_p = rho * (p_spacing ** 3)

                    local_pt = np.array([x_axial - length_m, y_trans, z_trans], dtype=np.float32)
                    world_pt = np.array([base_x, base_y, base_z], dtype=np.float32) + rot_mat @ local_pt

                    positions.append(world_pt)
                    velocities.append(v_vec)
                    masses.append(m_p)
                    mat_ids.append(mat_curr)
                    fuze_modes.append(f_mode)
                    fuze_delays.append(curr_delay)

    if positions:
        # V8.18: Coarse-grid APHE filler guarantee + physically scaled per-particle JWL yield
        he_yield_arr = np.ones(len(positions), dtype=np.float32)
        if shell_type in (SHELL_APHECBC, SHELL_APHE, SHELL_SAPHECBC, SHELL_HE, SHELL_HESH, SHELL_HEAT):
            mat_np = np.asarray(mat_ids, dtype=np.int32)
            he_idx = np.where(mat_np == MAT_EXPLOSIVE)[0]
            if shell_type == SHELL_HEAT:
                # V9.2.6 Preset-Scaled Jet Velocity Factor stored in he_yield on LINER_CONE particles:
                # Ignored in experimental HEAT v2 (pure JWL-driven collapse, no scripted velocity scaling).
                fm_np = np.asarray(fuze_modes, dtype=np.int32)
                if str(getattr(solver, "heat_model", "v1")).lower() == "v2":
                    he_yield_arr[fm_np == LINER_CONE] = 1.0
                else:
                    is_pzf_y = ("PANZERFAUST" in pname_up) or ("PZF" in pname_up)
                    is_rpg_y = ("RPG" in pname_up) or ("PG-7" in pname_up) or ("PG7" in pname_up)
                    jet_v_scale = 0.72 if is_pzf_y else (0.88 if is_rpg_y else 1.00)
                    he_yield_arr[fm_np == LINER_CONE] = jet_v_scale

            # Coarse-grid protection: ensure tiny historic APHE fillers (e.g. 18g 75mm PzGr 39)
            # never vanish to 0 particles on FAST grids
            if aphe_cav is not None and aphe_cav["he_filler_g"] > 0.0 and len(he_idx) < 4:
                pos_np = np.asarray(positions, dtype=np.float32)
                cav_center_local = np.array([
                    0.5 * (aphe_cav["x_start_m"] + aphe_cav["x_end_m"]) - length_m,
                    0.0, 0.0
                ], dtype=np.float32)
                cav_center_world = np.array([base_x, base_y, base_z], dtype=np.float32) + rot_mat @ cav_center_local
                dists = np.linalg.norm(pos_np - cav_center_world[None, :], axis=1)
                steel_candidates = np.where(mat_np == MAT_PROJECTILE_STEEL)[0]
                if len(steel_candidates) > 0:
                    nearest = steel_candidates[np.argsort(dists[steel_candidates])[:max(1, 4 - len(he_idx))]]
                    rho_he_vox = float(he_spec["density"])
                    for idx_c in nearest:
                        mat_ids[int(idx_c)] = MAT_EXPLOSIVE
                        masses[int(idx_c)] = rho_he_vox * (p_spacing ** 3)
                        fuze_modes[int(idx_c)] = FUZE_TIME_DELAY
                        fuze_delays[int(idx_c)] = default_fuze_delay
                    mat_np = np.asarray(mat_ids, dtype=np.int32)
                    he_idx = np.where(mat_np == MAT_EXPLOSIVE)[0]

            if len(he_idx) > 0:
                # Baseline JWL_PARAMS in material_models_3d.py represents Comp B / RDX (~1.30x TNT RE)
                base_re = 1.30
                re_rel = float(he_spec["re_factor"]) / base_re
                if aphe_cav is not None and aphe_cav["he_filler_g"] > 0.0:
                    spawned_he_g = float(np.sum(np.asarray(masses, dtype=np.float64)[he_idx])) * 1000.0
                    mass_ratio = aphe_cav["he_filler_g"] / max(1.0, spawned_he_g)
                    # Blend energy conservation smoothly so coarse grids match true TNT-eq yield
                    y_scale = max(0.15, min(3.5, re_rel * (mass_ratio ** 0.75)))
                elif raw_he_g is not None and float(raw_he_g) > 0.0:
                    spawned_he_g = float(np.sum(np.asarray(masses, dtype=np.float64)[he_idx])) * 1000.0
                    mass_ratio = float(raw_he_g) / max(1.0, spawned_he_g)
                    y_scale = max(0.15, min(3.5, re_rel * (mass_ratio ** 0.75)))
                else:
                    y_scale = max(0.20, min(3.0, re_rel))
                he_yield_arr[he_idx] = y_scale
                if aphe_cav is not None:
                    print(f"        [APHE FILLER] {aphe_cav['he_filler_g']:.1f} g {he_type_key} ({aphe_cav['tnt_eq_g']:.1f} g TNT eq. | {len(he_idx)} HE pts | yield={y_scale:.2f}x | wall={aphe_cav['min_wall_mm']:.1f} mm)")

        # V9.11 Authentic Mechanical Setback APHE Base-Fuze Sensitivity [mm RHA equivalent]
        if shell_type in (SHELL_APHE, SHELL_APHECBC, SHELL_SAPHECBC):
            raw_sens = proj_dict.get("fuze_sensitivity_mm", None)
            if raw_sens is None or str(raw_sens).strip() == "":
                sens_mm = 19.0 if shell_type == SHELL_APHE else 14.0
            else:
                sens_mm = float(raw_sens)
            a_pre, dv_arm = solver.set_proj_fuze_sensitivity(proj_idx + 1, sens_mm, length_m=length_m)
            print(f"        [FUZE SETBACK] Sensitivity={sens_mm:.1f} mm RHA | a_preload={a_pre / 9.81e3:.0f}k g | dv_arm={dv_arm:.1f} m/s")

        # V9.9.0 Physics-accurate Rifled Projectile Spin (RPM):
        # Spin around projectile's own body symmetry axis through its mass-weighted COM,
        # and initialize APIC affine spin tensor C = W_spin so spin is conserved from step 1!
        spin_rpm = float(proj_dict.get("spin_rpm", 0.0) or 0.0)
        C_init_arr = None
        if abs(spin_rpm) > 1.0:
            pos_arr = np.asarray(positions, dtype=np.float32)
            vel_arr = np.asarray(velocities, dtype=np.float32)
            mass_arr = np.asarray(masses, dtype=np.float32)
            body_axis = (rot_mat @ np.array([1.0, 0.0, 0.0], dtype=np.float32)).astype(np.float32)
            ax_norm = float(np.linalg.norm(body_axis))
            if ax_norm > 1e-6:
                body_axis = body_axis / ax_norm
            else:
                body_axis = v_dir
            m_sum = float(np.sum(mass_arr))
            if m_sum > 1e-12:
                com = (np.sum(pos_arr * mass_arr[:, None], axis=0) / m_sum).astype(np.float32)
            else:
                com = np.mean(pos_arr, axis=0).astype(np.float32)
            omega_rad = float(spin_rpm) * 2.0 * math.pi / 60.0
            omega_vec = (omega_rad * body_axis).astype(np.float32)
            v_rim = abs(omega_rad) * float(outer_r)
            if v_rim > 250.0:
                print(f"        [SPIN WARN] High centrifugal rim speed {v_rim:.1f} m/s (>250 m/s) — verify RPM & calibre!")
            r_rel = pos_arr - com[None, :]
            vel_arr = vel_arr + np.cross(omega_vec[None, :], r_rel).astype(np.float32)
            velocities = vel_arr
            wx, wy, wz = float(omega_vec[0]), float(omega_vec[1]), float(omega_vec[2])
            W_spin = np.array([
                [0.0, -wz,  wy],
                [ wz, 0.0, -wx],
                [-wy,  wx, 0.0],
            ], dtype=np.float32)
            C_init_arr = np.broadcast_to(W_spin[None, :, :], (len(pos_arr), 3, 3)).copy()
            print(f"        [RIFLED SPIN] Initialized {spin_rpm:,.0f} RPM around COM body axis (v_rim={v_rim:.1f} m/s, APIC C tensor synced).")

        solver.add_particles(
            pos=positions,
            vel=velocities,
            mass=masses,
            mat_ids=mat_ids,
            is_fixed=None,
            fuze_modes=fuze_modes,
            fuze_delays=fuze_delays,
            is_proj=proj_idx + 1,
            he_yield_scales=he_yield_arr,
            C_init=C_init_arr,
        )
    return len(positions)


def resolve_cuda_venv_python(base_dir=None):
    """
    Resolves the CUDA GPU Python 3.12 interpreter and environment from `.venv` or
    `~/.gemini/antigravity/aps_cuda_venv` (outside OneDrive).
    Prefers the signed base interpreter referenced by `pyvenv.cfg` with
    `PYTHONPATH` pointing to `Lib/site-packages`, avoiding Windows
    Application Control (WinError 4551) blocks on unsigned venv trampoline stubs.
    Returns (python_exe, env_dict) or (None, None).
    """
    if base_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))

    home_dir = os.path.expanduser("~")
    candidate_dirs = [
        os.path.join(base_dir, ".venv"),
        os.path.join(home_dir, ".gemini", "antigravity", "aps_cuda_venv"),
        os.path.join(home_dir, ".aps_cuda_venv"),
    ]

    for venv_dir in candidate_dirs:
        if not os.path.isdir(venv_dir):
            continue
        venv_py = os.path.join(venv_dir, "Scripts", "python.exe")
        site_pkgs = os.path.join(venv_dir, "Lib", "site-packages")
        cfg_path = os.path.join(venv_dir, "pyvenv.cfg")

        env = os.environ.copy()
        if os.path.isdir(site_pkgs):
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = site_pkgs + (os.pathsep + existing_pp if existing_pp else "")

        if os.path.isfile(cfg_path) and os.path.isdir(site_pkgs):
            try:
                with open(cfg_path, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        if line.strip().lower().startswith("home"):
                            _, val = line.split("=", 1)
                            home_py = os.path.join(val.strip(), "python.exe")
                            if os.path.isfile(home_py):
                                return home_py, env
            except Exception:
                pass

        if os.path.isfile(venv_py):
            return venv_py, env
    return None, None


# ---------------------------------------------------------------------------
# CLI Argument Parser & Main Simulation Runner
# ---------------------------------------------------------------------------
def main():
    from crash_reporter import install_crash_reporter
    install_crash_reporter("simulator_cli")
    parser = argparse.ArgumentParser(description=f"APS Terminal Ballistics Lab V{APP_VERSION} - 3D GPU Hydrocode")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"],
                        help="Compute backend: auto, cuda (GPU), or cpu")
    parser.add_argument("--preset", type=str, default=None,
                        choices=["fast", "balanced", "hd", "ultra", "extreme", "micro", "precision"],
                        help="Resolution preset: fast (12mm), balanced (8mm), hd (5mm), ultra (3.5mm), extreme (2.5mm), micro (2.0mm), precision (1.5mm body armor)")
    parser.add_argument("--frames", type=int, default=50, help="Number of output simulation frames")
    parser.add_argument("--substeps", type=int, default=10, help="Minimum MPM CFL substeps per frame (auto-scaled up dynamically for active materials & live velocity)")
    parser.add_argument("--dt", type=float, default=2e-5, help="Time per frame in seconds (default 20 µs)")
    parser.add_argument("--spacing", type=float, default=None, help="Explicit particle resolution spacing in meters (overrides preset)")
    parser.add_argument("--config", type=str, default="armor_config_3d.json", help="Path to 3D armor configuration JSON")
    parser.add_argument("--gif", type=str, default=None, help="Optional output path for rendered animated GIF")
    parser.add_argument("--mp4", type=str, default=None, help="Optional output path for 24-bit H.264 MP4 video")
    parser.add_argument("--log-dir", type=str, default="logs_3d", help="Directory for VTK frames and CSV telemetry")
    parser.add_argument("--format", type=str, default="compressed", choices=["compressed", "vtk_gz", "vtk"],
                        help="Frame storage format: 'compressed' (.npz, 98%% smaller & 30x faster), 'vtk_gz' (gzip VTK), or 'vtk' (legacy ASCII)")
    parser.add_argument("--resume", action="store_true",
                        help="Continue simulation from the latest frame / checkpoint in --log-dir")
    parser.add_argument("--followup", action="store_true",
                        help="V8.24 Multi-Hit: keep damaged armor from latest frame and fire a fresh projectile from config")
    parser.add_argument("--hull-mounted", action="store_true",
                        help="Enable gradual hull-impedance rim anchoring on outer plate edges (prevents free-floating drift under HESH/HE blast without faking mass)")
    parser.add_argument("--he-smoke", action="store_true",
                        help="Enable late-stage HE smoke plume physics (atmospheric drag, fireball-to-smoke cooling, gentle buoyancy on expanded <50 MPa gas)")
    parser.add_argument("--microstructure", action="store_true",
                        help="Enable optional material microstructure (±12%% interior-only sub-cell jitter + 3D grain-boundary fracture toughness contrast; keeps outer plate faces flat)")
    parser.add_argument("--heat-model", type=str, default=None, choices=["v1", "v2"],
                        help="HEAT shaped-charge model override: 'v1' (default BMPT-guided) or 'v2' (experimental pure JWL-driven liner collapse)")
    parser.add_argument("--resume-frame", type=int, default=None,
                        help="Optional specific frame number in --log-dir to resume from")

    args = parser.parse_args()

    # Automatically switch to the dedicated CUDA GPU Python 3.12 virtual environment if invoked from non-GPU Python
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if args.device in ["auto", "cuda"] and not is_gpu_available():
        gpu_py, gpu_env = resolve_cuda_venv_python(base_dir)
        if gpu_py and os.path.normcase(os.path.abspath(sys.executable)) != os.path.normcase(os.path.abspath(gpu_py)):
            print(f"[GPU AUTO-SWITCH] Re-launching under CUDA GPU environment ({gpu_py})...")
            try:
                res = subprocess.run([gpu_py, os.path.abspath(__file__)] + sys.argv[1:], env=gpu_env)
                sys.exit(res.returncode)
            except OSError as e:
                print(f"[GPU AUTO-SWITCH WARN] Could not launch GPU Python ({e}). Falling back to Multi-Core CPU.")

    return run_simulation(args)

def run_simulation(args, frame_callback=None, cancel_check=None):
    """
    Executes a 3D MPM ballistics simulation in-process.
    Used by both CLI `main()` and the persistent warm CUDA worker (`cuda_worker_service.py`).
    If `frame_callback(dict)` is provided, it is invoked after Frame 0 and each simulated frame
    for live GPU OpenGL viewport streaming. If `cancel_check()` returns True, exits cleanly.
    """
    # Load centralized simulation configuration and material balancing parameters
    from material_models_3d import load_simulation_config
    sim_params = load_simulation_config()
    print(f"[SIM CONFIG] Loaded centralized simulation & material parameters v{sim_params.get('version', '8.7')}")

    # Load configuration
    cfg_path = args.config
    if not os.path.exists(cfg_path):
        candidate = os.path.join(os.path.dirname(__file__), cfg_path)
        if os.path.exists(candidate):
            cfg_path = candidate

    if os.path.exists(cfg_path):
        with open(cfg_path, "r") as f:
            cfg = json.load(f)
        print(f"[CONFIG] Loaded 3D configuration: {cfg_path}")
    else:
        print(f"[CONFIG] '{cfg_path}' not found. Using default 3D parameters.")
        cfg = {}

    # Determine particle spacing based on CLI flag, config file, or preset
    preset_map = {
        "fast": 0.012,       # 12 mm: ~15k particles (Fast testing, 60+ FPS)
        "balanced": 0.008,   # 8 mm: ~50k particles (Great speed/fidelity balance)
        "hd": 0.005,         # 5 mm: ~200k particles (Sharp fracture lines & shear bands)
        "ultra": 0.0035,     # 3.5 mm: ~550k particles (Research-grade micro-spall & jet)
        "extreme": 0.0025,   # 2.5 mm: ~1.5-8M particles (High-density tank hydrocode)
        "micro": 0.0020,     # 2.0 mm: ~2x extreme density (ERA, HEAT liners, burlap sandbags, 12GB GPU)
        "precision": 0.0015  # 1.5 mm: Sub-2mm body armor & small-calibre precision (use compact <=1.0m arena!)
    }

    preset_choice = args.preset
    render_cfg = cfg.get("render", {})
    if preset_choice is None:
        if "resolution_preset" in cfg:
            preset_choice = cfg["resolution_preset"]
        elif "resolution_preset" in render_cfg:
            preset_choice = render_cfg["resolution_preset"]
        else:
            preset_choice = "balanced"

    if args.spacing is not None:
        effective_spacing = args.spacing
    elif "spacing" in cfg and cfg["spacing"] is not None:
        effective_spacing = float(cfg["spacing"])
    else:
        effective_spacing = preset_map.get(preset_choice, 0.008)

    # If resuming from existing logs, inspect existing checkpoint or frame_0000 to match exact spacing
    resume_target_frame = None
    resume_frame_path = None
    if args.resume:
        from render_3d_batch import fast_parse_vtk_3d
        import re as _re
        log_dir_abs = args.log_dir if os.path.isabs(args.log_dir) else os.path.join(os.path.dirname(os.path.abspath(__file__)), args.log_dir)
        args.log_dir = log_dir_abs
        existing_frames = sorted(
            glob.glob(os.path.join(args.log_dir, "frame_*.npz"))
            + glob.glob(os.path.join(args.log_dir, "frame_*.v8z"))
            + glob.glob(os.path.join(args.log_dir, "frame_*.vtk.gz"))
            + glob.glob(os.path.join(args.log_dir, "frame_*.vtk"))
        )
        if not existing_frames:
            print(f"[RESUME WARN] No existing frames found in '{args.log_dir}'. Starting fresh simulation from Frame 0.")
            args.resume = False
        else:
            frame_map = {}
            for fp in existing_frames:
                m_f = _re.search(r"frame_(\d+)", os.path.basename(fp))
                if m_f:
                    frame_map[int(m_f.group(1))] = fp
            if not frame_map:
                args.resume = False
            else:
                if args.resume_frame is not None and args.resume_frame in frame_map:
                    resume_target_frame = args.resume_frame
                else:
                    resume_target_frame = max(frame_map.keys())
                resume_frame_path = frame_map[resume_target_frame]

                # Remove any frames newer than resume_target_frame if resuming from an earlier frame
                for f_num, fp in list(frame_map.items()):
                    if f_num > resume_target_frame:
                        try:
                            os.remove(fp)
                        except OSError:
                            pass

                ckpt_candidate = os.path.join(args.log_dir, "checkpoint_latest.npz")
                detected_sp = None
                if os.path.exists(ckpt_candidate):
                    try:
                        with np.load(ckpt_candidate) as ckpt:
                            meta = ckpt["meta"]
                            if len(meta) > 2 and meta[2] > 0:
                                detected_sp = float(meta[2])
                    except Exception:
                        pass
                if detected_sp is None and 0 in frame_map:
                    try:
                        f0_pos, _ = fast_parse_vtk_3d(frame_map[0])
                        if f0_pos is not None and len(f0_pos) >= 2:
                            d01 = float(np.linalg.norm(f0_pos[1] - f0_pos[0]))
                            if 0.001 <= d01 <= 0.05:
                                detected_sp = round(d01, 5)
                    except Exception:
                        pass
                if detected_sp is not None:
                    effective_spacing = detected_sp
                    for pname, pval in preset_map.items():
                        if abs(pval - effective_spacing) < 1e-4:
                            preset_choice = pname
                            break

    print("=" * 78)
    print(f"APS Terminal Ballistics Lab V{__version__} - 3D GPU Hydrocode Suite")
    print(f"Resolution Preset: {preset_choice.upper()} (Spacing: {effective_spacing*1000:.1f} mm | Grid: {effective_spacing*1.5*1000:.1f} mm)")
    if args.resume and resume_target_frame is not None:
        print(f"Execution Mode:    CONTINUE FROM LOG (Starting at Frame {resume_target_frame:04d} -> +{args.frames} frames)")
    print("=" * 78)

    arena = cfg.get("arena", {})
    lx = float(arena.get("width_m", 1.8))
    ly = float(arena.get("height_m", 1.0))
    lz = float(arena.get("depth_m", 0.8))
    target_pos = (
        float(arena.get("target_x_m", lx / 2.0)),
        float(arena.get("target_y_m", ly / 2.0)),
        float(arena.get("target_z_m", lz / 2.0))
    )

    # Initialize 3D MLS-MPM Solver
    # Automatically tighten Eulerian grid_dx when sub-calibre rounds (APCR/HVAP/APFSDS) are active
    # so narrow cores do not suffer artificial B-spline stencil widening on coarse presets.
    grid_dx = effective_spacing * 1.5
    min_subcal_r = None
    for prj in cfg.get("projectiles", []):
        if not prj.get("enabled", True):
            continue
        p_type_str = str(prj.get("type", "AP")).strip().upper()
        st_id = SHELL_NAME_MAP.get(p_type_str, SHELL_AP)
        cal_mm = float(prj.get("calibre", 75.0))
        if st_id == SHELL_APFSDS:
            _, d_r, _, _ = compute_apfsds_geometry(cal_mm, prj.get("length"), prj.get("name", ""))
            min_subcal_r = d_r if min_subcal_r is None else min(min_subcal_r, d_r)
        elif st_id in (SHELL_APCR, SHELL_APCR_HOLLOW, SHELL_HVAP):
            c_r = (cal_mm / 2000.0) * (0.48 if st_id == SHELL_HVAP else 0.44)
            min_subcal_r = c_r if min_subcal_r is None else min(min_subcal_r, c_r)
    if min_subcal_r is not None:
        # Never shrink grid_dx below armor particle spacing (effective_spacing) so target plates stay watertight
        subcal_dx = max(effective_spacing, min_subcal_r * 0.55)
        if subcal_dx < grid_dx:
            grid_dx = subcal_dx
            print(f"[SUB-CALIBRE GRID] Tightened Eulerian grid_dx to {grid_dx*1000:.1f} mm for sub-calibre core resolution.")

    solver = MPMSolver3D(domain_size=(lx, ly, lz), grid_res=grid_dx, device=args.device)
    solver.he_smoke_mode = bool(getattr(args, "he_smoke", False))
    solver.microstructure_mode = bool(getattr(args, "microstructure", False))
    heat_model_arg = getattr(args, "heat_model", None)
    solver.heat_model = str(heat_model_arg if heat_model_arg else cfg.get("heat_model", "v1")).strip().lower()
    if solver.heat_model not in ("v1", "v2"):
        solver.heat_model = "v1"
    if solver.heat_model == "v2":
        print("[HEAT V2] Experimental pure JWL-driven liner collapse ENABLED (all scripted jet overrides disabled).")
    if solver.he_smoke_mode:
        print("[HE SMOKE] Late-stage atmospheric gas drag, cooling (3500 K -> 420 K) & thermal buoyancy ENABLED.")
    if solver.microstructure_mode:
        print("[MICROSTRUCTURE] ±12% interior-only sub-cell jitter + 3D grain-boundary flaw contrast ENABLED.")

    # Initialize data logger
    logger = DataLogger3D(log_dir=args.log_dir)
    ckpt_path = os.path.join(args.log_dir, "checkpoint_latest.npz")

    cfl_factor = float(sim_params.get("cfl_factor", 0.35))
    cfl_factor = max(0.10, min(0.45, cfl_factor))
    # V9.2.6 Tighten CFL wave speed to 13,500 m/s when SHELL_HEAT is active (8 km/s jet + 4 km/s c_Cu)
    # so hypervelocity jet particles never tunnel across thin ERA plates or armor layers!
    has_heat_proj = any(
        prj.get("enabled", True) and SHELL_NAME_MAP.get(str(prj.get("type", "AP")).strip().upper(), SHELL_AP) == SHELL_HEAT
        for prj in cfg.get("projectiles", [])
    )
    cfl_wave_speed = 13500.0 if has_heat_proj else 8500.0
    dt_cfl = cfl_factor * grid_dx / cfl_wave_speed
    actual_substeps = max(args.substeps, int(math.ceil(args.dt / dt_cfl)))
    dt_substep = args.dt / float(actual_substeps)

    start_time = time.time()
    frame_ext = ".npz" if args.format == "compressed" else (".vtk.gz" if args.format == "vtk_gz" else ".vtk")

    loaded_from_ckpt = False
    if args.resume and resume_target_frame is not None and resume_frame_path is not None:
        loaded_from_ckpt = solver.try_load_checkpoint(ckpt_path, resume_target_frame)

    if not loaded_from_ckpt:
        # V9.0 True Multi-Hit Follow-Up Mode: preserve FULL continuum state (pos, vel, C, stress,
        # pressure, damage, temp, ep_pl, J, ERA detonation & plate_id) of surviving armor particles!
        followup_loaded = False
        followup_armor_state = None
        if getattr(args, "followup", False):
            log_abs = args.log_dir if os.path.isabs(args.log_dir) else os.path.join(os.path.dirname(os.path.abspath(__file__)), args.log_dir)
            ckpt_f = os.path.join(log_abs, "checkpoint_latest.npz")
            margin_f = 3.0 * grid_dx
            if os.path.exists(ckpt_f):
                try:
                    with np.load(ckpt_f) as ck:
                        c_pos = np.asarray(ck["pos"], dtype=np.float32)
                        c_ip = np.asarray(ck["is_proj"], dtype=np.int32)
                        c_mass = np.asarray(ck["mass"], dtype=np.float32)
                        arm_mask = (
                            (c_ip == 0) & (c_mass > 0.0)
                            & (c_pos[:, 0] >= margin_f) & (c_pos[:, 0] <= lx - margin_f)
                            & (c_pos[:, 1] >= margin_f) & (c_pos[:, 1] <= ly - margin_f)
                            & (c_pos[:, 2] >= margin_f) & (c_pos[:, 2] <= lz - margin_f)
                        )
                        if np.any(arm_mask):
                            a_pos = c_pos[arm_mask]
                            a_vel = np.asarray(ck["vel"], dtype=np.float32)[arm_mask]
                            a_mass = c_mass[arm_mask]
                            a_mat = np.asarray(ck["mat_id"], dtype=np.int32)[arm_mask]
                            a_fm = np.asarray(ck["fuze_mode"], dtype=np.int32)[arm_mask] if "fuze_mode" in ck.files else np.ones(len(a_pos), dtype=np.int32)
                            a_fix = np.asarray(ck["is_fixed"], dtype=np.int32)[arm_mask] if "is_fixed" in ck.files else None
                            solver.add_particles(
                                pos=a_pos,
                                vel=a_vel,
                                mass=a_mass,
                                mat_ids=a_mat,
                                is_fixed=a_fix,
                                fuze_modes=a_fm,
                                is_proj=0,
                            )
                            followup_armor_state = {
                                "n": len(a_pos),
                                "mat": a_mat,
                                "C": np.asarray(ck["C"], dtype=np.float32)[arm_mask] if "C" in ck.files else None,
                                "stress": np.asarray(ck["stress"], dtype=np.float32)[arm_mask] if "stress" in ck.files else None,
                                "pressure": np.asarray(ck["pressure"], dtype=np.float32)[arm_mask] if "pressure" in ck.files else None,
                                "damage": np.asarray(ck["damage"], dtype=np.float32)[arm_mask] if "damage" in ck.files else None,
                                "temp": np.asarray(ck["temp"], dtype=np.float32)[arm_mask] if "temp" in ck.files else None,
                                "ep_pl": np.asarray(ck["ep_pl"], dtype=np.float32)[arm_mask] if "ep_pl" in ck.files else None,
                                "rho": np.asarray(ck["rho"], dtype=np.float32)[arm_mask] if "rho" in ck.files else None,
                                "stress_eff": np.asarray(ck["stress_eff"], dtype=np.float32)[arm_mask] if "stress_eff" in ck.files else None,
                                "J": np.asarray(ck["J"], dtype=np.float32)[arm_mask] if "J" in ck.files else None,
                                "volume": np.asarray(ck["volume"], dtype=np.float32)[arm_mask] if "volume" in ck.files else None,
                                "is_triggered": np.asarray(ck["is_triggered"], dtype=np.int32)[arm_mask] if "is_triggered" in ck.files else None,
                                "detonation_timer": np.asarray(ck["detonation_timer"], dtype=np.float32)[arm_mask] if "detonation_timer" in ck.files else None,
                                "is_detonated": np.asarray(ck["is_detonated"], dtype=np.int32)[arm_mask] if "is_detonated" in ck.files else None,
                            }
                            followup_loaded = True
                            vmax_a = float(np.max(np.linalg.norm(a_vel, axis=1))) if len(a_vel) > 0 else 0.0
                            print(f"[FOLLOW-UP MULTI-HIT] Loaded {len(a_pos):,} armor particles from 'checkpoint_latest.npz' (full velocity V_max={vmax_a:.0f} m/s, stress, strain, damage & ERA state preserved!)")
                except Exception as e:
                    print(f"[FOLLOW-UP WARN] Checkpoint load fallback to latest frame ({e})")

            if not followup_loaded:
                from render_3d_batch import fast_parse_vtk_3d
                prev_files = sorted(glob.glob(os.path.join(log_abs, "frame_*.npz")))
                if prev_files:
                    last_f = prev_files[-1]
                    pos_prev, dat_prev = fast_parse_vtk_3d(last_f)
                    ip_prev = dat_prev.get("is_proj")
                    if ip_prev is not None and np.any(ip_prev == 0):
                        arm_mask = (
                            (ip_prev == 0)
                            & (pos_prev[:, 0] >= margin_f) & (pos_prev[:, 0] <= lx - margin_f)
                            & (pos_prev[:, 1] >= margin_f) & (pos_prev[:, 1] <= ly - margin_f)
                            & (pos_prev[:, 2] >= margin_f) & (pos_prev[:, 2] <= lz - margin_f)
                        )
                        a_pos = pos_prev[arm_mask].astype(np.float32)
                        a_vel_src = dat_prev.get("velocity")
                        a_vel = a_vel_src[arm_mask].astype(np.float32) if (a_vel_src is not None and len(a_vel_src) == len(pos_prev)) else np.zeros_like(a_pos)
                        a_mat = dat_prev["mat_id"][arm_mask].astype(np.int32)
                        a_dmg = dat_prev.get("damage", np.zeros(len(pos_prev), dtype=np.float32))[arm_mask].astype(np.float32)
                        a_tmp = dat_prev.get("temperature", np.full(len(pos_prev), 298.0, dtype=np.float32))[arm_mask].astype(np.float32)
                        a_pres = dat_prev.get("pressure", np.zeros(len(pos_prev), dtype=np.float32))[arm_mask].astype(np.float32)
                        a_mass = np.array([DENSITY_MAP.get(int(m), 7850.0) * (effective_spacing ** 3) for m in a_mat], dtype=np.float32)
                        solver.add_particles(
                            pos=a_pos,
                            vel=a_vel,
                            mass=a_mass,
                            mat_ids=a_mat,
                            is_fixed=None,
                            fuze_modes=np.ones(len(a_pos), dtype=np.int32),
                            is_proj=0,
                        )
                        followup_armor_state = {
                            "n": len(a_pos), "mat": a_mat,
                            "damage": a_dmg, "temp": a_tmp, "pressure": a_pres,
                        }
                        followup_loaded = True
                        vmax_a = float(np.max(np.linalg.norm(a_vel, axis=1))) if len(a_vel) > 0 else 0.0
                        print(f"[FOLLOW-UP MULTI-HIT] Loaded {len(a_pos):,} armor particles from '{os.path.basename(last_f)}' (velocity V_max={vmax_a:.0f} m/s, craters & cracks preserved!)")

        if not followup_loaded:
            # Spawn 3D armor plates (unique 1-based plate_id; ERA = bit 256 Field 3; alternating non-ERA = bit 512 Field 5)
            plates = cfg.get("plates", [])
            use_hull_rim = bool(getattr(args, "hull_mounted", False))
            use_micro = bool(getattr(args, "microstructure", False))
            occupied_vox_state = [np.empty(0, dtype=np.int64)]
            non_era_sorted = sorted(
                [i for i, pl in enumerate(plates) if not any(str(l.get("material", "")).upper() == "MAT_EXPLOSIVE" for l in pl.get("layers", []))],
                key=lambda i: float(plates[i].get("x", 0.0))
            )
            plate_parity = {idx_p: (rank % 2) for rank, idx_p in enumerate(non_era_sorted)}
            total_plate_pts = 0
            for p_idx, p in enumerate(plates):
                has_era_lyr = any(str(l.get("material", "")).upper() == "MAT_EXPLOSIVE" for l in p.get("layers", []))
                is_t2_plate = (not has_era_lyr) and (plate_parity.get(p_idx, 0) == 1)
                pid_tag = (p_idx + 1) | (256 if has_era_lyr else 0) | (512 if is_t2_plate else 0)
                mount_this = use_hull_rim and (not has_era_lyr)
                p_name = p.get("name", "Plate")
                p_shape = str(p.get("shape", p.get("type", "box")))
                print(f"[ARMOR #{p_idx+1}/{len(plates)}] Spawning '{p_name}' (shape={p_shape}, dx={effective_spacing*1000.0:.2f}mm)...", flush=True)
                t_p0 = time.perf_counter()
                n_p = create_3d_armor_plate(
                    solver, p, effective_spacing, target_pos,
                    plate_id=pid_tag, hull_mounted=mount_this,
                    microstructure=use_micro, occupied_vox_state=occupied_vox_state
                )
                total_plate_pts += n_p
                print(f"[ARMOR #{p_idx+1}] Spawned plate '{p_name}' ({n_p:,} particles in {time.perf_counter()-t_p0:.2f}s){' [Field-3 Reactive ERA]' if has_era_lyr else ''}{' [Field-5 Decoupled Plate]' if is_t2_plate else ''}{' [Hull-Mounted Rim]' if mount_this else ''}{' [Microstructure]' if use_micro else ''}", flush=True)

        # Spawn 3D projectiles (Tandem-Charge HEAT auto-splits into coaxial Precursor + delayed Main Charge!)
        projectiles = cfg.get("projectiles", [])
        total_proj_pts = 0
        next_proj_id = 0
        for prj in projectiles:
            if not prj.get("enabled", True):
                continue
            pname_chk = str(prj.get("name", "")).upper()
            ptype_chk = str(prj.get("type", "")).strip().upper()
            is_tandem_heat = (ptype_chk == "HEAT") and (
                bool(prj.get("tandem", False)) or any(k in pname_chk for k in ("TANDEM", "PG-7VR", "PG7VR", "KORNET"))
            )
            if is_tandem_heat:
                # Stage 1: Forward Precursor Shaped Charge (clears front ERA brick)
                pre = dict(prj)
                pre["name"] = f"{prj.get('name', 'Tandem')} [Precursor]"
                pre["calibre"] = max(40.0, float(prj.get("calibre", 105.0)) * 0.60)
                pre["length"] = float(prj.get("length", prj.get("length_mm", 520.0))) * 0.42
                pre["fuze_delay"] = 0.0
                pre["tandem"] = False
                n_pre = create_3d_shell_projectile(solver, pre, effective_spacing, target_pos, proj_idx=next_proj_id)
                total_proj_pts += n_pre
                next_proj_id += 1
                print(f"[ROUND] Spawned Tandem Stage 1 '{pre['name']}' ({n_pre:,} particles)")

                # Stage 2: Rear Main Shaped Charge (trails precursor by ~180 µs to punch through cleared ERA gap)
                main_chg = dict(prj)
                main_chg["name"] = f"{prj.get('name', 'Tandem')} [Main Charge]"
                main_chg["tandem"] = False
                main_chg["fire_delay_us"] = float(prj.get("fire_delay_us", 0.0) or 0.0) + float(prj.get("tandem_delay_us", 180.0))
                n_main = create_3d_shell_projectile(solver, main_chg, effective_spacing, target_pos, proj_idx=next_proj_id)
                total_proj_pts += n_main
                next_proj_id += 1
                print(f"[ROUND] Spawned Tandem Stage 2 '{main_chg['name']}' ({n_main:,} particles)")
            else:
                n_pr = create_3d_shell_projectile(solver, prj, effective_spacing, target_pos, proj_idx=next_proj_id)
                total_proj_pts += n_pr
                next_proj_id += 1
                print(f"[ROUND] Spawned projectile '{prj.get('name', 'Shell')}' ({n_pr:,} particles)")

        print(f"[INIT] Total 3D Simulation Particles: {solver.num_particles:,}", flush=True)
        # V9.2.0 Pre-Flight VRAM Guard (prevents silent CUDA OOM on 1.5mm/2.0mm oversized arenas)
        est_grid_cells = solver.nx * solver.ny * solver.nz
        est_vram_gb = (est_grid_cells * 120.0 + solver.num_particles * 168.0) / (1024.0 ** 3)
        if est_vram_gb > 9.5:
            print(f"[VRAM WARN] Estimated GPU VRAM: ~{est_vram_gb:.2f} GB ({est_grid_cells/1e6:.1f}M grid cells, {solver.num_particles/1e6:.2f}M pts).", flush=True)
            if est_vram_gb > 11.2:
                print("[VRAM WARN] Exceeds typical 12 GB GPU budget! For 'precision (1.5mm)', shrink Arena Domain to <= 1.0 x 0.6 x 0.6 m.", flush=True)

        # Compile solver buffers (defer GPU upload if we are about to overwrite with frame log)
        do_upload = not (args.resume and resume_target_frame is not None)
        print(f"[SOLVER] Compiling host buffers & {'microstructure ' if solver.microstructure_mode else ''}material fields...", flush=True)
        t_comp0 = time.perf_counter()
        solver.compile(upload_device=False)
        print(f"[SOLVER] Host buffers ready in {time.perf_counter() - t_comp0:.2f}s.", flush=True)
        if followup_armor_state is not None:
            st = followup_armor_state
            n_a = int(st["n"])
            a_mat = st["mat"]
            if st.get("C") is not None:
                solver.C[:n_a] = st["C"]
            if st.get("stress") is not None:
                solver.stress[:n_a] = st["stress"]
            if st.get("pressure") is not None:
                solver.pressure[:n_a] = st["pressure"]
            if st.get("damage") is not None:
                solver.damage[:n_a] = st["damage"]
            if st.get("temp") is not None:
                solver.temp[:n_a] = np.clip(st["temp"], 298.0, 4500.0)
            if st.get("ep_pl") is not None:
                solver.ep_pl[:n_a] = st["ep_pl"]
            if st.get("rho") is not None:
                solver.rho[:n_a] = st["rho"]
            if st.get("stress_eff") is not None:
                solver.stress_eff[:n_a] = st["stress_eff"]
            if st.get("J") is not None:
                solver.J[:n_a] = np.clip(st["J"], 0.4, 2.5)
            if st.get("volume") is not None:
                solver.volume[:n_a] = st["volume"]
            if st.get("is_triggered") is not None:
                solver.is_triggered[:n_a] = st["is_triggered"]
            if st.get("detonation_timer") is not None:
                solver.detonation_timer[:n_a] = st["detonation_timer"]
            if st.get("is_detonated") is not None:
                solver.is_detonated[:n_a] = st["is_detonated"]
            elif st.get("temp") is not None:
                already_det = (a_mat == MAT_EXPLOSIVE) & (st["temp"] > 1200.0)
                if np.any(already_det):
                    solver.is_detonated[:n_a][already_det] = 1
                    solver.is_triggered[:n_a][already_det] = 1
        if solver.num_particles >= 150000:
            print(f"[SOLVER] Morton-sorting {solver.num_particles:,} particles for GPU cache locality...", flush=True)
            t_m0 = time.perf_counter()
            solver.sort_particles_morton()
            print(f"[SOLVER] Morton sort complete in {time.perf_counter() - t_m0:.2f}s.", flush=True)
        if do_upload:
            print(f"[SOLVER] Uploading {solver.num_particles:,} particles to GPU & compiling CUDA kernels...", flush=True)
            t_u0 = time.perf_counter()
            solver._upload_state_to_device()
            print(f"[SOLVER] GPU upload complete in {time.perf_counter() - t_u0:.2f}s.", flush=True)

    if args.resume and resume_target_frame is not None and resume_frame_path is not None:
        if not loaded_from_ckpt:
            solver.time = resume_target_frame * args.dt
            solver.resume_from_log(args.log_dir, resume_target_frame, resume_frame_path, spacing=effective_spacing)
        start_frame_idx = resume_target_frame
        end_frame_idx = resume_target_frame + args.frames
    else:
        # Clean previous frame logs on fresh run so old higher-numbered frames do not remain
        for old_f in glob.glob(os.path.join(args.log_dir, "frame_*.*")):
            try:
                os.remove(old_f)
            except OSError:
                pass
        if os.path.exists(ckpt_path):
            try:
                os.remove(ckpt_path)
            except OSError:
                pass

        start_frame_idx = 0
        end_frame_idx = args.frames
        # Initial frame 0 export
        p_data = solver.get_particles()
        f0_name = f"frame_0000{frame_ext}"
        logger.export_frame(
            p_data["pos"], p_data["vel"], p_data["damage"], p_data["mat_id"],
            f0_name,
            pressure=p_data["pressure"], stress=p_data["stress_eff"], temp=p_data["temperature"],
            is_proj=p_data.get("is_proj"), fmt=args.format
        )
        if frame_callback is not None:
            try:
                frame_callback({
                    "frame": 0,
                    "end_frame": end_frame_idx,
                    "sim_time_us": 0.0,
                    "v_pen": 0.0,
                    "v_max": 0.0,
                    "d_max": 0.0,
                    "t_max": 298.0,
                    "p_max": 0.0,
                    "eta": "--",
                    "npz_path": os.path.join(args.log_dir, f0_name),
                    "domain": [float(lx), float(ly), float(lz)],
                    "num_particles": int(solver.num_particles),
                })
            except Exception:
                pass

    print("\n" + "-" * 78)
    # V9.11 Material-Aware Dynamic Adaptive CFL (computed from active materials' true c_L_max!)
    mat_c_max = solver.get_max_material_wave_speed()
    cfl_wave_speed = max(13500.0, mat_c_max) if has_heat_proj else max(2200.0, mat_c_max)
    init_max_v = max([float(prj.get("speed", 1200.0)) for prj in cfg.get("projectiles", []) if prj.get("enabled", True)] + [0.0])
    c_init_eff = max(cfl_wave_speed, 1.05 * cfl_wave_speed + 1.35 * init_max_v)
    dt_cfl = cfl_factor * grid_dx / c_init_eff
    actual_substeps = max(args.substeps, int(math.ceil(args.dt / dt_cfl)))
    dt_substep = args.dt / float(actual_substeps)
    print(f"[CFL] Active Material c_L_max = {mat_c_max:,.0f} m/s | Dynamic substeps/frame: {actual_substeps} (floor {args.substeps}, dt_sub={dt_substep*1e6:.2f} µs)")
    print(f"Beginning 3D Simulation Execution (Frames {start_frame_idx + 1:04d} -> {end_frame_idx:04d} @ {actual_substeps}+ substeps/frame)")
    print("-" * 78)

    last_completed_frame = start_frame_idx
    recent_frame_times = []
    tel_csv_path = os.path.join(args.log_dir, "telemetry.csv")
    tel_mode = "a" if (args.resume and os.path.exists(tel_csv_path)) else "w"
    tel_fp = open(tel_csv_path, tel_mode, encoding="utf-8")
    if tel_mode == "w":
        tel_fp.write("frame,time_us,v_pen_ms,v_max_ms,d_max,t_max_k,p_max_gpa,ke_kj,mom_x_ns,substeps,frame_s,e_th_kj,e_el_kj,mass_kg\n")

    live_max_v = init_max_v
    live_max_p_gpa = 0.0
    cancelled = False
    try:
        for f_idx in range(start_frame_idx + 1, end_frame_idx + 1):
            if cancel_check is not None and cancel_check():
                cancelled = True
                print("[STOP] Simulation stopped cleanly by user (CUDA engine stays warm).")
                break
            # V9.11 Material-Aware Dynamic Adaptive CFL: scales substeps with active c_L_max, live peak velocity & shock pressure
            c_shock_extra = min(3000.0, 45.0 * live_max_p_gpa)
            c_eff = max(cfl_wave_speed, 1.05 * cfl_wave_speed + 1.35 * live_max_v + c_shock_extra)
            if has_heat_proj:
                c_eff = max(c_eff, 13500.0)
            dt_cfl_dyn = cfl_factor * grid_dx / c_eff
            frame_substeps = max(args.substeps, min(max(80, actual_substeps * 4), int(math.ceil(args.dt / dt_cfl_dyn))))
            frame_dt_sub = args.dt / float(frame_substeps)

            f_start = time.time()
            # Batched async GPU stepping (1 ti.sync() per frame instead of 65-130!)
            solver.step_n(frame_dt_sub, frame_substeps)
            f_time = time.time() - f_start

            rem_frames = end_frame_idx - f_idx
            # Exclude Frame 1 JIT warmup from ETA history so Frame 2 immediately shows true runtime
            if f_idx == start_frame_idx + 1 and rem_frames > 0:
                eta_str = "ETA -- (JIT warmup)"
            else:
                recent_frame_times.append(f_time)
                if len(recent_frame_times) > 10:
                    recent_frame_times.pop(0)
                sorted_ft = sorted(recent_frame_times)
                med_ft = sorted_ft[len(sorted_ft) // 2]
                eta_s = med_ft * rem_frames
                if eta_s < 60.0:
                    eta_str = f"ETA {eta_s:4.1f}s"
                else:
                    mins = int(eta_s // 60)
                    secs = int(eta_s % 60)
                    eta_str = f"ETA {mins:2d}m {secs:02d}s"

            # On-GPU telemetry reduction (V_pen, V_max, D_max, T_max, P_max, KE, Mom_X)
            avg_pen_v, max_v, max_dmg, max_temp, max_p, ke_j, mom_x = solver.get_telemetry_fast()
            live_max_v = max_v
            live_max_p_gpa = max_p

            p_data = solver.get_particles()

            # Export 3D frame snapshot asynchronously so MPM stepping never stalls on disk zlib compression
            frame_name = f"frame_{f_idx:04d}{frame_ext}"
            logger.export_frame_async(
                p_data["pos"], p_data["vel"], p_data["damage"], p_data["mat_id"],
                frame_name,
                pressure=p_data["pressure"], stress=p_data["stress_eff"], temp=p_data["temperature"],
                is_proj=p_data.get("is_proj"), fmt=args.format
            )
            last_completed_frame = f_idx

            if (f_idx - start_frame_idx) % 10 == 0 or f_idx == end_frame_idx:
                solver.save_checkpoint(ckpt_path, frame_idx=f_idx, spacing=effective_spacing)

            sim_t_us = f_idx * args.dt * 1e6
            # V9.2.0  On-GPU Energy & Mass Conservation Ledger (zero 7.8M-particle CPU NumPy stall!)
            e_th_kj, e_el_kj, mass_active_kg = 0.0, 0.0, 0.0
            if getattr(solver, "_last_energy_ledger", None) is not None and solver.use_gpu:
                e_th_kj, e_el_kj, mass_active_kg = solver._last_energy_ledger
            else:
                try:
                    m_arr = solver.mass
                    active_m = m_arr > 0.0
                    mass_active_kg = float(np.sum(m_arr[active_m]))
                    if mass_active_kg > 0.0:
                        mids_a = np.clip(p_data["mat_id"][active_m], 0, len(MAT_PARAMS) - 1)
                        cp_a = MAT_PARAMS[mids_a, 7]
                        dT_a = np.maximum(0.0, p_data["temperature"][active_m] - 298.0)
                        e_th_kj = float(np.sum(m_arr[active_m] * cp_a * dT_a)) / 1000.0
                        rho_a = np.maximum(100.0, MAT_PARAMS[mids_a, 8])
                        vol_a = m_arr[active_m] / rho_a
                        c0_a = np.maximum(500.0, MAT_EOS_PARAMS[mids_a, 0])
                        K_a = rho_a * (c0_a * c0_a)
                        G_a = np.maximum(1e8, MAT_PARAMS[mids_a, 9])
                        p_pa = p_data["pressure"][active_m].astype(np.float64)
                        s_pa = p_data["stress_eff"][active_m].astype(np.float64)
                        e_el_kj = float(np.sum(vol_a * ((p_pa * p_pa) / (2.0 * K_a) + (s_pa * s_pa) / (6.0 * G_a)))) / 1000.0
                except Exception:
                    pass
            tel_fp.write(f"{f_idx},{sim_t_us:.2f},{avg_pen_v:.2f},{max_v:.2f},{max_dmg:.4f},{max_temp:.1f},{max_p:.3f},{ke_j/1000.0:.3f},{mom_x:.3f},{frame_substeps},{f_time:.4f},{e_th_kj:.3f},{e_el_kj:.3f},{mass_active_kg:.4f}\n")
            tel_fp.flush()

            print(f"Frame {f_idx:04d}/{end_frame_idx:04d} | Sim T = {sim_t_us:6.1f} µs | V_pen = {avg_pen_v:6.1f} m/s | V_max = {max_v:6.1f} m/s | D_max = {max_dmg:.2f} | T_max = {max_temp:6.0f} K | P_max = {max_p:5.1f} GPa | {f_time:.2f}s ({f_time/frame_substeps*1000:.1f}ms/substep) | {eta_str}")
            if frame_callback is not None:
                try:
                    # Ensure frame file is flushed when streaming live to OpenGL viewport
                    logger.flush()
                    frame_callback({
                        "frame": int(f_idx),
                        "end_frame": int(end_frame_idx),
                        "sim_time_us": float(sim_t_us),
                        "v_pen": float(avg_pen_v),
                        "v_max": float(max_v),
                        "d_max": float(max_dmg),
                        "t_max": float(max_temp),
                        "p_max": float(max_p),
                        "frame_s": float(f_time),
                        "ms_per_substep": float(f_time / frame_substeps * 1000.0),
                        "eta": eta_str,
                        "npz_path": os.path.join(args.log_dir, frame_name),
                        "domain": [float(lx), float(ly), float(lz)],
                        "num_particles": int(solver.num_particles),
                    })
                except Exception:
                    pass
    finally:
        try:
            tel_fp.close()
        except Exception:
            pass
        try:
            logger.flush()
        except Exception:
            pass
        if last_completed_frame > start_frame_idx:
            try:
                solver.save_checkpoint(ckpt_path, frame_idx=last_completed_frame, spacing=effective_spacing)
            except Exception:
                pass

    total_time = time.time() - start_time
    print("-" * 78)
    print(f"[COMPLETE] Simulation finished in {total_time:.2f} seconds.")
    print(f"[OUTPUT] 3D VTK frames saved to directory: '{args.log_dir}'")

    # Optional GIF / MP4 generation if requested (matches Smooth Cinema PBR Frame Viewer defaults)
    if args.gif:
        print(f"\n[GIF] Rendering animated GIF output: {args.gif}")
        from render_3d_batch import render_vtk_sequence_to_gif
        render_vtk_sequence_to_gif(
            args.log_dir, args.gif, fps=20, visual_mode="mat_id",
            elevation=0.0,
            domain_size=(solver.lx, solver.ly, solver.lz),
            smooth_surface=True, smooth_iters=4, radius_scale=0.80, proj_radius_scale=0.20, cinema_fx=True
        )
    if args.mp4:
        print(f"\n[MP4] Rendering 24-bit H.264 MP4 output: {args.mp4}")
        from render_3d_batch import render_vtk_sequence_to_mp4
        render_vtk_sequence_to_mp4(
            args.log_dir, args.mp4, fps=30, visual_mode="mat_id",
            elevation=0.0,
            domain_size=(solver.lx, solver.ly, solver.lz),
            smooth_surface=True, smooth_iters=4, radius_scale=0.80, proj_radius_scale=0.20, cinema_fx=True
        )

    return {
        "cancelled": cancelled,
        "last_frame": int(last_completed_frame),
        "total_time_s": float(total_time),
        "log_dir": args.log_dir,
        "domain": [float(lx), float(ly), float(lz)],
    }


if __name__ == "__main__":
    main()
