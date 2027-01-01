"""
APS Terminal Ballistics Lab V8.0 - 3D VTK Frame & GIF Renderer
=============================================================================
Vectorized 3D perspective projection and high-resolution frame rendering engine.
Supports 3D camera orbit/elevation, dynamic cross-section clipping, colormapping,
and batch export to animated GIFs.
"""

import os
import glob
import re
import math
import numpy as np
import numba as nb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from PIL import Image, ImageDraw

from material_models_3d import MATERIAL_PALETTE, MATERIAL_NAMES

from version import APP_VERSION

__version__ = APP_VERSION
__module_version__ = "9.15.0"


VISUAL_MODES = {
    "mat_id": {
        "label": "🎨 Material Types",
        "cmap": ListedColormap(MATERIAL_PALETTE),
        "vmin": -0.5,
        "vmax": len(MATERIAL_PALETTE) - 0.5,
        "unit": "",
        "cbar_label": "Material Type",
        "show_cbar": False
    },
    "damage": {
        "label": "💥 Fracture Damage",
        "cmap": "YlOrRd",
        "vmin": 0.0,
        "vmax": 1.0,
        "unit": "",
        "cbar_label": "Damage Metric D [0.0 - 1.0]",
        "show_cbar": True
    },
    "pressure": {
        "label": "🌊 Hydro Pressure",
        "cmap": "coolwarm",
        "vmin": -2.0,
        "vmax": 5.0,
        "unit": " GPa",
        "cbar_label": "Pressure [GPa]",
        "show_cbar": True
    },
    "stress_eff": {
        "label": "⚡ Effective Stress",
        "cmap": "magma",
        "vmin": 0.0,
        "vmax": 2.5,
        "unit": " GPa",
        "cbar_label": "Von Mises Stress [GPa]",
        "show_cbar": True
    },
    "velocity": {
        "label": "🚀 Velocity Field",
        "cmap": "turbo",
        "vmin": 0.0,
        "vmax": 1800.0,
        "unit": " m/s",
        "cbar_label": "Velocity Magnitude [m/s]",
        "show_cbar": True
    },
    "temperature": {
        "label": "🔥 Thermal State",
        "cmap": "inferno",
        "vmin": 298.0,
        "vmax": 2500.0,
        "unit": " K",
        "cbar_label": "Temperature [Kelvin]",
        "show_cbar": True
    }
}


@nb.njit(parallel=True, fastmath=True, cache=True)
def _decode_pos_dshuf_numba(dshuf, pmin, pscale):
    """V9.2.1 Fused parallel unshuffle + uint16 modular cumsum + float32 dequantize (zero temp arrays!)."""
    n = dshuf.shape[2]
    out = np.empty((n, 3), dtype=np.float32)
    for ax in nb.prange(3):
        acc = np.uint16(0)
        sc = np.float32(pscale[ax] / 65535.0)
        mn = np.float32(pmin[ax])
        for i in range(n):
            lo = np.uint16(dshuf[ax, 0, i])
            hi = np.uint16(dshuf[ax, 1, i])
            d = np.uint16(lo | (hi << np.uint16(8)))
            acc = np.uint16(acc + d)
            out[i, ax] = np.float32(acc) * sc + mn
    return out


_STATIC_META_CACHE = {}


def _load_static_meta_for_frame(filename: str) -> dict:
    """Loads & caches per-run static_meta.npz (mat_id, is_proj) for V9.2.0 deduplicated frames."""
    run_dir = os.path.dirname(os.path.abspath(filename))
    meta_path = os.path.join(run_dir, "static_meta.npz")
    if not os.path.exists(meta_path):
        return {}
    mtime = os.path.getmtime(meta_path)
    cached = _STATIC_META_CACHE.get(meta_path)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    out = {}
    try:
        with np.load(meta_path) as md:
            if "mat_id" in md.files:
                out["mat_id"] = np.asarray(md["mat_id"], dtype=np.int32)
            if "is_proj" in md.files:
                out["is_proj"] = np.asarray(md["is_proj"], dtype=np.int32)
        if len(_STATIC_META_CACHE) > 8:
            _STATIC_META_CACHE.clear()
        _STATIC_META_CACHE[meta_path] = (mtime, out)
    except Exception:
        pass
    return out


def fast_parse_vtk_3d(filename, needed_keys=None):
    """
    Universal multi-format 3D particle state loader.
    Seamlessly parses V9.2.0 deduplicated static_meta.npz + frame_XXXX.npz archives,
    legacy .npz / .v8z archives, gzip-compressed VTK (.vtk.gz), or legacy ASCII PolyData (.vtk).
    When `needed_keys` is provided (e.g. {'mat_id'} for GIF export), skips
    decompressing unused 30-100 MB arrays for a 2.5-3x speedup on 2-3M particle frames.
    """
    if filename.endswith(".npz") or filename.endswith(".v8z"):
        try:
            with np.load(filename) as data:
                files_set = set(data.files)
                if "pos_dshuf" in files_set and "pos_bounds" in files_set:
                    bounds = np.asarray(data["pos_bounds"], dtype=np.float32)
                    pmin = np.ascontiguousarray(bounds[0], dtype=np.float32)
                    pscale = np.ascontiguousarray(np.maximum(1e-6, bounds[1] - pmin), dtype=np.float32)
                    dshuf = np.ascontiguousarray(data["pos_dshuf"], dtype=np.uint8)  # (3, 2, N)
                    pos_arr = _decode_pos_dshuf_numba(dshuf, pmin, pscale)
                elif "pos_u16" in files_set and "pos_bounds" in files_set:
                    bounds = np.asarray(data["pos_bounds"], dtype=np.float32)
                    pmin = bounds[0]
                    pscale = np.maximum(1e-6, bounds[1] - pmin)
                    pos_arr = (np.asarray(data["pos_u16"], dtype=np.float32) * (pscale / 65535.0) + pmin).astype(np.float32)
                else:
                    pos_arr = np.asarray(data["pos"], dtype=np.float32)
                data_dict = {}
                _key_alias = {
                    "vel": "velocity",
                    "vel_shuf": "velocity",
                    "damage_u8": "damage",
                    "pressure_gpa": "pressure",
                    "pressure_sqi8": "pressure",
                    "stress_gpa": "stress_eff",
                    "stress_squ8": "stress_eff",
                    "temp_shuf": "temperature",
                }
                for key in data.files:
                    if key in ("pos", "pos_u16", "pos_dshuf", "pos_bounds"):
                        continue
                    norm_key = _key_alias.get(key, key)
                    if needed_keys is not None and norm_key not in needed_keys:
                        continue
                    if key == "vel_shuf":
                        vsh = np.asarray(data[key], dtype=np.uint8)  # (3, 2, N)
                        v_T = np.ascontiguousarray(vsh.transpose(0, 2, 1)).view(np.float16).reshape(3, -1)
                        data_dict["velocity"] = v_T.T.astype(np.float32)
                    elif key == "temp_shuf":
                        tsh = np.asarray(data[key], dtype=np.uint8)  # (2, N)
                        data_dict["temperature"] = np.ascontiguousarray(tsh.T).view(np.float16).reshape(-1).astype(np.float32)
                    elif key == "pressure_sqi8":
                        pq = np.asarray(data[key], dtype=np.float32) * 0.1
                        data_dict["pressure"] = (np.sign(pq) * (pq * pq) * 1.0e9).astype(np.float32)
                    elif key == "stress_squ8":
                        sq = np.asarray(data[key], dtype=np.float32) * 0.05
                        data_dict["stress_eff"] = ((sq * sq) * 1.0e9).astype(np.float32)
                    elif norm_key == "velocity":
                        data_dict["velocity"] = np.asarray(data[key], dtype=np.float32)
                    elif norm_key == "mat_id":
                        data_dict["mat_id"] = np.asarray(data[key], dtype=np.int32)
                    elif norm_key == "is_proj":
                        data_dict["is_proj"] = np.asarray(data[key], dtype=np.int32)
                    elif key == "damage_u8":
                        data_dict["damage"] = np.asarray(data[key], dtype=np.float32) * (1.0 / 255.0)
                    elif key in ("pressure_gpa", "stress_gpa"):
                        data_dict[norm_key] = np.asarray(data[key], dtype=np.float32) * 1.0e9
                    else:
                        data_dict[norm_key] = np.asarray(data[key], dtype=np.float32)
                # V9.2.0 Static metadata fallback for deduplicated mat_id / is_proj
                need_mat = ("mat_id" not in data_dict) and (needed_keys is None or "mat_id" in needed_keys)
                need_proj = ("is_proj" not in data_dict) and (needed_keys is None or "is_proj" in needed_keys)
                if need_mat or need_proj:
                    smeta = _load_static_meta_for_frame(filename)
                    n_p = len(pos_arr)
                    if need_mat and "mat_id" in smeta and len(smeta["mat_id"]) == n_p:
                        data_dict["mat_id"] = smeta["mat_id"]
                    if need_proj and "is_proj" in smeta and len(smeta["is_proj"]) == n_p:
                        data_dict["is_proj"] = smeta["is_proj"]
                return pos_arr, data_dict
        except Exception:
            pass

    if filename.endswith(".vtk.gz"):
        import gzip
        with gzip.open(filename, "rt", encoding="ascii") as f:
            content = f.read()
    else:
        with open(filename, "r", errors="ignore") as f:
            content = f.read()

    data_dict = {}
    p_idx = content.find("POINTS")
    if p_idx == -1:
        return np.zeros((0, 3), dtype=np.float32), data_dict

    p_line_end = content.find("\n", p_idx)
    parts = content[p_idx:p_line_end].split()
    num_points = int(parts[1])

    pd_idx = content.find("POINT_DATA", p_line_end)
    points_end = pd_idx if pd_idx != -1 else len(content)
    points_str = content[p_line_end + 1:points_end]

    raw_pts = np.fromstring(points_str, sep=" ", dtype=np.float32)
    if len(raw_pts) >= num_points * 3:
        pos_arr = raw_pts[:num_points * 3].reshape(num_points, 3)
    else:
        pos_arr = np.zeros((num_points, 3), dtype=np.float32)

    fields = [
        ("damage", "SCALARS damage", False),
        ("mat_id", "SCALARS mat_id", True),
        ("pressure", "SCALARS pressure", False),
        ("stress_eff", "SCALARS stress_eff", False),
        ("temperature", "SCALARS temperature", False),
        ("velocity", "VECTORS velocity", "vec")
    ]

    for field_name, token, f_type in fields:
        t_idx = content.find(token, pd_idx if pd_idx != -1 else 0)
        if t_idx == -1:
            continue

        if f_type == "vec":
            data_start = content.find("\n", t_idx) + 1
        else:
            first_nl = content.find("\n", t_idx)
            data_start = content.find("\n", first_nl + 1) + 1

        next_sec = len(content)
        for _, n_token, _ in fields:
            if n_token == token:
                continue
            pos = content.find(n_token, data_start)
            if pos != -1 and pos < next_sec:
                next_sec = pos

        block_str = content[data_start:next_sec]
        if f_type == "vec":
            vec_vals = np.fromstring(block_str, sep=" ", dtype=np.float32)
            if len(vec_vals) >= num_points * 3:
                data_dict[field_name] = vec_vals[:num_points * 3].reshape(num_points, 3)
        elif f_type is True:
            m_vals = np.fromstring(block_str, sep=" ", dtype=np.int32)
            if len(m_vals) >= num_points:
                data_dict[field_name] = m_vals[:num_points]
        else:
            f_vals = np.fromstring(block_str, sep=" ", dtype=np.float32)
            if len(f_vals) >= num_points:
                data_dict[field_name] = f_vals[:num_points]

    return pos_arr, data_dict


def apply_cross_section_slice(pos, data_dict, slice_mode="none", plane_pos=0.0,
                              thickness=0.05, invert=False, domain_center=(0.9, 0.5, 0.4),
                              visible_materials=None, needed_keys=None):
    """
    Applies dynamic cross-section clipping and optional material ID visibility filtering
    to 3D particle positions and associated fields.
    Optimized for 2-3M particles: uses a 256-entry LUT instead of np.isin, returns zero-copy
    when all particles pass, and only slices `needed_keys` when specified.
    """
    n_pts = len(pos)
    if n_pts == 0:
        return pos, data_dict

    if slice_mode == "none" and visible_materials is None:
        return pos, data_dict

    cx, cy, cz = domain_center
    mode_lower = slice_mode.lower()
    mask = None

    if slice_mode != "none":
        x = pos[:, 0]
        y = pos[:, 1]
        z = pos[:, 2]
        if "side" in mode_lower or "tunnel" in mode_lower or "xz" in mode_lower or "vert" in mode_lower or "z" in mode_lower:
            threshold = cz + plane_pos
            mask = (z <= threshold) if not invert else (z >= threshold)
        elif "top" in mode_lower or "cavity" in mode_lower or "xy" in mode_lower or "horiz" in mode_lower or "y" in mode_lower:
            threshold = cy + plane_pos
            mask = (y <= threshold) if not invert else (y >= threshold)
        elif "axial" in mode_lower or "crater" in mode_lower or "yz" in mode_lower or "face" in mode_lower or "x" in mode_lower:
            threshold = cx + plane_pos
            mask = (x <= threshold) if not invert else (x >= threshold)
        elif "quarter" in mode_lower or "wedge" in mode_lower or "cad" in mode_lower or "90" in mode_lower:
            quad_mask = (y > cy + plane_pos) & (z > cz + plane_pos)
            mask = ~quad_mask if not invert else quad_mask
        elif "slab" in mode_lower or "2d" in mode_lower:
            thk = max(0.015, thickness)
            threshold = cz + plane_pos
            mask = (z >= threshold - thk / 2.0) & (z <= threshold + thk / 2.0)
            if invert:
                mask = ~mask

    if visible_materials is not None and "mat_id" in data_dict:
        mat_arr = data_dict["mat_id"]
        if len(mat_arr) == n_pts:
            if len(visible_materials) == 0:
                return pos[:0], {k: (v[:0] if hasattr(v, "__len__") and len(v) == n_pts else v) for k, v in data_dict.items()}
            vis_lut = np.zeros(256, dtype=np.bool_)
            for m_id in visible_materials:
                im = int(m_id)
                if 0 <= im < 256:
                    vis_lut[im] = True
            mat_mask = vis_lut[np.clip(mat_arr, 0, 255)]
            mask = mat_mask if mask is None else (mask & mat_mask)

    if mask is None or bool(mask.all()):
        return pos, data_dict

    filtered_pos = pos[mask]
    filtered_data = {}
    for k, v in data_dict.items():
        if needed_keys is not None and k not in needed_keys:
            continue
        if hasattr(v, "__len__") and len(v) == n_pts:
            filtered_data[k] = v[mask]
        else:
            filtered_data[k] = v

    return filtered_pos, filtered_data


@nb.njit(parallel=True, fastmath=True, cache=True)
def splat_spheres_3d_parallel(img_arr, z_buf, sx, sy, d_val, colors_rgb, radius, width, height, num_bands):
    """
    Ultra-optimized parallel 3D sphere rasterizer.
    Divides the screen into disjoint vertical bands and executes across CPU cores with zero write-race conditions.
    Achieves 50-80+ FPS on 400,000+ particles (a 35-40x rendering speedup over single-threaded splatting).
    """
    n = sx.shape[0]
    r_sq = radius * radius
    inv_r = 1.0 / radius
    inv_r_sq = 1.0 / r_sq

    # Directional key light from upper-left-front
    lx = 0.38
    ly = 0.62
    lz = 0.68

    band_h = (height + num_bands - 1) // num_bands

    for tid in nb.prange(num_bands):
        b_y0 = tid * band_h
        b_y1 = min(height, b_y0 + band_h)
        if b_y0 >= height:
            continue

        for p in range(n):
            cy = sy[p]
            if cy + radius < b_y0 or cy - radius >= b_y1:
                continue

            cx = sx[p]
            cz = d_val[p]
            if b_y0 <= cy < b_y1 and cz <= z_buf[cy, cx]:
                continue

            r_base = float(colors_rgb[p, 0])
            g_base = float(colors_rgb[p, 1])
            b_base = float(colors_rgb[p, 2])

            y_min = max(b_y0, cy - radius)
            y_max = min(b_y1 - 1, cy + radius)
            x_min = max(0, cx - radius)
            x_max = min(width - 1, cx + radius)

            for py in range(y_min, y_max + 1):
                dy = py - cy
                dy_sq = dy * dy
                ny = -float(dy) * inv_r
                for px in range(x_min, x_max + 1):
                    dx = px - cx
                    d2 = dx * dx + dy_sq
                    if d2 <= r_sq:
                        nz = math.sqrt(max(0.0, 1.0 - d2 * inv_r_sq))
                        nx = float(dx) * inv_r
                        z_surf = cz + nz * 0.05
                        if z_surf > z_buf[py, px]:
                            z_buf[py, px] = z_surf

                            diff = max(0.0, nx * lx + ny * ly + nz * lz)
                            spec_dot = max(0.0, nx * 0.2 + ny * 0.4 + nz * 0.89)
                            s2 = spec_dot * spec_dot
                            s4 = s2 * s2
                            spec = (s4 * s4 * s4) * 0.55
                            amb = 0.34
                            factor = min(1.4, amb + diff * 0.68 + spec)

                            img_arr[py, px, 0] = min(255, int(r_base * factor + spec * 220.0))
                            img_arr[py, px, 1] = min(255, int(g_base * factor + spec * 220.0))
                            img_arr[py, px, 2] = min(255, int(b_base * factor + spec * 220.0))
                            img_arr[py, px, 3] = 255


@nb.njit(fastmath=True, cache=True)
def splat_spheres_3d_numba(img_arr, z_buf, sx, sy, d_val, colors_rgb, radius, width, height):
    """
    Renders particles as dense, overlapping 3D spheres with Blinn-Phong specular lighting and z-buffering.
    Transforms sparse dots into a solid, watertight physical armor block and solid steel projectile.
    """
    n = sx.shape[0]
    r_sq = radius * radius

    # Directional key light from upper-left-front
    lx = 0.38
    ly = 0.62
    lz = 0.68

    for p in range(n):
        cx = sx[p]
        cy = sy[p]
        cz = d_val[p]

        # Early-Z occlusion check: if center pixel is already occluded by a closer particle,
        # skip this entire particle's bounding box calculation
        if cz <= z_buf[cy, cx]:
            continue

        r_base = colors_rgb[p, 0]
        g_base = colors_rgb[p, 1]
        b_base = colors_rgb[p, 2]

        y_min = max(0, cy - radius)
        y_max = min(height - 1, cy + radius)
        x_min = max(0, cx - radius)
        x_max = min(width - 1, cx + radius)

        for py in range(y_min, y_max + 1):
            dy = py - cy
            dy_sq = dy * dy
            for px in range(x_min, x_max + 1):
                dx = px - cx
                d2 = dx * dx + dy_sq
                if d2 <= r_sq:
                    nz = math.sqrt(max(0.0, 1.0 - d2 / r_sq))
                    nx = dx / radius
                    ny = -dy / radius

                    z_surf = cz + nz * 0.05
                    if z_surf > z_buf[py, px]:
                        z_buf[py, px] = z_surf

                        # Diffuse + Specular highlights
                        diff = max(0.0, nx * lx + ny * ly + nz * lz)
                        spec = (max(0.0, nx * 0.2 + ny * 0.4 + nz * 0.89)**12) * 0.55
                        amb = 0.34
                        factor = min(1.4, amb + diff * 0.68 + spec)

                        img_arr[py, px, 0] = min(255, int(r_base * factor + spec * 220))
                        img_arr[py, px, 1] = min(255, int(g_base * factor + spec * 220))
                        img_arr[py, px, 2] = min(255, int(b_base * factor + spec * 220))
                        img_arr[py, px, 3] = 255


@nb.njit(parallel=True, fastmath=True, cache=True)
def fused_project_and_zcull_numba(
    pos, cx, cy, cz,
    r00, r01, r02, r10, r11, r12, r20, r21, r22,
    scale, cx_screen, cy_screen, radius, width, height, step_sub, z_margin
):
    """
    Ultra-fast multi-core fused 3D projection + viewport clipping + per-pixel early-Z occlusion cull
    engineered for 2-3+ MILLION particles:
      1. Rotates & projects all particles in registers (zero 30 MB intermediate arrays).
      2. Builds a screen-space front depth map (z_pre) in parallel.
      3. Culls 85-95% of hidden interior particles BEFORE color lookup, sorting, or splatting,
         returning compact arrays of only the visible front-surface particles!
    """
    n_total = pos.shape[0]
    n_eff = (n_total + step_sub - 1) // step_sub

    tmp_sx = np.empty(n_eff, dtype=np.int32)
    tmp_sy = np.empty(n_eff, dtype=np.int32)
    tmp_z = np.empty(n_eff, dtype=np.float32)
    z_pre = np.full((height, width), -1e9, dtype=np.float32)

    x_max = width - radius
    y_max = height - radius

    # Pass 1a: Parallel fused rotate + project + viewport clip (NO shared writes to z_pre!)
    for i in nb.prange(n_eff):
        p = i * step_sub
        dx = pos[p, 0] - cx
        dy = pos[p, 1] - cy
        dz = pos[p, 2] - cz

        rx = r00 * dx + r01 * dy + r02 * dz
        ry = r10 * dx + r11 * dy + r12 * dz
        rz = r20 * dx + r21 * dy + r22 * dz

        sx_i = int(round(cx_screen + rx * scale))
        sy_i = int(round(cy_screen - ry * scale))

        if sx_i >= radius and sx_i < x_max and sy_i >= radius and sy_i < y_max:
            tmp_sx[i] = sx_i
            tmp_sy[i] = sy_i
            tmp_z[i] = rz
        else:
            tmp_sx[i] = -1

    # Pass 1b: Deterministic race-free front-Z prepass (~1 ms sequential for 1M particles)
    for i in range(n_eff):
        sx_i = tmp_sx[i]
        if sx_i >= 0:
            sy_i = tmp_sy[i]
            rz = tmp_z[i]
            if rz > z_pre[sy_i, sx_i]:
                z_pre[sy_i, sx_i] = rz

    # Pass 2: Parallel chunked counting of surviving front-surface particles
    n_chunks = 64
    chunk_sz = (n_eff + n_chunks - 1) // n_chunks
    chunk_counts = np.zeros(n_chunks, dtype=np.int32)

    for c in nb.prange(n_chunks):
        s0 = c * chunk_sz
        s1 = min(n_eff, s0 + chunk_sz)
        cnt = 0
        for i in range(s0, s1):
            sx_i = tmp_sx[i]
            if sx_i >= 0:
                sy_i = tmp_sy[i]
                if tmp_z[i] >= z_pre[sy_i, sx_i] - z_margin:
                    cnt += 1
                else:
                    tmp_sx[i] = -1
        chunk_counts[c] = cnt

    chunk_offsets = np.empty(n_chunks, dtype=np.int32)
    total_surv = 0
    for c in range(n_chunks):
        chunk_offsets[c] = total_surv
        total_surv += chunk_counts[c]

    out_idx = np.empty(total_surv, dtype=np.int32)
    out_sx = np.empty(total_surv, dtype=np.int32)
    out_sy = np.empty(total_surv, dtype=np.int32)
    out_z = np.empty(total_surv, dtype=np.float32)

    # Pass 3: Parallel compact scatter of surviving visible particles
    for c in nb.prange(n_chunks):
        s0 = c * chunk_sz
        s1 = min(n_eff, s0 + chunk_sz)
        dst = chunk_offsets[c]
        for i in range(s0, s1):
            sx_i = tmp_sx[i]
            if sx_i >= 0:
                out_idx[dst] = i * step_sub
                out_sx[dst] = sx_i
                out_sy[dst] = tmp_sy[i]
                out_z[dst] = tmp_z[i]
                dst += 1

    return out_idx, out_sx, out_sy, out_z


@nb.njit(fastmath=True, cache=True)
def coarse_front_to_back_order_numba(d_val):
    """
    O(N) 32-bin counting bucket sort (front-to-back) for early-Z occlusion culling.
    10-15x faster than np.argsort(-d_val) on 100k-500k particles while preserving
    nearly identical early-Z rejection rates.
    """
    n = d_val.shape[0]
    order = np.empty(n, dtype=np.int32)
    if n <= 1:
        if n == 1:
            order[0] = 0
        return order

    d_min = d_val[0]
    d_max = d_val[0]
    for i in range(1, n):
        v = d_val[i]
        if v < d_min:
            d_min = v
        elif v > d_max:
            d_max = v

    span = d_max - d_min
    if span <= 1e-7:
        for i in range(n):
            order[i] = i
        return order

    n_bins = 32
    inv_span = float(n_bins - 1) / span
    counts = np.zeros(n_bins, dtype=np.int32)
    bins = np.empty(n, dtype=np.int32)

    for i in range(n):
        # Larger d_val = closer to camera -> bin 0 (front-to-back)
        b = int((d_max - d_val[i]) * inv_span)
        if b < 0:
            b = 0
        elif b >= n_bins:
            b = n_bins - 1
        bins[i] = b
        counts[b] += 1

    offsets = np.empty(n_bins, dtype=np.int32)
    acc = 0
    for b in range(n_bins):
        offsets[b] = acc
        acc += counts[b]

    for i in range(n):
        b = bins[i]
        pos_idx = offsets[b]
        order[pos_idx] = i
        offsets[b] = pos_idx + 1

    return order


@nb.njit(inline="always", fastmath=True, cache=True)
def _hash3_grain(wx, wy, wz):
    """Fast branchless world-locked 3D procedural rolled-steel micro-grain in [-1, 1]."""
    ix = int(math.floor(wx * 220.0))
    iy = int(math.floor(wy * 220.0))
    iz = int(math.floor(wz * 220.0))
    h = (ix * 374761393 + iy * 668265263 + iz * 2147483647) & 0x7FFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0x7FFFFFFF
    h = h ^ (h >> 16)
    return (float(h & 0xFFFF) / 32767.5) - 1.0


@nb.njit(parallel=True, fastmath=True, cache=True)
def render_screen_space_smooth_surface_numba(
    img_arr, sx, sy, d_val, colors_rgb, mat_ids, dmg_vals, temp_vals,
    world_pos, vx_screen, vy_screen, speed_vals, is_proj_arr, cut_flags,
    radius, radius_proj, depth_scale_world, width, height, smooth_iters, apply_phys_fx, cinema_fx, spall_scale, light_mode=0, hide_dust=0,
    cut_n1x=0.0, cut_n1y=0.0, cut_n1z=1.0,
    cut_n2x=0.0, cut_n2y=1.0, cut_n2z=0.0,
    rim_strength=0.55,
    proj_scale=500.0
):
    """
    V9.15 Cinema PBR Multi-Core Parallel Screen-Space Surface Reconstruction:
      - Pass 1: Flat-disk splatting into material/damage/temperature/world-pos/cutaway G-buffer
      - Pass 2: Directional interior pinhole & micro-crack closing
      - Pass 3: Crease-preserving material-aware & cutaway-aware separable bilateral filter
      - Pass 4: CAD flat cutaway normal snap + zoom-adaptive plane-fit 3D normals + 2-pass normal polish
      - Pass 5: 3-point Studio Lighting (key + fill + grazing rim), HDRI reflections, 10-step cast shadows,
                2-ring SSAO, world-locked micro-grain, cutaway rim bevel, blackbody glow & ACES tonemap
      - Pass 6: Turbulent volumetric Fire -> Smoke cloud, quarter-res HDR bloom & spall spark streaks.
    """
    n = sx.shape[0]
    r_sq = radius * radius
    r_proj = max(1, int(radius_proj))
    r_sq_proj = float(r_proj * r_proj)
    inv_r_sq_proj = 1.0 / max(1.0, r_sq_proj)
    n_proj = is_proj_arr.shape[0]
    n_cut = cut_flags.shape[0]

    z_buf = np.full((height, width), -1e9, dtype=np.float32)
    r_buf = np.zeros((height, width), dtype=np.float32)
    g_buf = np.zeros((height, width), dtype=np.float32)
    b_buf = np.zeros((height, width), dtype=np.float32)
    dmg_buf = np.zeros((height, width), dtype=np.float32)
    tmp_buf = np.full((height, width), 298.0, dtype=np.float32)
    wx_buf = np.zeros((height, width), dtype=np.float32)
    wy_buf = np.zeros((height, width), dtype=np.float32)
    wz_buf = np.zeros((height, width), dtype=np.float32)
    mat_buf = np.full((height, width), -1, dtype=np.int32)
    mask_buf = np.zeros((height, width), dtype=np.uint8)
    spall_buf = np.zeros((height, width), dtype=np.uint8)
    cut_buf = np.zeros((height, width), dtype=np.uint8)

    # Pass 0: 3D Spatial-Isolation Detached-Spall Classifier (O(N), ~3ms)
    # Distinguishes TRUE detached flying spall (separated from intact solid in 3D space,
    # regardless of speed) from ATTACHED fractured crater-rim / petaling plate steel
    # (which sits right next to intact solid neighbors and must NEVER be hidden).
    is_broken_arr = np.zeros(n, dtype=np.uint8)
    if n > 0:
        xmin = world_pos[0, 0]
        xmax = xmin
        ymin = world_pos[0, 1]
        ymax = ymin
        zmin = world_pos[0, 2]
        zmax = zmin
        for p in range(1, n):
            px0 = world_pos[p, 0]
            py0 = world_pos[p, 1]
            pz0 = world_pos[p, 2]
            if px0 < xmin: xmin = px0
            elif px0 > xmax: xmax = px0
            if py0 < ymin: ymin = py0
            elif py0 > ymax: ymax = py0
            if pz0 < zmin: zmin = pz0
            elif pz0 > zmax: zmax = pz0

        cell_sz = 0.016  # 16 mm 3D voxel (~2-3x particle spacing)
        span_x = max(0.05, xmax - xmin)
        span_y = max(0.05, ymax - ymin)
        span_z = max(0.05, zmax - zmin)
        if span_x / cell_sz > 120.0:
            cell_sz = span_x / 120.0
        if span_y / cell_sz > 96.0:
            cell_sz = max(cell_sz, span_y / 96.0)
        if span_z / cell_sz > 96.0:
            cell_sz = max(cell_sz, span_z / 96.0)

        inv_cell = 1.0 / cell_sz
        gnx = min(124, int(span_x * inv_cell) + 3)
        gny = min(100, int(span_y * inv_cell) + 3)
        gnz = min(100, int(span_z * inv_cell) + 3)
        intact_grid = np.zeros((gnx, gny, gnz), dtype=np.uint16)
        broken_grid = np.zeros((gnx, gny, gnz), dtype=np.uint16)
        hide_spall_pre = 1 if float(spall_scale) <= 0.005 else 0

        n_spd0 = speed_vals.shape[0]
        for p in range(n):
            sp_p = speed_vals[p] if p < n_spd0 else 0.0
            is_pr_p = 1 if (p < n_proj and is_proj_arr[p] > 0) else 0
            gx = int((world_pos[p, 0] - xmin) * inv_cell) + 1
            gy = int((world_pos[p, 1] - ymin) * inv_cell) + 1
            gz = int((world_pos[p, 2] - zmin) * inv_cell) + 1
            if 0 <= gx < gnx and 0 <= gy < gny and 0 <= gz < gnz:
                # Any intact solid ARMOR counts as solid plate/scab (including shock-compressed zones & solid flying HESH scabs)
                if is_pr_p == 0 and dmg_vals[p] < 0.78:
                    if intact_grid[gx, gy, gz] < 65000:
                        intact_grid[gx, gy, gz] += 1
                elif mat_ids[p] != 3 and ((is_pr_p == 0 and dmg_vals[p] >= 0.78) or (is_pr_p == 1 and dmg_vals[p] >= 0.92 and sp_p >= 180.0)):
                    if broken_grid[gx, gy, gz] < 65000:
                        broken_grid[gx, gy, gz] += 1

        # V9.2.2 Resolution-Independent Density Scaling: measure average particles per occupied intact voxel
        # so chunk fusion behaves identically across balanced (8 mm), ultra (3.5 mm), and precision (1.5 mm)!
        occ_cells = 0
        tot_intact = 0
        for gx_i in range(gnx):
            for gy_i in range(gny):
                for gz_i in range(gnz):
                    c_v = int(intact_grid[gx_i, gy_i, gz_i])
                    if c_v > 0:
                        occ_cells += 1
                        tot_intact += c_v
        avg_per_cell = float(tot_intact) / float(max(1, occ_cells))
        intact_thresh = max(4, int(avg_per_cell * 0.40))
        # When hide_dust == 1, keep medium-to-large coherent torn steel chunks/petals (4.2x voxel density)
        # while stripping out sparse 1-2 px pulverized TV-static mist!
        chunk_thresh = max(14, int(avg_per_cell * (4.2 if hide_dust == 1 else 7.5)))

        for p in nb.prange(n):
            dp = dmg_vals[p]
            sp_p = speed_vals[p] if p < n_spd0 else 0.0
            is_pr_p = 1 if (p < n_proj and is_proj_arr[p] > 0) else 0
            # Detached fractured armor spall/ejecta OR shattered shell debris far from intact armor
            if (is_pr_p == 0 and dp >= 0.78) or (is_pr_p == 1 and dp >= 0.92 and sp_p >= 180.0):
                gx = int((world_pos[p, 0] - xmin) * inv_cell) + 1
                gy = int((world_pos[p, 1] - ymin) * inv_cell) + 1
                gz = int((world_pos[p, 2] - zmin) * inv_cell) + 1
                intact_nb = 0
                broken_nb = 0
                for dz in range(-1, 2):
                    zz = gz + dz
                    if 0 <= zz < gnz:
                        for dy in range(-1, 2):
                            yy = gy + dy
                            if 0 <= yy < gny:
                                for dx in range(-1, 2):
                                    xx = gx + dx
                                    if 0 <= xx < gnx:
                                        intact_nb += int(intact_grid[xx, yy, zz])
                                        broken_nb += int(broken_grid[xx, yy, zz])
                # Detached from intact solid plate => true spall!
                # V9.2.2 Density-Scaled Chunk Fusion: only genuinely dense torn metal slabs fuse,
                # while loose spraying ejecta render as sharp faceted metallic shards across all presets!
                if intact_nb < intact_thresh and (hide_spall_pre == 1 or broken_nb < chunk_thresh):
                    is_broken_arr[p] = 1

    # Pass 1: Multi-Core Band-Parallel Adaptive Splatting into G-buffer
    # - Intact armor, rod, and attached crater rims blend smoothly at full radius.
    # - Broken-out flying spall (damage >= 0.85 & speed >= 35 m/s, or damage >= 0.96) is NEVER hidden,
    #   but splats visually smaller (~48% radius) as sharp 3D metallic splinters.
    num_bands = 16
    band_h = (height + num_bands - 1) // num_bands
    inv_r_sq = 1.0 / max(1.0, float(r_sq))
    hide_spall = 1 if (float(spall_scale) <= 0.005 or hide_dust == 1) else 0
    sp_sc = max(0.01, min(1.0, float(spall_scale)))
    if sp_sc <= 0.25:
        # Ultra-fine 1x1 px pinpoint fragments (5x less visual clutter than 3x3 cross!)
        r_small = 0
        r_sq_small = 0.5
    else:
        r_small_f = max(1.0, float(radius) * sp_sc)
        r_small = max(1, int(math.floor(r_small_f)))
        # Keep small splinters round/diamond (never chunky 3x3 square blocks when r_small == 1!)
        r_sq_small = 1.05 if r_small == 1 else (r_small_f * r_small_f)
    inv_r_sq_small = 1.0 / max(1.0, r_sq_small)
    n_spd = speed_vals.shape[0]
    n_vscr = vx_screen.shape[0]
    d_cap_solid = depth_scale_world * 0.42
    d_cap_spall = depth_scale_world * 0.42

    for tid in nb.prange(num_bands):
        b_y0 = tid * band_h
        b_y1 = min(height, b_y0 + band_h)
        if b_y0 >= height:
            continue

        for p in range(n):
            cy = sy[p]
            dp = dmg_vals[p]
            mp = mat_ids[p]
            # V9.2.1: Detonated HE gas (mat_id=3, damage>0.85) is rendered in the volumetric
            # translucent Fire -> Smoke post-pass (Pass 6a) so it never hides solid steel/craters.
            if apply_phys_fx == 1 and mp == 3 and dp > 0.85:
                continue
            sp = speed_vals[p] if p < n_spd else 0.0
            is_pr = 1 if (p < n_proj and is_proj_arr[p] > 0) else 0
            is_broken = int(is_broken_arr[p])
            if is_broken == 1:
                if hide_spall == 1:
                    continue
                # V9.2.2 Temporally Coherent Faceted Metallic Shards (zero index-hash shimmer!)
                # Orientation, size & facet tilt derive smoothly from physical 3D velocity & damage
                # so shards NEVER flip, jump, or shimmer when other particles are culled or exit the arena.
                vxs = vx_screen[p] if p < n_vscr else 0.0
                vys = vy_screen[p] if p < n_vscr else 0.0
                vlen = math.sqrt(vxs * vxs + vys * vys)
                if vlen > 1.0:
                    inv_vl = 1.0 / vlen
                    cos_t = vxs * inv_vl
                    sin_t = vys * inv_vl
                else:
                    # Slow/stationary debris: deterministic orientation from material ID (stable across frames)
                    ang_s = float(mp % 7) * 0.4488
                    cos_t = math.cos(ang_s)
                    sin_t = math.sin(ang_s)

                # Smooth physical size & aspect variation driven by damage + speed (no random frame pops!)
                dmg_f = min(1.0, max(0.0, (dp - 0.78) / 0.22))
                spd_f = min(1.0, sp / 1200.0)
                base_sh = max(1.30, float(r_small)) * (1.12 - 0.30 * dmg_f)
                rad_long = max(1.0, base_sh * (1.35 + 0.55 * spd_f))
                rad_short = max(0.65, base_sh * (0.62 - 0.18 * spd_f))
                rad_p = max(1, int(math.ceil(rad_long)) + 1)

                cx = sx[p]
                cy = sy[p]
                if cy + rad_p < b_y0 or cy - rad_p >= b_y1:
                    continue

                cz = d_val[p]

                rc = float(colors_rgb[p, 0])
                gc = float(colors_rgb[p, 1])
                bc = float(colors_rgb[p, 2])
                tp = temp_vals[p]
                wxp = world_pos[p, 0]
                wyp = world_pos[p, 1]
                wzp = world_pos[p, 2]

                inv_rl = 1.0 / (rad_long + 0.35)
                inv_rs_s = 1.0 / (rad_short + 0.35)
                # Smooth flat-faceted metallic tilt aligned with flight vector (steady specular glint)
                u_tx = 0.55 * cos_t - 0.35 * sin_t
                u_ty = 0.55 * sin_t + 0.35 * cos_t

                y_min = max(b_y0, cy - rad_p)
                y_max = min(b_y1 - 1, cy + rad_p)
                x_min = max(0, cx - rad_p)
                x_max = min(width - 1, cx + rad_p)

                for py in range(y_min, y_max + 1):
                    dy_f = float(py - cy)
                    for px in range(x_min, x_max + 1):
                        dx_f = float(px - cx)
                        lx_s = dx_f * cos_t + dy_f * sin_t
                        ly_s = -dx_f * sin_t + dy_f * cos_t
                        ax = abs(lx_s) * inv_rl
                        # Asymmetric wedge taper: pointed leading edge, jagged torn trailing base
                        taper = max(0.38, 1.0 - 0.32 * (lx_s * inv_rl))
                        ay = abs(ly_s) * inv_rs_s / taper
                        # Angular diamond/faceted shard silhouette (never circular!)
                        m_edge = ax + ay * 0.90 + 0.32 * max(ax, ay)
                        if m_edge <= 1.24:
                            z_surf = cz + (lx_s * u_tx + ly_s * u_ty) * inv_rl * d_cap_spall * 0.42 + (0.14 - 0.10 * m_edge) * d_cap_spall
                            if z_surf > z_buf[py, px]:
                                z_buf[py, px] = z_surf
                                r_buf[py, px] = rc
                                g_buf[py, px] = gc
                                b_buf[py, px] = bc
                                dmg_buf[py, px] = dp
                                tmp_buf[py, px] = tp
                                wx_buf[py, px] = wxp
                                wy_buf[py, px] = wyp
                                wz_buf[py, px] = wzp
                                mat_buf[py, px] = mp
                                mask_buf[py, px] = 1
                                spall_buf[py, px] = 1
                                cut_buf[py, px] = 0
                continue
            elif is_pr == 1:
                rad_p = r_proj
                r_sq_use = 1.05 if r_proj == 1 else r_sq_proj
                inv_r_use = 1.0 / r_sq_use
            else:
                rad_p = radius
                r_sq_use = float(r_sq)
                inv_r_use = inv_r_sq

            if cy + rad_p < b_y0 or cy - rad_p >= b_y1:
                continue

            cx = sx[p]
            cz = d_val[p]

            rc = float(colors_rgb[p, 0])
            gc = float(colors_rgb[p, 1])
            bc = float(colors_rgb[p, 2])
            tp = temp_vals[p]
            wxp = world_pos[p, 0]
            wyp = world_pos[p, 1]
            wzp = world_pos[p, 2]
            cf_p = cut_flags[p] if p < n_cut else np.uint8(0)

            y_min = max(b_y0, cy - rad_p)
            y_max = min(b_y1 - 1, cy + rad_p)
            x_min = max(0, cx - rad_p)
            x_max = min(width - 1, cx + rad_p)

            for py in range(y_min, y_max + 1):
                dy = py - cy
                dy_sq = dy * dy
                for px in range(x_min, x_max + 1):
                    dx = px - cx
                    d2 = float(dx * dx + dy_sq)
                    if d2 <= r_sq_use:
                        q = d2 * inv_r_use
                        nz = math.sqrt(max(0.0, 1.0 - q))
                        z_surf = cz + nz * (d_cap_spall if is_broken == 1 else d_cap_solid)
                        # Strictly deterministic order-independent front-most Z (eliminates bucket-shuffle flicker!)
                        if z_surf > z_buf[py, px]:
                            z_buf[py, px] = z_surf
                            r_buf[py, px] = rc
                            g_buf[py, px] = gc
                            b_buf[py, px] = bc
                            dmg_buf[py, px] = dp
                            tmp_buf[py, px] = tp
                            wx_buf[py, px] = wxp
                            wy_buf[py, px] = wyp
                            wz_buf[py, px] = wzp
                            mat_buf[py, px] = mp
                            mask_buf[py, px] = 1
                            spall_buf[py, px] = is_broken
                            cut_buf[py, px] = cf_p

    # Pass 2: 3-Pass Parallel Directional Pinhole & Micro-Crack Closing
    z_temp = z_buf.copy()
    r_temp = r_buf.copy()
    g_temp = g_buf.copy()
    b_temp = b_buf.copy()
    dmg_temp = dmg_buf.copy()
    tmp_temp = tmp_buf.copy()
    wx_temp = wx_buf.copy()
    wy_temp = wy_buf.copy()
    wz_temp = wz_buf.copy()
    mat_temp = mat_buf.copy()
    mask_temp = mask_buf.copy()
    cut_temp = cut_buf.copy()

    close_iters = 5 if hide_spall == 1 else 3
    z_fg_gap = depth_scale_world * 0.85
    for close_pass in range(close_iters):
        for py in nb.prange(2, height - 2):
            for px in range(2, width - 2):
                if mask_buf[py, px] == 0:
                    horiz_bridge = (mask_buf[py, px - 1] == 1 and mask_buf[py, px + 1] == 1)
                    vert_bridge = (mask_buf[py - 1, px] == 1 and mask_buf[py + 1, px] == 1)
                    cnt = 0
                    z_sum = 0.0
                    r_sum = 0.0
                    g_sum = 0.0
                    b_sum = 0.0
                    d_sum = 0.0
                    t_sum = 0.0
                    wx_sum = 0.0
                    wy_sum = 0.0
                    wz_sum = 0.0
                    best_z = -1e9
                    best_m = -1
                    best_cut = np.uint8(0)
                    for ky in range(-1, 2):
                        for kx in range(-1, 2):
                            if mask_buf[py + ky, px + kx] == 1:
                                cnt += 1
                                zn = z_buf[py + ky, px + kx]
                                z_sum += zn
                                r_sum += r_buf[py + ky, px + kx]
                                g_sum += g_buf[py + ky, px + kx]
                                b_sum += b_buf[py + ky, px + kx]
                                d_sum += dmg_buf[py + ky, px + kx]
                                t_sum += tmp_buf[py + ky, px + kx]
                                wx_sum += wx_buf[py + ky, px + kx]
                                wy_sum += wy_buf[py + ky, px + kx]
                                wz_sum += wz_buf[py + ky, px + kx]
                                if zn > best_z:
                                    best_z = zn
                                    best_m = mat_buf[py + ky, px + kx]
                                    best_cut = cut_buf[py + ky, px + kx]
                    if cnt >= 5 or ((horiz_bridge or vert_bridge) and cnt >= 3):
                        inv_c = 1.0 / float(cnt)
                        z_temp[py, px] = z_sum * inv_c
                        r_temp[py, px] = r_sum * inv_c
                        g_temp[py, px] = g_sum * inv_c
                        b_temp[py, px] = b_sum * inv_c
                        dmg_temp[py, px] = d_sum * inv_c
                        tmp_temp[py, px] = t_sum * inv_c
                        wx_temp[py, px] = wx_sum * inv_c
                        wy_temp[py, px] = wy_sum * inv_c
                        wz_temp[py, px] = wz_sum * inv_c
                        mat_temp[py, px] = best_m
                        mask_temp[py, px] = 1
                        cut_temp[py, px] = best_cut
                else:
                    # V9.3.0 Foreground Depth-Pinhole Closing:
                    # Closes 1-2 px screen-door gaps on a foreground shell/plate when a deeper
                    # background object (armor/gel/crater wall) is poking through behind it!
                    zc_bg = z_buf[py, px]
                    z_thr = zc_bg + z_fg_gap
                    horiz_fg = (
                        mask_buf[py, px - 1] == 1 and spall_buf[py, px - 1] == 0 and z_buf[py, px - 1] > z_thr and
                        mask_buf[py, px + 1] == 1 and spall_buf[py, px + 1] == 0 and z_buf[py, px + 1] > z_thr
                    )
                    vert_fg = (
                        mask_buf[py - 1, px] == 1 and spall_buf[py - 1, px] == 0 and z_buf[py - 1, px] > z_thr and
                        mask_buf[py + 1, px] == 1 and spall_buf[py + 1, px] == 0 and z_buf[py + 1, px] > z_thr
                    )
                    diag1_fg = (
                        mask_buf[py - 1, px - 1] == 1 and spall_buf[py - 1, px - 1] == 0 and z_buf[py - 1, px - 1] > z_thr and
                        mask_buf[py + 1, px + 1] == 1 and spall_buf[py + 1, px + 1] == 0 and z_buf[py + 1, px + 1] > z_thr
                    )
                    diag2_fg = (
                        mask_buf[py - 1, px + 1] == 1 and spall_buf[py - 1, px + 1] == 0 and z_buf[py - 1, px + 1] > z_thr and
                        mask_buf[py + 1, px - 1] == 1 and spall_buf[py + 1, px - 1] == 0 and z_buf[py + 1, px - 1] > z_thr
                    )
                    cnt = 0
                    z_sum = 0.0
                    r_sum = 0.0
                    g_sum = 0.0
                    b_sum = 0.0
                    d_sum = 0.0
                    t_sum = 0.0
                    wx_sum = 0.0
                    wy_sum = 0.0
                    wz_sum = 0.0
                    best_z = -1e9
                    best_m = -1
                    best_cut = np.uint8(0)
                    for ky in range(-1, 2):
                        for kx in range(-1, 2):
                            if mask_buf[py + ky, px + kx] == 1 and spall_buf[py + ky, px + kx] == 0:
                                zn = z_buf[py + ky, px + kx]
                                if zn > z_thr:
                                    cnt += 1
                                    z_sum += zn
                                    r_sum += r_buf[py + ky, px + kx]
                                    g_sum += g_buf[py + ky, px + kx]
                                    b_sum += b_buf[py + ky, px + kx]
                                    d_sum += dmg_buf[py + ky, px + kx]
                                    t_sum += tmp_buf[py + ky, px + kx]
                                    wx_sum += wx_buf[py + ky, px + kx]
                                    wy_sum += wy_buf[py + ky, px + kx]
                                    wz_sum += wz_buf[py + ky, px + kx]
                                    if zn > best_z:
                                        best_z = zn
                                        best_m = mat_buf[py + ky, px + kx]
                                        best_cut = cut_buf[py + ky, px + kx]
                    if cnt >= 4 or ((horiz_fg or vert_fg or diag1_fg or diag2_fg) and cnt >= 2):
                        inv_c = 1.0 / float(cnt)
                        z_temp[py, px] = z_sum * inv_c
                        r_temp[py, px] = r_sum * inv_c
                        g_temp[py, px] = g_sum * inv_c
                        b_temp[py, px] = b_sum * inv_c
                        dmg_temp[py, px] = d_sum * inv_c
                        tmp_temp[py, px] = t_sum * inv_c
                        wx_temp[py, px] = wx_sum * inv_c
                        wy_temp[py, px] = wy_sum * inv_c
                        wz_temp[py, px] = wz_sum * inv_c
                        mat_temp[py, px] = best_m
                        mask_temp[py, px] = 1
                        spall_buf[py, px] = 0
                        cut_temp[py, px] = best_cut

        for py in nb.prange(height):
            for px in range(width):
                z_buf[py, px] = z_temp[py, px]
                r_buf[py, px] = r_temp[py, px]
                g_buf[py, px] = g_temp[py, px]
                b_buf[py, px] = b_temp[py, px]
                dmg_buf[py, px] = dmg_temp[py, px]
                tmp_buf[py, px] = tmp_temp[py, px]
                wx_buf[py, px] = wx_temp[py, px]
                wy_buf[py, px] = wy_temp[py, px]
                wz_buf[py, px] = wz_temp[py, px]
                mat_buf[py, px] = mat_temp[py, px]
                mask_buf[py, px] = mask_temp[py, px]
                cut_buf[py, px] = cut_temp[py, px]

    # Pass 2b: Silhouette Contour Despeckle & Staircase Nub Smoothing (removes 1-px fringe teeth &
    # outer diagonal staircase nubs on intact surfaces like tilted APFSDS shafts & curved turrets)
    for py in nb.prange(2, height - 2):
        for px in range(2, width - 2):
            if mask_buf[py, px] == 1 and spall_buf[py, px] == 0:
                c_card = (
                    int(mask_buf[py, px - 1]) + int(mask_buf[py, px + 1]) +
                    int(mask_buf[py - 1, px]) + int(mask_buf[py + 1, px])
                )
                if c_card <= 1:
                    mask_temp[py, px] = 0
                else:
                    mask_temp[py, px] = 1
            else:
                mask_temp[py, px] = mask_buf[py, px]
    for py in nb.prange(2, height - 2):
        for px in range(2, width - 2):
            mask_buf[py, px] = mask_temp[py, px]

    # Pass 3: Dense Scale-Adaptive Crease-Preserving Bilateral Depth & Albedo Filter
    # Uses dense step=1 (and step=2 only for wide-radius smooths) with zoom-adaptive k_rad
    # so high-zoom curved armor has ZERO checkerboard/waffle dimples, while depth flows smoothly
    # across coplanar multi-material boundaries (e.g. DU rod + Al sabot + Cu obturator band).
    sigma_depth = max(0.008, depth_scale_world * 2.2)
    sigma_cut = sigma_depth * 2.4
    inv_2sigma_d2 = 0.5 / (sigma_depth * sigma_depth)
    k_rad = max(3, min(11, int(radius * 0.90)))
    inv_2sigma_s2 = 0.5 / max(1.0, float(k_rad * k_rad) * 0.55)

    w_spat = np.empty(2 * k_rad + 1, dtype=np.float32)
    for k_idx in range(-k_rad, k_rad + 1):
        w_spat[k_idx + k_rad] = math.exp(-float(k_idx * k_idx) * inv_2sigma_s2)

    for s_iter in range(smooth_iters):
        step = 2 if (s_iter == smooth_iters - 1 and smooth_iters >= 3 and radius >= 6) else 1
        margin = k_rad * step
        if margin >= width // 2 or margin >= height // 2:
            step = 1
            margin = k_rad
        for py in nb.prange(height):
            for px in range(margin, width - margin):
                if mask_buf[py, px] == 0 or spall_buf[py, px] == 1:
                    z_temp[py, px] = z_buf[py, px]
                    r_temp[py, px] = r_buf[py, px]
                    g_temp[py, px] = g_buf[py, px]
                    b_temp[py, px] = b_buf[py, px]
                    continue
                z0 = z_buf[py, px]
                m0 = mat_buf[py, px]
                d0 = dmg_buf[py, px]
                c0 = cut_buf[py, px]
                # Minmod 1-px horizontal depth slope for tangent-plane-compensated bilateral smoothing
                ok_l = (mask_buf[py, px - 1] == 1 and spall_buf[py, px - 1] == 0 and cut_buf[py, px - 1] == c0)
                ok_r = (mask_buf[py, px + 1] == 1 and spall_buf[py, px + 1] == 0 and cut_buf[py, px + 1] == c0)
                dl = (z0 - z_buf[py, px - 1]) if ok_l else 0.0
                dr = (z_buf[py, px + 1] - z0) if ok_r else 0.0
                ok_l = ok_l and (abs(dl) < sigma_cut * 1.8)
                ok_r = ok_r and (abs(dr) < sigma_cut * 1.8)
                if ok_l and ok_r:
                    sz_x = dl if abs(dl) < abs(dr) else dr
                elif ok_l:
                    sz_x = dl
                elif ok_r:
                    sz_x = dr
                else:
                    sz_x = 0.0
                if sz_x > sigma_cut:
                    sz_x = sigma_cut
                elif sz_x < -sigma_cut:
                    sz_x = -sigma_cut
                wz_sum = 1.0
                z_acc = z0
                wc_sum = 1.0
                r_acc = r_buf[py, px]
                g_acc = g_buf[py, px]
                b_acc = b_buf[py, px]
                for kx in range(-k_rad, k_rad + 1):
                    if kx == 0:
                        continue
                    nx_p = px + kx * step
                    if mask_buf[py, nx_p] == 1:
                        # Preserve razor-sharp CAD cutaway edges, fracture lips & material seams
                        if cut_buf[py, nx_p] != c0 or abs(dmg_buf[py, nx_p] - d0) > 0.38:
                            continue
                        dev = (z_buf[py, nx_p] - z0) - sz_x * float(kx * step)
                        if abs(dev) < sigma_cut:
                            w = w_spat[kx + k_rad] * math.exp(-(dev * dev) * inv_2sigma_d2)
                            if mat_buf[py, nx_p] != m0:
                                w *= 0.20
                            wz_sum += w
                            z_acc += z_buf[py, nx_p] * w
                            # Keep albedo razor-sharp (only blend immediate +/-1 px same-material neighbors)
                            # while depth smooths across the full +/-k_rad window!
                            if abs(kx) == 1 and mat_buf[py, nx_p] == m0:
                                wc = w * 0.35
                                wc_sum += wc
                                r_acc += r_buf[py, nx_p] * wc
                                g_acc += g_buf[py, nx_p] * wc
                                b_acc += b_buf[py, nx_p] * wc
                z_temp[py, px] = z_acc / wz_sum
                inv_wc = 1.0 / wc_sum
                r_temp[py, px] = r_acc * inv_wc
                g_temp[py, px] = g_acc * inv_wc
                b_temp[py, px] = b_acc * inv_wc

        for py in nb.prange(margin, height - margin):
            for px in range(width):
                if mask_buf[py, px] == 0 or spall_buf[py, px] == 1:
                    continue
                z0 = z_temp[py, px]
                m0 = mat_buf[py, px]
                d0 = dmg_buf[py, px]
                c0 = cut_buf[py, px]
                # Minmod 1-px vertical depth slope for tangent-plane-compensated bilateral smoothing
                ok_u = (mask_buf[py - 1, px] == 1 and spall_buf[py - 1, px] == 0 and cut_buf[py - 1, px] == c0)
                ok_d = (mask_buf[py + 1, px] == 1 and spall_buf[py + 1, px] == 0 and cut_buf[py + 1, px] == c0)
                du = (z0 - z_temp[py - 1, px]) if ok_u else 0.0
                dd = (z_temp[py + 1, px] - z0) if ok_d else 0.0
                ok_u = ok_u and (abs(du) < sigma_cut * 1.8)
                ok_d = ok_d and (abs(dd) < sigma_cut * 1.8)
                if ok_u and ok_d:
                    sz_y = du if abs(du) < abs(dd) else dd
                elif ok_u:
                    sz_y = du
                elif ok_d:
                    sz_y = dd
                else:
                    sz_y = 0.0
                if sz_y > sigma_cut:
                    sz_y = sigma_cut
                elif sz_y < -sigma_cut:
                    sz_y = -sigma_cut
                wz_sum = 1.0
                z_acc = z0
                wc_sum = 1.0
                r_acc = r_temp[py, px]
                g_acc = g_temp[py, px]
                b_acc = b_temp[py, px]
                for ky in range(-k_rad, k_rad + 1):
                    if ky == 0:
                        continue
                    ny_p = py + ky * step
                    if mask_buf[ny_p, px] == 1:
                        if cut_buf[ny_p, px] != c0 or abs(dmg_buf[ny_p, px] - d0) > 0.38:
                            continue
                        dev = (z_temp[ny_p, px] - z0) - sz_y * float(ky * step)
                        if abs(dev) < sigma_cut:
                            w = w_spat[ky + k_rad] * math.exp(-(dev * dev) * inv_2sigma_d2)
                            if mat_buf[ny_p, px] != m0:
                                w *= 0.20
                            wz_sum += w
                            z_acc += z_temp[ny_p, px] * w
                            if abs(ky) == 1 and mat_buf[ny_p, px] == m0:
                                wc = w * 0.35
                                wc_sum += wc
                                r_acc += r_temp[ny_p, px] * wc
                                g_acc += g_temp[ny_p, px] * wc
                                b_acc += b_temp[ny_p, px] * wc
                z_buf[py, px] = z_acc / wz_sum
                inv_wc = 1.0 / wc_sum
                r_buf[py, px] = r_acc * inv_wc
                g_buf[py, px] = g_acc * inv_wc
                b_buf[py, px] = b_acc * inv_wc

    # Pass 4a: Zoom-Adaptive Weighted Least-Squares Local Plane-Fit 3D Surface Normals
    nx_buf = np.zeros((height, width), dtype=np.float32)
    ny_buf = np.zeros((height, width), dtype=np.float32)
    nz_buf = np.ones((height, width), dtype=np.float32)
    nx_tmp = np.zeros((height, width), dtype=np.float32)
    ny_tmp = np.zeros((height, width), dtype=np.float32)
    nz_tmp = np.ones((height, width), dtype=np.float32)

    normal_gain = max(50.0, float(proj_scale))
    edge_cut = max(0.008, depth_scale_world * 2.2)
    p_rad = max(2, min(5, int(radius * 0.45)))

    for py in nb.prange(p_rad, height - p_rad):
        for px in range(p_rad, width - p_rad):
            if mask_buf[py, px] == 0:
                continue
            cf_c = cut_buf[py, px]
            if cf_c == 1:
                nx_buf[py, px] = cut_n1x
                ny_buf[py, px] = cut_n1y
                nz_buf[py, px] = cut_n1z
                continue
            elif cf_c == 2:
                nx_buf[py, px] = cut_n2x
                ny_buf[py, px] = cut_n2y
                nz_buf[py, px] = cut_n2z
                continue
            z_c = z_buf[py, px]
            if spall_buf[py, px] == 1:
                # V9.2.3 Depth-Gated Facet Gradient for Spall Shards:
                # Ignore depth-cliff neighbors (>= edge_cut) from overlapping shards behind/in front
                # so dz_dx/dz_dy never explode and crush flying steel shrapnel into black static noise!
                z_r = z_buf[py, px + 1] if (mask_buf[py, px + 1] == 1 and abs(z_buf[py, px + 1] - z_c) < edge_cut) else z_c
                z_l = z_buf[py, px - 1] if (mask_buf[py, px - 1] == 1 and abs(z_buf[py, px - 1] - z_c) < edge_cut) else z_c
                z_u = z_buf[py - 1, px] if (mask_buf[py - 1, px] == 1 and abs(z_buf[py - 1, px] - z_c) < edge_cut) else z_c
                z_d = z_buf[py + 1, px] if (mask_buf[py + 1, px] == 1 and abs(z_buf[py + 1, px] - z_c) < edge_cut) else z_c
                dz_dx = max(-1.35, min(1.35, (z_r - z_l) * 0.5 * normal_gain))
                dz_dy = max(-1.35, min(1.35, (z_u - z_d) * 0.5 * normal_gain))
            else:
                # Tangent-plane-gated weighted least-squares plane fit with exact geometric normal_gain
                d_c = dmg_buf[py, px]
                m_c = mat_buf[py, px]
                is_intact = 1 if d_c < 0.12 else 0
                p_loc = min(7, p_rad + 2) if is_intact == 1 else p_rad
                if py < p_loc or py >= height - p_loc or px < p_loc or px >= width - p_loc:
                    p_loc = p_rad
                # Local 1-px minmod slopes (in (fx=kx, fy=-ky) coordinates)
                slope_lim = edge_cut * 2.5
                ok_l = (mask_buf[py, px - 1] == 1 and spall_buf[py, px - 1] == 0 and cut_buf[py, px - 1] == 0 and mat_buf[py, px - 1] == m_c)
                ok_r = (mask_buf[py, px + 1] == 1 and spall_buf[py, px + 1] == 0 and cut_buf[py, px + 1] == 0 and mat_buf[py, px + 1] == m_c)
                dl = (z_c - z_buf[py, px - 1]) if ok_l else 0.0
                dr = (z_buf[py, px + 1] - z_c) if ok_r else 0.0
                ok_l = ok_l and (abs(dl) < slope_lim)
                ok_r = ok_r and (abs(dr) < slope_lim)
                if ok_l and ok_r:
                    sz_x = dl if abs(dl) < abs(dr) else dr
                elif ok_l:
                    sz_x = dl
                elif ok_r:
                    sz_x = dr
                else:
                    sz_x = 0.0
                ok_u = (mask_buf[py - 1, px] == 1 and spall_buf[py - 1, px] == 0 and cut_buf[py - 1, px] == 0 and mat_buf[py - 1, px] == m_c)
                ok_d = (mask_buf[py + 1, px] == 1 and spall_buf[py + 1, px] == 0 and cut_buf[py + 1, px] == 0 and mat_buf[py + 1, px] == m_c)
                # fy = -ky: (py - 1) is fy = +1, (py + 1) is fy = -1
                du = (z_buf[py - 1, px] - z_c) if ok_u else 0.0
                dd = (z_c - z_buf[py + 1, px]) if ok_d else 0.0
                ok_u = ok_u and (abs(du) < slope_lim)
                ok_d = ok_d and (abs(dd) < slope_lim)
                if ok_u and ok_d:
                    sz_y = du if abs(du) < abs(dd) else dd
                elif ok_u:
                    sz_y = du
                elif ok_d:
                    sz_y = dd
                else:
                    sz_y = 0.0
                s_xx = 0.0
                s_yy = 0.0
                s_xz = 0.0
                s_yz = 0.0
                for ky in range(-p_loc, p_loc + 1):
                    ny_p = py + ky
                    fy = float(-ky)
                    for kx in range(-p_loc, p_loc + 1):
                        if kx == 0 and ky == 0:
                            continue
                        nx_p = px + kx
                        if mask_buf[ny_p, nx_p] == 1 and spall_buf[ny_p, nx_p] == 0:
                            if cut_buf[ny_p, nx_p] != 0:
                                continue
                            if is_intact == 1 and (mat_buf[ny_p, nx_p] != m_c or abs(dmg_buf[ny_p, nx_p] - d_c) > 0.30):
                                continue
                            fx = float(kx)
                            dz = z_buf[ny_p, nx_p] - z_c
                            dev = dz - (sz_x * fx + sz_y * fy)
                            if abs(dev) < edge_cut:
                                w = 1.0 / (1.0 + 0.22 * (fx * fx + fy * fy))
                                s_xx += w * fx * fx
                                s_yy += w * fy * fy
                                s_xz += w * fx * dz
                                s_yz += w * fy * dz
                dz_dx = (s_xz / s_xx) * normal_gain if s_xx > 1e-4 else 0.0
                dz_dy = (s_yz / s_yy) * normal_gain if s_yy > 1e-4 else 0.0

            nx = -dz_dx
            ny = -dz_dy
            nz = 1.0
            inv_len = 1.0 / math.sqrt(nx * nx + ny * ny + nz * nz)
            nx_buf[py, px] = nx * inv_len
            ny_buf[py, px] = ny * inv_len
            nz_buf[py, px] = nz * inv_len

    # Pass 4b: 2-Pass Normal- & Depth-Consistent 3x3 Normal Polish (smooths intact plates, keeps 90-deg edges crisp)
    polish_cut = edge_cut * 1.5
    for _ in range(2):
        for py in nb.prange(2, height - 2):
            for px in range(2, width - 2):
                if mask_buf[py, px] == 0:
                    continue
                if spall_buf[py, px] == 1 or cut_buf[py, px] > 0:
                    nx_tmp[py, px] = nx_buf[py, px]
                    ny_tmp[py, px] = ny_buf[py, px]
                    nz_tmp[py, px] = nz_buf[py, px]
                    continue
                z_c = z_buf[py, px]
                c_c = cut_buf[py, px]
                nxc = nx_buf[py, px]
                nyc = ny_buf[py, px]
                nzc = nz_buf[py, px]
                nx_s = nxc * 2.0
                ny_s = nyc * 2.0
                nz_s = nzc * 2.0
                for ky in range(-1, 2):
                    for kx in range(-1, 2):
                        if ky == 0 and kx == 0:
                            continue
                        ny_p = py + ky
                        nx_p = px + kx
                        if mask_buf[ny_p, nx_p] == 1 and cut_buf[ny_p, nx_p] == c_c:
                            if abs(z_buf[ny_p, nx_p] - z_c) < polish_cut:
                                nd_n = nxc * nx_buf[ny_p, nx_p] + nyc * ny_buf[ny_p, nx_p] + nzc * nz_buf[ny_p, nx_p]
                                if nd_n > 0.82:
                                    nx_s += nx_buf[ny_p, nx_p]
                                    ny_s += ny_buf[ny_p, nx_p]
                                    nz_s += nz_buf[ny_p, nx_p]
                inv_n = 1.0 / max(1e-6, math.sqrt(nx_s * nx_s + ny_s * ny_s + nz_s * nz_s))
                nx_tmp[py, px] = nx_s * inv_n
                ny_tmp[py, px] = ny_s * inv_n
                nz_tmp[py, px] = nz_s * inv_n
        for py in nb.prange(2, height - 2):
            for px in range(2, width - 2):
                nx_buf[py, px] = nx_tmp[py, px]
                ny_buf[py, px] = ny_tmp[py, px]
                nz_buf[py, px] = nz_tmp[py, px]

    # Pass 5: HDRI Reflections, Screen-Space Directional Cast Shadows, 2-Ring SSAO,
    # World-Locked Steel Micro-Grain, Raw Fractured Crater Sheen, Blackbody Glow & ACES Tonemap
    lx = 0.40
    ly = 0.62
    lz = 0.67
    hx = 0.21
    hy = 0.34
    hz = 0.92
    # Cool fill light & grazing 3-point rim backlight (normalized)
    inv_fl = 1.0 / math.sqrt(0.62 * 0.62 + 0.22 * 0.22 + 0.42 * 0.42)
    flx = -0.62 * inv_fl
    fly = -0.22 * inv_fl
    flz = 0.42 * inv_fl
    inv_rl = 1.0 / math.sqrt(0.52 * 0.52 + 0.56 * 0.56 + 0.64 * 0.64)
    rlx = -0.52 * inv_rl
    rly = 0.56 * inv_rl
    rlz = -0.64 * inv_rl
    rim_w_base = float(rim_strength) * (0.50 if light_mode == 1 else 1.0)
    rim_tr = 0.94 if light_mode == 1 else 0.76
    rim_tg = 0.96 if light_mode == 1 else 0.88
    rim_tb = 1.00
    ao_min = depth_scale_world * 0.42
    ao_max = sigma_depth * 3.0
    inv_ao_scale = 1.0 / max(1e-6, depth_scale_world * 0.65)
    sh_z_step = depth_scale_world * 0.48
    sh_z_bias = depth_scale_world * 0.45

    # Quarter-res HDR bloom buffer for fiery thermal halos
    bw = max(4, width // 4)
    bh = max(4, height // 4)
    bloom_r = np.zeros((bh, bw), dtype=np.float32)
    bloom_g = np.zeros((bh, bw), dtype=np.float32)
    bloom_b = np.zeros((bh, bw), dtype=np.float32)

    for py in nb.prange(5, height - 5):
        for px in range(5, width - 5):
            if mask_buf[py, px] == 0:
                continue

            z_c = z_buf[py, px]
            m_c = mat_buf[py, px]
            nx = nx_buf[py, px]
            ny = ny_buf[py, px]
            nz = nz_buf[py, px]

            # 2-Ring Multi-Scale SSAO
            ao_occ = 0.0
            for oy, ox in ((-2, 0), (2, 0), (0, -2), (0, 2), (-2, -2), (-2, 2), (2, -2), (2, 2)):
                if mask_buf[py + oy, px + ox] == 1:
                    dz_ao = z_buf[py + oy, px + ox] - z_c
                    if dz_ao > ao_min and dz_ao < ao_max:
                        ao_occ += min(1.0, dz_ao * inv_ao_scale)
            for oy, ox in ((-5, 0), (5, 0), (0, -5), (0, 5), (-4, -4), (-4, 4), (4, -4), (4, 4)):
                if mask_buf[py + oy, px + ox] == 1:
                    dz_ao = z_buf[py + oy, px + ox] - z_c
                    if dz_ao > ao_min * 1.5 and dz_ao < ao_max * 1.5:
                        ao_occ += 0.55 * min(1.0, dz_ao * inv_ao_scale)
            ao = max(0.38, 1.0 - ao_occ * 0.048)
            if spall_buf[py, px] == 1:
                # Keep detached flying steel shards bright & metallic instead of black SSAO-crushed soot
                ao = max(0.72, 0.45 + 0.55 * ao)

            # Phase 1: 10-Step Screen-Space Directional Cast Shadows along key light (lx, -ly, lz)
            shadow = 1.0
            if cinema_fx == 1:
                occ_sh = 0.0
                for s_i in range(1, 11):
                    dist_px = float(s_i) * 3.5
                    sx_r = int(px + lx * dist_px)
                    sy_r = int(py - ly * dist_px)
                    if sx_r < 2 or sx_r >= width - 2 or sy_r < 2 or sy_r >= height - 2:
                        break
                    if mask_buf[sy_r, sx_r] == 1:
                        z_ray = z_c + sh_z_bias + float(s_i) * sh_z_step
                        z_hit = z_buf[sy_r, sx_r]
                        if z_hit > z_ray and z_hit < z_ray + depth_scale_world * 12.0:
                            # Soft distance-weighted penumbra
                            occ_sh = max(occ_sh, 1.0 - 0.055 * float(s_i))
                shadow = 1.0 - 0.62 * occ_sh

            cov = (
                int(mask_buf[py, px + 1]) + int(mask_buf[py, px - 1]) +
                int(mask_buf[py + 1, px]) + int(mask_buf[py - 1, px])
            )
            is_mat_seam = (
                (mask_buf[py, px + 1] == 1 and mat_buf[py, px + 1] != m_c and abs(z_buf[py, px + 1] - z_c) > depth_scale_world * 0.35) or
                (mask_buf[py + 1, px] == 1 and mat_buf[py + 1, px] != m_c and abs(z_buf[py + 1, px] - z_c) > depth_scale_world * 0.35)
            )

            # Material metallic/roughness properties (V9.1.2 ANSYS-grade PBR material finishes)
            dmg_c = min(1.0, max(0.0, dmg_buf[py, px])) if apply_phys_fx == 1 else 0.0
            is_water = (m_c == 22 or m_c == 24)
            is_crystal = (m_c == 25 or m_c == 29)
            is_gold = (m_c == 20)
            is_lead = (m_c == 26)
            is_mineral = (m_c == 19 or m_c == 21 or m_c == 23 or m_c == 27 or m_c == 28)
            is_matte = (m_c == 8 or m_c == 10 or m_c == 3 or m_c == 6 or is_mineral)
            if is_water:
                metallic = 0.14
                spec_gain = 0.68
            elif is_crystal:
                metallic = 0.18 * (1.0 - 0.65 * dmg_c)
                spec_gain = 0.72 * (1.0 - 0.55 * dmg_c)
            elif is_gold:
                metallic = 0.90 * (1.0 - 0.35 * dmg_c)
                spec_gain = 0.56 * (1.0 - 0.30 * dmg_c)
            elif is_lead:
                metallic = 0.38 * (1.0 - 0.40 * dmg_c)
                spec_gain = 0.16 * (1.0 - 0.40 * dmg_c)
            elif is_mineral:
                metallic = 0.03
                spec_gain = 0.04
            else:
                metallic = 0.12 if is_matte else (0.72 if (m_c == 2 or m_c == 5 or m_c == 9) else 0.52)
                metallic *= (1.0 - 0.50 * dmg_c)
                spec_gain = (0.08 if is_matte else (0.36 if (m_c == 2 or m_c == 5 or m_c == 9) else 0.25)) * (1.0 - 0.45 * dmg_c)

            # Linearized base albedo
            ar = (r_buf[py, px] / 255.0)
            ag = (g_buf[py, px] / 255.0)
            ab = (b_buf[py, px] / 255.0)
            # Frosted white-blue shatter craze on fractured bulletproof glass & ice
            if is_crystal and dmg_c > 0.25:
                frost = min(0.70, (dmg_c - 0.25) * 0.95)
                ar = ar + (0.93 - ar) * frost
                ag = ag + (0.97 - ag) * frost
                ab = ab + (1.00 - ab) * frost
            ar *= ar; ag *= ag; ab *= ab

            # Phase 3: World-Locked Procedural Rolled-Steel Micro-Grain & Exposed Raw Fractured Metal
            if cinema_fx == 1 and apply_phys_fx == 1 and not is_water and not is_crystal:
                g_val = _hash3_grain(wx_buf[py, px], wy_buf[py, px], wz_buf[py, px])
                grain_amp = 0.095 if is_mineral else (0.045 if is_matte else 0.065)
                g_mul = 1.0 + grain_amp * g_val
                ar *= g_mul; ag *= g_mul; ab *= g_mul
                if not is_matte:
                    if dmg_c > 0.30 and dmg_c < 0.78:
                        # Freshly torn bright raw silver-steel fracture lip (or bright gold lip for Au)
                        tear = 1.0 - abs((dmg_c - 0.54) / 0.24)
                        tear = max(0.0, tear) * 0.42
                        if is_gold:
                            ar = ar * (1.0 - tear) + 0.92 * tear
                            ag = ag * (1.0 - tear) + 0.70 * tear
                            ab = ab * (1.0 - tear) + 0.16 * tear
                        else:
                            ar = ar * (1.0 - tear) + 0.55 * tear
                            ag = ag * (1.0 - tear) + 0.58 * tear
                            ab = ab * (1.0 - tear) + 0.62 * tear
                        spec_gain += 0.16 * tear
                    elif dmg_c >= 0.78:
                        if spall_buf[py, px] == 1:
                            # Freshly torn flying metal shrapnel: keep bright raw steel sheen instead of pitch-black soot
                            ar = ar * 0.78 + 0.42 * 0.22
                            ag = ag * 0.78 + 0.45 * 0.22
                            ab = ab * 0.78 + 0.49 * 0.22
                            spec_gain += 0.14
                        else:
                            # Dark scorched sheared crater interior
                            scorch = 1.0 - 0.36 * ((dmg_c - 0.78) / 0.22)
                            ar *= scorch; ag *= scorch; ab *= scorch
            elif apply_phys_fx == 1 and dmg_c > 0.30 and not is_water and not is_crystal:
                scorch = 1.0 - 0.32 * ((dmg_c - 0.30) / 0.70)
                ar *= scorch; ag *= scorch; ab *= scorch

            # Crisp CAD/ANSYS-style crease & fracture-bevel accent along steep normal jumps
            if cinema_fx == 1 and not is_water and spall_buf[py, px] == 0:
                ndot_min = 1.0
                if mask_buf[py, px + 1] == 1:
                    d_n = nx * nx_buf[py, px + 1] + ny * ny_buf[py, px + 1] + nz * nz_buf[py, px + 1]
                    if d_n < ndot_min:
                        ndot_min = d_n
                if mask_buf[py + 1, px] == 1:
                    d_n = nx * nx_buf[py + 1, px] + ny * ny_buf[py + 1, px] + nz * nz_buf[py + 1, px]
                    if d_n < ndot_min:
                        ndot_min = d_n
                if ndot_min < 0.88:
                    crease = min(1.0, (0.88 - ndot_min) / 0.38)
                    ao *= (1.0 - 0.22 * crease)
                    if not is_matte:
                        spec_gain += 0.12 * crease

            # Procedural Studio HDRI Environment Reflection
            ry = 2.0 * nz * ny
            rx = 2.0 * nz * nx
            if ry > 0.0:
                softbox = max(0.0, 1.0 - abs(ry - 0.62) * 3.8) * max(0.0, 1.0 - abs(rx - 0.18) * 1.4)
                env_r = 0.18 + 0.26 * ry + 0.85 * softbox
                env_g = 0.22 + 0.30 * ry + 0.88 * softbox
                env_b = 0.28 + 0.36 * ry + 0.92 * softbox
            else:
                g_f = min(1.0, -ry)
                env_r = 0.16 * (1.0 - 0.55 * g_f)
                env_g = 0.17 * (1.0 - 0.58 * g_f)
                env_b = 0.20 * (1.0 - 0.60 * g_f)

            # Machined CAD cutaway satin micro-brushing & crisp 1-px cut-edge bevel outline
            cf_here = cut_buf[py, px]
            if cf_here > 0 and apply_phys_fx == 1:
                is_cut_edge = (
                    (mask_buf[py, px - 1] == 1 and cut_buf[py, px - 1] != cf_here) or
                    (mask_buf[py, px + 1] == 1 and cut_buf[py, px + 1] != cf_here) or
                    (mask_buf[py - 1, px] == 1 and cut_buf[py - 1, px] != cf_here) or
                    (mask_buf[py + 1, px] == 1 and cut_buf[py + 1, px] != cf_here)
                )
                if is_cut_edge:
                    ao *= 0.72
                brush = 1.0 + 0.025 * math.sin((wx_buf[py, px] + wy_buf[py, px]) * 420.0)
                lift = 1.06 if not is_matte else 1.0
                ar *= brush * lift; ag *= brush * lift; ab *= brush * lift

            # Direct key light (modulated by cast shadow!) + cool fill + sky hemisphere diffuse
            diff = max(0.0, nx * lx + ny * ly + nz * lz) * shadow
            fill_l = max(0.0, nx * flx + ny * fly + nz * flz) * 0.22
            hemi = 0.5 + 0.5 * ny
            diff_r = (0.13 + 0.13 * hemi + 0.92 * diff + fill_l * 0.85) * ao
            diff_g = (0.15 + 0.15 * hemi + 0.90 * diff + fill_l * 0.95) * ao
            diff_b = (0.19 + 0.18 * hemi + 0.88 * diff + fill_l * 1.12) * ao

            # Key Blinn-Phong specular (modulated by cast shadow!)
            spec_dot = max(0.0, nx * hx + ny * hy + nz * hz)
            s2 = spec_dot * spec_dot
            s4 = s2 * s2
            s8 = s4 * s4
            spec = (s8 * s8 * s4) * spec_gain * shadow

            one_minus_nz = 1.0 - max(0.0, nz)
            fresnel = 0.04 + 0.42 * (one_minus_nz * one_minus_nz * one_minus_nz)

            env_w = (metallic * 0.42 + fresnel * 0.38) * ao * (0.55 + 0.45 * shadow)
            lr = ar * diff_r * (1.0 - 0.35 * metallic) + (ar * 0.65 + 0.35) * env_r * env_w + spec * 1.05
            lg = ag * diff_g * (1.0 - 0.35 * metallic) + (ag * 0.65 + 0.35) * env_g * env_w + spec * 1.02
            lb = ab * diff_b * (1.0 - 0.35 * metallic) + (ab * 0.65 + 0.35) * env_b * env_w + spec * 0.98

            # 3-Point Grazing Rim Backlight (pops silhouettes, staves & armor corners without blowing out light theme)
            if rim_w_base > 0.001 and cf_here == 0:
                rim_nd = max(0.0, nx * rlx + ny * rly + nz * rlz)
                rim_f = one_minus_nz * one_minus_nz * math.sqrt(one_minus_nz)
                rim_val = rim_f * (0.35 + 0.65 * rim_nd) * rim_w_base * ao
                lr += rim_val * rim_tr
                lg += rim_val * rim_tg
                lb += rim_val * rim_tb

            if is_mat_seam:
                lr *= 0.88; lg *= 0.88; lb *= 0.88

            # Physical Blackbody Thermal Incandescence + Quarter-Res Bloom Extraction
            if apply_phys_fx == 1:
                t_k = tmp_buf[py, px]
                if t_k > 950.0:
                    th = min(1.0, (t_k - 950.0) / 2200.0)
                    glow = th * th * 2.4
                    er = glow * 1.60
                    eg = glow * (0.22 + 0.96 * th)
                    eb = glow * max(0.0, (th - 0.40) * 1.45)
                    lr += er; lg += eg; lb += eb
                    if cinema_fx == 1 and t_k > 1300.0:
                        by = int(py) // 4
                        bx = int(px) // 4
                        if by < bh and bx < bw:
                            if er > bloom_r[by, bx]:
                                bloom_r[by, bx] = er
                            if eg > bloom_g[by, bx]:
                                bloom_g[by, bx] = eg
                            if eb > bloom_b[by, bx]:
                                bloom_b[by, bx] = eb

            # ACES Filmic Tone Mapping
            lr = (lr * (2.51 * lr + 0.03)) / (lr * (2.43 * lr + 0.59) + 0.14)
            lg = (lg * (2.51 * lg + 0.03)) / (lg * (2.43 * lg + 0.59) + 0.14)
            lb = (lb * (2.51 * lb + 0.03)) / (lb * (2.43 * lb + 0.59) + 0.14)

            out_r = math.sqrt(max(0.0, min(1.0, lr))) * 255.0
            out_g = math.sqrt(max(0.0, min(1.0, lg))) * 255.0
            out_b = math.sqrt(max(0.0, min(1.0, lb))) * 255.0

            if cov < 4:
                aa_w = 0.50 + 0.125 * float(cov)
                inv_aa = 1.0 - aa_w
                out_r = out_r * aa_w + float(img_arr[py, px, 0]) * inv_aa
                out_g = out_g * aa_w + float(img_arr[py, px, 1]) * inv_aa
                out_b = out_b * aa_w + float(img_arr[py, px, 2]) * inv_aa

            img_arr[py, px, 0] = min(255, max(0, int(out_r)))
            img_arr[py, px, 1] = min(255, max(0, int(out_g)))
            img_arr[py, px, 2] = min(255, max(0, int(out_b)))
            img_arr[py, px, 3] = 255

    # Pass 5b: Contrast-Adaptive Sharpening (CAS) on interior shaded metal + light outer-edge AA
    # Makes edges, APFSDS fins, crater rims, and metallic highlights tack-sharp instead of soft/blurry.
    aa_r = img_arr[:, :, 0].copy()
    aa_g = img_arr[:, :, 1].copy()
    aa_b = img_arr[:, :, 2].copy()
    for py in nb.prange(2, height - 2):
        for px in range(2, width - 2):
            m_here = mask_buf[py, px]
            n_m = (
                int(mask_buf[py, px - 1]) + int(mask_buf[py, px + 1]) +
                int(mask_buf[py - 1, px]) + int(mask_buf[py + 1, px])
            )
            if m_here == 1 and n_m == 4:
                # Subtle unsharp mask (+0.35) on interior solid pixels for crisp machined-metal clarity
                cr = float(aa_r[py, px])
                cg = float(aa_g[py, px])
                cb = float(aa_b[py, px])
                ar4 = 0.25 * (float(aa_r[py, px - 1]) + float(aa_r[py, px + 1]) + float(aa_r[py - 1, px]) + float(aa_r[py + 1, px]))
                ag4 = 0.25 * (float(aa_g[py, px - 1]) + float(aa_g[py, px + 1]) + float(aa_g[py - 1, px]) + float(aa_g[py + 1, px]))
                ab4 = 0.25 * (float(aa_b[py, px - 1]) + float(aa_b[py, px + 1]) + float(aa_b[py - 1, px]) + float(aa_b[py + 1, px]))
                img_arr[py, px, 0] = min(255, max(0, int(cr + 0.35 * (cr - ar4))))
                img_arr[py, px, 1] = min(255, max(0, int(cg + 0.35 * (cg - ag4))))
                img_arr[py, px, 2] = min(255, max(0, int(cb + 0.35 * (cb - ab4))))
            elif m_here == 0 and n_m >= 3:
                # Very light 1-px outer notch blend only (never blurs solid rod/plate edges!)
                r_avg = (int(aa_r[py, px]) * 3 + int(aa_r[py, px - 1]) + int(aa_r[py, px + 1]) + int(aa_r[py - 1, px]) + int(aa_r[py + 1, px])) // 7
                g_avg = (int(aa_g[py, px]) * 3 + int(aa_g[py, px - 1]) + int(aa_g[py, px + 1]) + int(aa_g[py - 1, px]) + int(aa_g[py + 1, px])) // 7
                b_avg = (int(aa_b[py, px]) * 3 + int(aa_b[py, px - 1]) + int(aa_b[py, px + 1]) + int(aa_b[py - 1, px]) + int(aa_b[py + 1, px])) // 7
                img_arr[py, px, 0] = r_avg
                img_arr[py, px, 1] = g_avg
                img_arr[py, px, 2] = b_avg
                img_arr[py, px, 3] = 255

    # Pass 6a: Volumetric Translucent Fire -> Smoke Cloud for Detonated HE Gas (V9.2.1)
    # Zero overhead when no detonated MAT_EXPLOSIVE particles are present (e.g. AP/APFSDS runs).
    if apply_phys_fx == 1:
        has_det_gas = 0
        for p in range(n):
            if mat_ids[p] == 3 and dmg_vals[p] > 0.85:
                has_det_gas = 1
                break
        if has_det_gas == 1:
            smk_w = np.zeros((height, width), dtype=np.float32)
            smk_r = np.zeros((height, width), dtype=np.float32)
            smk_g = np.zeros((height, width), dtype=np.float32)
            smk_b = np.zeros((height, width), dtype=np.float32)
            smk_hot = np.zeros((height, width), dtype=np.float32)
            rad_s_base = max(4, min(26, int(float(radius) * 2.4)))
            z_bias_s = depth_scale_world * 0.65
            smoke_base_r = 62.0 if light_mode == 1 else 46.0
            smoke_base_g = 67.0 if light_mode == 1 else 50.0
            smoke_base_b = 74.0 if light_mode == 1 else 56.0

            for tid in nb.prange(num_bands):
                b_y0 = tid * band_h
                b_y1 = min(height, b_y0 + band_h)
                if b_y0 >= height:
                    continue
                for p in range(n):
                    if mat_ids[p] != 3 or dmg_vals[p] <= 0.85:
                        continue
                    tp = temp_vals[p]
                    # Cool expanded smoke puffs billow slightly wider than compact fireball core
                    rad_s = rad_s_base + (3 if tp < 1300.0 else 0)
                    cy = sy[p]
                    if cy + rad_s < b_y0 or cy - rad_s >= b_y1:
                        continue
                    cx = sx[p]
                    cz = d_val[p]
                    r_s_sq = float(rad_s * rad_s)
                    inv_rs2 = 1.0 / max(1.0, r_s_sq)
                    inv_rs = 1.0 / max(1.0, float(rad_s))

                    # Temperature-driven Incandescent Gold Core -> Fiery Orange-Red -> Deep Ember -> Soft Smoke
                    hot_f = 0.0
                    if tp >= 2700.0:
                        f_hi = min(1.0, (tp - 2700.0) / 1000.0)
                        pr = 255.0
                        pg = 195.0 + 42.0 * f_hi
                        pb = 58.0 + 78.0 * f_hi
                        hot_f = 0.80 + 0.20 * f_hi
                        puff_op = 0.125
                    elif tp >= 1500.0:
                        f_md = (tp - 1500.0) / 1200.0
                        pr = 228.0 + 27.0 * f_md
                        pg = 72.0 + 123.0 * f_md
                        pb = 12.0 + 46.0 * f_md
                        hot_f = 0.25 + 0.55 * f_md
                        puff_op = 0.095
                    elif tp >= 700.0:
                        f_lo = (tp - 700.0) / 800.0
                        pr = smoke_base_r + (228.0 - smoke_base_r) * f_lo * f_lo
                        pg = smoke_base_g + (72.0 - smoke_base_g) * f_lo * f_lo
                        pb = smoke_base_b + (12.0 - smoke_base_b) * f_lo * f_lo
                        hot_f = 0.25 * f_lo * f_lo
                        puff_op = 0.090
                    else:
                        pr = smoke_base_r
                        pg = smoke_base_g
                        pb = smoke_base_b
                        hot_f = 0.0
                        puff_op = 0.080

                    wx_p = world_pos[p, 0]
                    wy_p = world_pos[p, 1]
                    wz_p = world_pos[p, 2]
                    y_min = max(b_y0, cy - rad_s)
                    y_max = min(b_y1 - 1, cy + rad_s)
                    x_min = max(0, cx - rad_s)
                    x_max = min(width - 1, cx + rad_s)

                    for py in range(y_min, y_max + 1):
                        dy = py - cy
                        dy_sq = dy * dy
                        # Soft top-lit volumetric puff shading (brighter top, darker underside)
                        shade = 1.0 - 0.18 * (float(dy) * inv_rs) * (1.0 - hot_f)
                        sr_p = pr * shade
                        sg_p = pg * shade
                        sb_p = pb * shade
                        for px in range(x_min, x_max + 1):
                            dx = px - cx
                            d2 = float(dx * dx + dy_sq)
                            if d2 <= r_s_sq:
                                # Depth-test against solid armor & spall
                                if mask_buf[py, px] == 1 and cz < z_buf[py, px] - z_bias_s:
                                    continue
                                q = 1.0 - d2 * inv_rs2
                                # Smooth cubic falloff + world-locked turbulent wispiness
                                turb = 0.72 + 0.28 * _hash3_grain(wx_p * 1.4 + float(dx) * 0.002, wy_p * 1.4 + float(dy) * 0.002, wz_p * 1.4)
                                w_p = puff_op * (q * q * (3.0 - 2.0 * q)) * turb
                                smk_w[py, px] += w_p
                                smk_r[py, px] += sr_p * w_p
                                smk_g[py, px] += sg_p * w_p
                                smk_b[py, px] += sb_p * w_p
                                smk_hot[py, px] += hot_f * w_p

            # Beer-Lambert optical-depth composite with softer smoke cap so armor/staves stay crisp
            for py in nb.prange(height):
                for px in range(width):
                    tw = smk_w[py, px]
                    if tw > 0.002:
                        inv_tw = 1.0 / tw
                        cr = smk_r[py, px] * inv_tw
                        cg = smk_g[py, px] * inv_tw
                        cb = smk_b[py, px] * inv_tw
                        ch = smk_hot[py, px] * inv_tw
                        # Richer volumetric contrast: dense edges pick up deep soot/orange, core stays fiery gold
                        core_lift = min(1.0, tw * 0.22)
                        if ch > 0.15:
                            edge_cool = 0.76 + 0.24 * core_lift
                            cr = min(255.0, cr * (0.92 + 0.12 * core_lift))
                            cg = cg * edge_cool
                            cb = cb * (0.55 + 0.45 * core_lift)
                        max_a = 0.60 + 0.24 * ch
                        alpha = min(max_a, 1.0 - math.exp(-tw))
                        inv_a = 1.0 - alpha
                        img_arr[py, px, 0] = min(255, max(0, int(float(img_arr[py, px, 0]) * inv_a + cr * alpha)))
                        img_arr[py, px, 1] = min(255, max(0, int(float(img_arr[py, px, 1]) * inv_a + cg * alpha)))
                        img_arr[py, px, 2] = min(255, max(0, int(float(img_arr[py, px, 2]) * inv_a + cb * alpha)))
                        # Feed hot fireball regions into quarter-res bloom buffer (cool smoke does not bloom)
                        if cinema_fx == 1 and ch > 0.35:
                            by = int(py) // 4
                            bx = int(px) // 4
                            if by < bh and bx < bw:
                                g_b = (ch - 0.35) * alpha * 2.2
                                if g_b > bloom_r[by, bx]:
                                    bloom_r[by, bx] = g_b
                                    bloom_g[by, bx] = g_b * (0.45 + 0.45 * ch)
                                    bloom_b[by, bx] = g_b * (0.12 + 0.55 * ch * ch)

    # Pass 6b: Quarter-Res Separable Gaussian Thermal Bloom Halo
    if cinema_fx == 1 and apply_phys_fx == 1:
        br_t = np.zeros((bh, bw), dtype=np.float32)
        bg_t = np.zeros((bh, bw), dtype=np.float32)
        bb_t = np.zeros((bh, bw), dtype=np.float32)
        # 2-pass 5-tap separable Gaussian blur at quarter-res (~1 ms)
        for _ in range(2):
            for by in nb.prange(bh):
                for bx in range(2, bw - 2):
                    br_t[by, bx] = 0.06 * (bloom_r[by, bx - 2] + bloom_r[by, bx + 2]) + 0.24 * (bloom_r[by, bx - 1] + bloom_r[by, bx + 1]) + 0.40 * bloom_r[by, bx]
                    bg_t[by, bx] = 0.06 * (bloom_g[by, bx - 2] + bloom_g[by, bx + 2]) + 0.24 * (bloom_g[by, bx - 1] + bloom_g[by, bx + 1]) + 0.40 * bloom_g[by, bx]
                    bb_t[by, bx] = 0.06 * (bloom_b[by, bx - 2] + bloom_b[by, bx + 2]) + 0.24 * (bloom_b[by, bx - 1] + bloom_b[by, bx + 1]) + 0.40 * bloom_b[by, bx]
            for by in nb.prange(2, bh - 2):
                for bx in range(bw):
                    bloom_r[by, bx] = 0.06 * (br_t[by - 2, bx] + br_t[by + 2, bx]) + 0.24 * (br_t[by - 1, bx] + br_t[by + 1, bx]) + 0.40 * br_t[by, bx]
                    bloom_g[by, bx] = 0.06 * (bg_t[by - 2, bx] + bg_t[by + 2, bx]) + 0.24 * (bg_t[by - 1, bx] + bg_t[by + 1, bx]) + 0.40 * bg_t[by, bx]
                    bloom_b[by, bx] = 0.06 * (bb_t[by - 2, bx] + bb_t[by + 2, bx]) + 0.24 * (bb_t[by - 1, bx] + bb_t[by + 1, bx]) + 0.40 * bb_t[by, bx]

        # Bilinear-upsampled bloom halo composite onto full-res framebuffer (zero 4x4 blockiness!)
        for py in nb.prange(height):
            fy = (float(py) + 0.5) * 0.25 - 0.5
            if fy < 0.0:
                fy = 0.0
            y0 = int(fy)
            if y0 >= bh - 1:
                y0 = bh - 2
            y1 = y0 + 1
            ty = fy - float(y0)
            if ty < 0.0:
                ty = 0.0
            elif ty > 1.0:
                ty = 1.0
            iy = 1.0 - ty
            for px in range(width):
                fx = (float(px) + 0.5) * 0.25 - 0.5
                if fx < 0.0:
                    fx = 0.0
                x0 = int(fx)
                if x0 >= bw - 1:
                    x0 = bw - 2
                x1 = x0 + 1
                tx = fx - float(x0)
                if tx < 0.0:
                    tx = 0.0
                elif tx > 1.0:
                    tx = 1.0
                ix = 1.0 - tx
                w00 = ix * iy
                w10 = tx * iy
                w01 = ix * ty
                w11 = tx * ty
                br = bloom_r[y0, x0] * w00 + bloom_r[y0, x1] * w10 + bloom_r[y1, x0] * w01 + bloom_r[y1, x1] * w11
                if br > 0.015:
                    bg = bloom_g[y0, x0] * w00 + bloom_g[y0, x1] * w10 + bloom_g[y1, x0] * w01 + bloom_g[y1, x1] * w11
                    bb = bloom_b[y0, x0] * w00 + bloom_b[y0, x1] * w10 + bloom_b[y1, x0] * w01 + bloom_b[y1, x1] * w11
                    if light_mode == 1:
                        # Daylight sky: warm orange-amber fire blend (prevents white/peach blowout)
                        alpha_b = min(0.38, br * 0.16)
                        inv_a = 1.0 - alpha_b
                        img_arr[py, px, 0] = min(255, int(img_arr[py, px, 0] * inv_a + 255.0 * alpha_b))
                        img_arr[py, px, 1] = min(255, int(img_arr[py, px, 1] * inv_a + 112.0 * alpha_b))
                        img_arr[py, px, 2] = min(255, int(img_arr[py, px, 2] * inv_a + 18.0 * alpha_b))
                    else:
                        img_arr[py, px, 0] = min(255, int(img_arr[py, px, 0]) + int(min(130.0, br * 68.0)))
                        img_arr[py, px, 1] = min(255, int(img_arr[py, px, 1]) + int(min(115.0, bg * 62.0)))
                        img_arr[py, px, 2] = min(255, int(img_arr[py, px, 2]) + int(min(100.0, bb * 56.0)))

    # Pass 6b: Velocity-Stretched Incandescent Spall Spark Streaks (high-speed fractured fragments)
    if cinema_fx == 1 and apply_phys_fx == 1 and speed_vals.shape[0] == n and vx_screen.shape[0] == n:
        for p in range(n):
            if mat_ids[p] == 3:
                continue
            spd = speed_vals[p]
            if spd > 380.0 and dmg_vals[p] > 0.80 and temp_vals[p] > 750.0:
                cx = sx[p]
                cy = sy[p]
                cz = d_val[p]
                if cz < z_buf[cy, cx] - depth_scale_world * 0.5:
                    continue
                vxs = vx_screen[p]
                vys = vy_screen[p]
                vlen = math.sqrt(vxs * vxs + vys * vys)
                if vlen > 1.0:
                    streak_px = min(14, max(3, int(spd / 160.0)))
                    inv_vl = 1.0 / vlen
                    dx_s = vxs * inv_vl
                    dy_s = vys * inv_vl
                    hot = min(1.0, (temp_vals[p] - 750.0) / 1600.0)
                    for st in range(streak_px):
                        px_s = int(cx - dx_s * float(st))
                        py_s = int(cy - dy_s * float(st))
                        if 1 <= px_s < width - 1 and 1 <= py_s < height - 1:
                            fade = (1.0 - float(st) / float(streak_px)) * (0.45 + 0.55 * hot)
                            img_arr[py_s, px_s, 0] = min(255, int(img_arr[py_s, px_s, 0]) + int(235.0 * fade))
                            img_arr[py_s, px_s, 1] = min(255, int(img_arr[py_s, px_s, 1]) + int((110.0 + 115.0 * hot) * fade))
                            img_arr[py_s, px_s, 2] = min(255, int(img_arr[py_s, px_s, 2]) + int((25.0 + 130.0 * hot * hot) * fade))


_CMAP_LUT_CACHE = {}
_BG_CACHE = {}
_MAT_PALETTE_U8 = (np.array(MATERIAL_PALETTE, dtype=np.float32) * 255.0).astype(np.uint8)


_HUD_FONT_CACHE = {}

def _get_hud_font(size: int, bold: bool = False):
    key = (int(size), bool(bold))
    f = _HUD_FONT_CACHE.get(key)
    if f is not None:
        return f
    from PIL import ImageFont
    cands = (
        [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
        if bold else
        [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    )
    for fp in cands:
        if os.path.exists(fp):
            try:
                f = ImageFont.truetype(fp, int(size))
                _HUD_FONT_CACHE[key] = f
                return f
            except Exception:
                pass
    f = ImageFont.load_default()
    _HUD_FONT_CACHE[key] = f
    return f


def _get_cmap_lut_u8(cmap_spec):
    """Returns a cached 256x3 uint8 RGB lookup table for ultra-fast vectorized colormapping."""
    key = cmap_spec if isinstance(cmap_spec, str) else id(cmap_spec)
    lut = _CMAP_LUT_CACHE.get(key)
    if lut is None:
        c_map = plt.get_cmap(cmap_spec) if isinstance(cmap_spec, str) else cmap_spec
        t = np.linspace(0.0, 1.0, 256, dtype=np.float32)
        lut = (c_map(t)[:, :3] * 255.0).astype(np.uint8)
        _CMAP_LUT_CACHE[key] = lut
    return lut


def _get_studio_bg(width, height, light_theme=False):
    """Returns a fresh copy of the cached studio spotlight (dark) or daylight sky (light) RGBA background."""
    key = (width, height, bool(light_theme))
    bg = _BG_CACHE.get(key)
    if bg is None:
        if len(_BG_CACHE) > 12:
            _BG_CACHE.clear()
        yy = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
        bg = np.empty((height, width, 4), dtype=np.uint8)
        if light_theme:
            # Crisp daylight proving-ground sky: rich sky blue -> bright atmospheric horizon -> subtle ground mist
            t = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
            sun_lift = np.clip(1.0 - 0.12 * (xx * xx + (yy + 0.40) ** 2), 0.90, 1.04)
            # Upper sky (t: 0.0 -> 0.78) brightens smoothly toward atmospheric horizon
            t_sky = np.clip(t / 0.78, 0.0, 1.0)
            r = (112.0 + 114.0 * (t_sky ** 0.85)) * sun_lift
            g = (172.0 + 66.0 * (t_sky ** 0.88)) * sun_lift
            b = (232.0 + 18.0 * (t_sky ** 0.92)) * sun_lift
            # Subtle proving-ground horizon mist below t = 0.78 (neutral cool-stone fade)
            gnd = np.clip((t - 0.78) / 0.22, 0.0, 1.0)
            gnd_s = gnd * gnd * (3.0 - 2.0 * gnd)
            r = r * (1.0 - 0.18 * gnd_s) + 178.0 * (0.18 * gnd_s)
            g = g * (1.0 - 0.20 * gnd_s) + 184.0 * (0.20 * gnd_s)
            b = b * (1.0 - 0.26 * gnd_s) + 188.0 * (0.26 * gnd_s)
            bg[:, :, 0] = np.clip(r, 0, 255).astype(np.uint8)
            bg[:, :, 1] = np.clip(g, 0, 255).astype(np.uint8)
            bg[:, :, 2] = np.clip(b, 0, 255).astype(np.uint8)
            bg[:, :, 3] = 255
        else:
            # Subtle overhead studio spotlight + gentle corner vignette
            rad2 = (xx * xx) * 0.65 + ((yy + 0.15) ** 2) * 0.85
            spot = np.clip(1.0 - 0.58 * rad2, 0.35, 1.0)
            y_base = np.linspace(18.0, 6.0, height, dtype=np.float32)[:, None] * spot
            bg[:, :, 0] = np.clip(y_base * 0.78, 0, 255).astype(np.uint8)
            bg[:, :, 1] = np.clip(y_base * 1.12, 0, 255).astype(np.uint8)
            bg[:, :, 2] = np.clip(y_base * 1.68, 0, 255).astype(np.uint8)
            bg[:, :, 3] = 255
        _BG_CACHE[key] = bg
    return bg.copy()


@nb.njit(parallel=True, fastmath=True, cache=True)
def filter_detached_spall_numba(pos, dmg, spd, is_proj):
    """
    O(N) 3D Spatial-Isolation Detached-Spall Filter executed BEFORE Early-Z culling.
    Returns boolean uint8 keep_mask (1 = keep solid armor/crater rim/intact shell, 0 = hide detached spall).
    Eliminates both flying armor ejecta and shattered shell cap spray across ALL colormaps without
    leaving Early-Z occlusion holes in the intact plates behind the spall!
    """
    n = pos.shape[0]
    keep = np.ones(n, dtype=np.uint8)
    if n == 0:
        return keep

    xmin = pos[0, 0]; xmax = xmin
    ymin = pos[0, 1]; ymax = ymin
    zmin = pos[0, 2]; zmax = zmin
    for p in range(1, n):
        px0 = pos[p, 0]; py0 = pos[p, 1]; pz0 = pos[p, 2]
        if px0 < xmin: xmin = px0
        elif px0 > xmax: xmax = px0
        if py0 < ymin: ymin = py0
        elif py0 > ymax: ymax = py0
        if pz0 < zmin: zmin = pz0
        elif pz0 > zmax: zmax = pz0

    cell_sz = 0.016
    span_x = max(0.05, xmax - xmin)
    span_y = max(0.05, ymax - ymin)
    span_z = max(0.05, zmax - zmin)
    if span_x / cell_sz > 120.0:
        cell_sz = span_x / 120.0
    if span_y / cell_sz > 96.0:
        cell_sz = max(cell_sz, span_y / 96.0)
    if span_z / cell_sz > 96.0:
        cell_sz = max(cell_sz, span_z / 96.0)

    inv_cell = 1.0 / cell_sz
    gnx = min(124, int(span_x * inv_cell) + 3)
    gny = min(100, int(span_y * inv_cell) + 3)
    gnz = min(100, int(span_z * inv_cell) + 3)
    intact_grid = np.zeros((gnx, gny, gnz), dtype=np.uint16)

    has_spd = spd.shape[0] == n
    has_ip = is_proj.shape[0] == n

    for p in range(n):
        sp_p = spd[p] if has_spd else 0.0
        ip_p = is_proj[p] if has_ip else 0
        if ip_p == 0 and dmg[p] < 0.78:
            gx = int((pos[p, 0] - xmin) * inv_cell) + 1
            gy = int((pos[p, 1] - ymin) * inv_cell) + 1
            gz = int((pos[p, 2] - zmin) * inv_cell) + 1
            if 0 <= gx < gnx and 0 <= gy < gny and 0 <= gz < gnz:
                if intact_grid[gx, gy, gz] < 65000:
                    intact_grid[gx, gy, gz] += 1

    for p in nb.prange(n):
        dp = dmg[p]
        sp_p = spd[p] if has_spd else 0.0
        ip_p = is_proj[p] if has_ip else 0
        if ip_p > 0:
            # Shattered flying projectile cap/jacket fragments -> hide cleanly
            if dp >= 0.85 and sp_p >= 140.0:
                keep[p] = 0
        else:
            # Detached fractured armor spall/ejecta far from intact plate/scab -> hide cleanly
            if dp >= 0.78:
                gx = int((pos[p, 0] - xmin) * inv_cell) + 1
                gy = int((pos[p, 1] - ymin) * inv_cell) + 1
                gz = int((pos[p, 2] - zmin) * inv_cell) + 1
                intact_nb = 0
                for dz in range(-1, 2):
                    zz = gz + dz
                    if 0 <= zz < gnz:
                        for dy in range(-1, 2):
                            yy = gy + dy
                            if 0 <= yy < gny:
                                for dx in range(-1, 2):
                                    xx = gx + dx
                                    if 0 <= xx < gnx:
                                        intact_nb += int(intact_grid[xx, yy, zz])
                if intact_nb < 4:
                    keep[p] = 0
    return keep


@nb.njit(cache=True)
def _splat_depth_mask_numba(sx, sy, depth_arr, mats, dmg, radius, width, height):
    """Fast per-pixel frontmost depth, material ID, and damage buffer for 2-layer translucent compositing."""
    z_buf = np.full((height, width), -1e9, dtype=np.float32)
    m_buf = np.full((height, width), -1, dtype=np.int32)
    d_buf = np.zeros((height, width), dtype=np.float32)
    r2 = radius * radius
    n = sx.shape[0]
    for i in range(n):
        cx = int(sx[i])
        cy = int(sy[i])
        z_i = depth_arr[i]
        m_i = mats[i]
        dg_i = dmg[i]
        y0 = max(0, cy - radius)
        y1 = min(height - 1, cy + radius)
        x0 = max(0, cx - radius)
        x1 = min(width - 1, cx + radius)
        for py in range(y0, y1 + 1):
            dy = py - cy
            dy2 = dy * dy
            for px in range(x0, x1 + 1):
                dx = px - cx
                if dx * dx + dy2 <= r2:
                    if z_i > z_buf[py, px]:
                        z_buf[py, px] = z_i
                        m_buf[py, px] = m_i
                        d_buf[py, px] = dg_i
    return z_buf, m_buf, d_buf


def fast_render_3d_viewport(pos, data_dict, visual_mode="mat_id", azimuth=45.0, elevation=0.0,
                            slice_mode="none", plane_pos=0.0, invert_slice=False,
                            thickness=0.05,
                            domain_size=(1.8, 1.0, 0.8), width=960, height=540,
                            frame_idx=0, sim_time_us=0.0, visible_materials=None,
                            zoom=1.0, pan_x=0.0, pan_y=0.0, subsample=1,
                            smooth_surface=False, smooth_iters=3, radius_scale=1.0,
                            cinema_fx=True, ref_num_pts=None, spall_scale=0.38,
                            proj_radius_scale=0.0, material_color_overrides=None,
                            light_theme=False, hide_spall_dust=False,
                            translucent_media=False, show_hud=True,
                            cad_cutaway=True, rim_strength=0.55, studio_floor=False):
    """
    High-end 3D terminal ballistics viewport renderer.
    Supports both multi-core parallel 3D Blinn-Phong sphere splatting and parallel
    Screen-Space Surface Reconstruction (`smooth_surface=True`).
    """
    cx = domain_size[0] / 2.0
    cy = domain_size[1] / 2.0
    cz = domain_size[2] / 2.0
    # Only slice the scalar arrays needed for the active visual_mode (avoids copying 100 MB on 2-3M particles)
    active_keys = {"mat_id"}
    if smooth_surface:
        active_keys.add("is_proj")
        active_keys.add("damage")
        active_keys.add("velocity")
    if smooth_surface and visual_mode == "mat_id":
        active_keys.add("temperature")
    if visual_mode == "damage":
        active_keys.add("damage")
    elif visual_mode == "pressure":
        active_keys.add("pressure")
    elif visual_mode == "stress_eff":
        active_keys.add("stress_eff")
    elif visual_mode == "temperature":
        active_keys.add("temperature")
    elif visual_mode == "velocity":
        active_keys.add("velocity")

    pos_cut, data_cut = apply_cross_section_slice(
        pos, data_dict, slice_mode=slice_mode, plane_pos=plane_pos,
        thickness=thickness, invert=invert_slice, domain_center=(cx, cy, cz),
        visible_materials=visible_materials, needed_keys=active_keys
    )

    num_pts = len(pos_cut)
    # V9.2.3 Pre-projection pulverized-dust filter (matches OpenGL viewport clean solid chunks!):
    # Strips completely failed crack-seam dust (damage > 0.72), exempting HE fire/smoke (3),
    # flowing sand (21), water (22), and the X-Ray Damage colormap itself!
    if num_pts > 0 and hide_spall_dust and visual_mode != "damage" and "damage" in data_cut:
        d_pre = data_cut["damage"]
        m_pre = data_cut.get("mat_id")
        if m_pre is None:
            keep_b = d_pre <= 0.72
        else:
            keep_b = (d_pre <= 0.72) | (m_pre == 3) | (m_pre == 21) | (m_pre == 22) | (m_pre == 24)
        if not np.all(keep_b):
            pos_cut = pos_cut[keep_b]
            data_cut = {k: (v[keep_b] if hasattr(v, "__len__") and len(v) == num_pts else v) for k, v in data_cut.items()}
            num_pts = len(pos_cut)

    # Pre-projection detached-spall hiding when spall_scale == 0:
    # Works identically across ALL colormaps (mat_id, velocity, damage, pressure, temp)
    # and prevents hidden flying spall from Early-Z culling intact armor/shell behind it!
    if num_pts > 0 and float(spall_scale) <= 0.005 and "damage" in data_cut:
        d_pre = np.ascontiguousarray(data_cut["damage"], dtype=np.float32)
        v_pre = data_cut.get("velocity")
        spd_pre = np.ascontiguousarray(np.linalg.norm(v_pre, axis=1), dtype=np.float32) if (v_pre is not None and len(v_pre) == num_pts) else np.zeros(0, dtype=np.float32)
        ip_pre = np.ascontiguousarray(data_cut["is_proj"], dtype=np.int32) if ("is_proj" in data_cut and len(data_cut["is_proj"]) == num_pts) else np.zeros(0, dtype=np.int32)
        keep_u8 = filter_detached_spall_numba(np.ascontiguousarray(pos_cut, dtype=np.float32), d_pre, spd_pre, ip_pre)
        keep_b = keep_u8 > 0
        if not np.all(keep_b):
            pos_cut = pos_cut[keep_b]
            data_cut = {k: (v[keep_b] if hasattr(v, "__len__") and len(v) == num_pts else v) for k, v in data_cut.items()}
            num_pts = len(pos_cut)
    cfg = VISUAL_MODES.get(visual_mode, VISUAL_MODES["mat_id"])

    # 3D Camera Rotation Matrix
    rad_p = math.radians(elevation)
    rad_y = math.radians(azimuth)

    Rz = np.array([
        [math.cos(rad_p), -math.sin(rad_p), 0.0],
        [math.sin(rad_p),  math.cos(rad_p), 0.0],
        [0.0,              0.0,             1.0]
    ], dtype=np.float32)

    Ry = np.array([
        [ math.cos(rad_y), 0.0, math.sin(rad_y)],
        [ 0.0,             1.0, 0.0],
        [-math.sin(rad_y), 0.0, math.cos(rad_y)]
    ], dtype=np.float32)

    rot_cam = Ry @ Rz

    # Screen projection scale (auto-framed + interactive zoom)
    zoom_clamped = max(0.15, min(10.0, float(zoom)))
    scale = min(width, height) * 0.88 * zoom_clamped
    cx_screen = width / 2.0 + float(pan_x)
    cy_screen = height / 2.0 + float(pan_y)

    # 1. Cached Studio / Sky Gradient Background
    img_arr = _get_studio_bg(width, height, light_theme=light_theme)

    if num_pts > 0:
        step_sub = max(1, int(subsample))

        # Smooth, continuous cube-root splat radius anchored to ref_num_pts (Frame 1 count)
        # Eliminates discontinuous step-function pops when particles exit the domain mid-animation!
        pts_for_rad = max(1, int(ref_num_pts) if (ref_num_pts is not None and ref_num_pts > 0) else len(pos))
        base_factor_raw = max(0.0022, min(0.0105, 0.0040 * ((250000.0 / float(pts_for_rad)) ** (1.0 / 3.0))))
        if smooth_surface:
            # Independent Armor (default 80% overlap) vs Shell (default 0% overlap) fusion radius!
            # V9.3.0: Keep shell base splat >= 0.85x base_factor_raw so shells never fall below
            # 1-cell coverage and let deeper armor/gel poke through as a screen-door dot grid.
            rs_c = max(0.0, min(2.5, float(radius_scale)))
            prs_c = max(0.0, min(2.5, float(proj_radius_scale)))
            base_factor = base_factor_raw * (0.65 + 0.78 * rs_c)
            proj_factor = base_factor_raw * (0.85 + 0.65 * prs_c)
            radius = max(2, min(36, int(round(scale * base_factor))))
            min_proj_r = 2 if radius >= 3 else 1
            radius_proj = max(min_proj_r, min(36, int(round(scale * proj_factor))))
        else:
            base_factor = base_factor_raw * (max(0.35, min(2.5, float(radius_scale))) if radius_scale != 1.0 else 1.0)
            radius = max(2, min(36, int(round(scale * base_factor))))
            radius_proj = radius
        # Anchor depth_scale_world to the fixed physical particle spacing (base_factor_raw),
        # NOT the Armor Fusion Overlap slider, so changing Armor Fusion never shifts shell
        # normals, SSAO, or cast shadows!
        depth_scale_world = float(base_factor_raw) * (1.27 if smooth_surface else 1.0)

        # Fused Multi-Core Parallel Projection + Early-Z Interior Particle Cull:
        # Culls 85-95% of hidden interior particles in registers BEFORE coloring, sorting, or splatting!
        # V9.5.0: When translucent_media=True, run Early-Z separately on Opaque vs Translucent layers so
        # outer Gel/Glass/Water never Early-Z-culls internal Bone/Shell/Steel particles behind it!
        z_margin = depth_scale_world * (2.4 if smooth_surface else 0.55)
        m_pre_all = data_cut.get("mat_id") if (translucent_media and smooth_surface and visual_mode == "mat_id") else None
        is_tr_all = (
            (m_pre_all == 22) | (m_pre_all == 24) | (m_pre_all == 25) | (m_pre_all == 29)
        ) if (m_pre_all is not None and len(m_pre_all) == num_pts) else None

        if is_tr_all is not None and np.any(is_tr_all) and np.any(~is_tr_all):
            op_all_idx = np.where(~is_tr_all)[0]
            s_op, sx_op, sy_op, dv_op = fused_project_and_zcull_numba(
                np.ascontiguousarray(pos_cut[op_all_idx]), np.float32(cx), np.float32(cy), np.float32(cz),
                np.float32(rot_cam[0, 0]), np.float32(rot_cam[0, 1]), np.float32(rot_cam[0, 2]),
                np.float32(rot_cam[1, 0]), np.float32(rot_cam[1, 1]), np.float32(rot_cam[1, 2]),
                np.float32(rot_cam[2, 0]), np.float32(rot_cam[2, 1]), np.float32(rot_cam[2, 2]),
                np.float32(scale), np.float32(cx_screen), np.float32(cy_screen),
                int(radius), int(width), int(height), int(step_sub), np.float32(z_margin)
            )
            surv_parts = [op_all_idx[s_op]]
            sx_parts = [sx_op]
            sy_parts = [sy_op]
            dv_parts = [dv_op]
            # Early-Z each translucent material separately so Glass never culls Gel/Water behind it!
            for tr_mid in (22, 24, 25, 29):
                tm_idx = np.where(m_pre_all == tr_mid)[0]
                if len(tm_idx) == 0:
                    continue
                s_tm, sx_tm, sy_tm, dv_tm = fused_project_and_zcull_numba(
                    np.ascontiguousarray(pos_cut[tm_idx]), np.float32(cx), np.float32(cy), np.float32(cz),
                    np.float32(rot_cam[0, 0]), np.float32(rot_cam[0, 1]), np.float32(rot_cam[0, 2]),
                    np.float32(rot_cam[1, 0]), np.float32(rot_cam[1, 1]), np.float32(rot_cam[1, 2]),
                    np.float32(rot_cam[2, 0]), np.float32(rot_cam[2, 1]), np.float32(rot_cam[2, 2]),
                    np.float32(scale), np.float32(cx_screen), np.float32(cy_screen),
                    int(radius), int(width), int(height), int(step_sub), np.float32(z_margin)
                )
                surv_parts.append(tm_idx[s_tm])
                sx_parts.append(sx_tm)
                sy_parts.append(sy_tm)
                dv_parts.append(dv_tm)
            surv_idx = np.concatenate(surv_parts)
            sx = np.concatenate(sx_parts)
            sy = np.concatenate(sy_parts)
            d_val = np.concatenate(dv_parts)
        else:
            surv_idx, sx, sy, d_val = fused_project_and_zcull_numba(
                pos_cut, np.float32(cx), np.float32(cy), np.float32(cz),
                np.float32(rot_cam[0, 0]), np.float32(rot_cam[0, 1]), np.float32(rot_cam[0, 2]),
                np.float32(rot_cam[1, 0]), np.float32(rot_cam[1, 1]), np.float32(rot_cam[1, 2]),
                np.float32(rot_cam[2, 0]), np.float32(rot_cam[2, 1]), np.float32(rot_cam[2, 2]),
                np.float32(scale), np.float32(cx_screen), np.float32(cy_screen),
                int(radius), int(width), int(height), int(step_sub), np.float32(z_margin)
            )

        if len(sx) > 0:
            # Fast LUT colormap extraction on surviving surface particles ONLY!
            if visual_mode == "mat_id":
                m_src = data_cut.get("mat_id", np.zeros(num_pts, dtype=np.int32))
                scalars = m_src[surv_idx]
                pal_u8 = _MAT_PALETTE_U8
                if material_color_overrides:
                    pal_u8 = _MAT_PALETTE_U8.copy()
                    for k_m, rgb_v in material_color_overrides.items():
                        ki = int(k_m)
                        if 0 <= ki < len(pal_u8):
                            pal_u8[ki, 0] = int(rgb_v[0])
                            pal_u8[ki, 1] = int(rgb_v[1])
                            pal_u8[ki, 2] = int(rgb_v[2])
                pal_len = len(pal_u8)
                idx_mapped = np.where((scalars < 0) | (scalars >= pal_len), 0, scalars)
                colors_rgb = pal_u8[idx_mapped]
            else:
                if visual_mode == "damage":
                    vals = data_cut.get("damage", np.zeros(num_pts, dtype=np.float32))[surv_idx]
                elif visual_mode == "pressure":
                    p = data_cut.get("pressure", np.zeros(num_pts, dtype=np.float32))[surv_idx]
                    vals = p * 1e-9 if np.max(np.abs(p)) > 1e6 else p
                elif visual_mode == "stress_eff":
                    s = data_cut.get("stress_eff", np.zeros(num_pts, dtype=np.float32))[surv_idx]
                    vals = s * 1e-9 if np.max(np.abs(s)) > 1e6 else s
                elif visual_mode == "temperature":
                    vals = data_cut.get("temperature", np.full(num_pts, 298.0, dtype=np.float32))[surv_idx]
                elif visual_mode == "velocity":
                    v = data_cut.get("velocity", np.zeros((num_pts, 3), dtype=np.float32))[surv_idx]
                    vals = np.linalg.norm(v, axis=1)
                else:
                    vals = data_cut.get("damage", np.zeros(num_pts, dtype=np.float32))[surv_idx]

                vmin = cfg["vmin"]
                vmax = cfg["vmax"]
                inv_span = 255.0 / max(1e-5, vmax - vmin)
                lut_idx = np.clip(((vals - vmin) * inv_span).astype(np.int32), 0, 255)
                lut = _get_cmap_lut_u8(cfg["cmap"])
                colors_rgb = lut[lut_idx]

            # 2. O(N_visible) 32-bin coarse front-to-back order for early-Z occlusion culling
            order = coarse_front_to_back_order_numba(d_val)
            sx = sx[order]
            sy = sy[order]
            d_val = d_val[order]
            colors_rgb = colors_rgb[order]

            if smooth_surface:
                m_src_all = data_cut.get("mat_id", np.zeros(num_pts, dtype=np.int32))
                surv_order = surv_idx[order]
                surv_mats = np.ascontiguousarray(m_src_all[surv_order], dtype=np.int32)
                surv_wpos = np.ascontiguousarray(pos_cut[surv_order], dtype=np.float32)
                use_cin = 1 if (cinema_fx and step_sub == 1) else 0
                d_src_all = data_cut.get("damage")
                v_src_all = data_cut.get("velocity")
                surv_dmg = np.ascontiguousarray(d_src_all[surv_order], dtype=np.float32) if (d_src_all is not None and len(d_src_all) == num_pts) else np.zeros(len(sx), dtype=np.float32)
                if v_src_all is not None and len(v_src_all) == num_pts:
                    v_surv = v_src_all[surv_order]
                    spd_arr = np.ascontiguousarray(np.linalg.norm(v_surv, axis=1), dtype=np.float32)
                else:
                    v_surv = None
                    spd_arr = np.zeros(0, dtype=np.float32)

                if visual_mode == "mat_id":
                    t_src_all = data_cut.get("temperature")
                    surv_tmp = np.ascontiguousarray(t_src_all[surv_order], dtype=np.float32) if (t_src_all is not None and len(t_src_all) == num_pts) else np.full(len(sx), 298.0, dtype=np.float32)
                    if use_cin == 1 and v_surv is not None:
                        v_rot = v_surv @ rot_cam.T
                        vx_scr = np.ascontiguousarray(v_rot[:, 0], dtype=np.float32)
                        vy_scr = np.ascontiguousarray(-v_rot[:, 1], dtype=np.float32)
                    else:
                        vx_scr = np.zeros(0, dtype=np.float32)
                        vy_scr = np.zeros(0, dtype=np.float32)
                    phys_fx = 1
                else:
                    surv_tmp = np.full(len(sx), 298.0, dtype=np.float32)
                    vx_scr = np.zeros(0, dtype=np.float32)
                    vy_scr = np.zeros(0, dtype=np.float32)
                    phys_fx = 0
                ip_src_all = data_cut.get("is_proj")
                if ip_src_all is not None and len(ip_src_all) == num_pts:
                    surv_is_proj = np.ascontiguousarray(ip_src_all[surv_order] > 0, dtype=np.uint8)
                else:
                    # Fallback for legacy frames without is_proj: identify common projectile materials
                    surv_is_proj = np.ascontiguousarray(
                        (surv_mats == 1) | (surv_mats == 2) | (surv_mats == 4) | (surv_mats == 5) |
                        (surv_mats == 6) | (surv_mats == 7) | (surv_mats == 9) | (surv_mats == 13),
                        dtype=np.uint8
                    )
                iters = max(1, int(smooth_iters)) if step_sub == 1 else max(1, int(smooth_iters) - 1)
                # V9.15 CAD Flat Cutaway Plane Tagging: exact machined normals along active slice plane(s)
                surv_cut_flag = np.zeros(len(sx), dtype=np.uint8)
                cut_n1 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                cut_n2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                if cad_cutaway and slice_mode != "none":
                    slab_tol = max(0.0045, depth_scale_world * 1.45)
                    solid_m = (surv_dmg < 0.85) & (surv_mats != 3)
                    sm_l = slice_mode.lower()
                    if "quarter" in sm_l or "wedge" in sm_l or "cad" in sm_l or "90" in sm_l:
                        m_z = solid_m & (np.abs(surv_wpos[:, 2] - (cz + plane_pos)) <= slab_tol) & (surv_wpos[:, 1] >= cy + plane_pos - slab_tol)
                        m_y = solid_m & (np.abs(surv_wpos[:, 1] - (cy + plane_pos)) <= slab_tol) & (surv_wpos[:, 2] >= cz + plane_pos - slab_tol)
                        surv_cut_flag[m_z] = 1
                        surv_cut_flag[m_y] = 2
                        cut_n1 = rot_cam @ np.array([0.0, 0.0, 1.0], dtype=np.float32)
                        cut_n2 = rot_cam @ np.array([0.0, 1.0, 0.0], dtype=np.float32)
                    elif "slab" in sm_l or "2d" in sm_l:
                        thk_s = max(0.015, thickness)
                        thr_s = cz + plane_pos
                        m_s = solid_m & (np.abs(surv_wpos[:, 2] - (thr_s + thk_s * 0.5)) <= slab_tol)
                        surv_cut_flag[m_s] = 1
                        cut_n1 = rot_cam @ np.array([0.0, 0.0, 1.0], dtype=np.float32)
                    elif "side" in sm_l or "tunnel" in sm_l or "xz" in sm_l or "vert" in sm_l or "z" in sm_l:
                        thr_s = cz + plane_pos
                        m_s = solid_m & (np.abs(surv_wpos[:, 2] - thr_s) <= slab_tol)
                        surv_cut_flag[m_s] = 1
                        nw = np.array([0.0, 0.0, -1.0 if invert_slice else 1.0], dtype=np.float32)
                        cut_n1 = rot_cam @ nw
                    elif "top" in sm_l or "cavity" in sm_l or "xy" in sm_l or "horiz" in sm_l or "y" in sm_l:
                        thr_s = cy + plane_pos
                        m_s = solid_m & (np.abs(surv_wpos[:, 1] - thr_s) <= slab_tol)
                        surv_cut_flag[m_s] = 1
                        nw = np.array([0.0, -1.0 if invert_slice else 1.0, 0.0], dtype=np.float32)
                        cut_n1 = rot_cam @ nw
                    elif "axial" in sm_l or "crater" in sm_l or "yz" in sm_l or "face" in sm_l or "x" in sm_l:
                        thr_s = cx + plane_pos
                        m_s = solid_m & (np.abs(surv_wpos[:, 0] - thr_s) <= slab_tol)
                        surv_cut_flag[m_s] = 1
                        nw = np.array([-1.0 if invert_slice else 1.0, 0.0, 0.0], dtype=np.float32)
                        cut_n1 = rot_cam @ nw
                    n1_len = float(np.linalg.norm(cut_n1))
                    if n1_len > 1e-6:
                        cut_n1 = cut_n1 / n1_len
                    if cut_n1[2] < 0.0:
                        cut_n1 = -cut_n1
                    n2_len = float(np.linalg.norm(cut_n2))
                    if n2_len > 1e-6:
                        cut_n2 = cut_n2 / n2_len
                    if cut_n2[2] < 0.0:
                        cut_n2 = -cut_n2
                cut_n1x, cut_n1y, cut_n1z = np.float32(cut_n1[0]), np.float32(cut_n1[1]), np.float32(cut_n1[2])
                cut_n2x, cut_n2y, cut_n2z = np.float32(cut_n2[0]), np.float32(cut_n2[1]), np.float32(cut_n2[2])
                rim_s_f32 = np.float32(rim_strength if use_cin == 1 else 0.0)

                is_trans_mask = (
                    (surv_mats == 22) | (surv_mats == 24) | (surv_mats == 25) | (surv_mats == 29)
                ) if (translucent_media and visual_mode == "mat_id") else None
                if is_trans_mask is not None and np.any(is_trans_mask) and np.any(~is_trans_mask):
                    # V9.5.0 Depth-Accurate Back-to-Front Multi-Layer Translucent Media Pass:
                    # Renders opaque solids (Bone/Steel/Lead/Shell) first, then composites each translucent
                    # material (Gel, Glass, Water, Ice) back-to-front so Gel stays visible behind Glass!
                    op_idx = np.where(~is_trans_mask)[0]

                    def _slice_opt(arr, idx_arr):
                        return np.ascontiguousarray(arr[idx_arr]) if len(arr) == len(sx) else arr

                    # Pass A: Opaque solids into img_arr
                    render_screen_space_smooth_surface_numba(
                        img_arr,
                        np.ascontiguousarray(sx[op_idx]), np.ascontiguousarray(sy[op_idx]),
                        np.ascontiguousarray(d_val[op_idx]), np.ascontiguousarray(colors_rgb[op_idx]),
                        np.ascontiguousarray(surv_mats[op_idx]), np.ascontiguousarray(surv_dmg[op_idx]),
                        np.ascontiguousarray(surv_tmp[op_idx]), np.ascontiguousarray(surv_wpos[op_idx]),
                        _slice_opt(vx_scr, op_idx), _slice_opt(vy_scr, op_idx), _slice_opt(spd_arr, op_idx),
                        np.ascontiguousarray(surv_is_proj[op_idx]),
                        np.ascontiguousarray(surv_cut_flag[op_idx]),
                        int(radius), int(radius_proj), np.float32(depth_scale_world), int(width), int(height),
                        int(iters), int(phys_fx), int(use_cin), np.float32(spall_scale), int(1 if light_theme else 0),
                        int(1 if hide_spall_dust else 0),
                        cut_n1x, cut_n1y, cut_n1z, cut_n2x, cut_n2y, cut_n2z, rim_s_f32, np.float32(scale)
                    )
                    z_op, m_op, _ = _splat_depth_mask_numba(
                        np.ascontiguousarray(sx[op_idx]), np.ascontiguousarray(sy[op_idx]),
                        np.ascontiguousarray(d_val[op_idx]), np.ascontiguousarray(surv_mats[op_idx]),
                        np.ascontiguousarray(surv_dmg[op_idx]), int(max(radius, radius_proj)), int(width), int(height)
                    )
                    has_op = m_op >= 0
                    has_scene = has_op.copy()
                    z_tr_front = np.full((height, width), -1e9, dtype=np.float32)

                    # Sort present translucent materials back-to-front by median camera depth (smaller d_val = farther)
                    tr_layers = []
                    for tr_mid in (22, 24, 25, 29):
                        t_idx = np.where(surv_mats == tr_mid)[0]
                        if len(t_idx) > 0:
                            tr_layers.append((float(np.median(d_val[t_idx])), tr_mid, t_idx))
                    tr_layers.sort(key=lambda item: item[0])

                    bg_tr_ref = _get_studio_bg(width, height, light_theme=light_theme)
                    for _med_z, tr_mid, t_idx in tr_layers:
                        img_tr = bg_tr_ref.copy()
                        render_screen_space_smooth_surface_numba(
                            img_tr,
                            np.ascontiguousarray(sx[t_idx]), np.ascontiguousarray(sy[t_idx]),
                            np.ascontiguousarray(d_val[t_idx]), np.ascontiguousarray(colors_rgb[t_idx]),
                            np.ascontiguousarray(surv_mats[t_idx]), np.ascontiguousarray(surv_dmg[t_idx]),
                            np.ascontiguousarray(surv_tmp[t_idx]), np.ascontiguousarray(surv_wpos[t_idx]),
                            _slice_opt(vx_scr, t_idx), _slice_opt(vy_scr, t_idx), _slice_opt(spd_arr, t_idx),
                            np.ascontiguousarray(surv_is_proj[t_idx]),
                            np.ascontiguousarray(surv_cut_flag[t_idx]),
                            int(radius), int(radius_proj), np.float32(depth_scale_world), int(width), int(height),
                            int(iters), int(phys_fx), int(use_cin), np.float32(spall_scale), int(1 if light_theme else 0),
                            int(1 if hide_spall_dust else 0),
                            cut_n1x, cut_n1y, cut_n1z, cut_n2x, cut_n2y, cut_n2z, rim_s_f32, np.float32(scale)
                        )
                        z_tr, m_tr, d_tr = _splat_depth_mask_numba(
                            np.ascontiguousarray(sx[t_idx]), np.ascontiguousarray(sy[t_idx]),
                            np.ascontiguousarray(d_val[t_idx]), np.ascontiguousarray(surv_mats[t_idx]),
                            np.ascontiguousarray(surv_dmg[t_idx]), int(radius), int(width), int(height)
                        )
                        # Exact rendered-pixel mask: prevents empty dark background halo around small broken shards!
                        tr_painted = np.any(img_tr[:, :, :3] != bg_tr_ref[:, :, :3], axis=2)
                        has_tr = (m_tr >= 0) & tr_painted
                        tr_in_front = has_tr & ((~has_op) | (z_tr >= z_op - depth_scale_world * 0.25))
                        if np.any(tr_in_front):
                            if tr_mid == 22:
                                alpha_map = np.full((height, width), 0.44, dtype=np.float32)
                            elif tr_mid == 24:
                                alpha_map = np.full((height, width), 0.50, dtype=np.float32)
                            elif tr_mid == 25:
                                alpha_map = np.clip(0.36 + 0.42 * d_tr, 0.36, 0.78).astype(np.float32)
                            else:
                                alpha_map = np.clip(0.52 + 0.30 * d_tr, 0.52, 0.82).astype(np.float32)
                            # If embedded shards (e.g. broken glass) are BEHIND a closer translucent surface (gel front wall),
                            # soften their alpha so they read cleanly submerged inside the amber gel!
                            submerged = tr_in_front & (z_tr < z_tr_front - depth_scale_world * 0.25)
                            alpha_map[submerged] *= 0.45
                            over_sky = tr_in_front & (~has_scene)
                            alpha_map[over_sky] = np.minimum(0.84, alpha_map[over_sky] + 0.24)
                            a3 = alpha_map[tr_in_front, None]
                            bg_rgb = img_arr[tr_in_front, :3].astype(np.float32)
                            fg_rgb = img_tr[tr_in_front, :3].astype(np.float32)
                            img_arr[tr_in_front, :3] = np.clip(fg_rgb * a3 + bg_rgb * (1.0 - a3), 0.0, 255.0).astype(np.uint8)
                            has_scene |= tr_in_front
                            z_tr_front[tr_in_front] = np.maximum(z_tr_front[tr_in_front], z_tr[tr_in_front])
                else:
                    render_screen_space_smooth_surface_numba(
                        img_arr, sx, sy, d_val, colors_rgb, surv_mats, surv_dmg, surv_tmp,
                        surv_wpos, vx_scr, vy_scr, spd_arr, surv_is_proj, surv_cut_flag,
                        int(radius), int(radius_proj), np.float32(depth_scale_world), int(width), int(height),
                        int(iters), int(phys_fx), int(use_cin), np.float32(spall_scale), int(1 if light_theme else 0),
                        int(1 if hide_spall_dust else 0),
                        cut_n1x, cut_n1y, cut_n1z, cut_n2x, cut_n2y, cut_n2z, rim_s_f32, np.float32(scale)
                    )
            else:
                z_buf = np.full((height, width), -1e9, dtype=np.float32)
                if len(sx) > 8000:
                    splat_spheres_3d_parallel(img_arr, z_buf, sx, sy, d_val, colors_rgb, radius, width, height, 16)
                else:
                    splat_spheres_3d_numba(img_arr, z_buf, sx, sy, d_val, colors_rgb, radius, width, height)

    out_img = Image.fromarray(img_arr, mode="RGBA")
    draw = ImageDraw.Draw(out_img)

    # 5. Perspective Metric Ground Grid
    floor_y = -domain_size[1] / 2.0
    lx = domain_size[0]
    lz = domain_size[2]
    for gx in np.linspace(-lx/2.0, lx/2.0, 7):
        pt1 = np.array([gx, floor_y, -lz/2.0])
        pt2 = np.array([gx, floor_y, lz/2.0])
        p1_r = rot_cam @ pt1
        p2_r = rot_cam @ pt2
        s1x = int(cx_screen + p1_r[0] * scale)
        s1y = int(cy_screen - p1_r[1] * scale)
        s2x = int(cx_screen + p2_r[0] * scale)
        s2y = int(cy_screen - p2_r[1] * scale)
        draw.line([s1x, s1y, s2x, s2y], fill=(30, 42, 60, 160), width=1)

    # 6. Tactical Telemetry HUD Overlay (Top-Left) — Crisp TrueType Segoe UI (zero □ glyphs!)
    if not show_hud:
        return out_img
    hud_sc = max(0.78, min(1.25, width / 1080.0))
    f_hdr = _get_hud_font(max(11, int(round(15 * hud_sc))), bold=True)
    f_txt = _get_hud_font(max(10, int(round(13 * hud_sc))), bold=False)
    f_sml = _get_hud_font(max(10, int(round(12 * hud_sc))), bold=False)

    # Strip non-BMP emoji from mode label so Segoe UI never renders a missing-glyph □ box
    clean_mode = "".join(ch for ch in str(cfg["label"]) if ord(ch) < 0x10000 and not (0x2600 <= ord(ch) <= 0x27BF)).strip()
    slice_tag = ""
    if slice_mode != "none":
        sm = slice_mode.lower()
        if "side" in sm or "xz" in sm or "z" in sm:
            slice_tag = f"  |  CUT: SIDE PROFILE (Z={plane_pos*1000:+.0f}mm)"
        elif "top" in sm or "xy" in sm or "y" in sm:
            slice_tag = f"  |  CUT: TOP PROFILE (Y={plane_pos*1000:+.0f}mm)"
        elif "quarter" in sm or "wedge" in sm or "90" in sm:
            slice_tag = "  |  CUT: 90° QUARTER-WEDGE"
        elif "slab" in sm:
            slice_tag = f"  |  CUT: {thickness*1000:.0f}mm 2D SLAB"
        elif "axial" in sm or "yz" in sm or "x" in sm:
            slice_tag = f"  |  CUT: AXIAL FACE (X={plane_pos*1000:+.0f}mm)"
        else:
            slice_tag = f"  |  CUT: {slice_mode.upper()}"

    line1 = f"APS 3D TERMINAL BALLISTICS LAB V{APP_VERSION}"
    line2 = f"FRAME {frame_idx:04d}  |  TIME: {sim_time_us:5.1f} µs  |  ACTIVE: {num_pts:,} pts"
    line3 = f"MODE: {clean_mode}{slice_tag}"
    hud_w = int(max(draw.textlength(line1, font=f_hdr), draw.textlength(line2, font=f_txt), draw.textlength(line3, font=f_txt))) + 24
    lh = int(round(20 * hud_sc))
    hud_h = 16 + lh * 3
    hud_fill = (248, 250, 252, 228) if light_theme else (12, 18, 30, 225)
    hud_border = (2, 132, 199, 200) if light_theme else (0, 229, 255, 190)
    leg_border = (148, 163, 184) if light_theme else (51, 65, 85)
    hdr_col = (3, 105, 161) if light_theme else (0, 229, 255)
    txt_col = (15, 23, 42) if light_theme else (248, 250, 252)
    txt_col2 = (30, 41, 59) if light_theme else (241, 245, 249)
    mode_col = (180, 83, 9) if light_theme else (255, 213, 79)
    tick_col = (71, 85, 105) if light_theme else (176, 190, 197)
    sw_outline = (71, 85, 105) if light_theme else (203, 213, 225)

    draw.rectangle([14, 14, min(width - 14, 14 + hud_w), 14 + hud_h], fill=hud_fill, outline=hud_border, width=1)
    draw.text((24, 20), line1, fill=hdr_col, font=f_hdr)
    draw.text((24, 20 + lh), line2, fill=txt_col, font=f_txt)
    draw.text((24, 20 + lh * 2), line3, fill=mode_col, font=f_txt)

    # 6b. Scientific Gradient Colorbar or Material Legend (Top-Right)
    if visual_mode == "mat_id" and num_pts > 0 and "mat_id" in data_cut:
        u_mats = np.unique(data_cut["mat_id"])
        if len(u_mats) > 0:
            mat_names = [MATERIAL_NAMES.get(int(mid), f"Material {int(mid)}") for mid in u_mats]
            max_nw = max([draw.textlength("ACTIVE MATERIALS", font=f_hdr)] + [draw.textlength(mn, font=f_txt) for mn in mat_names])
            leg_w = int(max_nw) + 40
            leg_x = max(14, width - leg_w - 14)
            leg_y = 14
            row_h = int(round(21 * hud_sc))
            box_h = int(round(30 * hud_sc)) + len(u_mats) * row_h + 6
            draw.rectangle([leg_x, leg_y, width - 14, leg_y + box_h], fill=hud_fill, outline=leg_border, width=1)
            draw.text((leg_x + 10, leg_y + 6), "ACTIVE MATERIALS", fill=hdr_col, font=f_hdr)
            for idx_m, (mid, m_name) in enumerate(zip(u_mats, mat_names)):
                ry = leg_y + int(round(28 * hud_sc)) + idx_m * row_h
                pal_idx = int(mid) if 0 <= int(mid) < len(MATERIAL_PALETTE) else 0
                if material_color_overrides and int(mid) in material_color_overrides:
                    ov_rgb = material_color_overrides[int(mid)]
                    c_rgb = (int(ov_rgb[0]), int(ov_rgb[1]), int(ov_rgb[2]))
                else:
                    c_rgb = tuple(int(c * 255) for c in MATERIAL_PALETTE[pal_idx])
                sw = int(round(12 * hud_sc))
                draw.rectangle([leg_x + 10, ry + 3, leg_x + 10 + sw, ry + 3 + sw], fill=c_rgb, outline=sw_outline)
                draw.text((leg_x + 18 + sw, ry), m_name, fill=txt_col2, font=f_txt)
    elif cfg.get("show_cbar", True):
        cbar_w = int(round(170 * hud_sc))
        cbar_h = int(round(14 * hud_sc))
        cbar_x = width - cbar_w - 28
        cbar_y = 18

        draw.rectangle([cbar_x - 10, cbar_y - 6, width - 14, cbar_y + int(round(52 * hud_sc))], fill=hud_fill, outline=leg_border, width=1)
        draw.text((cbar_x, cbar_y - 2), cfg["cbar_label"], fill=txt_col2, font=f_txt)

        # Gradient bar (fast LUT lookup)
        lut = _get_cmap_lut_u8(cfg.get("cmap", "viridis"))
        bar_top = cbar_y + int(round(18 * hud_sc))
        for col_i in range(cbar_w):
            l_idx = int((col_i * 255) // max(1, cbar_w - 1))
            c_rgb = (int(lut[l_idx, 0]), int(lut[l_idx, 1]), int(lut[l_idx, 2]))
            draw.line([cbar_x + col_i, bar_top, cbar_x + col_i, bar_top + cbar_h], fill=c_rgb)

        # Ticks
        unit = cfg.get("unit", "")
        vmin_s = f"{cfg['vmin']:.1f}{unit}"
        vmax_s = f"{cfg['vmax']:.1f}{unit}"
        draw.text((cbar_x, bar_top + cbar_h + 4), vmin_s, fill=tick_col, font=f_sml)
        vw = draw.textlength(vmax_s, font=f_sml)
        draw.text((cbar_x + cbar_w - vw, bar_top + cbar_h + 4), vmax_s, fill=tick_col, font=f_sml)

    # 7. 3D Coordinate Axis Compass (Bottom-Left) & Navigation Hint (Bottom-Right)
    gizmo_x, gizmo_y = 45, height - 45
    g_len = 32.0
    ax_cols = [(220, 38, 38), (22, 163, 74), (37, 99, 235)] if light_theme else [(255, 82, 82), (105, 240, 174), (68, 138, 255)]
    for axis_v, col, name in [
        (np.array([1.0, 0.0, 0.0]), ax_cols[0], "X"),
        (np.array([0.0, 1.0, 0.0]), ax_cols[1], "Y"),
        (np.array([0.0, 0.0, 1.0]), ax_cols[2], "Z")
    ]:
        v_proj = rot_cam @ axis_v
        ax_end = (int(gizmo_x + v_proj[0] * g_len), int(gizmo_y - v_proj[1] * g_len))
        draw.line([gizmo_x, gizmo_y, ax_end[0], ax_end[1]], fill=col, width=2)
        draw.text((ax_end[0] + 5, ax_end[1] - 7), name, fill=col, font=f_sml)

    nav_txt = f"Zoom: {zoom_clamped*100:.0f}%  |  Drag: Orbit  |  Ctrl+Drag / R-Drag: Move  |  Ctrl+Scroll: Zoom"
    nw = draw.textlength(nav_txt, font=f_sml)
    draw.text((max(100, width - nw - 16), height - int(round(24 * hud_sc))), nav_txt, fill=(51, 65, 85) if light_theme else (148, 163, 184), font=f_sml)

    return out_img


def render_3d_frame(pos, data_dict, visual_mode="mat_id", azimuth=45.0, elevation=0.0,
                    slice_mode="none", plane_pos=0.0, invert_slice=False,
                    domain_size=(1.8, 1.0, 0.8), figsize=(12, 7), dpi=100,
                    frame_idx=0, sim_time_us=0.0, visible_materials=None,
                    spall_scale=0.38, hide_spall_dust=False):
    """
    Renders an HD 3D perspective visualization of the particle field with camera orientation,
    active cross-section slicing, and physical scalar colormap. Returns a PIL Image.
    """
    # Apply cross-section clipping
    cx = domain_size[0] / 2.0
    cy = domain_size[1] / 2.0
    cz = domain_size[2] / 2.0
    pos_cut, data_cut = apply_cross_section_slice(
        pos, data_dict, slice_mode=slice_mode, plane_pos=plane_pos,
        invert=invert_slice, domain_center=(cx, cy, cz),
        visible_materials=visible_materials
    )

    num_pts = len(pos_cut)
    # V9.2.3 Pre-projection pulverized-dust filter (matches OpenGL viewport clean solid chunks!):
    # Strips completely failed crack-seam dust (damage > 0.72), exempting HE fire/smoke (3),
    # flowing sand (21), water (22), and the X-Ray Damage colormap itself!
    if num_pts > 0 and hide_spall_dust and visual_mode != "damage" and "damage" in data_cut:
        d_pre = data_cut["damage"]
        m_pre = data_cut.get("mat_id")
        if m_pre is None:
            keep_b = d_pre <= 0.72
        else:
            keep_b = (d_pre <= 0.72) | (m_pre == 3) | (m_pre == 21) | (m_pre == 22) | (m_pre == 24)
        if not np.all(keep_b):
            pos_cut = pos_cut[keep_b]
            data_cut = {k: (v[keep_b] if hasattr(v, "__len__") and len(v) == num_pts else v) for k, v in data_cut.items()}
            num_pts = len(pos_cut)

    # Pre-projection detached-spall hiding when spall_scale == 0:
    # Works identically across ALL colormaps (mat_id, velocity, damage, pressure, temp)
    # and prevents hidden flying spall from Early-Z culling intact armor/shell behind it!
    if num_pts > 0 and float(spall_scale) <= 0.005 and "damage" in data_cut:
        d_pre = np.ascontiguousarray(data_cut["damage"], dtype=np.float32)
        v_pre = data_cut.get("velocity")
        spd_pre = np.ascontiguousarray(np.linalg.norm(v_pre, axis=1), dtype=np.float32) if (v_pre is not None and len(v_pre) == num_pts) else np.zeros(0, dtype=np.float32)
        ip_pre = np.ascontiguousarray(data_cut["is_proj"], dtype=np.int32) if ("is_proj" in data_cut and len(data_cut["is_proj"]) == num_pts) else np.zeros(0, dtype=np.int32)
        keep_u8 = filter_detached_spall_numba(np.ascontiguousarray(pos_cut, dtype=np.float32), d_pre, spd_pre, ip_pre)
        keep_b = keep_u8 > 0
        if not np.all(keep_b):
            pos_cut = pos_cut[keep_b]
            data_cut = {k: (v[keep_b] if hasattr(v, "__len__") and len(v) == num_pts else v) for k, v in data_cut.items()}
            num_pts = len(pos_cut)
    if num_pts == 0:
        # Return blank placeholder image
        w, h = int(figsize[0] * dpi), int(figsize[1] * dpi)
        return Image.new("RGBA", (w, h), (14, 22, 34, 255))

    cfg = VISUAL_MODES.get(visual_mode, VISUAL_MODES["mat_id"])

    fig = plt.figure(figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor('#0B0F17')
    ax = fig.add_subplot(111, projection='3d')
    ax.set_facecolor('#111722')

    # Extract scalar fields
    m_ids = data_cut.get("mat_id", np.zeros(num_pts, dtype=np.int32))
    damage = data_cut.get("damage", np.zeros(num_pts, dtype=np.float32))
    pressure = data_cut.get("pressure", np.zeros(num_pts, dtype=np.float32))
    stress_eff = data_cut.get("stress_eff", np.zeros(num_pts, dtype=np.float32))
    temp = data_cut.get("temperature", np.full(num_pts, 298.0, dtype=np.float32))
    vel = data_cut.get("velocity", np.zeros((num_pts, 3), dtype=np.float32))

    if visual_mode == "mat_id":
        pal_len = len(MATERIAL_PALETTE)
        scalars = np.where(m_ids >= pal_len, 0, np.clip(m_ids, 0, pal_len - 1))
        cmap = cfg["cmap"]
        norm = Normalize(vmin=cfg["vmin"], vmax=cfg["vmax"])
    elif visual_mode == "damage":
        scalars = damage
        cmap = plt.get_cmap(cfg["cmap"])
        norm = Normalize(vmin=cfg["vmin"], vmax=cfg["vmax"])
    elif visual_mode == "pressure":
        p_gpa = pressure / 1e9 if np.max(np.abs(pressure)) > 1e6 else pressure
        scalars = p_gpa
        cmap = plt.get_cmap(cfg["cmap"])
        norm = Normalize(vmin=cfg["vmin"], vmax=cfg["vmax"])
    elif visual_mode == "stress_eff":
        s_gpa = stress_eff / 1e9 if np.max(np.abs(stress_eff)) > 1e6 else stress_eff
        scalars = s_gpa
        cmap = plt.get_cmap(cfg["cmap"])
        norm = Normalize(vmin=cfg["vmin"], vmax=cfg["vmax"])
    elif visual_mode == "temperature":
        scalars = temp
        cmap = plt.get_cmap(cfg["cmap"])
        norm = Normalize(vmin=cfg["vmin"], vmax=cfg["vmax"])
    elif visual_mode == "velocity":
        speed = np.linalg.norm(vel, axis=1)
        scalars = speed
        cmap = plt.get_cmap(cfg["cmap"])
        norm = Normalize(vmin=cfg["vmin"], vmax=cfg["vmax"])
    else:
        scalars = damage
        cmap = plt.get_cmap("viridis")
        norm = Normalize()

    # Downsample points slightly if exceeding 60k points for render responsiveness
    step = 1
    if num_pts > 60000:
        step = int(math.ceil(num_pts / 50000))

    sc = ax.scatter(
        pos_cut[::step, 0], pos_cut[::step, 1], pos_cut[::step, 2],
        c=scalars[::step], cmap=cmap, norm=norm,
        s=10, depthshade=True, alpha=0.92, edgecolors='none'
    )

    # Set 3D Camera view
    ax.view_init(elev=elevation, azim=azimuth)

    # Colorbar
    if cfg.get("show_cbar", True):
        cbar = fig.colorbar(sc, ax=ax, fraction=0.024, pad=0.08)
        cbar.set_label(cfg["cbar_label"], color='#ECEFF1', fontsize=9, fontweight='bold')
        cbar.ax.tick_params(labelsize=8, colors='#ECEFF1')

    # Domain limits & labels
    ax.set_xlim(0.0, domain_size[0])
    ax.set_ylim(0.0, domain_size[1])
    ax.set_zlim(0.0, domain_size[2])

    ax.set_xlabel("X Flight [m]", color='#90A4AE', fontsize=8)
    ax.set_ylabel("Y Vertical [m]", color='#90A4AE', fontsize=8)
    ax.set_zlabel("Z Width [m]", color='#90A4AE', fontsize=8)
    ax.tick_params(colors='#78909C', labelsize=7)

    # Dark grid styling
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('#263238')
    ax.yaxis.pane.set_edgecolor('#263238')
    ax.zaxis.pane.set_edgecolor('#263238')

    slice_tag = f" | Section: {slice_mode.upper()}" if slice_mode != "none" else ""
    ax.set_title(
        f"APS 3D Ballistics Lab V{APP_VERSION} | Frame {frame_idx:04d} (T = {sim_time_us:.1f} µs) | N = {num_pts:,} pts\n"
        f"Mode: {cfg['label']}{slice_tag} | View: Azim {azimuth:.0f}°, Elev {elevation:.0f}°",
        fontsize=9, color='#00E5FF', fontweight='bold', pad=10
    )

    fig.tight_layout()

    # Convert Matplotlib canvas to PIL Image
    fig.canvas.draw()
    rgba_buffer = fig.canvas.buffer_rgba()
    pil_img = Image.frombuffer("RGBA", fig.canvas.get_width_height(), rgba_buffer, "raw", "RGBA", 0, 1)

    plt.close(fig)
    return pil_img


def _eval_director_camera(frame_f: float, camera_keyframes, defaults: dict) -> dict:
    """
    V8.20 Director Mode keyframe evaluator.
    Given a (possibly fractional) 1-based frame index `frame_f` and a list of keyframe dicts:
      {frame, azimuth, elevation, zoom, pan_x, pan_y, slice_mode, plane_pos, visual_mode, smooth_surface, transition}
    returns the evaluated camera/view parameters dict.
    - transition == "smooth": cosine ease-in-out glide of azimuth (shortest arc), elevation, zoom, pan_x, pan_y, plane_pos.
    - transition == "cut": holds keyframe A until keyframe B is reached, then snaps instantly.
    """
    if not camera_keyframes:
        return dict(defaults)

    kfs = sorted(camera_keyframes, key=lambda k: float(k.get("frame", 1)))
    if frame_f <= float(kfs[0].get("frame", 1)):
        out = dict(defaults)
        out.update(kfs[0])
        return out
    if frame_f >= float(kfs[-1].get("frame", 1)):
        out = dict(defaults)
        out.update(kfs[-1])
        return out

    # Locate enclosing segment [k_a, k_b]
    k_a, k_b = kfs[0], kfs[-1]
    for i in range(len(kfs) - 1):
        fa = float(kfs[i].get("frame", 1))
        fb = float(kfs[i + 1].get("frame", 1))
        if fa <= frame_f <= fb:
            k_a, k_b = kfs[i], kfs[i + 1]
            break

    fa = float(k_a.get("frame", 1))
    fb = float(k_b.get("frame", 1))
    trans = str(k_a.get("transition", "smooth")).lower()
    out = dict(defaults)
    out.update(k_a)

    if trans == "cut" or fb <= fa + 1e-6:
        if frame_f >= fb - 1e-6:
            out.update(k_b)
        return out

    # Cosine ease-in-out smooth glide
    u = max(0.0, min(1.0, (frame_f - fa) / (fb - fa)))
    w = 0.5 - 0.5 * math.cos(math.pi * u)

    az_a = float(k_a.get("azimuth", defaults["azimuth"]))
    az_b = float(k_b.get("azimuth", defaults["azimuth"]))
    d_az = ((az_b - az_a + 180.0) % 360.0) - 180.0
    out["azimuth"] = az_a + w * d_az

    for fld in ("elevation", "zoom", "pan_x", "pan_y", "plane_pos"):
        va = float(k_a.get(fld, defaults[fld]))
        vb = float(k_b.get(fld, defaults[fld]))
        out[fld] = va + w * (vb - va)

    # Discrete view modes switch cleanly at midpoint or end
    if u >= 0.999:
        out["slice_mode"] = k_b.get("slice_mode", defaults["slice_mode"])
        out["visual_mode"] = k_b.get("visual_mode", defaults["visual_mode"])
        out["smooth_surface"] = k_b.get("smooth_surface", defaults["smooth_surface"])
    return out


def _collect_needed_keys(visual_mode, smooth_surface, cinema_fx, camera_keyframes=None):
    keys = {"mat_id"}
    modes = {visual_mode}
    any_smooth = bool(smooth_surface)
    if camera_keyframes:
        for kf in camera_keyframes:
            if "visual_mode" in kf:
                modes.add(kf["visual_mode"])
            if kf.get("smooth_surface"):
                any_smooth = True
    if any_smooth:
        keys.add("is_proj")
        keys.add("damage")
        keys.add("velocity")
    if any_smooth and ("mat_id" in modes):
        keys.add("temperature")
    for vm in modes:
        if vm in ("damage", "pressure", "stress_eff", "temperature", "velocity"):
            keys.add(vm)
    return keys


def render_vtk_sequence_to_gif(log_dir, output_gif_path, fps=20, visual_mode="mat_id",
                               azimuth=45.0, elevation=0.0, slice_mode="none", plane_pos=0.0,
                               invert_slice=False, thickness=0.05, domain_size=(1.8, 1.0, 0.8),
                               frame_range=None, width=1280, height=720, progress_callback=None,
                               visible_materials=None, zoom=1.0, pan_x=0.0, pan_y=0.0,
                               smooth_surface=False, smooth_iters=3, radius_scale=1.0,
                               temporal_subframes=1, cinema_fx=True, spall_scale=0.38,
                               proj_radius_scale=0.0, material_color_overrides=None,
                               camera_keyframes=None, slowmo_window=None,
                               light_theme=False, hide_spall_dust=False, translucent_media=False):
    """
    High-speed streaming 3D animated GIF exporter.
    Supports V8.20 Director Mode multi-view camera keyframes (Cut / Smooth Glide)
    and optional Impact Slow-Mo Window.
    """
    from concurrent.futures import ThreadPoolExecutor

    found = []
    for ext in ("*.npz", "*.v8z", "*.vtk.gz", "*.vtk"):
        found.extend(glob.glob(os.path.join(log_dir, f"frame_{ext}")))

    frame_dict = {}
    for f in found:
        m = re.search(r'frame_(\d+)', os.path.basename(f))
        if m:
            idx = int(m.group(1))
            if idx not in frame_dict:
                frame_dict[idx] = f
            elif f.endswith(".npz") or f.endswith(".v8z"):
                frame_dict[idx] = f

    def num_key(f):
        m = re.search(r'frame_(\d+)', os.path.basename(f))
        return int(m.group(1)) if m else 0

    files = [frame_dict[k] for k in sorted(frame_dict.keys())]

    if not files:
        print(f"[ERROR] No simulation frames found in {log_dir}")
        return False

    if frame_range is not None:
        start_f, end_f = frame_range
        files = [f for f in files if start_f <= num_key(f) <= end_f]

    if not files:
        print(f"[ERROR] No simulation frames in requested range {frame_range}")
        return False

    base_sub_n = max(1, int(temporal_subframes))
    def _sub_n_for_frame(f_num):
        if slowmo_window is not None:
            sw_s, sw_e, sw_m = slowmo_window
            if sw_s <= f_num <= sw_e:
                return max(base_sub_n, int(sw_m))
        return base_sub_n

    total = 1 if len(files) == 1 else (1 + sum(_sub_n_for_frame(num_key(files[i])) for i in range(len(files) - 1)))
    dt_us = 20.0  # Default 20 µs/frame

    cam_defaults = dict(
        visual_mode=visual_mode, azimuth=azimuth, elevation=elevation,
        slice_mode=slice_mode, plane_pos=plane_pos, zoom=zoom,
        pan_x=pan_x, pan_y=pan_y, smooth_surface=smooth_surface,
    )

    rgb_frames = []
    rendered_cnt = 0
    n_files = len(files)
    max_workers = min(4, max(2, (os.cpu_count() or 4) // 2))

    # Only decompress the scalar fields needed across all keyframes
    gif_keys = _collect_needed_keys(visual_mode, smooth_surface, cinema_fx, camera_keyframes)

    # Stream & prefetch parsed frames using a small sliding window
    with ThreadPoolExecutor(max_workers=max_workers) as io_pool:
        futures = [io_pool.submit(fast_parse_vtk_3d, fp, gif_keys) for fp in files[:min(3, n_files)]]
        next_submit = len(futures)

        pos_a, data_a = futures[0].result()
        f_num_a = num_key(files[0])
        gif_ref_pts = max(1, len(pos_a))

        for idx in range(n_files):
            if next_submit < n_files and len(futures) < idx + 3:
                futures.append(io_pool.submit(fast_parse_vtk_3d, files[next_submit], gif_keys))
                next_submit += 1

            sim_t_a = f_num_a * dt_us
            st_a = _eval_director_camera(float(f_num_a), camera_keyframes, cam_defaults)
            img_a = fast_render_3d_viewport(
                pos_a, data_a, visual_mode=st_a["visual_mode"], azimuth=st_a["azimuth"], elevation=st_a["elevation"],
                slice_mode=st_a["slice_mode"], plane_pos=st_a["plane_pos"], invert_slice=invert_slice,
                thickness=thickness,
                domain_size=domain_size, width=width, height=height,
                frame_idx=f_num_a, sim_time_us=sim_t_a,
                visible_materials=visible_materials,
                zoom=st_a["zoom"], pan_x=st_a["pan_x"], pan_y=st_a["pan_y"],
                smooth_surface=st_a["smooth_surface"], smooth_iters=smooth_iters, radius_scale=radius_scale,
                cinema_fx=cinema_fx, ref_num_pts=gif_ref_pts, spall_scale=spall_scale,
                proj_radius_scale=proj_radius_scale, material_color_overrides=material_color_overrides,
                light_theme=light_theme, hide_spall_dust=hide_spall_dust, translucent_media=translucent_media
            )
            rgb_frames.append(img_a.convert("RGB"))
            rendered_cnt += 1
            if progress_callback:
                progress_callback(rendered_cnt, total)

            if idx + 1 < n_files:
                pos_b, data_b = futures[idx + 1].result()
                f_num_b = num_key(files[idx + 1])
                futures[idx] = None

                sub_n = _sub_n_for_frame(f_num_a)
                if sub_n > 1 and len(pos_a) == len(pos_b):
                    for s_i in range(1, sub_n):
                        alpha = float(s_i) / float(sub_n)
                        pos_interp = (1.0 - alpha) * pos_a + alpha * pos_b
                        data_interp = {}
                        for k, va in data_a.items():
                            if k.startswith("_"):
                                continue
                            vb = data_b.get(k)
                            if (
                                isinstance(va, np.ndarray) and isinstance(vb, np.ndarray)
                                and len(va) == len(vb) and k not in ("mat_id", "is_proj")
                            ):
                                data_interp[k] = (1.0 - alpha) * va + alpha * vb
                            else:
                                data_interp[k] = va
                        f_frac = (1.0 - alpha) * f_num_a + alpha * f_num_b
                        sim_t_interp = f_frac * dt_us
                        st_s = _eval_director_camera(f_frac, camera_keyframes, cam_defaults)
                        img_sub = fast_render_3d_viewport(
                            pos_interp, data_interp, visual_mode=st_s["visual_mode"], azimuth=st_s["azimuth"], elevation=st_s["elevation"],
                            slice_mode=st_s["slice_mode"], plane_pos=st_s["plane_pos"], invert_slice=invert_slice,
                            thickness=thickness,
                            domain_size=domain_size, width=width, height=height,
                            frame_idx=f_num_a, sim_time_us=sim_t_interp,
                            visible_materials=visible_materials,
                            zoom=st_s["zoom"], pan_x=st_s["pan_x"], pan_y=st_s["pan_y"],
                            smooth_surface=st_s["smooth_surface"], smooth_iters=smooth_iters, radius_scale=radius_scale,
                            cinema_fx=cinema_fx, ref_num_pts=gif_ref_pts, spall_scale=spall_scale,
                            proj_radius_scale=proj_radius_scale, material_color_overrides=material_color_overrides
                        )
                        rgb_frames.append(img_sub.convert("RGB"))
                        rendered_cnt += 1
                        if progress_callback:
                            progress_callback(rendered_cnt, total)

                pos_a, data_a, f_num_a = pos_b, data_b, f_num_b

    if rgb_frames:
        # Build ONE shared 256-color adaptive palette from up to 8 evenly spaced keyframes
        # (captures mid-impact thermal glow & sparks as well as smooth metallic gradients)
        n_rf = len(rgb_frames)
        n_samples = min(8, n_rf)
        sample_indices = sorted(set(
            int(round(i * (n_rf - 1) / max(1, n_samples - 1))) for i in range(n_samples)
        ))
        thumb_w = min(320, width)
        thumb_h = min(180, height)
        mosaic = Image.new("RGB", (thumb_w * len(sample_indices), thumb_h))
        for m_i, s_idx in enumerate(sample_indices):
            mosaic.paste(rgb_frames[s_idx].resize((thumb_w, thumb_h), Image.Resampling.BILINEAR), (m_i * thumb_w, 0))
        shared_pal = mosaic.quantize(colors=256, method=Image.Quantize.MEDIANCUT)

        # Quantize all frames in parallel with Dither.NONE against the 8-keyframe shared palette:
        # prevents Floyd-Steinberg horizontal scanline error-bleed from moving projectiles onto
        # static smooth armor plates (zero frame-to-frame shimmer!).
        def _quantize_one(im):
            return im.quantize(palette=shared_pal, dither=Image.Dither.NONE)

        with ThreadPoolExecutor(max_workers=max_workers) as q_pool:
            pal_frames = list(q_pool.map(_quantize_one, rgb_frames))

        duration_ms = int(1000.0 / max(1, fps))
        pal_frames[0].save(
            output_gif_path,
            save_all=True,
            append_images=pal_frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=False,
            disposal=2
        )
        print(f"[GIF] Exported {len(pal_frames)} frames to: {output_gif_path}")
        return True
    return False


def render_vtk_sequence_to_mp4(log_dir, output_mp4_path, fps=20, visual_mode="mat_id",
                               azimuth=45.0, elevation=0.0, slice_mode="none", plane_pos=0.0,
                               invert_slice=False, thickness=0.05, domain_size=(1.8, 1.0, 0.8),
                               frame_range=None, width=1280, height=720, progress_callback=None,
                               visible_materials=None, zoom=1.0, pan_x=0.0, pan_y=0.0,
                               smooth_surface=False, smooth_iters=3, radius_scale=1.0,
                               temporal_subframes=1, cinema_fx=True, spall_scale=0.38,
                               proj_radius_scale=0.0, material_color_overrides=None,
                               camera_keyframes=None, slowmo_window=None,
                               light_theme=False, hide_spall_dust=False, translucent_media=False):
    """
    V8.19/V8.20 High-speed streaming 24-bit H.264 MP4 exporter (zero 256-color GIF banding).
    Supports Director Mode multi-view camera keyframes (Cut / Smooth Glide) and Impact Slow-Mo Window.
    """
    from concurrent.futures import ThreadPoolExecutor

    try:
        import imageio
    except ImportError:
        print("[MP4] Error: 'imageio' and 'imageio-ffmpeg' are required for MP4 export. Install with: pip install imageio imageio-ffmpeg")
        return False

    found = []
    for ext in ("*.npz", "*.v8z", "*.vtk.gz", "*.vtk"):
        found.extend(glob.glob(os.path.join(log_dir, f"frame_{ext}")))

    frame_dict = {}
    for f in found:
        m = re.search(r'frame_(\d+)', os.path.basename(f))
        if m:
            idx = int(m.group(1))
            if idx not in frame_dict:
                frame_dict[idx] = f
            elif f.endswith(".npz") or f.endswith(".v8z"):
                frame_dict[idx] = f

    def num_key(f):
        m = re.search(r'frame_(\d+)', os.path.basename(f))
        return int(m.group(1)) if m else 0

    files = [frame_dict[k] for k in sorted(frame_dict.keys())]
    if not files:
        print(f"[ERROR] No simulation frames found in {log_dir}")
        return False

    if frame_range is not None:
        start_f, end_f = frame_range
        files = [f for f in files if start_f <= num_key(f) <= end_f]
    if not files:
        print(f"[ERROR] No simulation frames in requested range {frame_range}")
        return False

    # H.264 yuv420p requires even dimensions
    w_even = int(width) - (int(width) % 2)
    h_even = int(height) - (int(height) % 2)

    base_sub_n = max(1, int(temporal_subframes))
    def _sub_n_for_frame(f_num):
        if slowmo_window is not None:
            sw_s, sw_e, sw_m = slowmo_window
            if sw_s <= f_num <= sw_e:
                return max(base_sub_n, int(sw_m))
        return base_sub_n

    total = 1 if len(files) == 1 else (1 + sum(_sub_n_for_frame(num_key(files[i])) for i in range(len(files) - 1)))
    dt_us = 20.0
    rendered_cnt = 0
    n_files = len(files)
    max_workers = min(4, max(2, (os.cpu_count() or 4) // 2))

    cam_defaults = dict(
        visual_mode=visual_mode, azimuth=azimuth, elevation=elevation,
        slice_mode=slice_mode, plane_pos=plane_pos, zoom=zoom,
        pan_x=pan_x, pan_y=pan_y, smooth_surface=smooth_surface,
    )
    mp4_keys = _collect_needed_keys(visual_mode, smooth_surface, cinema_fx, camera_keyframes)

    out_dir = os.path.dirname(os.path.abspath(output_mp4_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    try:
        writer = imageio.get_writer(
            output_mp4_path,
            fps=max(1, int(fps)),
            codec="libx264",
            quality=8,
            pixelformat="yuv420p",
            macro_block_size=None,
        )
    except Exception as e:
        print(f"[MP4] Failed to open H.264 writer: {e}")
        return False

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as io_pool:
            futures = [io_pool.submit(fast_parse_vtk_3d, fp, mp4_keys) for fp in files[:min(3, n_files)]]
            next_submit = len(futures)

            pos_a, data_a = futures[0].result()
            f_num_a = num_key(files[0])
            mp4_ref_pts = max(1, len(pos_a))

            for idx in range(n_files):
                if next_submit < n_files and len(futures) < idx + 3:
                    futures.append(io_pool.submit(fast_parse_vtk_3d, files[next_submit], mp4_keys))
                    next_submit += 1

                sim_t_a = f_num_a * dt_us
                st_a = _eval_director_camera(float(f_num_a), camera_keyframes, cam_defaults)
                img_a = fast_render_3d_viewport(
                    pos_a, data_a, visual_mode=st_a["visual_mode"], azimuth=st_a["azimuth"], elevation=st_a["elevation"],
                    slice_mode=st_a["slice_mode"], plane_pos=st_a["plane_pos"], invert_slice=invert_slice,
                    thickness=thickness,
                    domain_size=domain_size, width=w_even, height=h_even,
                    frame_idx=f_num_a, sim_time_us=sim_t_a,
                    visible_materials=visible_materials,
                    zoom=st_a["zoom"], pan_x=st_a["pan_x"], pan_y=st_a["pan_y"],
                    smooth_surface=st_a["smooth_surface"], smooth_iters=smooth_iters, radius_scale=radius_scale,
                    cinema_fx=cinema_fx, ref_num_pts=mp4_ref_pts, spall_scale=spall_scale,
                    proj_radius_scale=proj_radius_scale, material_color_overrides=material_color_overrides,
                    light_theme=light_theme, hide_spall_dust=hide_spall_dust, translucent_media=translucent_media
                )
                writer.append_data(np.asarray(img_a.convert("RGB"), dtype=np.uint8))
                rendered_cnt += 1
                if progress_callback:
                    progress_callback(rendered_cnt, total)

                if idx + 1 < n_files:
                    pos_b, data_b = futures[idx + 1].result()
                    f_num_b = num_key(files[idx + 1])
                    futures[idx] = None

                    sub_n = _sub_n_for_frame(f_num_a)
                    if sub_n > 1 and len(pos_a) == len(pos_b):
                        for s_i in range(1, sub_n):
                            alpha = float(s_i) / float(sub_n)
                            pos_interp = (1.0 - alpha) * pos_a + alpha * pos_b
                            data_interp = {}
                            for k, va in data_a.items():
                                if k.startswith("_"):
                                    continue
                                vb = data_b.get(k)
                                if (
                                    isinstance(va, np.ndarray) and isinstance(vb, np.ndarray)
                                    and len(va) == len(vb) and k not in ("mat_id", "is_proj")
                                ):
                                    data_interp[k] = (1.0 - alpha) * va + alpha * vb
                                else:
                                    data_interp[k] = va
                            f_frac = (1.0 - alpha) * f_num_a + alpha * f_num_b
                            sim_t_interp = f_frac * dt_us
                            st_s = _eval_director_camera(f_frac, camera_keyframes, cam_defaults)
                            img_sub = fast_render_3d_viewport(
                                pos_interp, data_interp, visual_mode=st_s["visual_mode"], azimuth=st_s["azimuth"], elevation=st_s["elevation"],
                                slice_mode=st_s["slice_mode"], plane_pos=st_s["plane_pos"], invert_slice=invert_slice,
                                thickness=thickness,
                                domain_size=domain_size, width=w_even, height=h_even,
                                frame_idx=f_num_a, sim_time_us=sim_t_interp,
                                visible_materials=visible_materials,
                                zoom=st_s["zoom"], pan_x=st_s["pan_x"], pan_y=st_s["pan_y"],
                                smooth_surface=st_s["smooth_surface"], smooth_iters=smooth_iters, radius_scale=radius_scale,
                                cinema_fx=cinema_fx, ref_num_pts=mp4_ref_pts, spall_scale=spall_scale,
                                proj_radius_scale=proj_radius_scale, material_color_overrides=material_color_overrides
                            )
                            writer.append_data(np.asarray(img_sub.convert("RGB"), dtype=np.uint8))
                            rendered_cnt += 1
                            if progress_callback:
                                progress_callback(rendered_cnt, total)

                    pos_a, data_a, f_num_a = pos_b, data_b, f_num_b
    finally:
        writer.close()

    if rendered_cnt > 0:
        print(f"[MP4] Exported {rendered_cnt} 24-bit H.264 frames to: {output_mp4_path}")
        return True
    return False
