"""
APS 3D Terminal Ballistics Lab — Pure-NumPy 3D CAD Mesh Utilities
=================================================================
Zero Tkinter / matplotlib dependencies so headless CLI & CUDA worker runs
can parse, normalize, and decimate .stl / .obj CAD meshes without loading GUIs.
"""

import os
import struct
import numpy as np

from version import APP_VERSION

__version__ = APP_VERSION
__module_version__ = "9.8.0"


def simplify_mesh_grid(triangles, cell_size):
    """
    Fast O(N) Spatial Grid Vertex Clustering (Lindstrom/Rossignac).
    Collapses micro-facets within grid cells of size 'cell_size' (in meters),
    eliminates degenerate slivers, deduplicates faces, and preserves continuous manifold hulls.
    """
    tris = np.asarray(triangles, dtype=np.float32)
    if len(tris) == 0 or cell_size <= 0:
        return tris

    verts = tris.reshape(-1, 3)
    coords = np.floor(verts / cell_size).astype(np.int64)
    _, inv, counts = np.unique(coords, axis=0, return_inverse=True, return_counts=True)
    num_unique = len(counts)
    cell_centroids = np.zeros((num_unique, 3), dtype=np.float32)
    np.add.at(cell_centroids, inv, verts)
    cell_centroids /= counts[:, None]
    new_verts = cell_centroids[inv].reshape(-1, 3, 3)

    v0, v1, v2 = new_verts[:, 0], new_verts[:, 1], new_verts[:, 2]
    d01 = np.sum((v0 - v1) ** 2, axis=1)
    d12 = np.sum((v1 - v2) ** 2, axis=1)
    d20 = np.sum((v2 - v0) ** 2, axis=1)
    cross = np.cross(v1 - v0, v2 - v0)
    area2 = np.sum(cross ** 2, axis=1)

    valid = (d01 > 1e-8) & (d12 > 1e-8) & (d20 > 1e-8) & (area2 > 1e-10)
    filtered_tris = new_verts[valid]
    face_cell_ids = inv.reshape(-1, 3)[valid]
    sorted_ids = np.sort(face_cell_ids, axis=1)
    _, unique_faces = np.unique(sorted_ids, axis=0, return_index=True)
    return filtered_tris[unique_faces]


def decimate_mesh_to_target(triangles, target_count, tol=0.15, max_iter=7):
    """
    Adaptive spatial decimation that converges onto a desired target triangle count.
    Preserves continuous closed hull topology without creating swiss-cheese voids.
    """
    tris = np.asarray(triangles, dtype=np.float32)
    n_orig = len(tris)
    if n_orig <= target_count or target_count <= 0:
        return tris

    all_v = tris.reshape(-1, 3)
    span = np.max(all_v, axis=0) - np.min(all_v, axis=0)
    diag = float(np.linalg.norm(span))
    if diag < 1e-4:
        return tris

    low_cell = 0.002 * diag
    high_cell = 0.35 * diag

    best_res = tris
    best_diff = abs(len(best_res) - target_count)

    for _ in range(max_iter):
        mid_cell = (low_cell + high_cell) / 2.0
        res = simplify_mesh_grid(tris, mid_cell)
        c = len(res)
        diff = abs(c - target_count)
        if diff < best_diff:
            best_diff = diff
            best_res = res
        if abs(c - target_count) / target_count <= tol:
            return res
        if c > target_count:
            low_cell = mid_cell
        else:
            high_cell = mid_cell

    return best_res


def parse_3d_model_file(filepath, scale_multiplier=None, align_vehicle=None, full_resolution=False, max_display_tris=2000):
    """
    Parses a 3D CAD mesh file (.stl or .obj) with automatic vehicle alignment and real-world 1:1 scaling.
    Returns:
        norm_tris: list of np.ndarray of shape (3, 3) representing normalized triangles (in meters)
        bounds: dict with width_mm, height_mm, thick_mm, raw_spans, tri_count, etc.
    """
    if not os.path.exists(filepath):
        # Check alternate relative directory locations
        base_dir = os.path.dirname(os.path.abspath(__file__))
        for d in [
            base_dir,
            os.path.join(base_dir, "presets"),
            os.path.join(base_dir, "presets", "armor"),
            os.path.join(base_dir, "models"),
            os.path.join(base_dir, "..", "models"),
            os.path.join("aps_simulator", "presets"),
            os.path.join("aps_simulator", "models"),
            "models",
        ]:
            cand = os.path.join(d, os.path.basename(filepath))
            if os.path.exists(cand):
                filepath = cand
                break

    triangles = []
    ext = os.path.splitext(filepath)[1].lower()
    fname = os.path.basename(filepath).lower()

    # Auto-detect vehicle scale & alignment
    is_jagdpanther = "jagdpanther" in fname
    is_is3_turret = ("is-3_turret" in fname) or ("is3_turret" in fname)
    if scale_multiplier is None:
        if is_jagdpanther:
            scale_multiplier = 52.0  # Calibrated 1:52 3D-print scale to 1:1 military scale (3.27m width, 2.72m height)
        elif is_is3_turret:
            scale_multiplier = 29.0  # Scales 29.32u IS-3 STL turret cleanly to 850mm wide x 1000mm long x 275mm tall
        else:
            scale_multiplier = 1.0

    if align_vehicle is None:
        align_vehicle = is_jagdpanther or is_is3_turret

    if ext == ".stl":
        is_binary = False
        file_size = os.path.getsize(filepath)
        with open(filepath, "rb") as f:
            _ = f.read(80)
            if file_size >= 84:
                num_tris = struct.unpack("<I", f.read(4))[0]
                expected_size = 84 + num_tris * 50
                if file_size == expected_size:
                    is_binary = True

        if is_binary:
            with open(filepath, "rb") as f:
                f.seek(84)
                data = np.frombuffer(f.read(), dtype=np.dtype([
                    ("normal", "<f4", 3),
                    ("v0", "<f4", 3),
                    ("v1", "<f4", 3),
                    ("v2", "<f4", 3),
                    ("attr", "<u2"),
                ]))
            v0_raw = data["v0"].astype(np.float32)
            v1_raw = data["v1"].astype(np.float32)
            v2_raw = data["v2"].astype(np.float32)

            if is_is3_turret and align_vehicle:
                # IS-3_Turret_Update_2.stl alignment:
                # Raw STL: +Y = forward (mantlet -> gun barrel), +Z = up (roof), X = lateral width (center ~42.66)
                # Filter out bottom 3D-print peg (Z < 5.0), stray antenna vertex (Z > 16.0), and long gun barrel (Y > 23.5)
                c_raw = (v0_raw + v1_raw + v2_raw) / 3.0
                keep = (c_raw[:, 1] <= 23.5) & (c_raw[:, 2] >= 5.0) & (c_raw[:, 2] <= 16.0)
                v0_raw = v0_raw[keep]
                v1_raw = v1_raw[keep]
                v2_raw = v2_raw[keep]
                sf = scale_multiplier / 1000.0
                # Map to simulator: -X = forward, +Y = up (base ring at 0), Z = centered lateral
                # Negating Y_raw flips handedness, so swap v1 <-> v2 to preserve outward normals!
                v0 = np.column_stack([-(v0_raw[:, 1] - 5.5) * sf, (v0_raw[:, 2] - 5.15) * sf, (v0_raw[:, 0] - 42.66) * sf])
                v1 = np.column_stack([-(v2_raw[:, 1] - 5.5) * sf, (v2_raw[:, 2] - 5.15) * sf, (v2_raw[:, 0] - 42.66) * sf])
                v2 = np.column_stack([-(v1_raw[:, 1] - 5.5) * sf, (v1_raw[:, 2] - 5.15) * sf, (v1_raw[:, 0] - 42.66) * sf])
            elif align_vehicle:
                # Vehicle CAD alignment:
                # In standard 3D-print STL: X = lateral [-32, 32], Y = longitudinal [-111.5 gun tip, 70 rear], Z = vertical [-0.5 belly, 52 roof]
                # In Simulator: X = longitudinal (front faces -X, rear at +X), Y = vertical (ground at 0), Z = lateral (centered)
                min_z = float(np.min([v0_raw[:, 2].min(), v1_raw[:, 2].min(), v2_raw[:, 2].min()]))
                y_nose = -50.0 if is_jagdpanther else float(np.min([v0_raw[:, 1].min(), v1_raw[:, 1].min(), v2_raw[:, 1].min()]))

                v0 = np.column_stack([(v0_raw[:, 1] - y_nose) * scale_multiplier / 1000.0, (v0_raw[:, 2] - min_z) * scale_multiplier / 1000.0, v0_raw[:, 0] * scale_multiplier / 1000.0])
                v1 = np.column_stack([(v1_raw[:, 1] - y_nose) * scale_multiplier / 1000.0, (v1_raw[:, 2] - min_z) * scale_multiplier / 1000.0, v1_raw[:, 0] * scale_multiplier / 1000.0])
                v2 = np.column_stack([(v2_raw[:, 1] - y_nose) * scale_multiplier / 1000.0, (v2_raw[:, 2] - min_z) * scale_multiplier / 1000.0, v2_raw[:, 0] * scale_multiplier / 1000.0])
            else:
                scale_fac = scale_multiplier if scale_multiplier != 1.0 else (1000.0 if np.max(v0_raw.max(axis=0) - v0_raw.min(axis=0)) < 5.0 else 1.0)
                v0 = v0_raw * scale_fac / 1000.0
                v1 = v1_raw * scale_fac / 1000.0
                v2 = v2_raw * scale_fac / 1000.0

            all_verts = np.vstack([v0, v1, v2])
            min_pt_mm = np.min(all_verts, axis=0) * 1000.0
            max_pt_mm = np.max(all_verts, axis=0) * 1000.0
            spans_mm = max_pt_mm - min_pt_mm

            full_tris = [np.array([v0[i], v1[i], v2[i]], dtype=np.float32) for i in range(len(v0))]
            if len(full_tris) > max_display_tris:
                display_tris = decimate_mesh_to_target(full_tris, target_count=max_display_tris)
            else:
                display_tris = full_tris

            bounds = {
                "thick_mm": round(float(spans_mm[1] if not is_jagdpanther else 80.0), 1),
                "height_mm": round(float(spans_mm[1]), 1),
                "width_mm": round(float(spans_mm[2]), 1),
                "length_mm": round(float(spans_mm[0]), 1),
                "raw_spans": spans_mm.tolist() if hasattr(spans_mm, "tolist") else spans_mm,
                "tri_count": len(full_tris),
                "display_tri_count": len(display_tris),
            }
            if full_resolution:
                return full_tris, bounds
            return display_tris, bounds
        else:
            with open(filepath, "r", errors="ignore") as f:
                cur_tri = []
                for line in f:
                    line = line.strip()
                    if line.startswith("vertex"):
                        parts = line.split()
                        cur_tri.append([float(parts[1]), float(parts[2]), float(parts[3])])
                        if len(cur_tri) == 3:
                            triangles.append(np.array(cur_tri, dtype=np.float32))
                            cur_tri = []
    elif ext == ".obj":
        verts = []
        with open(filepath, "r", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if line.startswith("v "):
                    parts = line.split()
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                elif line.startswith("f "):
                    parts = line.split()[1:]
                    f_indices = []
                    for p in parts:
                        v_idx = int(p.split("/")[0])
                        idx = v_idx - 1 if v_idx > 0 else len(verts) + v_idx
                        f_indices.append(idx)
                    for k in range(1, len(f_indices) - 1):
                        i0, i1, i2 = f_indices[0], f_indices[k], f_indices[k + 1]
                        if i0 < len(verts) and i1 < len(verts) and i2 < len(verts):
                            triangles.append(np.array([verts[i0], verts[i1], verts[i2]], dtype=np.float32))

    if triangles is None or len(triangles) == 0:
        raise ValueError("No valid 3D polygon triangles found in file.")

    all_verts = np.vstack(triangles)
    min_pt = np.min(all_verts, axis=0)
    max_pt = np.max(all_verts, axis=0)
    spans = max_pt - min_pt

    scale_fac = scale_multiplier if (scale_multiplier is not None and scale_multiplier != 1.0) else (1000.0 if np.max(spans) < 5.0 else 1.0)
    spans_mm = spans * scale_fac
    min_pt_mm = min_pt * scale_fac
    max_pt_mm = max_pt * scale_fac
    center_mm = (min_pt_mm + max_pt_mm) / 2.0

    full_tris = [(t * scale_fac - center_mm) / 1000.0 for t in triangles]
    if len(full_tris) > max_display_tris:
        display_tris = decimate_mesh_to_target(full_tris, target_count=max_display_tris)
    else:
        display_tris = full_tris

    dim_order = np.argsort(spans_mm)
    thick_mm = max(5.0, float(spans_mm[dim_order[0]]))
    width_mm = max(10.0, float(spans_mm[dim_order[1]]))
    height_mm = max(10.0, float(spans_mm[dim_order[2]]))

    bounds = {
        "thick_mm": round(thick_mm, 1),
        "height_mm": round(height_mm, 1),
        "width_mm": round(width_mm, 1),
        "raw_spans": spans_mm,
        "tri_count": len(full_tris),
        "display_tri_count": len(display_tris),
    }
    if full_resolution:
        return full_tris, bounds
    return display_tris, bounds
