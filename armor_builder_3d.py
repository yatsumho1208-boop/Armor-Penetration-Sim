"""
APS Terminal Ballistics Lab V8.0 - 3D Armor Builder Studio (Pro Military Edition)
=============================================================================
High-performance 3D CAD suite for multi-layer composite armor arrays, compound
angle orientations (Pitch, Yaw, Roll), and authentic 3D ammunition arsenals.
Features solid face depth-shaded 3D rendering, layer cutaway, and particle budgeting.
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import json
import os
import glob
import math
import copy
import numpy as np

from material_models_3d import (
    MATERIAL_NAMES, MATERIAL_PALETTE,
    MAT_RHA, MAT_TUNGSTEN, MAT_AL, MAT_EXPLOSIVE, MAT_SOFT_STEEL, MAT_COPPER,
    MAT_FUZE, MAT_DU, MAT_CERAMIC, MAT_PROJECTILE_STEEL, MAT_RUBBER, MAT_TITANIUM,
    MAT_FHA, MAT_WC, MAT_KEVLAR, MAT_AL_FOAM, MAT_TEXTOLITE, MAT_CHA, MAT_HHS,
    MAT_CONCRETE, MAT_GOLD, MAT_SAND, MAT_WATER, MAT_FABRIC, MAT_JELLY,
    MAT_GLASS, MAT_LEAD, MAT_BONE, MAT_WOOD, MAT_ICE, DENSITY_MAP,
    SHELL_NAME_MAP, get_default_fuze_delay, compute_apfsds_geometry,
    EXPLOSIVE_TYPES, DEFAULT_EXPLOSIVE_BY_SHELL, compute_aphe_cavity_geometry,
    estimate_analytical_penetration_mm,
    eval_curved_plate_surface
)

__version__ = "9.0.1"


def make_json_serializable(obj):
    """Recursively converts numpy structures to native Python types for clean, error-free JSON serialization."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): make_json_serializable(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [make_json_serializable(x) for x in obj]
    return obj


class CollapsibleSection(ttk.Frame):
    """
    Collapsible section card for compact, clutter-free layouts on smaller screens.
    Features smooth toggle indicator (▼ / ►), header click target, and dynamic resize callback.
    """
    def __init__(self, parent, title="Section", collapsed=False, on_toggle=None, *args, **kwargs):
        super().__init__(parent, style="Card.TFrame", *args, **kwargs)
        self.is_collapsed = collapsed
        self.title_text = title
        self.on_toggle = on_toggle

        # Header bar
        self.header = tk.Frame(self, bg="#161F30", cursor="hand2")
        self.header.pack(fill=tk.X, padx=4, pady=3)
        self.header.bind("<Button-1>", self.toggle)

        arrow = "► " if self.is_collapsed else "▼ "
        self.lbl_arrow = tk.Label(self.header, text=arrow, bg="#161F30", fg="#00E5FF", font=("Segoe UI", 9, "bold"), cursor="hand2")
        self.lbl_arrow.pack(side=tk.LEFT, padx=(4, 2))
        self.lbl_arrow.bind("<Button-1>", self.toggle)

        self.lbl_title = tk.Label(self.header, text=self.title_text, bg="#161F30", fg="#ECEFF1", font=("Segoe UI", 9, "bold"), cursor="hand2")
        self.lbl_title.pack(side=tk.LEFT, padx=2)
        self.lbl_title.bind("<Button-1>", self.toggle)

        # Body container
        self.body = ttk.Frame(self, style="CardInner.TFrame" if "CardInner.TFrame" in ttk.Style().theme_names() else "TFrame", padding=6)
        if not self.is_collapsed:
            self.body.pack(fill=tk.BOTH, expand=True, padx=4, pady=(0, 4))

    def toggle(self, event=None):
        if self.is_collapsed:
            self.body.pack(fill=tk.BOTH, expand=True, padx=4, pady=(0, 4))
            self.lbl_arrow.config(text="▼ ")
            self.is_collapsed = False
        else:
            self.body.pack_forget()
            self.lbl_arrow.config(text="► ")
            self.is_collapsed = True
        if callable(self.on_toggle):
            self.on_toggle()


# Material color definitions with realistic shading
MAT_FACE_COLORS = {
    "MAT_RHA": {"base": "#455A64", "hi": "#607D8B", "shadow": "#263238"},
    "MAT_FHA": {"base": "#263238", "hi": "#455A64", "shadow": "#1A2327"},
    "MAT_TUNGSTEN": {"base": "#D84315", "hi": "#FF7043", "shadow": "#BF360C"},
    "MAT_AL": {"base": "#B0BEC5", "hi": "#ECEFF1", "shadow": "#78909C"},
    "MAT_EXPLOSIVE": {"base": "#FFA000", "hi": "#FFD54F", "shadow": "#FF8F00"},
    "MAT_SOFT_STEEL": {"base": "#78909C", "hi": "#90A4AE", "shadow": "#546E7A"},
    "MAT_COPPER": {"base": "#D84315", "hi": "#FF8A65", "shadow": "#BF360C"},
    "MAT_FUZE": {"base": "#8E24AA", "hi": "#BA68C8", "shadow": "#6A1B9A"},
    "MAT_DU": {"base": "#558B2F", "hi": "#7CB342", "shadow": "#33691E"},
    "MAT_CERAMIC": {"base": "#00B4D8", "hi": "#48CAE4", "shadow": "#0077B6"},
    "MAT_PROJECTILE_STEEL": {"base": "#303F9F", "hi": "#3F51B5", "shadow": "#1A237E"},
    "MAT_RUBBER": {"base": "#1B242A", "hi": "#2B3740", "shadow": "#11171B"},
    "MAT_TITANIUM": {"base": "#5E35B1", "hi": "#7E57C2", "shadow": "#4527A0"},
    "MAT_WC": {"base": "#29313D", "hi": "#455266", "shadow": "#151A21"},
    "MAT_KEVLAR": {"base": "#C7AD3D", "hi": "#E6CF65", "shadow": "#8C7621"},
    "MAT_AL_FOAM": {"base": "#8FB8BE", "hi": "#B8DDE2", "shadow": "#5E858B"},
    "MAT_TEXTOLITE": {"base": "#9E7A47", "hi": "#C29C63", "shadow": "#6E522B"},
    "MAT_CHA": {"base": "#6B7378", "hi": "#8C959C", "shadow": "#494F54"},
    "MAT_HHS": {"base": "#3D5770", "hi": "#5C7C99", "shadow": "#26384A"},
    "MAT_CONCRETE": {"base": "#A8A69E", "hi": "#C7C5BC", "shadow": "#75736D"},
    "MAT_GOLD": {"base": "#F5C733", "hi": "#FFE169", "shadow": "#B88A14"},
    "MAT_SAND": {"base": "#D1B880", "hi": "#E6D2A3", "shadow": "#9C8454"},
    "MAT_WATER": {"base": "#2E9EEB", "hi": "#69C2FF", "shadow": "#1565A6"},
    "MAT_FABRIC": {"base": "#947045", "hi": "#B58E5E", "shadow": "#63492B"},
    "MAT_JELLY": {"base": "#EBAD47", "hi": "#FFD078", "shadow": "#B5791E"},
    "MAT_GLASS": {"base": "#7DD3FC", "hi": "#BAE6FD", "shadow": "#38BDF8"},
    "MAT_LEAD": {"base": "#576375", "hi": "#7A889B", "shadow": "#38414F"},
    "MAT_BONE": {"base": "#F0E8D6", "hi": "#FCF8EE", "shadow": "#C7BDA6"},
    "MAT_WOOD": {"base": "#946338", "hi": "#B8804E", "shadow": "#633F20"},
    "MAT_ICE": {"base": "#C2E8FC", "hi": "#E6F7FF", "shadow": "#88C7E8"},
}

AVAILABLE_ARMOR_MATERIALS = [
    "MAT_RHA",
    "MAT_CHA",
    "MAT_HHS",
    "MAT_FHA",
    "MAT_CERAMIC",
    "MAT_AL",
    "MAT_AL_FOAM",
    "MAT_TEXTOLITE",
    "MAT_TITANIUM",
    "MAT_RUBBER",
    "MAT_SOFT_STEEL",
    "MAT_PROJECTILE_STEEL",
    "MAT_TUNGSTEN",
    "MAT_WC",
    "MAT_KEVLAR",
    "MAT_DU",
    "MAT_COPPER",
    "MAT_EXPLOSIVE",
    "MAT_CONCRETE",
    "MAT_GOLD",
    "MAT_SAND",
    "MAT_WATER",
    "MAT_FABRIC",
    "MAT_JELLY",
    "MAT_GLASS",
    "MAT_LEAD",
    "MAT_BONE",
    "MAT_WOOD",
    "MAT_ICE",
]


def rotation_matrix_3d(pitch_deg, yaw_deg, roll_deg=0.0):
    p = math.radians(pitch_deg)
    y = math.radians(yaw_deg)
    r = math.radians(roll_deg)

    Rz = np.array([
        [math.cos(p), -math.sin(p), 0.0],
        [math.sin(p),  math.cos(p), 0.0],
        [0.0,          0.0,         1.0]
    ], dtype=np.float32)

    Ry = np.array([
        [ math.cos(y), 0.0, math.sin(y)],
        [ 0.0,         1.0, 0.0],
        [-math.sin(y), 0.0, math.cos(y)]
    ], dtype=np.float32)

    Rx = np.array([
        [1.0, 0.0,          0.0],
        [0.0, math.cos(r), -math.sin(r)],
        [0.0, math.sin(r),  math.cos(r)]
    ], dtype=np.float32)

    return Ry @ Rz @ Rx


def clip_polygon_2d(poly, A, B, C):
    """Clips a 2D convex polygon against halfspace Au + Bv + C <= 0 (Sutherland-Hodgman)."""
    out = []
    if len(poly) == 0:
        return out
    for i in range(len(poly)):
        p1 = poly[i]
        p2 = poly[(i + 1) % len(poly)]
        d1 = A * p1[0] + B * p1[1] + C
        d2 = A * p2[0] + B * p2[1] + C
        if d1 <= 1e-7:
            out.append(p1)
            if d2 > 1e-7:
                t = -d1 / (d2 - d1)
                out.append(p1 + t * (p2 - p1))
        elif d2 <= 1e-7:
            t = -d1 / (d2 - d1)
            out.append(p1 + t * (p2 - p1))
    return out


def shade_hex_color(hex_str, factor):
    """Applies a lighting scale factor to a hex color string #RRGGBB."""
    hex_str = hex_str.lstrip('#')
    if len(hex_str) != 6:
        return "#888888"
    try:
        r = int(hex_str[0:2], 16)
        g = int(hex_str[2:4], 16)
        b = int(hex_str[4:6], 16)
        r = min(255, max(0, int(r * factor)))
        g = min(255, max(0, int(g * factor)))
        b = min(255, max(0, int(b * factor)))
        return f"#{r:02X}{g:02X}{b:02X}"
    except Exception:
        return f"#{hex_str}"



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
    d01 = np.sum((v0 - v1)**2, axis=1)
    d12 = np.sum((v1 - v2)**2, axis=1)
    d20 = np.sum((v2 - v0)**2, axis=1)
    cross = np.cross(v1 - v0, v2 - v0)
    area2 = np.sum(cross**2, axis=1)
    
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
    import struct
    if not os.path.exists(filepath):
        # Check alternate relative directory locations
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
            header = f.read(80)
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
                    ("attr", "<u2")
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
                "display_tri_count": len(display_tris)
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
        "display_tri_count": len(display_tris)
    }
    if full_resolution:
        return full_tris, bounds
    return display_tris, bounds


def generate_3d_shell_mesh(pr, is_selected, cutaway_active, rot_cam, project_3d):
    """
    Constructs high-fidelity 3D solid-of-revolution polygon meshes and cutaways
    for authentic military projectiles (APFSDS, HEAT, APCR, APHE-CBC, APCBC, HESH, AP, HE).
    Aligned with simulator_v8 coordinates: (x, y, z) is the exact nose tip.
    Returns (polys, overlay_info).
    """
    px = float(pr.get("x", -500.0)) / 1000.0
    py = float(pr.get("y", 0.0)) / 1000.0
    pz = float(pr.get("z", 0.0)) / 1000.0
    target_tip_pos = np.array([px, py, pz], dtype=np.float32)

    pitch = float(pr.get("pitch", 0.0))
    yaw = float(pr.get("yaw", 0.0))
    p_rot = rotation_matrix_3d(pitch, yaw, 0.0)

    u_x = p_rot @ np.array([1.0, 0.0, 0.0], dtype=np.float32)  # Projectile flight axis
    u_y = p_rot @ np.array([0.0, 1.0, 0.0], dtype=np.float32)  # Up vector
    u_z = p_rot @ np.array([0.0, 0.0, 1.0], dtype=np.float32)  # Lateral vector

    calibre_mm = float(pr.get("calibre", 32.0))
    calibre_m = calibre_mm / 1000.0
    R = max(0.005, calibre_m / 2.0)

    raw_type = str(pr.get("type", "APFSDS")).upper().replace("-", "").replace(" ", "").replace("_", "")
    if "APFSDS" in raw_type or "DART" in raw_type:
        stype = "APFSDS"
    elif "HEAT" in raw_type:
        stype = "HEAT"
    elif "HVAP" in raw_type:
        stype = "HVAP"
    elif "APCR" in raw_type:
        stype = "APCR_HOLLOW" if ("HOLLOW" in raw_type) else "APCR"
    elif "HESH" in raw_type or "HEP" in raw_type:
        stype = "HESH"
    elif "APHECBC" in raw_type:
        stype = "APHECBC"
    elif "APCBC" in raw_type:
        stype = "APCBC"
    elif "APHE" in raw_type:
        stype = "APHE"
    elif "APC" in raw_type:
        stype = "APC"
    elif "HE" in raw_type and ("AP" not in raw_type):
        stype = "HE"
    else:
        stype = "AP"

    # Define stations: (x, r_outer, base_color, r_inner, inner_color)
    stations = []
    fin_wings = []

    custom_length = None
    if "length" in pr and float(pr["length"]) > 0.0:
        custom_length = float(pr["length"]) / 1000.0

    if stype == "APFSDS":
        L, dart_r, r_fin_tip, r_hub = compute_apfsds_geometry(
            calibre_mm, pr.get("length"), pr.get("name", "")
        )

        stations = [
            (0.000 * L, dart_r * 0.80, "#78909C", dart_r * 0.46, "#8E24AA"),  # Boattail base / pyrotechnic tracer element
            (0.022 * L, r_hub,         "#90A4AE", dart_r * 0.46, "#8E24AA"),  # Fin hub flare / tracer cavity end
            (0.032 * L, r_hub,         "#90A4AE", dart_r * 0.74, "#558B2F"),  # Extruded Al fin collar over DU rear stem
            (0.120 * L, r_hub,         "#90A4AE", dart_r * 0.74, "#558B2F"),  # Fin collar hub forward end
            (0.145 * L, dart_r,        "#558B2F", 0.0,           "#558B2F"),  # Hub fairing taper to main DU rod shaft
            (0.360 * L, dart_r,        "#558B2F", 0.0,           "#558B2F"),  # Rear smooth DU penetrator shaft
            (0.380 * L, dart_r * 1.13, "#B0BEC5", dart_r,        "#558B2F"),  # Rear sabot buttress driving land start
            (0.465 * L, dart_r * 1.13, "#B0BEC5", dart_r,        "#558B2F"),  # Rear sabot buttress serration land end
            (0.482 * L, dart_r * 1.18, "#D84315", dart_r,        "#558B2F"),  # Central copper obturator seal collar start
            (0.518 * L, dart_r * 1.18, "#D84315", dart_r,        "#558B2F"),  # Central copper obturator seal collar end
            (0.535 * L, dart_r * 1.13, "#B0BEC5", dart_r,        "#558B2F"),  # Forward sabot buttress driving land start
            (0.620 * L, dart_r * 1.13, "#B0BEC5", dart_r,        "#558B2F"),  # Forward sabot buttress driving land end
            (0.640 * L, dart_r,        "#558B2F", 0.0,           "#558B2F"),  # Forward smooth DU penetrator shaft
            (0.840 * L, dart_r,        "#558B2F", 0.0,           "#558B2F"),  # Penetrator frustum shoulder start
            (0.900 * L, dart_r * 0.64, "#558B2F", dart_r * 0.58, "#558B2F"),  # Primary frustum taper
            (0.918 * L, dart_r * 0.60, "#B0BEC5", dart_r * 0.50, "#D84315"),  # Anti-ricochet step collar / WHA nose core
            (0.975 * L, dart_r * 0.30, "#ECEFF1", dart_r * 0.16, "#D84315"),  # Ballistic windscreen over WHA tip
            (1.000 * L, dart_r * 0.12, "#ECEFF1", 0.0,           "#ECEFF1"),  # Aerodynamic windscreen nose tip
        ]

        # 6 Swept Delta Stabilizing Tail Fins (60° radial spacing)
        for m_fin in range(6):
            ang = m_fin * (math.pi / 3.0)
            fin_wings.append({
                "x_root_start": 0.012 * L, "x_root_end": 0.138 * L,
                "x_tip_start": 0.022 * L, "x_tip_end": 0.075 * L,
                "r_root": r_hub * 0.96, "r_tip": r_fin_tip,
                "angle": ang, "color": "#90A4AE"
            })

    elif stype == "HEAT":
        L = custom_length if custom_length else calibre_m * 3.5  # Authentic compact HEAT shell length (v7.2.3)
        r_probe = R * 0.12
        r_btn = R * 0.20

        stations = [
            (0.00 * L, 0.88 * R, "#263238", 0.35 * R, "#8E24AA"),        # Rear base plug / slave detonator
            (0.08 * L, R, "#263238", 0.35 * R, "#8E24AA"),               # Flare to full caliber
            (0.09 * L, 1.03 * R, "#D84315", 0.0, "#8E24AA"),            # Copper driving band start
            (0.16 * L, 1.03 * R, "#D84315", 0.0, "#8E24AA"),            # Copper driving band end
            (0.17 * L, R, "#37474F", 0.80 * R, "#FFA000"),               # Warhead steel casing / HE driver
            (0.20 * L, R, "#37474F", 0.0, "#FFA000"),                    # Shaped charge liner apex
            (0.52 * L, R, "#37474F", 0.80 * R, "#FF5722"),               # Liner base (OFHC copper)
            (0.65 * L, R, "#78909C", 0.0, "#111722"),                    # End of warhead cylinder / hollow collar
            (0.86 * L, 0.40 * R, "#78909C", 0.0, "#111722"),            # Standoff ogive collar taper
            (0.87 * L, r_probe, "#90A4AE", 0.0, "#90A4AE"),              # Standoff probe shaft start
            (0.95 * L, r_probe, "#90A4AE", 0.0, "#90A4AE"),              # Probe shaft end
            (0.96 * L, r_btn, "#FFB300", 0.0, "#FFB300"),                # Contact switch sensor
            (1.00 * L, 0.001, "#FFA000", 0.0, "#FFA000"),                # Nose switch tip
        ]

        # 4 small stabilizing tail tabs
        for ang in [math.pi/4, 3*math.pi/4, 5*math.pi/4, 7*math.pi/4]:
            fin_wings.append({
                "x_root_start": 0.01 * L, "x_root_end": 0.07 * L,
                "x_tip_start": 0.01 * L, "x_tip_end": 0.04 * L,
                "r_root": 0.88 * R, "r_tip": 1.15 * R,
                "angle": ang, "color": "#78909C"
            })

    elif stype in ["APCR", "APCR_HOLLOW"]:
        L = custom_length if custom_length else calibre_m * 3.0  # Authentic German WWII PzGr 40 length (v7.2.3)
        r_waist = R * 0.68   # Blueprint 0.68*R narrow waist
        core_r = R * 0.44    # Blueprint 0.44*R tungsten core
        is_hollow = (stype == "APCR_HOLLOW")

        stations = [
            (0.00 * L, R, "#546E7A", 0.0, "#111722"),                    # Base with recessed dish cavity
            (0.04 * L, R, "#546E7A", 0.20 * R, "#455A64"),               # Threaded tracer plug
            (0.08 * L, 1.025 * R, "#D84315", 0.20 * R, "#455A64"),       # Copper driving band start
            (0.18 * L, 1.025 * R, "#D84315", 0.0, "#546E7A"),           # Copper driving band end
            (0.22 * L, R, "#546E7A", 0.0, "#546E7A"),                    # Lower bourrelet
            (0.27 * L, r_waist, "#607D8B", 0.0, "#607D8B"),              # Narrowing taper to waist
            (0.28 * L, r_waist, "#607D8B", core_r, "#101215"),           # Tungsten Carbide Core base
            (0.42 * L, r_waist, "#607D8B", core_r, "#101215"),           # Narrow spool waist
            (0.47 * L, R, "#78909C", core_r, "#101215"),                 # Upper bourrelet flare
            (0.52 * L, R, "#78909C", core_r, "#101215"),                 # Upper guide bourrelet
            (0.58 * L, 0.88 * R, "#90A4AE", core_r, "#101215"),          # Core shoulder / ogive start
            (0.78 * L, 0.55 * R, "#90A4AE", 0.0, "#101215"),             # Tungsten core sharp tip
            (0.85 * L, 0.40 * R, "#B0BEC5", 0.0 if is_hollow else 0.0, "#111722" if is_hollow else "#B0BEC5"), # Windscreen
            (1.00 * L, 0.001, "#B0BEC5", 0.0, "#B0BEC5"),                # Windscreen tip
        ]

    elif stype == "HVAP":
        L = custom_length if custom_length else calibre_m * 3.2  # Authentic US WWII M93 / T4 HVAP-T length
        core_r = R * 0.48    # 0.48*R sintered tungsten carbide core
        stations = [
            (0.00 * L, 0.90 * R, "#78909C", 0.22 * R, "#455A64"),         # Boattail base / M13 tracer plug
            (0.06 * L, R,        "#90A4AE", 0.22 * R, "#455A64"),         # Base flare to full calibre
            (0.08 * L, 1.025 * R, "#D84315", 0.22 * R, "#455A64"),        # Gilding-metal driving band start
            (0.18 * L, 1.025 * R, "#D84315", 0.0,      "#90A4AE"),        # Gilding-metal driving band end
            (0.20 * L, R,        "#B0BEC5", core_r,    "#101215"),        # Aluminum carrier body / WC core base
            (0.48 * L, R,        "#B0BEC5", core_r,    "#101215"),        # Full-calibre aluminum body bourrelet
            (0.60 * L, 0.80 * R, "#CFD8DC", core_r,    "#101215"),        # Aluminum windshield / WC core shoulder
            (0.82 * L, 0.40 * R, "#ECEFF1", 0.0,       "#101215"),        # Sintered WC core ogive tip
            (0.92 * L, 0.20 * R, "#ECEFF1", 0.0,       "#ECEFF1"),        # Streamlined aluminum ballistic windshield
            (1.00 * L, 0.001,    "#ECEFF1", 0.0,       "#ECEFF1"),        # Aluminum windshield nose point
        ]

    elif stype == "APCBC":
        L = custom_length if custom_length else calibre_m * 3.6  # Authentic APCBC length (v7.2.3)
        stations = [
            (0.00 * L, 0.92 * R, "#263238", 0.18 * R, "#455A64"),        # Boattail base / tracer plug
            (0.06 * L, 1.03 * R, "#D84315", 0.18 * R, "#455A64"),        # Copper driving band start
            (0.16 * L, 1.03 * R, "#D84315", 0.0, "#283593"),            # Copper driving band end
            (0.38 * L, R, "#283593", 0.0, "#1A237E"),                    # Full-caliber projectile steel body
            (0.45 * L, R, "#283593", 0.85 * R, "#1A237E"),               # Soft steel penetrative cap skirt start
            (0.54 * L, R, "#42A5F5", 0.60 * R, "#1A237E"),               # Penetrative cap shoulder / windscreen start
            (0.65 * L, 0.80 * R, "#42A5F5", 0.0, "#1A237E"),             # Projectile steel body tip inside cap
            (0.70 * L, 0.68 * R, "#42A5F5", 0.0, "#42A5F5"),             # Soft steel penetrative cap blunt dome
            (0.85 * L, 0.40 * R, "#78909C", 0.0, "#111722"),             # Hollow ballistic windscreen
            (1.00 * L, 0.001, "#90A4AE", 0.0, "#90A4AE"),                # Windscreen sharp tip
        ]

    elif stype == "APHECBC":
        L = custom_length if custom_length else calibre_m * 3.6  # Authentic German PzGr 39 length (v7.2.3)
        cav = compute_aphe_cavity_geometry(
            calibre_mm, L * 1000.0, pr.get("he_filler_g", None),
            pr.get("he_type", "RDX_WAX"), "APHECBC"
        )
        r_cav = cav["r_cav_m"]
        x_c0 = min(0.36 * L, max(0.08 * L, cav["x_start_m"]))
        x_c1 = min(0.47 * L, max(x_c0 + 0.02 * L, cav["x_end_m"]))
        he_col = "#FFA000" if r_cav > 0.0 else "#1A237E"
        stations = [
            (0.00 * L, 0.92 * R, "#263238", 0.22 * R, "#8E24AA"),        # Boattail base / base delay fuze
            (0.06 * L, 1.03 * R, "#D84315", 0.22 * R, "#8E24AA"),        # Copper driving band start
            (x_c0,     1.03 * R, "#D84315", r_cav,    he_col),           # Rear explosive cavity start
            (0.16 * L, 1.03 * R, "#D84315", r_cav,    he_col),           # Copper driving band end
            (x_c1,     R,        "#283593", 0.35 * r_cav, he_col),       # Explosive cavity forward wall
            (max(x_c1 + 0.01 * L, 0.42 * L), R, "#283593", 0.0, "#1A237E"), # Full-caliber projectile steel body
            (0.48 * L, R, "#283593", 0.85 * R, "#1A237E"),               # Soft steel penetrative cap skirt start
            (0.54 * L, R, "#42A5F5", 0.60 * R, "#1A237E"),               # Penetrative cap shoulder / windscreen start
            (0.65 * L, 0.80 * R, "#42A5F5", 0.0, "#1A237E"),             # Projectile steel body tip inside cap
            (0.70 * L, 0.68 * R, "#42A5F5", 0.0, "#42A5F5"),             # Soft steel penetrative cap blunt dome
            (0.85 * L, 0.40 * R, "#78909C", 0.0, "#111722"),             # Hollow ballistic windscreen
            (1.00 * L, 0.001, "#90A4AE", 0.0, "#90A4AE"),                # Windscreen sharp tip
        ]

    elif stype == "APC":
        L = custom_length if custom_length else calibre_m * 2.6  # Authentic APC length without windscreen (v7.2.3)
        stations = [
            (0.00 * L, 0.92 * R, "#263238", 0.20 * R, "#455A64"),        # Boattail base / tracer plug
            (0.08 * L, 1.025 * R, "#D84315", 0.20 * R, "#455A64"),       # Copper driving band start
            (0.22 * L, 1.025 * R, "#D84315", 0.0, "#283593"),            # Copper driving band end
            (0.55 * L, R, "#283593", 0.0, "#1A237E"),                    # Main projectile steel cylinder
            (0.65 * L, 0.98 * R, "#42A5F5", 0.85 * R, "#1A237E"),        # Soft steel penetrative cap skirt
            (0.75 * L, 0.92 * R, "#42A5F5", 0.65 * R, "#1A237E"),        # Cap shoulder
            (0.92 * L, 0.60 * R, "#42A5F5", 0.0, "#1A237E"),             # Projectile steel tip under cap
            (1.00 * L, 0.001, "#42A5F5", 0.0, "#42A5F5"),                # Blunt rounded soft steel cap dome
        ]

    elif stype == "APHE":
        L = custom_length if custom_length else calibre_m * 3.6  # Authentic APHE length (matching simulator_v8.py)
        cav = compute_aphe_cavity_geometry(
            calibre_mm, L * 1000.0, pr.get("he_filler_g", None),
            pr.get("he_type", "A_IX_2"), "APHE"
        )
        r_cav = cav["r_cav_m"]
        x_c0 = min(0.40 * L, max(0.06 * L, cav["x_start_m"]))
        x_c1 = min(0.55 * L, max(x_c0 + 0.02 * L, cav["x_end_m"]))
        he_col = "#FFA000" if r_cav > 0.0 else "#283593"
        stations = [
            (0.00 * L, 0.92 * R, "#263238", 0.35 * R, "#8E24AA"),        # Base delay fuze plug
            (x_c0,     1.025 * R, "#D84315", r_cav,   he_col),           # Driving band start / HE cavity
            (0.18 * L, 1.025 * R, "#D84315", r_cav,   he_col),           # Driving band end
            (x_c1,     R,         "#283593", 0.40 * r_cav, he_col),      # HE cavity front wall
            (max(x_c1 + 0.01 * L, 0.56 * L), R, "#283593", 0.0, "#283593"), # Full-caliber body
            (0.78 * L, 0.82 * R, "#3949AB", 0.0, "#3949AB"),             # Ogive arc
            (0.92 * L, 0.45 * R, "#3949AB", 0.0, "#3949AB"),             # Ogive taper
            (1.00 * L, 0.001, "#5C6BC0", 0.0, "#5C6BC0"),                # Hardened penetrator point
        ]

    elif stype == "HESH":
        L = custom_length if custom_length else calibre_m * 3.4  # Authentic HESH length (v7.2.3)
        stations = [
            (0.00 * L, R, "#263238", 0.45 * R, "#8E24AA"),               # Heavy base plate / inertial delay fuze
            (0.08 * L, 1.025 * R, "#D84315", 0.45 * R, "#8E24AA"),       # Copper driving band start
            (0.16 * L, 1.025 * R, "#D84315", 0.80 * R, "#FFA000"),       # Driving band end / plastic HE filler
            (0.20 * L, R, "#37474F", 0.80 * R, "#FFA000"),               # Ductile outer casing
            (0.68 * L, R, "#37474F", 0.80 * R, "#FFA000"),               # Casing forward
            (0.70 * L, 0.98 * R, "#42A5F5", 0.0, "#42A5F5"),             # Solid soft steel blunt squash nose
            (0.88 * L, 0.82 * R, "#42A5F5", 0.0, "#42A5F5"),             # Rounded squash dome
            (1.00 * L, 0.001, "#42A5F5", 0.0, "#42A5F5"),                # Center of blunt nose
        ]

    elif stype == "HE":
        L = custom_length if custom_length else calibre_m * 3.8  # Authentic HE length (v7.2.3)
        stations = [
            (0.00 * L, 0.92 * R, "#263238", 0.0, "#263238"),             # Boattail base
            (0.06 * L, 1.025 * R, "#D84315", 0.0, "#263238"),            # Copper driving band start
            (0.14 * L, 1.025 * R, "#D84315", 0.70 * R, "#FFA000"),       # Driving band end / HE filler
            (0.16 * L, R, "#283593", 0.70 * R, "#FFA000"),               # Fragmentation steel casing
            (0.55 * L, R, "#283593", 0.70 * R, "#FFA000"),               # Main body
            (0.80 * L, 0.72 * R, "#3949AB", 0.50 * R, "#FFA000"),        # Ogive nose
            (0.94 * L, 0.32 * R, "#3949AB", 0.0, "#8E24AA"),             # Point detonating fuze collar
            (1.00 * L, 0.001, "#8E24AA", 0.0, "#8E24AA"),                # Nose fuze tip
        ]

    else:  # Standard AP Solid Shot
        L = custom_length if custom_length else calibre_m * 3.0  # Authentic AP length (v7.2.3)
        stations = [
            (0.00 * L, 0.92 * R, "#263238", 0.0, "#263238"),             # Boattail base
            (0.08 * L, 1.025 * R, "#D84315", 0.0, "#263238"),            # Copper driving band start
            (0.18 * L, 1.025 * R, "#D84315", 0.0, "#263238"),            # Copper driving band end
            (0.20 * L, R, "#283593", 0.0, "#283593"),                    # Solid projectile steel
            (0.55 * L, R, "#283593", 0.0, "#283593"),                    # Full calibre body
            (0.78 * L, 0.82 * R, "#3949AB", 0.0, "#3949AB"),             # Ogive arc
            (0.92 * L, 0.45 * R, "#3949AB", 0.0, "#3949AB"),             # Ogive taper
            (1.00 * L, 0.001, "#5C6BC0", 0.0, "#5C6BC0"),                # Hardened penetrator point
        ]

    # Calculate tail origin: nose tip is placed at target_tip_pos (px, py, pz) matching simulator_v8
    tail_origin = target_tip_pos - L * u_x

    # Calculate lighting vectors
    light_dir = np.array([0.35, 0.75, 0.55], dtype=np.float32)
    light_dir = light_dir / np.linalg.norm(light_dir)

    try:
        inv_rot = np.linalg.inv(rot_cam)
        cam_view = inv_rot @ np.array([0.0, 0.0, 1.0], dtype=np.float32)
        cam_view = cam_view / np.linalg.norm(cam_view)
        half_vec = light_dir + cam_view
        half_vec = half_vec / np.linalg.norm(half_vec)
    except Exception:
        half_vec = light_dir

    polys = []

    # 1. 3D Revoluted Surface Quads
    num_sectors = 16
    phi_start = math.pi if cutaway_active else 0.0
    phi_end = 2.0 * math.pi
    phi_angles = np.linspace(phi_start, phi_end, num_sectors + 1)

    for i in range(len(stations) - 1):
        x_a, r_a, col_a, _, _ = stations[i]
        x_b, r_b, col_b, _, _ = stations[i + 1]
        c_base = col_a

        for j in range(len(phi_angles) - 1):
            p0 = phi_angles[j]
            p1 = phi_angles[j + 1]

            v00 = tail_origin + x_a * u_x + r_a * (math.cos(p0) * u_y + math.sin(p0) * u_z)
            v01 = tail_origin + x_a * u_x + r_a * (math.cos(p1) * u_y + math.sin(p1) * u_z)
            v11 = tail_origin + x_b * u_x + r_b * (math.cos(p1) * u_y + math.sin(p1) * u_z)
            v10 = tail_origin + x_b * u_x + r_b * (math.cos(p0) * u_y + math.sin(p0) * u_z)

            d1 = v01 - v00
            d2 = v10 - v00
            norm = np.cross(d1, d2)
            norm_len = np.linalg.norm(norm)
            if norm_len > 1e-7:
                n_vec = norm / norm_len
            else:
                n_vec = np.array([0.0, 1.0, 0.0], dtype=np.float32)

            d_diff = max(0.0, float(np.dot(n_vec, light_dir)))
            s_spec = max(0.0, float(np.dot(n_vec, half_vec))) ** 10
            f_shade = min(1.45, max(0.28, 0.35 + 0.65 * d_diff + 0.35 * s_spec))

            f_col = shade_hex_color(c_base, f_shade)
            out_col = shade_hex_color(c_base, f_shade * 0.85)

            s00 = project_3d(v00)
            s01 = project_3d(v01)
            s11 = project_3d(v11)
            s10 = project_3d(v10)

            avg_z = (s00[2] + s01[2] + s11[2] + s10[2]) / 4.0
            pts = [(s00[0], s00[1]), (s01[0], s01[1]), (s11[0], s11[1]), (s10[0], s10[1])]
            polys.append((avg_z, pts, f_col, out_col, 1))

    # 2. Cutaway Cross-Section Polygons (when cutaway is active)
    if cutaway_active:
        cut_norm = -u_z
        d_diff = max(0.0, float(np.dot(cut_norm, light_dir)))
        f_cut = min(1.3, max(0.65, 0.80 + 0.35 * d_diff))

        for i in range(len(stations) - 1):
            x_a, r_a, col_a, r_in_a, col_in_a = stations[i]
            x_b, r_b, col_b, r_in_b, col_in_b = stations[i + 1]

            # Inner cavity / core filler (HE, Tungsten, Fuze)
            if r_in_a > 0.0 or r_in_b > 0.0:
                p_in_0 = tail_origin + x_a * u_x + 0.0 * u_y
                p_in_1 = tail_origin + x_b * u_x + 0.0 * u_y
                p_in_2 = tail_origin + x_b * u_x - r_in_b * u_y
                p_in_3 = tail_origin + x_a * u_x - r_in_a * u_y

                s0 = project_3d(p_in_0)
                s1 = project_3d(p_in_1)
                s2 = project_3d(p_in_2)
                s3 = project_3d(p_in_3)
                avg_z = (s0[2] + s1[2] + s2[2] + s3[2]) / 4.0
                pts = [(s0[0], s0[1]), (s1[0], s1[1]), (s2[0], s2[1]), (s3[0], s3[1])]
                c_in_shaded = shade_hex_color(col_in_a, f_cut)
                polys.append((avg_z, pts, c_in_shaded, "#00E5FF" if is_selected else "#263238", 1))

            # Outer casing wall
            p_w_0 = tail_origin + x_a * u_x - r_in_a * u_y
            p_w_1 = tail_origin + x_b * u_x - r_in_b * u_y
            p_w_2 = tail_origin + x_b * u_x - r_b * u_y
            p_w_3 = tail_origin + x_a * u_x - r_a * u_y

            s0 = project_3d(p_w_0)
            s1 = project_3d(p_w_1)
            s2 = project_3d(p_w_2)
            s3 = project_3d(p_w_3)
            avg_z = (s0[2] + s1[2] + s2[2] + s3[2]) / 4.0
            pts = [(s0[0], s0[1]), (s1[0], s1[1]), (s2[0], s2[1]), (s3[0], s3[1])]
            c_w_shaded = shade_hex_color(col_a, f_cut * 0.92)
            polys.append((avg_z, pts, c_w_shaded, "#00E5FF" if is_selected else "#37474F", 1))

        # HEAT Inverted Copper Liner Cone explicitly in cutaway
        if stype == "HEAT":
            x_apex, x_base_liner = 0.32 * L, 0.62 * L
            r_liner = 0.88 * R
            t_liner = 0.05 * R
            p_c0 = tail_origin + x_apex * u_x + 0.0 * u_y
            p_c1 = tail_origin + x_base_liner * u_x - r_liner * u_y
            p_c2 = tail_origin + x_base_liner * u_x - (r_liner - t_liner) * u_y
            p_c3 = tail_origin + (x_apex + 0.04 * L) * u_x + 0.0 * u_y

            s0 = project_3d(p_c0)
            s1 = project_3d(p_c1)
            s2 = project_3d(p_c2)
            s3 = project_3d(p_c3)
            avg_z = (s0[2] + s1[2] + s2[2] + s3[2]) / 4.0
            pts = [(s0[0], s0[1]), (s1[0], s1[1]), (s2[0], s2[1]), (s3[0], s3[1])]
            polys.append((avg_z, pts, "#FF5722", "#FF8A65", 1))

    # 3. Fin Blades (APFSDS & HEAT)
    for fin in fin_wings:
        x_r0 = fin["x_root_start"]
        x_r1 = fin["x_root_end"]
        x_t0 = fin["x_tip_start"]
        x_t1 = fin["x_tip_end"]
        r_r = fin["r_root"]
        r_t = fin["r_tip"]
        ang = fin["angle"]
        f_col = fin["color"]

        w_dir = math.cos(ang) * u_y + math.sin(ang) * u_z
        f_norm = -math.sin(ang) * u_y + math.cos(ang) * u_z

        v0 = tail_origin + x_r0 * u_x + r_r * w_dir
        v1 = tail_origin + x_r1 * u_x + r_r * w_dir
        v2 = tail_origin + x_t1 * u_x + r_t * w_dir
        v3 = tail_origin + x_t0 * u_x + r_t * w_dir

        d_diff = abs(float(np.dot(f_norm, light_dir)))
        f_shade = min(1.3, max(0.5, 0.45 + 0.65 * d_diff))
        c_fin = shade_hex_color(f_col, f_shade)

        s0 = project_3d(v0)
        s1 = project_3d(v1)
        s2 = project_3d(v2)
        s3 = project_3d(v3)
        avg_z = (s0[2] + s1[2] + s2[2] + s3[2]) / 4.0
        pts = [(s0[0], s0[1]), (s1[0], s1[1]), (s2[0], s2[1]), (s3[0], s3[1])]
        polys.append((avg_z, pts, c_fin, "#37474F", 1))

    # 4. Overlays & HUD Annotations
    p_tip = target_tip_pos
    s_tip = project_3d(p_tip)
    p_laser_target = target_tip_pos + 0.9 * u_x
    s_laser = project_3d(p_laser_target)

    overlay = {
        "laser_line": (s_tip[0], s_tip[1], s_laser[0], s_laser[1]),
        "tip_pos": (s_tip[0], s_tip[1]),
        "name": pr.get("name", "Round"),
        "type": stype,
        "speed": float(pr.get("speed", 1650.0)),
        "calibre": calibre_mm,
        "is_selected": is_selected
    }
    return polys, overlay



class ArmorBuilder3DApp:
    """3D Armor Builder Studio GUI with solid depth shading, compound angles, and particle budgeting."""
    def __init__(self, root):
        self.root = root
        if isinstance(self.root, (tk.Tk, tk.Toplevel)):
            self.root.title(f"APS 3D Armor Builder Studio V{__version__} - Pro CAD Ballistics Suite")
            self.root.geometry("1300x800")
            self.root.minsize(960, 580)
            self.root.configure(bg="#0B0F17")

        self.config_file = "armor_config_3d.json"
        self.config = self._load_default_config()

        self.selected_plate_idx = 0
        self.selected_proj_idx = 0
        self.selected_layer_idx = 0

        # 3D Viewport Camera (no tilt angle by default)
        self.cam_azimuth = 42.0
        self.cam_elevation = 0.0
        self.cam_scale = 360.0  # Pixels per meter
        self.cam_pan_x = 40.0
        self.cam_pan_y = 30.0
        self.mouse_drag = {"active": False, "x": 0, "y": 0, "button": 1}

        self.view_mode = "3d"       # "3d", "xy", "xz", "yz"
        self.cutaway_active = True  # Cutaway enabled by default for layer clarity
        self.resolution_preset = str(self.config.get("resolution_preset", "hd")).lower()
        self.config["resolution_preset"] = self.resolution_preset

        # Undo / Redo history state (JSON snapshots of self.config)
        self._history_undo = []
        self._history_redo = []
        self._history_current = None
        self._history_max = 60
        self._history_restoring = False
        self._history_after_id = None

        self._setup_styles()
        self._build_ui()
        self._bind_hotkeys()
        self.refresh_ui()
        self._history_current = self._capture_history_snapshot()
        self._update_undo_redo_buttons()

    def _get_simple_default_config(self):
        preset_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "presets", "scenarios", "default_ap_vs_rha.json")
        if os.path.exists(preset_path):
            try:
                with open(preset_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {
            "arena": {
                "width_m": 1.4,
                "height_m": 0.7,
                "depth_m": 0.6,
                "target_x_m": 0.65,
                "target_y_m": 0.35,
                "target_z_m": 0.3
            },
            "plates": [
                {
                    "name": "100mm RHA Plate",
                    "type": "box",
                    "x": 0.0, "y": 0.0, "z": 0.0,
                    "pitch": 0.0, "yaw": 0.0, "roll": 0.0,
                    "height": 450.0, "width": 450.0,
                    "layers": [
                        {"material": "MAT_RHA", "thickness": 100.0, "face_hardened": False, "case_depth": 0.25}
                    ],
                    "is_fixed": True,
                    "anchor_mode": "both_edges"
                }
            ],
            "projectiles": [
                {
                    "name": "75mm Solid AP",
                    "type": "AP",
                    "x": -120.0, "y": 0.0, "z": 0.0,
                    "speed": 800.0,
                    "pitch": 0.0, "yaw": 0.0,
                    "calibre": 75.0,
                    "fuze_delay": 0.0,
                    "enabled": True
                }
            ],
            "resolution_preset": "hd"
        }

    def reset_to_simple_default(self):
        if hasattr(self, "_commit_history_snapshot"):
            self._commit_history_snapshot()
        self.config = self._get_simple_default_config()
        self.selected_plate_idx = 0
        self.selected_proj_idx = 0
        self.resolution_preset = str(self.config.get("resolution_preset", "hd")).lower()
        if hasattr(self, "refresh_ui"):
            self.refresh_ui()
        if hasattr(self, "_commit_history_snapshot"):
            self._commit_history_snapshot()
        self.save_config()

    def _load_default_config(self):
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, "r") as f:
                    return json.load(f)
            except Exception:
                pass
        return self._get_simple_default_config()

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")

        style.configure(".", background="#111722", foreground="#ECEFF1", font=("Segoe UI", 9))
        style.configure("TFrame", background="#111722")
        style.configure("Card.TFrame", background="#161F30", relief="solid", borderwidth=1)
        style.configure("CardInner.TFrame", background="#161F30", borderwidth=0)
        style.configure("Header.TLabel", font=("Segoe UI", 10, "bold"), foreground="#00E5FF", background="#161F30")
        style.configure("SubHeader.TLabel", font=("Segoe UI", 8, "bold"), foreground="#90A4AE", background="#161F30")
        style.configure("TLabel", background="#161F30", foreground="#ECEFF1", font=("Segoe UI", 9))

        # Styled Entry & Combobox with dark backgrounds
        style.configure("TEntry", fieldbackground="#1E293B", foreground="#00E5FF", bordercolor="#37474F", lightcolor="#00E5FF", darkcolor="#1E293B")
        style.configure(
            "TCombobox",
            background="#1E293B",
            foreground="#00E5FF",
            fieldbackground="#1E293B",
            darkcolor="#1E293B",
            lightcolor="#37474F",
            bordercolor="#37474F",
            arrowcolor="#00E5FF",
            arrowsize=12
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", "#1E293B"), ("disabled", "#111722"), ("focus", "#24344D")],
            selectbackground=[("readonly", "#1E293B"), ("focus", "#24344D")],
            selectforeground=[("readonly", "#00E5FF"), ("focus", "#00E5FF")],
            background=[("readonly", "#1E293B"), ("active", "#2A3B53")],
            foreground=[("readonly", "#00E5FF"), ("disabled", "#546E7A")]
        )

        # Dropdown popup listbox dark theme options (prevents white popdown menu)
        self.root.option_add("*TCombobox*Listbox.background", "#1E293B")
        self.root.option_add("*TCombobox*Listbox.foreground", "#ECEFF1")
        self.root.option_add("*TCombobox*Listbox.selectBackground", "#0288D1")
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#FFFFFF")
        self.root.option_add("*TCombobox*Listbox.font", ("Segoe UI", 9))

        # Treeview styling with dark rows, dark headers, and dark fieldbackground for empty space
        style.configure(
            "Treeview",
            background="#1E293B",
            foreground="#ECEFF1",
            fieldbackground="#141D2B",
            bordercolor="#263238",
            lightcolor="#263238",
            darkcolor="#101826",
            borderwidth=1,
            rowheight=24,
            font=("Segoe UI", 9)
        )
        style.map(
            "Treeview",
            background=[("selected", "#0288D1")],
            foreground=[("selected", "#FFFFFF")],
            fieldbackground=[("!disabled", "#141D2B")]
        )
        style.configure(
            "Treeview.Heading",
            background="#0E1624",
            foreground="#00E5FF",
            relief="flat",
            borderwidth=1,
            bordercolor="#263238",
            font=("Segoe UI", 8, "bold")
        )
        style.map(
            "Treeview.Heading",
            background=[("active", "#1A273A"), ("pressed", "#0E1624")],
            foreground=[("active", "#40C4FF")]
        )

        # Checkbutton & Radiobutton dark styling
        style.configure("TCheckbutton", background="#161F30", foreground="#ECEFF1", font=("Segoe UI", 8))
        style.map("TCheckbutton", background=[("active", "#161F30")])
        style.configure("TRadiobutton", background="#161F30", foreground="#ECEFF1", font=("Segoe UI", 9))
        style.map("TRadiobutton", background=[("active", "#161F30")])

        # Scrollbar dark styling
        style.configure("Vertical.TScrollbar", background="#1E293B", troughcolor="#111722", bordercolor="#111722", arrowcolor="#00E5FF")
        style.map("Vertical.TScrollbar", background=[("active", "#0288D1")])
        style.configure("Horizontal.TScrollbar", background="#1E293B", troughcolor="#111722", bordercolor="#111722", arrowcolor="#00E5FF")
        style.map("Horizontal.TScrollbar", background=[("active", "#0288D1")])

        style.configure("TButton", font=("Segoe UI", 9, "bold"), background="#1E293B", foreground="#ECEFF1", borderwidth=1)
        style.map("TButton", background=[("active", "#0288D1"), ("pressed", "#01579B")])

        style.configure("Save.TButton", font=("Segoe UI", 10, "bold"), background="#00E676", foreground="#000000")
        style.map("Save.TButton", background=[("active", "#69F0AE"), ("pressed", "#00C853")])

        style.configure("TNotebook", background="#111722", borderwidth=0)
        style.configure("TNotebook.Tab", background="#1E293B", foreground="#ECEFF1", font=("Segoe UI", 9, "bold"), padding=[14, 6])
        style.map("TNotebook.Tab", background=[("selected", "#0288D1")])

    def _build_ui(self):
        main_pane = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, bg="#0B0F17", sashwidth=4)
        main_pane.pack(fill=tk.BOTH, expand=True)

        # Left Sidebar (Configuration)
        sidebar = tk.Frame(main_pane, bg="#111722", width=460)
        main_pane.add(sidebar, minsize=380)

        # Right Viewport (3D CAD Canvas)
        viewport_frame = tk.Frame(main_pane, bg="#0B0F17")
        main_pane.add(viewport_frame, minsize=520)

        # Top Control Bar
        top_bar = tk.Frame(sidebar, bg="#161F30", height=48)
        top_bar.pack(fill=tk.X, side=tk.TOP, padx=6, pady=(6, 4))

        btn_save = ttk.Button(top_bar, text="💾 Save", style="Save.TButton", command=self.save_config)
        btn_save.pack(side=tk.LEFT, padx=(4, 2), pady=6)

        self.btn_undo = ttk.Button(top_bar, text="↩ Undo", width=8, command=self.undo)
        self.btn_undo.pack(side=tk.LEFT, padx=2, pady=6)

        self.btn_redo = ttk.Button(top_bar, text="↪ Redo", width=8, command=self.redo)
        self.btn_redo.pack(side=tk.LEFT, padx=(2, 4), pady=6)

        btn_ammo = ttk.Button(top_bar, text="🚀 Arsenal", command=self.open_proj_presets_menu)
        btn_ammo.pack(side=tk.LEFT, padx=2, pady=6)

        btn_presets = ttk.Button(top_bar, text="📁 Presets", command=self.open_presets_library_dialog)
        btn_presets.pack(side=tk.LEFT, padx=2, pady=6)

        btn_import = ttk.Button(top_bar, text="📥 CAD", command=self.import_3d_model)
        btn_import.pack(side=tk.LEFT, padx=2, pady=6)

        btn_reset_def = ttk.Button(top_bar, text="🔄 Reset Default", command=self.reset_to_simple_default)
        btn_reset_def.pack(side=tk.LEFT, padx=2, pady=6)

        self.light_theme = False
        self.btn_theme = ttk.Button(top_bar, text="☀️ Sky", command=self._toggle_light_theme)
        self.btn_theme.pack(side=tk.RIGHT, padx=4, pady=6)

        # Notebook tabs
        self.notebook = ttk.Notebook(sidebar)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)

        self.tab_plates = ttk.Frame(self.notebook, style="TFrame")
        self.tab_projs = ttk.Frame(self.notebook, style="TFrame")
        self.tab_perf = ttk.Frame(self.notebook, style="TFrame")
        self.tab_arena = ttk.Frame(self.notebook, style="TFrame")

        self.notebook.add(self.tab_plates, text="🛡️ Armor Plates")
        self.notebook.add(self.tab_projs, text="🚀 Projectiles")
        self.notebook.add(self.tab_perf, text="⚡ Speed & Particles")
        self.notebook.add(self.tab_arena, text="🌐 Arena Domain")

        self._build_plates_tab()
        self._build_projectiles_tab()
        self._build_perf_tab()
        self._build_arena_tab()
        self._build_viewport(viewport_frame)

    # -----------------------------------------------------------------------
    # Armor Plates Tab
    # -----------------------------------------------------------------------
    def _create_scrollable_container(self, parent):
        canvas = tk.Canvas(parent, bg="#111722", highlightthickness=0)
        vscroll = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=canvas.yview)
        content = ttk.Frame(canvas, style="TFrame")
        content.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        win_id = canvas.create_window((0, 0), window=content, anchor="nw")
        parent.bind("<Configure>", lambda e: canvas.itemconfig(win_id, width=e.width - 20))
        canvas.configure(yscrollcommand=vscroll.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vscroll.pack(side=tk.RIGHT, fill=tk.Y)
        return content

    def _build_plates_tab(self):
        p = self._create_scrollable_container(self.tab_plates)

        # 1. Active Armor Plates Card (Collapsible)
        sec_list = CollapsibleSection(p, title="🛡️ Active Armor Plates & Management", collapsed=False)
        sec_list.pack(fill=tk.X, padx=6, pady=4)
        card_list = sec_list.body

        self.plate_tree = ttk.Treeview(card_list, columns=("height", "width", "pitch", "thick"), height=4, selectmode="browse")
        self.plate_tree.heading("#0", text="Priority / Plate Name (Drag to Reorder)")
        self.plate_tree.heading("height", text="Height (mm)")
        self.plate_tree.heading("width", text="Width (mm)")
        self.plate_tree.heading("pitch", text="Pitch (deg)")
        self.plate_tree.heading("thick", text="Thick (mm)")
        self.plate_tree.column("#0", width=165)
        self.plate_tree.column("height", width=65)
        self.plate_tree.column("width", width=65)
        self.plate_tree.column("pitch", width=60)
        self.plate_tree.column("thick", width=60)
        self.plate_tree.pack(fill=tk.X, pady=(4, 6))
        self.plate_tree.bind("<<TreeviewSelect>>", self._on_plate_selected)
        self._drag_plate_src = None
        self.plate_tree.bind("<ButtonPress-1>", self._on_plate_drag_start, add="+")
        self.plate_tree.bind("<B1-Motion>", self._on_plate_drag_motion, add="+")
        self.plate_tree.bind("<ButtonRelease-1>", self._on_plate_drag_drop, add="+")

        btn_row = ttk.Frame(card_list, style="CardInner.TFrame")
        btn_row.pack(fill=tk.X, pady=(0, 2))
        ttk.Button(btn_row, text="➕ Add Plate", command=self.add_plate).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row, text="🗑️ Remove", command=self.remove_plate).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row, text="▲", width=3, command=lambda: self.move_plate_priority(-1)).pack(side=tk.LEFT, padx=1)
        ttk.Button(btn_row, text="▼", width=3, command=lambda: self.move_plate_priority(1)).pack(side=tk.LEFT, padx=1)
        ttk.Button(btn_row, text="📋 Dup Slope", command=self.duplicate_plate).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row, text="↔️ Dup Z", command=self.duplicate_plate_sideways).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row, text="📥 CAD", command=self.import_3d_model).pack(side=tk.LEFT, padx=2)

        btn_row2 = ttk.Frame(card_list, style="CardInner.TFrame")
        btn_row2.pack(fill=tk.X, pady=(2, 0))
        ttk.Button(btn_row2, text="✂️ Crop Armor to Arena", command=self.crop_armor_to_arena).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row2, text="🕹️ Shift All Plates", command=self.open_shift_plates_dialog).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row2, text="🎯 Center on Selected", command=self.center_target_on_selected_plate).pack(side=tk.LEFT, padx=2)

        btn_row3 = ttk.Frame(card_list, style="CardInner.TFrame")
        btn_row3.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(btn_row3, text="Quick Add:", font=("Segoe UI", 8), foreground="#90A4AE").pack(side=tk.LEFT, padx=(2, 4))
        ttk.Button(btn_row3, text="💥 + ERA (K-5)", command=lambda: self.add_plate_preset("era_k5")).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row3, text="💥 + ERA (K-1)", command=lambda: self.add_plate_preset("era_k1")).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row3, text="🛞 + NERA", command=lambda: self.add_plate_preset("nera")).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row3, text="💎 + SiC", command=lambda: self.add_plate_preset("ceramic")).pack(side=tk.LEFT, padx=2)

        btn_row3b = ttk.Frame(card_list, style="CardInner.TFrame")
        btn_row3b.pack(fill=tk.X, pady=(3, 0))
        ttk.Label(btn_row3b, text="Screens:", font=("Segoe UI", 8), foreground="#90A4AE").pack(side=tk.LEFT, padx=(2, 4))
        ttk.Button(btn_row3b, text="🛡️ + BDD Brow", command=lambda: self.add_plate_preset("screen_bdd")).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row3b, text="🧱 + Chobham", command=lambda: self.add_plate_preset("screen_chobham")).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row3b, text="🪶 + MEXAS", command=lambda: self.add_plate_preset("screen_mexas")).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row3b, text="💥 + Damped ERA", command=lambda: self.add_plate_preset("era_damped")).pack(side=tk.LEFT, padx=2)

        btn_row3c = ttk.Frame(card_list, style="CardInner.TFrame")
        btn_row3c.pack(fill=tk.X, pady=(3, 0))
        ttk.Label(btn_row3c, text="Special:", font=("Segoe UI", 8), foreground="#90A4AE").pack(side=tk.LEFT, padx=(2, 4))
        ttk.Button(btn_row3c, text="🧱 + Sandbag", command=lambda: self.add_plate_preset("sandbag")).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row3c, text="💧 + Water Tank", command=lambda: self.add_plate_preset("water_tank")).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row3c, text="🧍 + Ballistic Dummy", command=lambda: self.add_plate_preset("ballistic_dummy")).pack(side=tk.LEFT, padx=2)

        btn_row3d = ttk.Frame(card_list, style="CardInner.TFrame")
        btn_row3d.pack(fill=tk.X, pady=(3, 0))
        ttk.Label(btn_row3d, text="Targets:", font=("Segoe UI", 8), foreground="#90A4AE").pack(side=tk.LEFT, padx=(2, 4))
        ttk.Button(btn_row3d, text="🦺 + SAPI Vest", command=lambda: self.add_plate_preset("sapi_vest")).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row3d, text="🪟 + BP Glass", command=lambda: self.add_plate_preset("bulletproof_glass")).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row3d, text="🪵 + Oak", command=lambda: self.add_plate_preset("oak_timber")).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row3d, text="🧊 + Ice", command=lambda: self.add_plate_preset("ice_wall")).pack(side=tk.LEFT, padx=2)

        btn_row4 = ttk.Frame(card_list, style="CardInner.TFrame")
        btn_row4.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(btn_row4, text="WWII Tanks:", font=("Segoe UI", 8), foreground="#90A4AE").pack(side=tk.LEFT, padx=(2, 4))
        ttk.Button(btn_row4, text="🐾 Tiger II (P)", command=lambda: self.load_tank_armor_preset("tiger2_porsche_shot_trap")).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row4, text="🐾 Tiger II (H)", command=lambda: self.load_tank_armor_preset("tiger2_henschel_turret")).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row4, text="🐾 Tiger I", command=lambda: self.load_tank_armor_preset("tiger1_ausf_e")).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row4, text="🐾 Panther", command=lambda: self.load_tank_armor_preset("panther_mantlet_shot_trap")).pack(side=tk.LEFT, padx=2)

        btn_row5 = ttk.Frame(card_list, style="CardInner.TFrame")
        btn_row5.pack(fill=tk.X, pady=(3, 0))
        ttk.Label(btn_row5, text="Heavy/MBT:", font=("Segoe UI", 8), foreground="#90A4AE").pack(side=tk.LEFT, padx=(2, 4))
        ttk.Button(btn_row5, text="🛡️ IS-3 Dome", command=lambda: self.load_tank_armor_preset("is3_pike_and_dome")).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row5, text="💥 T-80U ERA", command=lambda: self.load_tank_armor_preset("t80u_kontakt5_composite")).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row5, text="🇺🇸 M1A2 SEP", command=lambda: self.load_tank_armor_preset("m1a2_sep_composite")).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row5, text="🇩🇪 Leo 2A6", command=lambda: self.load_tank_armor_preset("leopard2a6_arrowhead")).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row5, text="⭐ T-34-85M", command=lambda: self.load_tank_armor_preset("t34_85m_modernized")).pack(side=tk.LEFT, padx=2)

        # V8.21 1-Click Quick Matchup Bar (loads Armor + Aimed Projectile in 1 click!)
        match_row = ttk.Frame(card_list, style="CardInner.TFrame")
        match_row.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(match_row, text="⚡ Matchup:", font=("Segoe UI", 8, "bold"), foreground="#FFD54F").pack(side=tk.LEFT, padx=(2, 4))
        self.cbo_quick_matchup = ttk.Combobox(
            match_row, state="readonly", width=34,
            values=[
                "T-34-85M Modernized vs 120mm DM53 APFSDS",
                "Tiger II (P) Shot Trap vs 122mm BR-471B APHE",
                "IS-3 Pike & Dome vs 88mm PzGr 39/43 APHECBC",
                "M1A2 SEP Composite vs 125mm 3BM60 Svinets",
            ]
        )
        self.cbo_quick_matchup.current(0)
        self.cbo_quick_matchup.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        ttk.Button(match_row, text="Load", width=6, command=self.load_quick_matchup).pack(side=tk.RIGHT, padx=2)

        # V8.24 Save / Load Complete Scenario Bundle (Armor + Ammo + Arena)
        scen_row = ttk.Frame(card_list, style="CardInner.TFrame")
        scen_row.pack(fill=tk.X, pady=(3, 0))
        ttk.Label(scen_row, text="Scenario:", font=("Segoe UI", 8), foreground="#90A4AE").pack(side=tk.LEFT, padx=(2, 4))
        ttk.Button(scen_row, text="💾 Save Scenario...", command=self.save_full_scenario).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        ttk.Button(scen_row, text="📂 Load Scenario...", command=self.load_full_scenario).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)

        self.lbl_armor_weight = ttk.Label(
            card_list,
            text="⚖️ Assembly Mass: -- kg  |  Areal Density: -- kg/m²",
            font=("Consolas", 8, "bold"),
            foreground="#80D8FF"
        )
        self.lbl_armor_weight.pack(anchor="w", padx=4, pady=(5, 0))

        # 2. 3D Geometry card (Collapsible)
        sec_geom = CollapsibleSection(p, title="📐 3D Geometry & Plate Parameters", collapsed=False)
        sec_geom.pack(fill=tk.X, padx=6, pady=4)
        card_geom = sec_geom.body

        gf = ttk.Frame(card_geom, style="CardInner.TFrame")
        gf.pack(fill=tk.X, pady=6)

        ttk.Label(gf, text="Plate Name:").grid(row=0, column=0, sticky="w", padx=4, pady=3)
        self.ent_plate_name = tk.Entry(gf, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1, font=("Segoe UI", 9))
        self.ent_plate_name.grid(row=0, column=1, columnspan=3, sticky="we", padx=4, pady=3)

        ttk.Label(gf, text="Height [mm]:").grid(row=1, column=0, sticky="w", padx=4, pady=3)
        self.ent_plate_height = tk.Entry(gf, width=10, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_plate_height.grid(row=1, column=1, sticky="w", padx=4, pady=3)

        ttk.Label(gf, text="Width [mm]:").grid(row=1, column=2, sticky="w", padx=4, pady=3)
        self.ent_plate_width = tk.Entry(gf, width=10, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_plate_width.grid(row=1, column=3, sticky="w", padx=4, pady=3)

        ttk.Label(gf, text="Pitch Tilt [°]:").grid(row=2, column=0, sticky="w", padx=4, pady=3)
        self.ent_plate_pitch = tk.Entry(gf, width=10, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_plate_pitch.grid(row=2, column=1, sticky="w", padx=4, pady=3)

        ttk.Label(gf, text="Yaw Angle [°]:").grid(row=2, column=2, sticky="w", padx=4, pady=3)
        self.ent_plate_yaw = tk.Entry(gf, width=10, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_plate_yaw.grid(row=2, column=3, sticky="w", padx=4, pady=3)

        ttk.Label(gf, text="Offset X [mm]:").grid(row=3, column=0, sticky="w", padx=4, pady=3)
        self.ent_plate_x = tk.Entry(gf, width=10, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_plate_x.grid(row=3, column=1, sticky="w", padx=4, pady=3)

        ttk.Label(gf, text="Offset Y [mm]:").grid(row=3, column=2, sticky="w", padx=4, pady=3)
        self.ent_plate_y = tk.Entry(gf, width=10, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_plate_y.grid(row=3, column=3, sticky="w", padx=4, pady=3)

        ttk.Label(gf, text="Total Thick:").grid(row=4, column=0, sticky="w", padx=4, pady=3)
        self.ent_plate_thick = tk.Entry(gf, width=10, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_plate_thick.grid(row=4, column=1, sticky="w", padx=4, pady=3)

        ttk.Label(gf, text="Offset Z [mm]:").grid(row=4, column=2, sticky="w", padx=4, pady=3)
        self.ent_plate_z = tk.Entry(gf, width=10, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_plate_z.grid(row=4, column=3, sticky="w", padx=4, pady=3)

        ttk.Label(gf, text="Plate Material:").grid(row=5, column=0, sticky="w", padx=4, pady=3)
        self.cbo_plate_primary_mat = ttk.Combobox(gf, state="readonly", values=AVAILABLE_ARMOR_MATERIALS, width=11)
        self.cbo_plate_primary_mat.grid(row=5, column=1, sticky="w", padx=4, pady=3)

        ttk.Label(gf, text="Plate Shape:").grid(row=6, column=0, sticky="w", padx=4, pady=3)
        self.cbo_plate_shape = ttk.Combobox(
            gf, state="readonly",
            values=["box", "is3_full_turret_dome", "cast_turret_dome", "tiger2_p_turret", "saukopf_mantlet", "is3_pike_nose", "is3_lower_glacis"],
            width=18
        )
        self.cbo_plate_shape.grid(row=6, column=1, columnspan=3, sticky="we", padx=4, pady=3)

        # Slope-Aligned Plate Movement Controls (Move Up/Down along current tilt angle + Normal standoff)
        slope_box = ttk.Frame(card_geom, style="CardInner.TFrame")
        slope_box.pack(fill=tk.X, pady=(4, 2))

        row_slide = ttk.Frame(slope_box, style="CardInner.TFrame")
        row_slide.pack(fill=tk.X, pady=2)
        ttk.Label(row_slide, text="Along Slope:", font=("Segoe UI", 8, "bold"), foreground="#00E5FF").pack(side=tk.LEFT, padx=(4, 4))
        for d_mm, lbl in [(-50, "⏬-50"), (-10, "▼-10"), (-5, "▼-5"), (+5, "▲+5"), (+10, "▲+10"), (+50, "⏫+50")]:
            ttk.Button(row_slide, text=lbl, width=5, command=lambda d=d_mm: self._nudge_plate_local(0.0, d)).pack(side=tk.LEFT, padx=1)

        row_slider = ttk.Frame(slope_box, style="CardInner.TFrame")
        row_slider.pack(fill=tk.X, pady=2)
        self.lbl_slope_slider = ttk.Label(row_slider, text="Slide [0 mm]:", font=("Segoe UI", 8), foreground="#90A4AE", width=13)
        self.lbl_slope_slider.pack(side=tk.LEFT, padx=(4, 2))
        self._slope_drag_origin = None
        self.scale_slope_slide = ttk.Scale(
            row_slider, from_=-250.0, to=250.0, orient=tk.HORIZONTAL,
            command=self._on_slope_slider_move
        )
        self.scale_slope_slide.set(0.0)
        self.scale_slope_slide.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 6))
        self.scale_slope_slide.bind("<ButtonPress-1>", self._on_slope_slider_start)
        self.scale_slope_slide.bind("<ButtonRelease-1>", self._on_slope_slider_end)

        row_norm = ttk.Frame(slope_box, style="CardInner.TFrame")
        row_norm.pack(fill=tk.X, pady=2)
        ttk.Label(row_norm, text="Normal Gap:", font=("Segoe UI", 8, "bold"), foreground="#FFB300").pack(side=tk.LEFT, padx=(4, 4))
        for d_mm, lbl in [(-50, "⏪-50"), (-10, "◀-10"), (-5, "◀-5"), (+5, "▶+5"), (+10, "▶+10"), (+50, "⏩+50")]:
            ttk.Button(row_norm, text=lbl, width=5, command=lambda d=d_mm: self._nudge_plate_local(d, 0.0)).pack(side=tk.LEFT, padx=1)

        # Real-time interactive binding
        self.cbo_plate_shape.bind("<<ComboboxSelected>>", self._on_plate_shape_changed)
        self.ent_plate_thick.bind("<KeyRelease>", self._on_plate_thick_changed)
        self.cbo_plate_primary_mat.bind("<<ComboboxSelected>>", self._on_plate_primary_mat_changed)
        for ent in [self.ent_plate_name, self.ent_plate_height, self.ent_plate_width,
                    self.ent_plate_pitch, self.ent_plate_yaw, self.ent_plate_x, self.ent_plate_y, self.ent_plate_z]:
            ent.bind("<KeyRelease>", self._on_plate_field_changed)

        # 3. Multi-layer stack table card (Collapsible)
        sec_layer = CollapsibleSection(p, title="🧱 Multi-Layer Composite Stack", collapsed=False)
        sec_layer.pack(fill=tk.X, padx=6, pady=4)
        card_layer = sec_layer.body

        self.layer_tree = ttk.Treeview(card_layer, columns=("mat", "thick", "fha"), height=3, selectmode="browse")
        self.layer_tree.heading("#0", text="#")
        self.layer_tree.heading("mat", text="Material Type")
        self.layer_tree.heading("thick", text="Thick (mm)")
        self.layer_tree.heading("fha", text="Face-Hardened (FHA)")
        self.layer_tree.column("#0", width=30)
        self.layer_tree.column("mat", width=140)
        self.layer_tree.column("thick", width=75)
        self.layer_tree.column("fha", width=135)
        self.layer_tree.pack(fill=tk.X, pady=4)
        self.layer_tree.bind("<<TreeviewSelect>>", self._on_layer_selected)

        l_btn_row = ttk.Frame(card_layer, style="CardInner.TFrame")
        l_btn_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Button(l_btn_row, text="➕ Add Layer", command=self.add_layer).pack(side=tk.LEFT, padx=2)
        ttk.Button(l_btn_row, text="🗑️ Remove", command=self.remove_layer).pack(side=tk.LEFT, padx=2)
        ttk.Button(l_btn_row, text="⬆ Move Up", command=lambda: self.shift_layer(-1)).pack(side=tk.LEFT, padx=2)
        ttk.Button(l_btn_row, text="⬇ Move Down", command=lambda: self.shift_layer(1)).pack(side=tk.LEFT, padx=2)

        # Dedicated Layer Editor Card
        card_layer_edit = ttk.Frame(card_layer, style="CardInner.TFrame", padding=2)
        card_layer_edit.pack(fill=tk.X, pady=(2, 0))

        self.lbl_selected_layer_title = ttk.Label(card_layer_edit, text="🛠️ Edit Selected Layer #1", style="SubHeader.TLabel")
        self.lbl_selected_layer_title.pack(anchor="w", pady=(2, 4))

        lf = ttk.Frame(card_layer_edit, style="CardInner.TFrame")
        lf.pack(fill=tk.X)

        ttk.Label(lf, text="Material:").grid(row=0, column=0, sticky="w", padx=2, pady=2)
        self.cbo_layer_mat = ttk.Combobox(lf, state="readonly", values=AVAILABLE_ARMOR_MATERIALS, width=16)
        self.cbo_layer_mat.grid(row=0, column=1, sticky="w", padx=2, pady=2)
        self.cbo_layer_mat.bind("<<ComboboxSelected>>", self._on_layer_field_changed)

        ttk.Label(lf, text="Thick [mm]:").grid(row=0, column=2, sticky="w", padx=6, pady=2)
        self.ent_layer_thick = tk.Entry(lf, width=8, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_layer_thick.grid(row=0, column=3, sticky="w", padx=2, pady=2)
        self.ent_layer_thick.bind("<KeyRelease>", self._on_layer_field_changed)

        # Quick thickness stepper nudge buttons
        btn_stepper = ttk.Frame(card_layer_edit, style="CardInner.TFrame")
        btn_stepper.pack(fill=tk.X, pady=2)
        ttk.Label(btn_stepper, text="Nudge:", font=("Segoe UI", 8), foreground="#90A4AE").pack(side=tk.LEFT, padx=(2, 4))
        for delta in [-20, -10, -5, +5, +10, +20]:
            ttk.Button(btn_stepper, text=f"{delta:+d}", width=4, command=lambda d=delta: self._nudge_layer_thick(d)).pack(side=tk.LEFT, padx=1)

        # Quick Material preset palette buttons
        btn_mat_presets = ttk.Frame(card_layer_edit, style="CardInner.TFrame")
        btn_mat_presets.pack(fill=tk.X, pady=2)
        ttk.Label(btn_mat_presets, text="Quick Mat:", font=("Segoe UI", 8), foreground="#90A4AE").pack(side=tk.LEFT, padx=(2, 4))
        for mat_key, label in [("MAT_RHA", "🛡️ RHA"), ("MAT_FHA", "⚔️ FHA"), ("MAT_CERAMIC", "💎 SiC"),
                               ("MAT_RUBBER", "🛞 Rubber"), ("MAT_AL_FOAM", "🧽 Foam"), ("MAT_TEXTOLITE", "🟫 Textolite"),
                               ("MAT_KEVLAR", "🦺 Kevlar"), ("MAT_EXPLOSIVE", "💥 ERA"), ("MAT_TITANIUM", "⚡ Ti")]:
            ttk.Button(btn_mat_presets, text=label, command=lambda m=mat_key: self._set_layer_mat_quick(m)).pack(side=tk.LEFT, padx=1)

        btn_mat_presets2 = ttk.Frame(card_layer_edit, style="CardInner.TFrame")
        btn_mat_presets2.pack(fill=tk.X, pady=(0, 2))
        ttk.Label(btn_mat_presets2, text="          ", font=("Segoe UI", 8), foreground="#90A4AE").pack(side=tk.LEFT, padx=(2, 4))
        for mat_key, label in [("MAT_CONCRETE", "🏛️ Concrete"), ("MAT_GOLD", "🪙 Gold"),
                               ("MAT_SAND", "🧱 Sand"), ("MAT_WATER", "💧 Water"), ("MAT_FABRIC", "🧵 Fabric"),
                               ("MAT_JELLY", "🍮 Gel")]:
            ttk.Button(btn_mat_presets2, text=label, command=lambda m=mat_key: self._set_layer_mat_quick(m)).pack(side=tk.LEFT, padx=1)

        # Face-Hardened (FHA) options
        fha_row = ttk.Frame(card_layer_edit, style="CardInner.TFrame")
        fha_row.pack(fill=tk.X, pady=(2, 0))
        self.var_layer_fha = tk.BooleanVar(value=False)
        self.chk_layer_fha = ttk.Checkbutton(fha_row, text="Face-Hardened Case (Krupp Cemented 650 HB)",
                                             variable=self.var_layer_fha, command=self._on_layer_field_changed)
        self.chk_layer_fha.pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(fha_row, text="Case %:").pack(side=tk.LEFT, padx=(4, 2))
        self.ent_layer_case = tk.Entry(fha_row, width=5, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_layer_case.pack(side=tk.LEFT, padx=2)
        self.ent_layer_case.insert(0, "30")
        self.ent_layer_case.bind("<KeyRelease>", self._on_layer_field_changed)


    # -----------------------------------------------------------------------
    # Projectiles Tab
    # -----------------------------------------------------------------------
    def _build_projectiles_tab(self):
        p = self._create_scrollable_container(self.tab_projs)

        # 1. Active Ammunition Rounds (Collapsible)
        sec_list = CollapsibleSection(p, title="🚀 Active Ammunition Rounds", collapsed=False)
        sec_list.pack(fill=tk.X, padx=6, pady=4)
        card_list = sec_list.body

        self.proj_tree = ttk.Treeview(card_list, columns=("type", "speed", "calibre"), height=3, selectmode="browse")
        self.proj_tree.heading("#0", text="Round Name")
        self.proj_tree.heading("type", text="Type")
        self.proj_tree.heading("speed", text="Speed (m/s)")
        self.proj_tree.heading("calibre", text="Calibre (mm)")
        self.proj_tree.column("#0", width=140)
        self.proj_tree.column("type", width=90)
        self.proj_tree.column("speed", width=80)
        self.proj_tree.column("calibre", width=80)
        self.proj_tree.pack(fill=tk.X, pady=(4, 4))
        self.proj_tree.bind("<<TreeviewSelect>>", self._on_proj_selected)

        p_btn_row = ttk.Frame(card_list, style="CardInner.TFrame")
        p_btn_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Button(p_btn_row, text="➕ Add Round", command=self.add_projectile).pack(side=tk.LEFT, padx=2)
        ttk.Button(p_btn_row, text="🗑️ Remove", command=self.remove_projectile).pack(side=tk.LEFT, padx=2)
        ttk.Button(p_btn_row, text="🚀 Round Presets", command=self.open_proj_presets_menu).pack(side=tk.LEFT, padx=2)

        # 2. 3D Projectile Form (Collapsible)
        sec_form = CollapsibleSection(p, title="🎯 3D Round Parameters & Trajectory", collapsed=False)
        sec_form.pack(fill=tk.X, padx=6, pady=4)
        card_form = sec_form.body

        pf = ttk.Frame(card_form, style="CardInner.TFrame")
        pf.pack(fill=tk.X, pady=6)

        ttk.Label(pf, text="Round Name:").grid(row=0, column=0, sticky="w", padx=4, pady=3)
        self.ent_proj_name = tk.Entry(pf, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1, font=("Segoe UI", 9))
        self.ent_proj_name.grid(row=0, column=1, columnspan=3, sticky="we", padx=4, pady=3)

        ttk.Label(pf, text="Shell Type:").grid(row=1, column=0, sticky="w", padx=4, pady=3)
        self.cbo_proj_type = ttk.Combobox(
            pf, state="readonly",
            values=[k for k in SHELL_NAME_MAP.keys() if "HEAT" not in str(k).upper()],
            width=12
        )
        self.cbo_proj_type.grid(row=1, column=1, sticky="w", padx=4, pady=3)

        ttk.Label(pf, text="Speed [m/s]:").grid(row=1, column=2, sticky="w", padx=4, pady=3)
        self.ent_proj_speed = tk.Entry(pf, width=10, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_proj_speed.grid(row=1, column=3, sticky="w", padx=4, pady=3)

        ttk.Label(pf, text="Calibre [mm]:").grid(row=2, column=0, sticky="w", padx=4, pady=3)
        self.ent_proj_calibre = tk.Entry(pf, width=10, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_proj_calibre.grid(row=2, column=1, sticky="w", padx=4, pady=3)

        ttk.Label(pf, text="Fuze Delay [s]:").grid(row=2, column=2, sticky="w", padx=4, pady=3)
        self.ent_proj_fuze = tk.Entry(pf, width=10, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_proj_fuze.grid(row=2, column=3, sticky="w", padx=4, pady=3)

        ttk.Label(pf, text="Start X [mm]:").grid(row=3, column=0, sticky="w", padx=4, pady=3)
        self.ent_proj_x = tk.Entry(pf, width=10, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_proj_x.grid(row=3, column=1, sticky="w", padx=4, pady=3)

        ttk.Label(pf, text="Start Y [mm]:").grid(row=3, column=2, sticky="w", padx=4, pady=3)
        self.ent_proj_y = tk.Entry(pf, width=10, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_proj_y.grid(row=3, column=3, sticky="w", padx=4, pady=3)

        ttk.Label(pf, text="Start Z [mm]:").grid(row=4, column=0, sticky="w", padx=4, pady=3)
        self.ent_proj_z = tk.Entry(pf, width=10, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_proj_z.grid(row=4, column=1, sticky="w", padx=4, pady=3)

        ttk.Label(pf, text="Round Length [mm]:").grid(row=4, column=2, sticky="w", padx=4, pady=3)
        self.ent_proj_len = tk.Entry(pf, width=10, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_proj_len.grid(row=4, column=3, sticky="w", padx=4, pady=3)

        ttk.Label(pf, text="Pitch Tilt [°]:").grid(row=5, column=0, sticky="w", padx=4, pady=3)
        self.ent_proj_pitch = tk.Entry(pf, width=10, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_proj_pitch.grid(row=5, column=1, sticky="w", padx=4, pady=3)

        ttk.Label(pf, text="Yaw Angle [°]:").grid(row=5, column=2, sticky="w", padx=4, pady=3)
        self.ent_proj_yaw = tk.Entry(pf, width=10, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_proj_yaw.grid(row=5, column=3, sticky="w", padx=4, pady=3)

        ttk.Label(pf, text="Core Material:").grid(row=6, column=0, sticky="w", padx=4, pady=3)
        self.cbo_proj_core = ttk.Combobox(
            pf, state="readonly",
            values=["AUTO", "MAT_DU", "MAT_TUNGSTEN", "MAT_WC", "MAT_PROJECTILE_STEEL", "MAT_LEAD", "MAT_GOLD"],
            width=14
        )
        self.cbo_proj_core.set("AUTO")
        self.cbo_proj_core.grid(row=6, column=1, sticky="w", padx=4, pady=3)

        ttk.Label(pf, text="Attack Yaw [°]:").grid(row=6, column=2, sticky="w", padx=4, pady=3)
        self.ent_proj_attack_yaw = tk.Entry(pf, width=10, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_proj_attack_yaw.grid(row=6, column=3, sticky="w", padx=4, pady=3)

        # V8.18: Customizable Explosive Filler (APHE / APHECBC / HE / HESH)
        ttk.Label(pf, text="HE Filler [g]:").grid(row=7, column=0, sticky="w", padx=4, pady=3)
        self.ent_proj_he_g = tk.Entry(pf, width=10, bg="#1E293B", fg="#FFB300", insertbackground="#FFB300", relief="solid", bd=1)
        self.ent_proj_he_g.grid(row=7, column=1, sticky="w", padx=4, pady=3)

        ttk.Label(pf, text="HE Type:").grid(row=7, column=2, sticky="w", padx=4, pady=3)
        self.cbo_proj_he_type = ttk.Combobox(
            pf, state="readonly",
            values=list(EXPLOSIVE_TYPES.keys()),
            width=12
        )
        self.cbo_proj_he_type.set("RDX_WAX")
        self.cbo_proj_he_type.grid(row=7, column=3, sticky="w", padx=4, pady=3)

        ttk.Label(pf, text="Spin [RPM]:").grid(row=8, column=0, sticky="w", padx=4, pady=3)
        self.ent_proj_spin = tk.Entry(pf, width=10, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_proj_spin.grid(row=8, column=1, sticky="w", padx=4, pady=3)

        ttk.Label(pf, text="Fire Delay [µs]:").grid(row=8, column=2, sticky="w", padx=4, pady=3)
        self.ent_proj_fire_delay = tk.Entry(pf, width=10, bg="#1E293B", fg="#FFB300", insertbackground="#FFB300", relief="solid", bd=1)
        self.ent_proj_fire_delay.grid(row=8, column=3, sticky="w", padx=4, pady=3)

        # V8.24 Engagement Range (0 - 3,000 m) Aerodynamic Velocity Drop Slider
        rng_row = ttk.Frame(card_form, style="CardInner.TFrame")
        rng_row.pack(fill=tk.X, padx=4, pady=(2, 2))
        self.lbl_proj_range = ttk.Label(rng_row, text="Range: 0 m (Muzzle)", font=("Segoe UI", 8, "bold"), foreground="#80D8FF", width=20)
        self.lbl_proj_range.pack(side=tk.LEFT, padx=(2, 4))
        self.proj_range_var = tk.DoubleVar(value=0.0)
        self.scl_proj_range = tk.Scale(
            rng_row, from_=0.0, to=3000.0, resolution=100.0, orient=tk.HORIZONTAL,
            variable=self.proj_range_var, command=self._on_range_slider_moved,
            bg="#111722", fg="#80D8FF", troughcolor="#1E293B", highlightthickness=0, showvalue=False, length=180
        )
        self.scl_proj_range.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)

        he_slider_row = ttk.Frame(card_form, style="CardInner.TFrame")
        he_slider_row.pack(fill=tk.X, padx=4, pady=(0, 2))
        ttk.Label(he_slider_row, text="HE Fill:", font=("Segoe UI", 8), foreground="#FFB300").pack(side=tk.LEFT, padx=(0, 4))
        self.he_fill_var = tk.DoubleVar(value=59.0)
        self.scl_proj_he = tk.Scale(
            he_slider_row, from_=0.0, to=300.0, resolution=1.0, orient=tk.HORIZONTAL,
            variable=self.he_fill_var, command=self._on_he_slider_moved,
            bg="#111722", fg="#FFB300", troughcolor="#1E293B", highlightthickness=0, showvalue=False, length=180
        )
        self.scl_proj_he.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        self.lbl_he_summary = ttk.Label(card_form, text="TNT Eq: -- | Cavity: --", font=("Segoe UI", 8), foreground="#FFB300")
        self.lbl_he_summary.pack(anchor="w", padx=6, pady=(0, 3))

        # V8.18: Intuitive Fuze Travel-Distance Helper & Quick Pills
        fuze_row = ttk.Frame(card_form, style="CardInner.TFrame")
        fuze_row.pack(fill=tk.X, padx=4, pady=(0, 3))
        self.lbl_fuze_dist = ttk.Label(fuze_row, text="Fuze: --", font=("Segoe UI", 8), foreground="#90CAF9")
        self.lbl_fuze_dist.pack(side=tk.LEFT, padx=(2, 6))
        for flbl, fval in [("Inert", 0.0), ("0.15ms", 0.00015), ("0.28ms", 0.00028), ("0.60ms", 0.00060)]:
            ttk.Button(fuze_row, text=flbl, width=6, command=lambda fv=fval: self._set_quick_fuze(fv)).pack(side=tk.LEFT, padx=1)

        btn_aim_row = ttk.Frame(card_form, style="CardInner.TFrame")
        btn_aim_row.pack(fill=tk.X, pady=(4, 2))
        ttk.Button(btn_aim_row, text="🎯 Aim at Selected Plate Center", command=self.aim_projectile_at_selected_plate).pack(side=tk.LEFT, padx=4)

        # V8.22 Live Analytical Textbook Penetration Predictor (Lanz-Odermatt / De Marre / HEAT)
        self.lbl_analytical_pen = ttk.Label(
            card_form,
            text="📐 Est. Pen: -- mm RHA (0°) | -- mm (@ slope)",
            font=("Consolas", 8, "bold"),
            foreground="#00E676"
        )
        self.lbl_analytical_pen.pack(anchor="w", padx=6, pady=(2, 2))

        # Real-time interactive binding
        self.cbo_proj_type.bind("<<ComboboxSelected>>", self._on_proj_type_changed)
        self.cbo_proj_core.bind("<<ComboboxSelected>>", self._on_proj_field_changed)
        self.cbo_proj_he_type.bind("<<ComboboxSelected>>", self._on_proj_field_changed)
        self.ent_proj_calibre.bind("<KeyRelease>", self._on_proj_calibre_or_speed_changed)
        self.ent_proj_speed.bind("<KeyRelease>", self._on_proj_calibre_or_speed_changed)
        for ent in [self.ent_proj_name,
                    self.ent_proj_fuze, self.ent_proj_x, self.ent_proj_y,
                    self.ent_proj_z, self.ent_proj_len,
                    self.ent_proj_pitch, self.ent_proj_yaw, self.ent_proj_attack_yaw,
                    self.ent_proj_he_g, self.ent_proj_spin, self.ent_proj_fire_delay]:
            ent.bind("<KeyRelease>", self._on_proj_field_changed)

    # -----------------------------------------------------------------------
    # Speed & Particle Budgeting Tab (Direct Solution for "too slow")
    # -----------------------------------------------------------------------
    def _build_perf_tab(self):
        p = self._create_scrollable_container(self.tab_perf)

        sec_perf = CollapsibleSection(p, title="⚡ Performance & Particle Resolution", collapsed=False)
        sec_perf.pack(fill=tk.X, padx=6, pady=6)
        card = sec_perf.body

        desc = (
            "In 3D simulation, particle counts scale cubically with resolution.\n"
            "Choose a speed preset to ensure maximum frame rate on your hardware:"
        )
        ttk.Label(card, text=desc, wraplength=420, foreground="#90A4AE").pack(anchor="w", pady=(4, 10))

        # Resolution preset radio buttons
        self.var_preset = tk.StringVar(value=self.resolution_preset)

        f_opt = ttk.Frame(card, style="CardInner.TFrame")
        f_opt.pack(fill=tk.X, pady=4)

        rb_fast = ttk.Radiobutton(f_opt, text="⚡ Fast / Interactive (12 mm spacing) — ~6k-12k particles, 60+ FPS",
                                  variable=self.var_preset, value="fast", command=self._on_preset_change)
        rb_fast.pack(anchor="w", pady=4)

        rb_bal = ttk.Radiobutton(f_opt, text="⚖️ Balanced (8 mm spacing) — ~25k-40k particles, high accuracy",
                                 variable=self.var_preset, value="balanced", command=self._on_preset_change)
        rb_bal.pack(anchor="w", pady=4)

        rb_hd = ttk.Radiobutton(f_opt, text="🔬 High-Definition (5 mm spacing) — ~90k-200k particles (Sharp damage)",
                                variable=self.var_preset, value="hd", command=self._on_preset_change)
        rb_hd.pack(anchor="w", pady=4)

        rb_ultra = ttk.Radiobutton(f_opt, text="💎 Ultra-HD (3.5 mm spacing) — ~250k-550k particles (Fine micro-spall)",
                                   variable=self.var_preset, value="ultra", command=self._on_preset_change)
        rb_ultra.pack(anchor="w", pady=4)

        rb_extreme = ttk.Radiobutton(f_opt, text="🌟 Extreme Fidelity (2.5 mm spacing) — ~1M–8M pts (Tank Hydrocode)",
                                     variable=self.var_preset, value="extreme", command=self._on_preset_change)
        rb_extreme.pack(anchor="w", pady=4)

        rb_micro = ttk.Radiobutton(f_opt, text="🔬 Micro Fidelity (2.0 mm spacing) — ~2× Extreme (ERA, HEAT, Sandbags)",
                                   variable=self.var_preset, value="micro", command=self._on_preset_change)
        rb_micro.pack(anchor="w", pady=4)

        rb_prec = ttk.Radiobutton(f_opt, text="🎯 Precision Body-Armor (1.5 mm spacing) — Sub-2mm (Compact ≤1.0m Arena!)",
                                  variable=self.var_preset, value="precision", command=self._on_preset_change)
        rb_prec.pack(anchor="w", pady=4)

        # Budget telemetry box
        card_bud = ttk.Frame(card, style="CardInner.TFrame", padding=10)
        card_bud.pack(fill=tk.X, pady=(12, 0))

        self.lbl_budget = ttk.Label(
            card_bud,
            text="Estimated Particles: ~8,400\nExpected Performance: Ultra-Fast (60+ FPS)\nRecommended Device: GPU or Multi-Core CPU",
            font=("Consolas", 9, "bold"), foreground="#00E5FF", justify=tk.LEFT
        )
        self.lbl_budget.pack(anchor="w")

    def _on_preset_change(self):
        val = self.var_preset.get()
        self.resolution_preset = val
        self.config["resolution_preset"] = val
        self.update_particle_budget()

    def update_particle_budget(self):
        spacing_map = {
            "fast": 0.012,
            "balanced": 0.008,
            "hd": 0.005,
            "ultra": 0.0035,
            "extreme": 0.0025,
            "micro": 0.0020,
            "precision": 0.0015
        }
        sp = spacing_map.get(self.resolution_preset, 0.005)

        total_pts = 0
        total_mass_kg = 0.0
        max_face_area = 1e-6
        mat_rho_str = {
            "MAT_RHA": DENSITY_MAP.get(MAT_RHA, 7850.0),
            "MAT_FHA": DENSITY_MAP.get(MAT_FHA, 7850.0),
            "MAT_CERAMIC": DENSITY_MAP.get(MAT_CERAMIC, 3200.0),
            "MAT_AL": DENSITY_MAP.get(MAT_AL, 2700.0),
            "MAT_AL_FOAM": DENSITY_MAP.get(MAT_AL_FOAM, 520.0),
            "MAT_TEXTOLITE": DENSITY_MAP.get(MAT_TEXTOLITE, 1850.0),
            "MAT_CHA": DENSITY_MAP.get(MAT_CHA, 7800.0),
            "MAT_HHS": DENSITY_MAP.get(MAT_HHS, 7850.0),
            "MAT_TITANIUM": DENSITY_MAP.get(MAT_TITANIUM, 4430.0),
            "MAT_RUBBER": DENSITY_MAP.get(MAT_RUBBER, 1100.0),
            "MAT_SOFT_STEEL": DENSITY_MAP.get(MAT_SOFT_STEEL, 7850.0),
            "MAT_PROJECTILE_STEEL": DENSITY_MAP.get(MAT_PROJECTILE_STEEL, 7850.0),
            "MAT_TUNGSTEN": DENSITY_MAP.get(MAT_TUNGSTEN, 17600.0),
            "MAT_WC": DENSITY_MAP.get(MAT_WC, 14800.0),
            "MAT_KEVLAR": DENSITY_MAP.get(MAT_KEVLAR, 1440.0),
            "MAT_DU": DENSITY_MAP.get(MAT_DU, 18600.0),
            "MAT_COPPER": DENSITY_MAP.get(MAT_COPPER, 8960.0),
            "MAT_EXPLOSIVE": DENSITY_MAP.get(MAT_EXPLOSIVE, 1700.0),
            "MAT_CONCRETE": DENSITY_MAP.get(MAT_CONCRETE, 2400.0),
            "MAT_GOLD": DENSITY_MAP.get(MAT_GOLD, 19300.0),
            "MAT_SAND": DENSITY_MAP.get(MAT_SAND, 1650.0),
            "MAT_WATER": DENSITY_MAP.get(MAT_WATER, 1000.0),
            "MAT_FABRIC": DENSITY_MAP.get(MAT_FABRIC, 650.0),
            "MAT_JELLY": DENSITY_MAP.get(MAT_JELLY, 1060.0),
            "MAT_GLASS": DENSITY_MAP.get(MAT_GLASS, 2500.0),
            "MAT_LEAD": DENSITY_MAP.get(MAT_LEAD, 11340.0),
            "MAT_BONE": DENSITY_MAP.get(MAT_BONE, 1900.0),
            "MAT_WOOD": DENSITY_MAP.get(MAT_WOOD, 750.0),
            "MAT_ICE": DENSITY_MAP.get(MAT_ICE, 917.0),
        }
        sel_mass_kg = 0.0
        for idx_p, p in enumerate(self.config.get("plates", [])):
            h = float(p.get("height", 600.0)) / 1000.0
            w = float(p.get("width", 500.0)) / 1000.0
            area_m2 = h * w
            max_face_area = max(max_face_area, area_m2)
            t = sum(float(l.get("thickness", 50.0)) for l in p.get("layers", [])) / 1000.0
            pts = int((h / sp) * (w / sp) * (t / sp))
            total_pts += pts
            p_kg = 0.0
            for l in p.get("layers", []):
                rho_l = mat_rho_str.get(str(l.get("material", "MAT_RHA")), 7850.0)
                p_kg += area_m2 * (float(l.get("thickness", 0.0)) / 1000.0) * rho_l
            total_mass_kg += p_kg
            if idx_p == self.selected_plate_idx:
                sel_mass_kg = p_kg
        areal_kg_m2 = total_mass_kg / max_face_area
        if hasattr(self, "lbl_armor_weight"):
            self.lbl_armor_weight.config(
                text=f"⚖️ Total Armor: {total_mass_kg:.1f} kg  |  Selected: {sel_mass_kg:.1f} kg  |  Areal: {areal_kg_m2:.0f} kg/m²"
            )

        # Add projectile particle estimate
        for pr in self.config.get("projectiles", []):
            ptype = str(pr.get("type", "APFSDS")).upper()
            cal_mm = float(pr.get("calibre", 120.0))
            if "APFSDS" in ptype:
                l_m, d_r, _, _ = compute_apfsds_geometry(cal_mm, pr.get("length"), pr.get("name", ""))
                p_sp = min(sp, max(0.0016, d_r / 4.2))
                vol_est = math.pi * (d_r ** 2) * l_m * 1.15
                total_pts += int(vol_est / (p_sp ** 3))
            else:
                total_pts += int(800 * (0.008 / sp)**3)

        if total_pts < 25000:
            fps_text = "60+ FPS (Ultra Smooth Realtime)"
        elif total_pts < 80000:
            fps_text = "35-55 FPS (Smooth High Fidelity)"
        elif total_pts < 300000:
            fps_text = "15-30 FPS (Heavy GPU Accelerated)"
        else:
            fps_text = "5-15 FPS (Ultra-Dense Research Simulation)"

        self.lbl_budget.config(
            text=f"Spacing Resolution:    {sp*1000:.1f} mm\n"
                 f"Estimated Particles:   ~{total_pts:,} particles\n"
                 f"Expected Performance:  {fps_text}\n"
                 f"Preset:                {self.resolution_preset.upper()}"
        )

    # -----------------------------------------------------------------------
    # Arena Domain Tab
    # -----------------------------------------------------------------------
    def _build_arena_tab(self):
        p = self._create_scrollable_container(self.tab_arena)

        sec_arena = CollapsibleSection(p, title="🌐 3D Physical Simulation Domain (Arena)", collapsed=False)
        sec_arena.pack(fill=tk.X, padx=6, pady=6)
        card = sec_arena.body

        desc = (
            "Configure the 3D MPM simulation arena dimensions.\n"
            "All armor plates and ammunition flight paths must fit inside this volume.\n"
            "The domain boundary is drawn as a high-tech cyan wireframe cage in the viewport."
        )
        ttk.Label(card, text=desc, wraplength=440, foreground="#90A4AE").pack(anchor="w", pady=(4, 8))

        # Arena Dimensions Form Card
        af = ttk.Frame(card, style="CardInner.TFrame")
        af.pack(fill=tk.X, pady=4)

        ttk.Label(af, text="Arena Width (X) [m]:", font=("Segoe UI", 9, "bold")).grid(row=0, column=0, sticky="w", padx=4, pady=3)
        self.ent_arena_w = tk.Entry(af, width=8, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_arena_w.grid(row=0, column=1, sticky="w", padx=4, pady=3)

        ttk.Label(af, text="Arena Height (Y) [m]:", font=("Segoe UI", 9, "bold")).grid(row=0, column=2, sticky="w", padx=4, pady=3)
        self.ent_arena_h = tk.Entry(af, width=8, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_arena_h.grid(row=0, column=3, sticky="w", padx=4, pady=3)

        ttk.Label(af, text="Arena Depth (Z) [m]:", font=("Segoe UI", 9, "bold")).grid(row=1, column=0, sticky="w", padx=4, pady=3)
        self.ent_arena_d = tk.Entry(af, width=8, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_arena_d.grid(row=1, column=1, sticky="w", padx=4, pady=3)

        # Target Origin Offset
        ttk.Label(af, text="Target Focal Point X [m]:").grid(row=2, column=0, sticky="w", padx=4, pady=3)
        self.ent_arena_tx = tk.Entry(af, width=8, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_arena_tx.grid(row=2, column=1, sticky="w", padx=4, pady=3)

        ttk.Label(af, text="Target Focal Point Y [m]:").grid(row=2, column=2, sticky="w", padx=4, pady=3)
        self.ent_arena_ty = tk.Entry(af, width=8, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_arena_ty.grid(row=2, column=3, sticky="w", padx=4, pady=3)

        ttk.Label(af, text="Target Focal Point Z [m]:").grid(row=3, column=0, sticky="w", padx=4, pady=3)
        self.ent_arena_tz = tk.Entry(af, width=8, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        self.ent_arena_tz.grid(row=3, column=1, sticky="w", padx=4, pady=3)

        # Live interaction bindings
        for ent in [self.ent_arena_w, self.ent_arena_h, self.ent_arena_d,
                    self.ent_arena_tx, self.ent_arena_ty, self.ent_arena_tz]:
            ent.bind("<KeyRelease>", self._on_arena_field_changed)

        # Quick Arena Presets
        ttk.Label(card, text="Quick Domain Sizing Presets:", style="Header.TLabel").pack(anchor="w", pady=(12, 4))
        btn_presets = ttk.Frame(card, style="CardInner.TFrame")
        btn_presets.pack(fill=tk.X, pady=2)

        presets = [
            ("Standard Arena (1.8m x 1.0m x 0.8m)", 1.8, 1.0, 0.8),
            ("Large Arena (2.5m x 1.4m x 1.0m)", 2.5, 1.4, 1.0),
            ("Extra Large Arena (3.2m x 1.8m x 1.2m)", 3.2, 1.8, 1.2),
            ("Long-Range Arena (4.0m x 1.5m x 1.0m)", 4.0, 1.5, 1.0)
        ]
        for label, w, h, d in presets:
            ttk.Button(btn_presets, text=label, command=lambda _w=w, _h=h, _d=d: self._set_arena_preset(_w, _h, _d)).pack(anchor="w", pady=2)

        self.lbl_arena_info = ttk.Label(card, text="", foreground="#80D8FF", font=("Segoe UI", 8, "italic"))
        self.lbl_arena_info.pack(anchor="w", pady=(8, 0))

    def _set_arena_preset(self, w, h, d, tx=None, ty=None, tz=None):
        self.ent_arena_w.delete(0, tk.END)
        self.ent_arena_w.insert(0, str(w))
        self.ent_arena_h.delete(0, tk.END)
        self.ent_arena_h.insert(0, str(h))
        self.ent_arena_d.delete(0, tk.END)
        self.ent_arena_d.insert(0, str(d))
        self.ent_arena_tx.delete(0, tk.END)
        self.ent_arena_tx.insert(0, str(tx if tx is not None else round(w / 2.0, 2)))
        self.ent_arena_ty.delete(0, tk.END)
        self.ent_arena_ty.insert(0, str(ty if ty is not None else round(h / 2.0, 2)))
        self.ent_arena_tz.delete(0, tk.END)
        self.ent_arena_tz.insert(0, str(tz if tz is not None else round(d / 2.0, 2)))
        self._on_arena_field_changed()

    def _on_arena_field_changed(self, event=None):
        try:
            arena = self.config.setdefault("arena", {})
            w = float(self.ent_arena_w.get() or 1.8)
            h = float(self.ent_arena_h.get() or 1.0)
            d = float(self.ent_arena_d.get() or 0.8)
            arena["width_m"] = w
            arena["height_m"] = h
            arena["depth_m"] = d
            tx_s = self.ent_arena_tx.get().strip()
            arena["target_x_m"] = float(tx_s) if tx_s else round(w / 2.0, 2)
            ty_s = self.ent_arena_ty.get().strip()
            arena["target_y_m"] = float(ty_s) if ty_s else round(h / 2.0, 2)
            tz_s = self.ent_arena_tz.get().strip()
            arena["target_z_m"] = float(tz_s) if tz_s else round(d / 2.0, 2)
            if hasattr(self, 'lbl_arena_info'):
                self.lbl_arena_info.config(text=f"Domain Volume: {w*h*d:.2f} m³ | Dimensions: {w*1000:.0f} x {h*1000:.0f} x {d*1000:.0f} mm")
            self.draw_viewport()
        except ValueError:
            pass


    # -----------------------------------------------------------------------
    # 3D Viewport CAD Canvas
    # -----------------------------------------------------------------------
    def _build_viewport(self, parent):
        top_ctrl = tk.Frame(parent, bg="#161F30", height=42)
        top_ctrl.pack(fill=tk.X, side=tk.TOP, padx=6, pady=6)

        ttk.Label(top_ctrl, text="View:").pack(side=tk.LEFT, padx=(6, 4))
        ttk.Button(top_ctrl, text="🎥 3D Orbit", command=lambda: self.set_view_mode("3d")).pack(side=tk.LEFT, padx=2)
        ttk.Button(top_ctrl, text="Side (XY)", command=lambda: self.set_view_mode("xy")).pack(side=tk.LEFT, padx=2)
        ttk.Button(top_ctrl, text="Top (XZ)", command=lambda: self.set_view_mode("xz")).pack(side=tk.LEFT, padx=2)
        ttk.Button(top_ctrl, text="Front (YZ)", command=lambda: self.set_view_mode("yz")).pack(side=tk.LEFT, padx=2)

        ttk.Button(top_ctrl, text="🎯 Reset Tilt & Zoom", command=self.center_view).pack(side=tk.LEFT, padx=6)
        ttk.Button(top_ctrl, text="📐 Reset Tilt (0°)", command=self.reset_tilt_only).pack(side=tk.LEFT, padx=2)
        ttk.Button(top_ctrl, text="🔍 Reset Zoom", command=self.reset_zoom_only).pack(side=tk.LEFT, padx=2)

        self.btn_cutaway = ttk.Button(top_ctrl, text="🔪 Cutaway: ON", command=self.toggle_cutaway)
        self.btn_cutaway.pack(side=tk.RIGHT, padx=6)

        # Main interactive drawing canvas
        self.canvas = tk.Canvas(parent, bg="#080C14", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=6, pady=(0, 6))

        self.canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.canvas.bind("<ButtonPress-3>", self._on_canvas_right_press)
        self.canvas.bind("<B3-Motion>", self._on_canvas_right_drag)
        self.canvas.bind("<MouseWheel>", self._on_canvas_wheel)
        self.canvas.bind("<Configure>", lambda e: self.draw_viewport())

    def _toggle_light_theme(self):
        self.light_theme = not self.light_theme
        if hasattr(self, "btn_theme"):
            self.btn_theme.config(text=("🌙 Dark" if self.light_theme else "☀️ Sky"))
        if hasattr(self, "canvas"):
            self.canvas.configure(bg="#A8D5F7" if self.light_theme else "#080C14")
        if hasattr(self, "draw_viewport"):
            self.draw_viewport()

    def center_view(self):
        """Resets camera tilt (0°), orbit, pan, and zoom to default center."""
        self.cam_azimuth = 42.0
        self.cam_elevation = 0.0
        self.cam_pan_x = 0.0
        self.cam_pan_y = 20.0
        self.cam_scale = 380.0
        self.draw_viewport()

    def reset_tilt_only(self):
        """Resets camera tilt (elevation) angle to 0°."""
        self.cam_elevation = 0.0
        self.draw_viewport()

    def reset_zoom_only(self):
        """Resets camera zoom and pan to default 100%."""
        self.cam_scale = 380.0
        self.cam_pan_x = 0.0
        self.cam_pan_y = 20.0
        self.draw_viewport()

    def set_view_mode(self, mode):
        self.view_mode = mode
        if mode == "xy":
            self.cam_azimuth = 0.0
            self.cam_elevation = 0.0
        elif mode == "xz":
            self.cam_azimuth = 0.0
            self.cam_elevation = 90.0
        elif mode == "yz":
            self.cam_azimuth = 90.0
            self.cam_elevation = 0.0
        elif mode == "3d":
            self.cam_azimuth = 42.0
            self.cam_elevation = 0.0
        self.draw_viewport()

    def toggle_cutaway(self):
        self.cutaway_active = not self.cutaway_active
        self.btn_cutaway.config(text=f"🔪 Cutaway: {'ON' if self.cutaway_active else 'OFF'}")
        self.draw_viewport()

    def _on_canvas_press(self, event):
        ctrl_held = (event.state & 0x0004) != 0
        self.mouse_drag["active"] = True
        self.mouse_drag["x"] = event.x
        self.mouse_drag["y"] = event.y
        self.mouse_drag["button"] = 3 if ctrl_held else 1

    def _on_canvas_right_press(self, event):
        self.mouse_drag["active"] = True
        self.mouse_drag["x"] = event.x
        self.mouse_drag["y"] = event.y
        self.mouse_drag["button"] = 3

    def _on_canvas_drag(self, event):
        if not self.mouse_drag["active"]:
            return
        dx = event.x - self.mouse_drag["x"]
        dy = event.y - self.mouse_drag["y"]
        self.mouse_drag["x"] = event.x
        self.mouse_drag["y"] = event.y

        ctrl_held = (event.state & 0x0004) != 0
        if self.view_mode == "3d" and not ctrl_held and self.mouse_drag.get("button") != 3:
            self.cam_azimuth = (self.cam_azimuth - dx * 0.5) % 360.0
            self.cam_elevation = max(-89.0, min(89.0, self.cam_elevation + dy * 0.4))
        else:
            self.cam_pan_x += dx
            self.cam_pan_y += dy
        self.draw_viewport()

    def _on_canvas_right_drag(self, event):
        if not self.mouse_drag["active"]:
            return
        dx = event.x - self.mouse_drag["x"]
        dy = event.y - self.mouse_drag["y"]
        self.mouse_drag["x"] = event.x
        self.mouse_drag["y"] = event.y
        self.cam_pan_x += dx
        self.cam_pan_y += dy
        self.draw_viewport()

    def _on_canvas_release(self, event):
        self.mouse_drag["active"] = False

    def _on_canvas_wheel(self, event):
        factor = 1.12 if event.delta > 0 else 0.88
        self.cam_scale = max(80.0, min(1800.0, self.cam_scale * factor))
        self.draw_viewport()

    # -----------------------------------------------------------------------
    # 3D Viewport Solid Face Depth Shading Engine
    # -----------------------------------------------------------------------
    def draw_viewport(self):
        self._schedule_history_snapshot()
        self.canvas.delete("all")
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 50 or ch < 50:
            return

        cx = cw / 2.0 + self.cam_pan_x
        cy = ch / 2.0 + self.cam_pan_y

        rot_cam = rotation_matrix_3d(self.cam_elevation, self.cam_azimuth, 0.0)

        def project_3d(pt_m):
            p_rot = rot_cam @ pt_m
            sx = cx + p_rot[0] * self.cam_scale
            sy = cy - p_rot[1] * self.cam_scale
            depth = p_rot[2]
            return sx, sy, depth

        # 1. Physical Arena Domain & Coordinate Framing
        arena = self.config.get("arena", {})
        lx = float(arena.get("width_m", 1.8))
        ly = float(arena.get("height_m", 1.0))
        lz = float(arena.get("depth_m", 0.8))
        target_x = float(arena.get("target_x_m", lx / 2.0))
        target_y = float(arena.get("target_y_m", ly / 2.0))
        target_z = float(arena.get("target_z_m", lz / 2.0))

        # CAD coordinates relative to simulation focal target_pos (0, 0, 0)
        x_min = -target_x
        x_max = lx - target_x
        y_min = -target_y
        y_max = ly - target_y
        z_min = -target_z
        z_max = lz - target_z

        # Exact 3D rotated bounding-box out-of-bounds checking across plates and projectiles
        out_of_bounds = False
        oob_items = []
        oob_tol = 1e-4  # 0.1 mm floating-point tolerance
        plates = self.config.get("plates", [])
        for p in plates:
            px = float(p.get("x", 0.0)) / 1000.0
            py = float(p.get("y", 0.0)) / 1000.0
            pz = float(p.get("z", 0.0)) / 1000.0
            layers_p = p.get("layers", [])
            t_mm = sum(float(l.get("thickness", 50.0)) for l in layers_p) if layers_p else float(p.get("thickness", 100.0))
            hx = max(0.005, t_mm / 2000.0)
            hy = max(0.005, float(p.get("height", 600.0)) / 2000.0)
            hz = max(0.005, float(p.get("width", 500.0)) / 2000.0)
            rot_bb = rotation_matrix_3d(float(p.get("pitch", 0.0)), float(p.get("yaw", 0.0)), float(p.get("roll", 0.0)))
            corners = np.array([
                [-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, -hz], [-hx, hy, hz],
                [ hx, -hy, -hz], [ hx, -hy, hz], [ hx, hy, -hz], [ hx, hy, hz],
            ], dtype=np.float32) @ rot_bb.T + np.array([px, py, pz], dtype=np.float32)
            over_x = max(0.0, x_min - float(np.min(corners[:, 0])), float(np.max(corners[:, 0])) - x_max)
            over_y = max(0.0, y_min - float(np.min(corners[:, 1])), float(np.max(corners[:, 1])) - y_max)
            over_z = max(0.0, z_min - float(np.min(corners[:, 2])), float(np.max(corners[:, 2])) - z_max)
            axes_over = []
            if over_x > oob_tol:
                axes_over.append(f"X+{over_x * 1000.0:.0f}mm")
            if over_y > oob_tol:
                axes_over.append(f"Y+{over_y * 1000.0:.0f}mm")
            if over_z > oob_tol:
                axes_over.append(f"Z+{over_z * 1000.0:.0f}mm")
            if axes_over:
                out_of_bounds = True
                oob_items.append(f"{p.get('name', 'Plate')} ({', '.join(axes_over)})")

        projs = self.config.get("projectiles", [])
        for pr in projs:
            if not pr.get("enabled", True):
                continue
            pr_x = float(pr.get("x", -500.0)) / 1000.0
            pr_y = float(pr.get("y", 0.0)) / 1000.0
            pr_z = float(pr.get("z", 0.0)) / 1000.0
            cal_r = float(pr.get("calibre", 75.0)) / 2000.0
            len_m = float(pr.get("length", float(pr.get("calibre", 75.0)) * 3.0)) / 1000.0
            over_x = max(0.0, x_min - (pr_x - len_m), pr_x - x_max)
            over_y = max(0.0, y_min - (pr_y - cal_r), (pr_y + cal_r) - y_max)
            over_z = max(0.0, z_min - (pr_z - cal_r), (pr_z + cal_r) - z_max)
            axes_over = []
            if over_x > oob_tol:
                axes_over.append(f"X+{over_x * 1000.0:.0f}mm")
            if over_y > oob_tol:
                axes_over.append(f"Y+{over_y * 1000.0:.0f}mm")
            if over_z > oob_tol:
                axes_over.append(f"Z+{over_z * 1000.0:.0f}mm")
            if axes_over:
                out_of_bounds = True
                oob_items.append(f"{pr.get('name', 'Round')} ({', '.join(axes_over)})")

        # Perspective Metric Grid Floor at domain bottom y_min
        floor_y = y_min
        for gx in np.linspace(x_min, x_max, 9):
            p1 = project_3d(np.array([gx, floor_y, z_min]))
            p2 = project_3d(np.array([gx, floor_y, z_max]))
            self.canvas.create_line(p1[0], p1[1], p2[0], p2[1], fill="#131C2E", width=1)

        for gz in np.linspace(z_min, z_max, 7):
            p1 = project_3d(np.array([x_min, floor_y, gz]))
            p2 = project_3d(np.array([x_max, floor_y, gz]))
            self.canvas.create_line(p1[0], p1[1], p2[0], p2[1], fill="#131C2E", width=1)

        # 3D Domain Boundary Constraint Wireframe Cage
        cage_color = "#FF7043" if out_of_bounds else "#00BCD4"
        cage_corners = [
            np.array([x_min, y_min, z_min]),  # 0
            np.array([x_max, y_min, z_min]),  # 1
            np.array([x_max, y_max, z_min]),  # 2
            np.array([x_min, y_max, z_min]),  # 3
            np.array([x_min, y_min, z_max]),  # 4
            np.array([x_max, y_min, z_max]),  # 5
            np.array([x_max, y_max, z_max]),  # 6
            np.array([x_min, y_max, z_max]),  # 7
        ]
        cp = [project_3d(c) for c in cage_corners]

        cage_edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),  # Back box
            (4, 5), (5, 6), (6, 7), (7, 4),  # Front box
            (0, 4), (1, 5), (2, 6), (3, 7)   # Struts
        ]
        for i1, i2 in cage_edges:
            self.canvas.create_line(cp[i1][0], cp[i1][1], cp[i2][0], cp[i2][1],
                                    fill=cage_color, dash=(6, 4), width=1)

        for pt in cp:
            self.canvas.create_rectangle(pt[0] - 2, pt[1] - 2, pt[0] + 2, pt[1] + 2,
                                         outline=cage_color, fill="#161F30")

        # Simulation Target Focal Point Marker at (0, 0, 0)
        p_t = project_3d(np.array([0.0, 0.0, 0.0]))
        tx_2d, ty_2d = p_t[0], p_t[1]
        self.canvas.create_oval(tx_2d - 5, ty_2d - 5, tx_2d + 5, ty_2d + 5, outline="#FFD54F", width=1)
        self.canvas.create_line(tx_2d - 9, ty_2d, tx_2d + 9, ty_2d, fill="#FFD54F", width=1)
        self.canvas.create_line(tx_2d, ty_2d - 9, tx_2d, ty_2d + 9, fill="#FFD54F", width=1)

        # 2. Collect 3D Polygonal Faces for Depth Sorting (Painter's Algorithm)
        render_polys = []

        for p_idx, p in enumerate(plates):
            px = float(p.get("x", 0.0)) / 1000.0
            py = float(p.get("y", 0.0)) / 1000.0
            pz = float(p.get("z", 0.0)) / 1000.0
            pitch = float(p.get("pitch", 0.0))
            yaw = float(p.get("yaw", 0.0))
            roll = float(p.get("roll", 0.0))
            rot_p = rotation_matrix_3d(pitch, yaw, roll)
            is_sel = (p_idx == self.selected_plate_idx)
            base = np.array([px, py, pz], dtype=np.float32)

            # Check if this is an imported 3D mesh CAD plate
            mesh_tris = p.get("_mesh_tris", None)
            if mesh_tris is None and p.get("mesh_file"):
                mpath = str(p.get("mesh_file"))
                if not os.path.exists(mpath):
                    base_d = os.path.dirname(os.path.abspath(__file__))
                    for d_cand in (base_d, os.path.join(base_d, "presets"), os.path.join(base_d, "presets", "armor"), os.path.join(base_d, "models")):
                        cand = os.path.join(d_cand, os.path.basename(mpath))
                        if os.path.exists(cand):
                            mpath = cand
                            break
                if os.path.exists(mpath):
                    try:
                        norm_tris, _ = parse_3d_model_file(
                            mpath,
                            scale_multiplier=p.get("mesh_scale", None),
                            align_vehicle=p.get("align_vehicle", None),
                        )
                        p["_mesh_tris"] = norm_tris
                        mesh_tris = norm_tris
                    except Exception:
                        pass

            if mesh_tris is not None and len(mesh_tris) > 0:
                layers = p.get("layers", [])
                primary_mat = layers[0].get("material", "MAT_RHA") if layers else "MAT_RHA"
                c_set = MAT_FACE_COLORS.get(primary_mat, MAT_FACE_COLORS["MAT_RHA"])
                light_dir = np.array([0.45, 0.70, 0.55], dtype=np.float32)
                light_dir /= np.linalg.norm(light_dir)

                for tri in mesh_tris:
                    v_world = [base + rot_p @ pt for pt in tri]
                    e1 = v_world[1] - v_world[0]
                    e2 = v_world[2] - v_world[0]
                    n = np.cross(e1, e2)
                    norm_len = np.linalg.norm(n)
                    if norm_len > 1e-6:
                        n /= norm_len
                    else:
                        n = np.array([0.0, 1.0, 0.0])
                    d_diff = max(0.0, float(np.dot(n, light_dir)))
                    f_shade = min(1.35, max(0.55, 0.55 + 0.65 * d_diff))
                    tri_col = shade_hex_color(c_set["hi" if d_diff > 0.5 else "base"], f_shade)

                    proj_pts = [project_3d(v) for v in v_world]
                    avg_depth = sum(pt[2] for pt in proj_pts) / 3.0
                    pts_2d = [(pt[0], pt[1]) for pt in proj_pts]
                    render_polys.append((avg_depth, pts_2d, tri_col, "#00E5FF" if is_sel else "#1E293B", 2 if is_sel else 1))
            elif str(p.get("shape", p.get("type", "box"))).lower() in (
                "tiger2_p_turret", "saukopf_mantlet", "is3_pike_nose", "is3_lower_glacis",
                "is5_pike_nose", "is5_lower_glacis", "cast_turret_dome", "is3_full_turret_dome", "is3_hull_roof"
            ):
                shape_type = str(p.get("shape", p.get("type", "box"))).lower()
                height = float(p.get("height", 600.0)) / 1000.0
                width = float(p.get("width", 500.0)) / 1000.0
                layers = p.get("layers", [])
                total_thick = sum(float(l.get("thickness", 0.0)) for l in layers) / 1000.0

                is_full_dome = (shape_type == "is3_full_turret_dome")
                ny_sub = 16
                nz_sub = (14 if self.cutaway_active else 28) if is_full_dome else (6 if self.cutaway_active else 12)
                uz_start = 0.0 if self.cutaway_active else -0.5
                uz_vals = np.linspace(uz_start, 0.5, nz_sub + 1)
                uy_vals = np.linspace(-0.5, 0.5, ny_sub + 1)

                grid_mid = np.zeros((ny_sub + 1, nz_sub + 1, 3), dtype=np.float32)
                grid_nrm = np.zeros((ny_sub + 1, nz_sub + 1, 3), dtype=np.float32)
                for jy, uy in enumerate(uy_vals):
                    for kz, uz in enumerate(uz_vals):
                        pm, nv = eval_curved_plate_surface(shape_type, float(uy), float(uz), height, width)
                        grid_mid[jy, kz] = pm
                        grid_nrm[jy, kz] = nv

                light_dir = np.array([-0.55, 0.65, 0.45], dtype=np.float32)
                light_dir /= np.linalg.norm(light_dir)
                b_col = "#00E5FF" if is_sel else "#1E293B"

                is_inward_extrude = shape_type in (
                    "is3_full_turret_dome", "is3_pike_nose", "is3_lower_glacis",
                    "is5_pike_nose", "is5_lower_glacis", "is3_hull_roof"
                )
                curr_x = 0.0 if is_inward_extrude else (-total_thick / 2.0)
                for l_idx, lyr in enumerate(layers):
                    thk = float(lyr.get("thickness", 50.0)) / 1000.0
                    mat_str = lyr.get("material", "MAT_RHA")
                    c_set = MAT_FACE_COLORS.get(mat_str, MAT_FACE_COLORS["MAT_RHA"])
                    dx0 = curr_x
                    dx1 = curr_x + thk

                    # Front & Back curved surfaces
                    for jy in range(ny_sub):
                        for kz in range(nz_sub):
                            n_avg = rot_p @ (-grid_nrm[jy, kz])
                            d_diff = max(0.0, float(np.dot(n_avg, light_dir)))
                            f_col = shade_hex_color(c_set["hi"], 0.62 + 0.55 * d_diff)
                            bk_col = shade_hex_color(c_set["shadow"], 0.78)

                            # Front strike face quad
                            vf = [
                                base + rot_p @ (grid_mid[jy, kz] + dx0 * grid_nrm[jy, kz]),
                                base + rot_p @ (grid_mid[jy + 1, kz] + dx0 * grid_nrm[jy + 1, kz]),
                                base + rot_p @ (grid_mid[jy + 1, kz + 1] + dx0 * grid_nrm[jy + 1, kz + 1]),
                                base + rot_p @ (grid_mid[jy, kz + 1] + dx0 * grid_nrm[jy, kz + 1]),
                            ]
                            pf = [project_3d(v) for v in vf]
                            render_polys.append((sum(q[2] for q in pf) / 4.0, [(q[0], q[1]) for q in pf], f_col, b_col, 1))

                            # Back face quad
                            vb = [
                                base + rot_p @ (grid_mid[jy, kz] + dx1 * grid_nrm[jy, kz]),
                                base + rot_p @ (grid_mid[jy, kz + 1] + dx1 * grid_nrm[jy, kz + 1]),
                                base + rot_p @ (grid_mid[jy + 1, kz + 1] + dx1 * grid_nrm[jy + 1, kz + 1]),
                                base + rot_p @ (grid_mid[jy + 1, kz] + dx1 * grid_nrm[jy + 1, kz]),
                            ]
                            pb = [project_3d(v) for v in vb]
                            render_polys.append((sum(q[2] for q in pb) / 4.0, [(q[0], q[1]) for q in pb], bk_col, b_col, 1))

                    # Left (Cutaway cross-section at uz_start) & Right (uz = +0.5) side strips
                    for kz_edge, col_key in [(0, "base"), (nz_sub, "base")]:
                        s_col = c_set[col_key]
                        out_edge = "#00E5FF" if (is_sel and kz_edge == 0) else b_col
                        w_edge = 2 if (is_sel and kz_edge == 0) else 1
                        for jy in range(ny_sub):
                            vs = [
                                base + rot_p @ (grid_mid[jy, kz_edge] + dx0 * grid_nrm[jy, kz_edge]),
                                base + rot_p @ (grid_mid[jy, kz_edge] + dx1 * grid_nrm[jy, kz_edge]),
                                base + rot_p @ (grid_mid[jy + 1, kz_edge] + dx1 * grid_nrm[jy + 1, kz_edge]),
                                base + rot_p @ (grid_mid[jy + 1, kz_edge] + dx0 * grid_nrm[jy + 1, kz_edge]),
                            ]
                            ps = [project_3d(v) for v in vs]
                            render_polys.append((sum(q[2] for q in ps) / 4.0, [(q[0], q[1]) for q in ps], s_col, out_edge, w_edge))

                    # Top (jy = ny_sub) & Bottom (jy = 0) thickness rim strips
                    for jy_edge, col_key in [(0, "shadow"), (ny_sub, "hi")]:
                        r_col = c_set[col_key]
                        for kz in range(nz_sub):
                            vr = [
                                base + rot_p @ (grid_mid[jy_edge, kz] + dx0 * grid_nrm[jy_edge, kz]),
                                base + rot_p @ (grid_mid[jy_edge, kz] + dx1 * grid_nrm[jy_edge, kz]),
                                base + rot_p @ (grid_mid[jy_edge, kz + 1] + dx1 * grid_nrm[jy_edge, kz + 1]),
                                base + rot_p @ (grid_mid[jy_edge, kz + 1] + dx0 * grid_nrm[jy_edge, kz + 1]),
                            ]
                            pr_pts = [project_3d(v) for v in vr]
                            render_polys.append((sum(q[2] for q in pr_pts) / 4.0, [(q[0], q[1]) for q in pr_pts], r_col, b_col, 1))

                    curr_x += thk
            else:
                height = float(p.get("height", 600.0)) / 1000.0
                width = float(p.get("width", 500.0)) / 1000.0
                layers = p.get("layers", [])
                total_thick = sum(float(l.get("thickness", 0.0)) for l in layers) / 1000.0

                curr_x = -total_thick / 2.0
                for l_idx, lyr in enumerate(layers):
                    thk = float(lyr.get("thickness", 50.0)) / 1000.0
                    mat_str = lyr.get("material", "MAT_RHA")
                    c_set = MAT_FACE_COLORS.get(mat_str, MAT_FACE_COLORS["MAT_RHA"])

                    dx0 = curr_x
                    dx1 = curr_x + thk
                    dy0 = -height / 2.0
                    dy1 = height / 2.0

                    # Cutaway mode: slice open front half of width to reveal interior layers
                    dz0 = 0.0 if self.cutaway_active else -width / 2.0
                    dz1 = width / 2.0

                    c_box = [
                        np.array([dx0, dy0, dz0]), np.array([dx1, dy0, dz0]),
                        np.array([dx1, dy1, dz0]), np.array([dx0, dy1, dz0]),
                        np.array([dx0, dy0, dz1]), np.array([dx1, dy0, dz1]),
                        np.array([dx1, dy1, dz1]), np.array([dx0, dy1, dz1]),
                    ]

                    w_pts = [base + rot_p @ c for c in c_box]
                    proj_pts = [project_3d(pt) for pt in w_pts]

                    # 6 Faces per layer
                    faces_def = [
                        ([0, 1, 2, 3], c_set["hi"], 1.1),      # Front Strike Face
                        ([4, 7, 6, 5], c_set["shadow"], 0.8),  # Back Face
                        ([0, 4, 5, 1], c_set["shadow"], 0.7),  # Bottom
                        ([3, 2, 6, 7], c_set["hi"], 1.2),      # Top
                        ([0, 3, 7, 4], c_set["base"], 1.0),    # Left / Cutaway section
                        ([1, 5, 6, 2], c_set["base"], 0.9),    # Right
                    ]

                    for f_indices, f_col, shade in faces_def:
                        pts_2d = [(proj_pts[k][0], proj_pts[k][1]) for k in f_indices]
                        avg_depth = sum(proj_pts[k][2] for k in f_indices) / len(f_indices)
                        render_polys.append((avg_depth, pts_2d, f_col, "#00E5FF" if is_sel else "#1E293B", 2 if is_sel else 1))

                    curr_x += thk

        # 3. Collect Authentic 3D Projectile Meshes & Overlays
        proj_overlays = []
        for pr_idx, pr in enumerate(projs):
            if not pr.get("enabled", True):
                continue
            is_pr_sel = (pr_idx == self.selected_proj_idx)
            p_polys, p_ov = generate_3d_shell_mesh(pr, is_pr_sel, self.cutaway_active, rot_cam, project_3d)
            render_polys.extend(p_polys)
            if p_ov:
                proj_overlays.append(p_ov)

        # 4. Sort from farthest to nearest (Painter's algorithm for plates + projectiles)
        render_polys.sort(key=lambda item: item[0])

        for item in render_polys:
            if len(item) == 5:
                depth, pts_2d, col, border_col, out_w = item
            else:
                depth, pts_2d, col, is_sel = item
                border_col = "#00E5FF" if is_sel else "#1E293B"
                out_w = 2 if is_sel else 1
            flat = [c for pt in pts_2d for c in pt]
            self.canvas.create_polygon(flat, fill=col, outline=border_col, width=out_w)

        # 5. Render Laser Trajectory Impact Paths & Military HUD Annotations
        for ov in proj_overlays:
            # Dashed laser impact projection line
            ll = ov["laser_line"]
            self.canvas.create_line(ll[0], ll[1], ll[2], ll[3], fill="#FFD54F", dash=(4, 4), width=1)

            tx, ty = ov["tip_pos"]
            is_s = ov["is_selected"]
            if is_s:
                # High-tech CAD targeting reticle
                self.canvas.create_oval(tx - 12, ty - 12, tx + 12, ty + 12, outline="#00E5FF", width=2)
                self.canvas.create_line(tx - 18, ty, tx + 18, ty, fill="#00E5FF", width=1)
                self.canvas.create_line(tx, ty - 18, tx, ty + 18, fill="#00E5FF", width=1)

            hud_txt = f"{ov['name']} [{ov['type']}] ({ov['speed']:.0f} m/s | ⌀{ov['calibre']:.0f}mm)"
            fg_col = "#00E5FF" if is_s else "#FFD54F"
            self.canvas.create_text(tx, ty - 22, text=hud_txt, fill=fg_col, font=("Segoe UI", 9, "bold"))

        # 6. Domain HUD Telemetry Badge, Live LOS Thickness Readout & Out-of-Bounds Warning (Top-Left)
        hud_domain_str = f"🌐 Arena Domain: {lx:.2f}m x {ly:.2f}m x {lz:.2f}m  ({lx*1000:.0f} x {ly*1000:.0f} x {lz*1000:.0f} mm)"
        self.canvas.create_rectangle(12, 12, 390, 36, fill="#0E1624", outline="#263238")
        self.canvas.create_text(20, 24, anchor="w", text=hud_domain_str, fill="#00E5FF", font=("Segoe UI", 9, "bold"))

        los_str = self._compute_live_los_summary()
        hud_y_next = 42
        if los_str:
            self.canvas.create_rectangle(12, hud_y_next, 520, hud_y_next + 24, fill="#0E1B2A", outline="#0288D1")
            self.canvas.create_text(20, hud_y_next + 12, anchor="w", text=los_str, fill="#69F0AE", font=("Segoe UI", 8, "bold"))
            hud_y_next += 30

        if out_of_bounds:
            oob_msg = f"⚠️ [OUT OF BOUNDS] {'; '.join(oob_items[:2])} — expand in 'Arena Domain' tab."
            box_w = max(510, min(cw - 24, 28 + len(oob_msg) * 7))
            self.canvas.create_rectangle(12, hud_y_next, 12 + box_w, hud_y_next + 24, fill="#3E1A1A", outline="#FF5722")
            self.canvas.create_text(20, hud_y_next + 12, anchor="w", text=oob_msg, fill="#FF8A65", font=("Segoe UI", 8, "bold"))

        # 7. 3D Coordinate Axis Compass (Bottom-Left)
        gizmo_cx, gizmo_cy = 50, ch - 50
        g_len = 35.0
        for axis_v, col, name in [
            (np.array([1.0, 0.0, 0.0]), "#FF5252", "X (Depth)"),
            (np.array([0.0, 1.0, 0.0]), "#69F0AE", "Y (Elev)"),
            (np.array([0.0, 0.0, 1.0]), "#448AFF", "Z (Width)")
        ]:
            v_proj = rot_cam @ axis_v
            ax_end = (gizmo_cx + v_proj[0] * g_len, gizmo_cy - v_proj[1] * g_len)
            self.canvas.create_line(gizmo_cx, gizmo_cy, ax_end[0], ax_end[1], fill=col, width=2, arrow=tk.LAST)
            self.canvas.create_text(ax_end[0]+6, ax_end[1], text=name[0], fill=col, font=("Segoe UI", 8, "bold"))

        # 8. Top-Right Material Layer Legend
        if plates and 0 <= self.selected_plate_idx < len(plates):
            p_sel = plates[self.selected_plate_idx]
            layers = p_sel.get("layers", [])
            leg_w = 210
            leg_x = cw - leg_w - 12
            leg_y = 16
            self.canvas.create_rectangle(leg_x - 10, leg_y - 6, cw - 12, leg_y + len(layers) * 20 + 8,
                                         fill="#0E1624", outline="#263238")
            self.canvas.create_text(leg_x, leg_y + 4, anchor="w", text="Composite Layers:", fill="#00E5FF", font=("Segoe UI", 8, "bold"))

            for l_idx, lyr in enumerate(layers):
                mat_str = lyr.get("material", "MAT_RHA")
                c_set = MAT_FACE_COLORS.get(mat_str, MAT_FACE_COLORS["MAT_RHA"])
                thk = lyr.get("thickness", 50.0)
                y_row = leg_y + 24 + l_idx * 18
                if lyr.get("face_hardened") or mat_str == "MAT_FHA":
                    disp_str = f"FHA ({int(lyr.get('case_depth', 0.3)*100)}%): {thk:.0f}mm"
                elif mat_str == "MAT_RHA":
                    disp_str = f"RHA: {thk:.0f}mm"
                else:
                    disp_str = f"{mat_str[4:]}: {thk:.0f}mm"
                self.canvas.create_rectangle(leg_x, y_row - 4, leg_x + 12, y_row + 6, fill=c_set["hi"], outline="#FFFFFF")
                self.canvas.create_text(leg_x + 18, y_row, anchor="w", text=disp_str, fill="#ECEFF1", font=("Segoe UI", 8))

        # Bottom Controls Hint
        hint = "Left-Drag: 3D Orbit  |  Right-Drag: Pan Canvas  |  Scroll: Zoom View  |  Click Presets for 1-Click Setups"
        self.canvas.create_text(cw / 2.0, ch - 16, text=hint, fill="#90A4AE", font=("Segoe UI", 8))


    # -----------------------------------------------------------------------
    # Plate & Layer Form Callbacks
    # -----------------------------------------------------------------------
    def _on_plate_selected(self, event=None):
        sel = self.plate_tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        self.selected_plate_idx = idx
        self._populate_plate_form(idx)
        self.draw_viewport()

    def _populate_plate_form(self, idx):
        plates = self.config.get("plates", [])
        if not (0 <= idx < len(plates)):
            return
        p = plates[idx]

        self.ent_plate_name.delete(0, tk.END)
        self.ent_plate_name.insert(0, p.get("name", "Plate"))
        self.ent_plate_height.delete(0, tk.END)
        self.ent_plate_height.insert(0, str(p.get("height", 600.0)))
        self.ent_plate_width.delete(0, tk.END)
        self.ent_plate_width.insert(0, str(p.get("width", 500.0)))

        self.ent_plate_pitch.delete(0, tk.END)
        self.ent_plate_pitch.insert(0, str(p.get("pitch", p.get("angle", 0.0))))
        self.ent_plate_yaw.delete(0, tk.END)
        self.ent_plate_yaw.insert(0, str(p.get("yaw", 0.0)))

        self.ent_plate_x.delete(0, tk.END)
        self.ent_plate_x.insert(0, str(p.get("x", 0.0)))
        self.ent_plate_y.delete(0, tk.END)
        self.ent_plate_y.insert(0, str(p.get("y", 0.0)))
        self.ent_plate_z.delete(0, tk.END)
        self.ent_plate_z.insert(0, str(p.get("z", 0.0)))

        layers = p.get("layers", [])
        total_thk = sum(float(l.get("thickness", 0.0)) for l in layers)
        self.ent_plate_thick.delete(0, tk.END)
        self.ent_plate_thick.insert(0, f"{total_thk:.1f}")

        primary_mat = layers[0].get("material", "MAT_RHA") if layers else "MAT_RHA"
        self.cbo_plate_primary_mat.set(primary_mat)
        if hasattr(self, "cbo_plate_shape"):
            self.cbo_plate_shape.set(str(p.get("shape", p.get("type", "box"))).lower())

        self.layer_tree.delete(*self.layer_tree.get_children())
        for l_idx, lyr in enumerate(layers):
            mat_key = lyr.get("material", "MAT_RHA")
            if lyr.get("face_hardened") or mat_key == "MAT_FHA":
                spec_tag = f"FHA ({int(lyr.get('case_depth', 0.25)*100)}%)"
            elif mat_key == "MAT_RHA":
                spec_tag = "Standard RHA"
            else:
                spec_tag = mat_key[4:]
            self.layer_tree.insert("", "end", iid=str(l_idx), text=str(l_idx+1),
                                   values=(mat_key, lyr.get("thickness", 50.0), spec_tag))

        if layers:
            self.selected_layer_idx = max(0, min(self.selected_layer_idx, len(layers) - 1))
            self.layer_tree.selection_set(str(self.selected_layer_idx))
            self._populate_layer_form(self.selected_layer_idx)

        self.update_particle_budget()

    def _populate_layer_form(self, l_idx):
        plates = self.config.get("plates", [])
        if not (0 <= self.selected_plate_idx < len(plates)):
            return
        layers = plates[self.selected_plate_idx].get("layers", [])
        if not (0 <= l_idx < len(layers)):
            return
        lyr = layers[l_idx]
        self.lbl_selected_layer_title.config(text=f"🛠️ Edit Selected Layer #{l_idx + 1}")
        mat = lyr.get("material", "MAT_RHA")
        self.cbo_layer_mat.set(mat)
        self.ent_layer_thick.delete(0, tk.END)
        self.ent_layer_thick.insert(0, str(lyr.get("thickness", 50.0)))
        self.var_layer_fha.set(bool(lyr.get("face_hardened", False)))
        self.ent_layer_case.delete(0, tk.END)
        self.ent_layer_case.insert(0, str(int(lyr.get("case_depth", 0.25) * 100)))

    def _on_layer_selected(self, event=None):
        sel = self.layer_tree.selection()
        if not sel:
            return
        self.selected_layer_idx = int(sel[0])
        self._populate_layer_form(self.selected_layer_idx)

    def _on_layer_field_changed(self, event=None):
        plates = self.config.get("plates", [])
        if not (0 <= self.selected_plate_idx < len(plates)):
            return
        layers = plates[self.selected_plate_idx].get("layers", [])
        if not (0 <= self.selected_layer_idx < len(layers)):
            return
        lyr = layers[self.selected_layer_idx]
        try:
            mat = self.cbo_layer_mat.get()
            thk_str = self.ent_layer_thick.get().strip()
            thk = float(thk_str) if thk_str else 50.0
            thk = max(1.0, thk)
            is_fha = bool(self.var_layer_fha.get())
            case_str = self.ent_layer_case.get().strip()
            case_pct = float(case_str) / 100.0 if case_str else 0.25
            case_depth = max(0.05, min(0.95, case_pct))

            lyr["material"] = mat
            lyr["thickness"] = thk
            lyr["face_hardened"] = is_fha
            lyr["case_depth"] = case_depth
            if "bhn" in lyr:
                del lyr["bhn"]

            if is_fha or mat == "MAT_FHA":
                spec_tag = f"FHA ({int(case_depth * 100)}%)"
            elif mat == "MAT_RHA":
                spec_tag = "Standard RHA"
            else:
                spec_tag = mat[4:]

            if self.layer_tree.exists(str(self.selected_layer_idx)):
                self.layer_tree.item(str(self.selected_layer_idx),
                                     values=(mat, thk, spec_tag))

            if self.selected_layer_idx == 0:
                self.cbo_plate_primary_mat.set(mat)

            total_thk = sum(float(l.get("thickness", 0.0)) for l in layers)
            self.ent_plate_thick.delete(0, tk.END)
            self.ent_plate_thick.insert(0, f"{total_thk:.1f}")
            p = plates[self.selected_plate_idx]
            if self.plate_tree.exists(str(self.selected_plate_idx)):
                self.plate_tree.item(str(self.selected_plate_idx), text=p.get("name", "Plate"),
                                     values=(p.get("height", 600.0), p.get("width", 500.0),
                                             p.get("pitch", p.get("angle", 0.0)), f"{total_thk:.1f}"))

            self.update_particle_budget()
            self.draw_viewport()
        except ValueError:
            pass


    def _nudge_layer_thick(self, delta):
        plates = self.config.get("plates", [])
        if not (0 <= self.selected_plate_idx < len(plates)):
            return
        layers = plates[self.selected_plate_idx].get("layers", [])
        if not (0 <= self.selected_layer_idx < len(layers)):
            return
        try:
            cur = float(self.ent_layer_thick.get() or layers[self.selected_layer_idx].get("thickness", 50.0))
        except ValueError:
            cur = 50.0
        new_thk = max(5.0, cur + delta)
        self.ent_layer_thick.delete(0, tk.END)
        self.ent_layer_thick.insert(0, f"{new_thk:.0f}")
        self._on_layer_field_changed()

    def _set_layer_mat_quick(self, mat_key):
        self.cbo_layer_mat.set(mat_key)
        if mat_key == "MAT_FHA":
            self.var_layer_fha.set(True)
        self._on_layer_field_changed()

    def _on_plate_thick_changed(self, event=None):
        try:
            val_str = self.ent_plate_thick.get().strip()
            if not val_str:
                return
            target_thk = float(val_str)
            if target_thk <= 0.0:
                return
            plates = self.config.get("plates", [])
            if not (0 <= self.selected_plate_idx < len(plates)):
                return
            layers = plates[self.selected_plate_idx].get("layers", [])
            if not layers:
                return
            cur_total = sum(float(l.get("thickness", 0.0)) for l in layers)
            if cur_total > 0.0 and len(layers) > 1:
                ratio = target_thk / cur_total
                for l in layers:
                    l["thickness"] = round(float(l.get("thickness", 0.0)) * ratio, 1)
            else:
                idx = self.selected_layer_idx if (0 <= self.selected_layer_idx < len(layers)) else 0
                layers[idx]["thickness"] = target_thk

            self._populate_plate_form(self.selected_plate_idx)
            self.draw_viewport()
        except ValueError:
            pass

    def _on_plate_primary_mat_changed(self, event=None):
        plates = self.config.get("plates", [])
        if not (0 <= self.selected_plate_idx < len(plates)):
            return
        layers = plates[self.selected_plate_idx].get("layers", [])
        new_mat = self.cbo_plate_primary_mat.get()
        if not layers:
            layers.append({"material": new_mat, "thickness": 100.0})
        else:
            target_idx = self.selected_layer_idx if (0 <= self.selected_layer_idx < len(layers)) else 0
            layers[target_idx]["material"] = new_mat
            if new_mat == "MAT_FHA":
                layers[target_idx]["face_hardened"] = True
                layers[target_idx]["case_depth"] = 0.30

        self._populate_plate_form(self.selected_plate_idx)
        self.draw_viewport()

    def _nudge_plate_local(self, d_normal_mm: float, d_along_slope_mm: float):
        """Moves the selected plate along its own local normal (d_normal_mm) and/or along its tilted slope (d_along_slope_mm)."""
        plates = self.config.get("plates", [])
        if not (0 <= self.selected_plate_idx < len(plates)):
            return
        p = plates[self.selected_plate_idx]
        pitch = float(p.get("pitch", p.get("angle", 0.0)))
        yaw = float(p.get("yaw", 0.0))
        roll = float(p.get("roll", 0.0))
        R = rotation_matrix_3d(pitch, yaw, roll)
        delta_world = R @ np.array([float(d_normal_mm), float(d_along_slope_mm), 0.0], dtype=np.float32)

        p["x"] = round(float(p.get("x", 0.0)) + float(delta_world[0]), 1)
        p["y"] = round(float(p.get("y", 0.0)) + float(delta_world[1]), 1)
        p["z"] = round(float(p.get("z", 0.0)) + float(delta_world[2]), 1)
        self._sync_plate_xyz_entries(p)
        self.draw_viewport()

    def _sync_plate_xyz_entries(self, p):
        for ent, key in ((self.ent_plate_x, "x"), (self.ent_plate_y, "y"), (self.ent_plate_z, "z")):
            ent.delete(0, tk.END)
            ent.insert(0, str(p.get(key, 0.0)))

    def _on_slope_slider_start(self, event=None):
        plates = self.config.get("plates", [])
        if not (0 <= self.selected_plate_idx < len(plates)):
            self._slope_drag_origin = None
            return
        p = plates[self.selected_plate_idx]
        pitch = float(p.get("pitch", p.get("angle", 0.0)))
        yaw = float(p.get("yaw", 0.0))
        roll = float(p.get("roll", 0.0))
        R = rotation_matrix_3d(pitch, yaw, roll)
        slope_dir = R @ np.array([0.0, 1.0, 0.0], dtype=np.float32)
        self._slope_drag_origin = (
            float(p.get("x", 0.0)),
            float(p.get("y", 0.0)),
            float(p.get("z", 0.0)),
            slope_dir,
        )

    def _on_slope_slider_move(self, val):
        if getattr(self, "_initializing", False) or self._slope_drag_origin is None:
            return
        plates = self.config.get("plates", [])
        if not (0 <= self.selected_plate_idx < len(plates)):
            return
        d_mm = float(val)
        ox, oy, oz, sdir = self._slope_drag_origin
        p = plates[self.selected_plate_idx]
        p["x"] = round(ox + float(sdir[0]) * d_mm, 1)
        p["y"] = round(oy + float(sdir[1]) * d_mm, 1)
        p["z"] = round(oz + float(sdir[2]) * d_mm, 1)
        if hasattr(self, "lbl_slope_slider"):
            self.lbl_slope_slider.config(text=f"Slide [{d_mm:+.0f} mm]:")
        self._sync_plate_xyz_entries(p)
        self.draw_viewport()

    def _on_slope_slider_end(self, event=None):
        self._slope_drag_origin = None
        self._initializing = True
        try:
            self.scale_slope_slide.set(0.0)
            if hasattr(self, "lbl_slope_slider"):
                self.lbl_slope_slider.config(text="Slide [0 mm]:")
        finally:
            self._initializing = False
        self._commit_history_snapshot()

    def _on_plate_shape_changed(self, event=None):
        plates = self.config.get("plates", [])
        if not (0 <= self.selected_plate_idx < len(plates)):
            return
        new_shape = self.cbo_plate_shape.get().strip().lower() or "box"
        p = plates[self.selected_plate_idx]
        p["shape"] = new_shape
        p["type"] = new_shape
        self.update_particle_budget()
        self.draw_viewport()

    def _on_range_slider_moved(self, val=None):
        """V8.24 Applies authentic aerodynamic drag velocity decay v(R) = v0 * exp(-k * R) for 0-3,000 m."""
        projs = self.config.get("projectiles", [])
        if not (0 <= self.selected_proj_idx < len(projs)):
            return
        pr = projs[self.selected_proj_idx]
        rng_m = float(self.proj_range_var.get())
        v0 = float(pr.get("muzzle_speed", pr.get("speed", 1000.0)))
        if "muzzle_speed" not in pr:
            pr["muzzle_speed"] = v0
        ptype = str(pr.get("type", "AP")).upper()
        # Authentic ballistic drag decay constants k (1/m)
        if ptype == "APFSDS":
            k_drag = 0.000035  # ~55-60 m/s drop per km
        elif ptype in ("APCR", "APCR_HOLLOW", "HVAP"):
            k_drag = 0.000240  # Lightweight sub-calibre loses velocity rapidly
        elif ptype == "HEAT":
            k_drag = 0.000020  # Rocket/fin-stabilized warhead (penetration is velocity-independent)
        elif ptype in ("APCBC", "APHECBC"):
            k_drag = 0.000125  # Aerodynamic ballistic cap (~115 m/s per km)
        else:
            k_drag = 0.000160  # Uncapped AP / HE / HESH
        v_at_rng = round(v0 * math.exp(-k_drag * rng_m), 1)
        pr["range_m"] = rng_m
        pr["speed"] = v_at_rng
        if hasattr(self, "lbl_proj_range"):
            self.lbl_proj_range.config(text=f"Range: {int(rng_m)} m ({v_at_rng:.0f} m/s)")
        if hasattr(self, "ent_proj_speed"):
            self.ent_proj_speed.delete(0, tk.END)
            self.ent_proj_speed.insert(0, str(v_at_rng))
        self._update_analytical_pen_label(pr)

    def save_full_scenario(self):
        """V8.24 Saves complete custom setup (plates + projectiles + arena) to presets/scenarios/."""
        base_dir = os.path.dirname(os.path.abspath(__file__))
        scen_dir = os.path.join(base_dir, "presets", "scenarios")
        os.makedirs(scen_dir, exist_ok=True)
        out_p = filedialog.asksaveasfilename(
            initialdir=scen_dir, defaultextension=".json",
            filetypes=[("Scenario JSON", "*.json")], initialfile="custom_scenario.json",
            title="Save Full Ballistics Scenario"
        )
        if not out_p:
            return
        try:
            self.save_config()
            with open(out_p, "w", encoding="utf-8") as fw:
                json.dump(make_json_serializable(self.config), fw, indent=2)
            messagebox.showinfo("Scenario Saved", f"Full scenario saved to:\n{out_p}")
        except Exception as e:
            messagebox.showerror("Save Error", f"Could not save scenario:\n{e}")

    def load_full_scenario(self):
        """V8.24 Loads a complete custom scenario bundle (plates + projectiles + arena)."""
        base_dir = os.path.dirname(os.path.abspath(__file__))
        scen_dir = os.path.join(base_dir, "presets", "scenarios")
        os.makedirs(scen_dir, exist_ok=True)
        in_p = filedialog.askopenfilename(
            initialdir=scen_dir, filetypes=[("Scenario JSON", "*.json")],
            title="Load Full Ballistics Scenario"
        )
        if not in_p:
            return
        try:
            if hasattr(self, "_push_undo_state"):
                self._push_undo_state()
            with open(in_p, "r", encoding="utf-8") as fr:
                loaded = json.load(fr)
            if "plates" in loaded:
                self.config["plates"] = loaded["plates"]
            if "projectiles" in loaded:
                self.config["projectiles"] = loaded["projectiles"]
            if "arena" in loaded:
                self.config["arena"] = loaded["arena"]
            self.selected_plate_idx = 0
            self.selected_proj_idx = 0
            self.refresh_ui()
            self.save_config()
        except Exception as e:
            messagebox.showerror("Load Error", f"Could not load scenario:\n{e}")

    def _update_analytical_pen_label(self, pr: dict):
        if not hasattr(self, "lbl_analytical_pen"):
            return
        try:
            plates = self.config.get("plates", [])
            obliq = 0.0
            los_mm = 0.0
            if 0 <= self.selected_plate_idx < len(plates):
                pl = plates[self.selected_plate_idx]
                obliq = abs(float(pl.get("pitch", pl.get("angle", 0.0))))
                thk = sum(float(l.get("thickness", 0.0)) for l in pl.get("layers", []))
                los_mm = thk / max(0.20, math.cos(math.radians(min(78.0, obliq))))
            est = estimate_analytical_penetration_mm(pr, obliquity_deg=obliq)
            p0 = est["pen_0_mm"]
            pob = est["pen_obliq_mm"]
            fn = est["formula_name"]
            verdict_s = ""
            if los_mm > 1.0:
                verdict_s = "  [LIKELY PEN]" if pob >= los_mm * 1.05 else ("  [MARGINAL]" if pob >= los_mm * 0.85 else "  [LIKELY STOP]")
            self.lbl_analytical_pen.config(
                text=f"📐 {fn}: {p0:.0f}mm @0° | {pob:.0f}mm @{obliq:.0f}° (LOS {los_mm:.0f}mm){verdict_s}"
            )
        except Exception:
            pass

    def load_quick_matchup(self, matchup_label=None):
        """V8.21 1-Click Matchup Loader: loads both an armor preset and a matching aimed projectile."""
        sel = matchup_label or (self.cbo_quick_matchup.get() if hasattr(self, "cbo_quick_matchup") else "")
        matchups = {
            "T-34-85M Modernized vs PG-7VR Tandem HEAT": ("t34_85m_modernized", "pg7vr_rpg7_tandem", -180.0, 20.0),
            "T-34-85M Modernized vs PG-7VL RPG-7 HEAT": ("t34_85m_modernized", "pg7vl_rpg7_heat", -240.0, 20.0),
            "T-34-85M Modernized vs 120mm DM53 APFSDS": ("t34_85m_modernized", "120mm_dm53_wha_apfsds", -240.0, 20.0),
            "T-80U Kontakt-5 vs 9M133 Kornet Tandem ATGM": ("t80u_kontakt5_composite", "9m133_kornet_tandem", -220.0, 0.0),
            "Tiger II (P) Shot Trap vs 122mm BR-471B APHE": ("tiger2_porsche_shot_trap", "122mm_br471b_aphe", -260.0, 0.0),
            "IS-3 Pike & Dome vs 88mm PzGr 39/43 APHECBC": ("is3_pike_and_dome", "88mm_pzgr39_aphecbc", -280.0, 40.0),
            "M1A2 SEP Composite vs 125mm 3BM60 Svinets": ("m1a2_sep_composite", "125mm_3bm60_svinets_apfsds", -260.0, 0.0),
        }
        entry = matchups.get(sel)
        if not entry:
            return
        armor_key, ammo_key, px, py = entry
        self.load_tank_armor_preset(armor_key)
        base_dir = os.path.dirname(os.path.abspath(__file__))
        ammo_path = os.path.join(base_dir, "presets", "ammunition", f"{ammo_key}.json")
        if os.path.exists(ammo_path):
            try:
                with open(ammo_path, "r", encoding="utf-8") as af:
                    adata = json.load(af)
                adata.setdefault("x", px)
                adata.setdefault("y", py)
                adata.setdefault("z", 0.0)
                adata.setdefault("pitch", 0.0)
                adata.setdefault("yaw", 0.0)
                adata["enabled"] = True
                self.config["projectiles"] = [adata]
                self.selected_proj_idx = 0
                self.refresh_ui()
                self.aim_projectile_at_selected_plate()
            except Exception as e:
                messagebox.showerror("Matchup Error", f"Failed to load ammo preset:\n{e}")

    def load_tank_armor_preset(self, preset_name: str):
        """Loads a multi-plate historical curved/composite tank armor preset from presets/armor/."""
        base_dir = os.path.dirname(os.path.abspath(__file__))
        fpath = os.path.join(base_dir, "presets", "armor", f"{preset_name}.json")
        if not os.path.exists(fpath):
            messagebox.showwarning("Preset Not Found", f"Armor preset file not found:\n{fpath}")
            return
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                pdata = json.load(f)
            plates = pdata.get("plates", [])
            if not plates:
                return
            self.config["plates"] = [dict(pl) for pl in plates]
            # Apply preset arena dimensions when provided so full multi-plate hulls/turrets never clip
            if isinstance(pdata.get("arena"), dict):
                arena = self.config.setdefault("arena", {})
                for k, v in pdata["arena"].items():
                    arena[k] = v
            # Auto-align active projectile X/Y to hit the curved shot-trap / glacis zone cleanly
            if "recommended_aim_y_mm" in pdata or "recommended_aim_x_mm" in pdata:
                for pr in self.config.get("projectiles", []):
                    if "recommended_aim_y_mm" in pdata:
                        pr["y"] = float(pdata["recommended_aim_y_mm"])
                    if "recommended_aim_x_mm" in pdata:
                        pr["x"] = float(pdata["recommended_aim_x_mm"])
                    pr["pitch"] = 0.0
            self.selected_plate_idx = 0
            self.selected_layer_idx = 0
            self.refresh_ui()
        except Exception as e:
            messagebox.showerror("Preset Load Error", f"Failed to load preset:\n{e}")

    def add_plate(self):
        new_p = {
            "name": f"Plate {len(self.config['plates']) + 1}",
            "type": "box",
            "x": 80.0, "y": 0.0, "z": 0.0,
            "pitch": 0.0, "yaw": 0.0, "roll": 0.0,
            "height": 600.0, "width": 500.0,
            "layers": [{"material": "MAT_RHA", "thickness": 100.0}],
            "is_fixed": True, "anchor_mode": "both_edges"
        }
        self.config["plates"].append(new_p)
        self.refresh_ui()

    def add_plate_preset(self, preset_key: str):
        """Adds a ready-made ERA / NERA / Composite armor plate, automatically placed in front of the selected plate."""
        presets = {
            "era_k5": {
                "name": "ERA Kontakt-5 Heavy",
                "height": 360.0, "width": 360.0, "pitch": -45.0,
                "layers": [
                    {"material": "MAT_RHA", "thickness": 15.0},
                    {"material": "MAT_EXPLOSIVE", "thickness": 22.0},
                    {"material": "MAT_RHA", "thickness": 10.0},
                ],
            },
            "era_k1": {
                "name": "ERA Kontakt-1 Light",
                "height": 300.0, "width": 300.0, "pitch": -50.0,
                "layers": [
                    {"material": "MAT_RHA", "thickness": 6.0},
                    {"material": "MAT_EXPLOSIVE", "thickness": 16.0},
                    {"material": "MAT_RHA", "thickness": 6.0},
                ],
            },
            "nera": {
                "name": "NERA Elastomer Sandwich",
                "height": 420.0, "width": 400.0, "pitch": -45.0,
                "layers": [
                    {"material": "MAT_RHA", "thickness": 12.0},
                    {"material": "MAT_RUBBER", "thickness": 24.0},
                    {"material": "MAT_RHA", "thickness": 12.0},
                ],
            },
            "ceramic": {
                "name": "SiC Ceramic Composite",
                "height": 460.0, "width": 420.0, "pitch": -30.0,
                "layers": [
                    {"material": "MAT_RHA", "thickness": 15.0},
                    {"material": "MAT_CERAMIC", "thickness": 45.0},
                    {"material": "MAT_RHA", "thickness": 35.0},
                ],
            },
            "screen_bdd": {
                "name": "BDD Composite Screen (T-55AM)",
                "height": 340.0, "width": 340.0, "pitch": -60.0, "gap_mm": 25.0,
                "layers": [
                    {"material": "MAT_FHA", "thickness": 15.0},
                    {"material": "MAT_RUBBER", "thickness": 30.0},
                    {"material": "MAT_RHA", "thickness": 10.0},
                    {"material": "MAT_RUBBER", "thickness": 30.0},
                    {"material": "MAT_RHA", "thickness": 15.0},
                ],
            },
            "screen_chobham": {
                "name": "Chobham Composite Screen",
                "height": 340.0, "width": 340.0, "pitch": -45.0, "gap_mm": 25.0,
                "layers": [
                    {"material": "MAT_RHA", "thickness": 15.0},
                    {"material": "MAT_CERAMIC", "thickness": 35.0},
                    {"material": "MAT_RUBBER", "thickness": 20.0},
                    {"material": "MAT_TITANIUM", "thickness": 20.0},
                    {"material": "MAT_KEVLAR", "thickness": 15.0},
                ],
            },
            "screen_mexas": {
                "name": "MEXAS Light Ceramic Screen",
                "height": 320.0, "width": 320.0, "pitch": -45.0, "gap_mm": 20.0,
                "layers": [
                    {"material": "MAT_FHA", "thickness": 8.0},
                    {"material": "MAT_CERAMIC", "thickness": 25.0},
                    {"material": "MAT_KEVLAR", "thickness": 15.0},
                    {"material": "MAT_AL", "thickness": 10.0},
                ],
            },
            "era_damped": {
                "name": "Light Damped ERA (Al-Foam Safe)",
                "height": 320.0, "width": 320.0, "pitch": -60.0, "gap_mm": 45.0,
                "layers": [
                    {"material": "MAT_RHA", "thickness": 6.0},
                    {"material": "MAT_EXPLOSIVE", "thickness": 12.0},
                    {"material": "MAT_AL", "thickness": 6.0},
                    {"material": "MAT_AL_FOAM", "thickness": 25.0},
                ],
            },
            "concrete_wall": {
                "name": "Reinforced Concrete Wall (150mm)",
                "height": 500.0, "width": 500.0, "pitch": 0.0, "gap_mm": 25.0,
                "layers": [{"material": "MAT_CONCRETE", "thickness": 150.0}],
            },
            "gold_block": {
                "name": "Solid 24k Gold Block (80mm)",
                "height": 360.0, "width": 360.0, "pitch": 0.0, "gap_mm": 25.0,
                "layers": [{"material": "MAT_GOLD", "thickness": 80.0}],
            },
        }
        if preset_key == "sandbag":
            sb_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "presets", "sandbag_pillow.stl")
            x_pos, y_pos, z_pos = 0.0, 0.0, 0.0
            pitch, yaw, roll = 0.0, 0.0, 0.0
            plates = self.config.get("plates", [])
            if 0 <= self.selected_plate_idx < len(plates):
                ref = plates[self.selected_plate_idx]
                ref_thick = sum(float(l.get("thickness", 50.0)) for l in ref.get("layers", []))
                pitch = float(ref.get("pitch", 0.0))
                yaw = float(ref.get("yaw", 0.0))
                roll = float(ref.get("roll", 0.0))
                R_ref = rotation_matrix_3d(pitch, yaw, roll)
                offset_mm = 0.5 * (ref_thick + 140.0) + 10.0
                delta_w = R_ref @ np.array([-offset_mm, 0.0, 0.0], dtype=np.float32)
                x_pos = round(float(ref.get("x", 80.0)) + float(delta_w[0]), 1)
                y_pos = round(float(ref.get("y", 0.0)) + float(delta_w[1]), 1)
                z_pos = round(float(ref.get("z", 0.0)) + float(delta_w[2]), 1)
            new_p = {
                "name": "Field Sandbag (140mm Silica)",
                "type": "mesh",
                "mesh_file": "presets/sandbag_pillow.stl",
                "x": x_pos, "y": y_pos, "z": z_pos,
                "pitch": pitch, "yaw": yaw, "roll": roll,
                "height": 260.0, "width": 418.2,
                "layers": [{"material": "MAT_SAND", "thickness": 70.0}],
                "is_fixed": False, "anchor_mode": "free",
            }
            if os.path.exists(sb_path):
                try:
                    norm_tris, _ = parse_3d_model_file(sb_path)
                    new_p["_mesh_tris"] = norm_tris
                except Exception:
                    pass
            self.config.setdefault("plates", []).append(new_p)
            self.selected_plate_idx = len(self.config["plates"]) - 1
            self.refresh_ui()
            return

        if preset_key == "water_tank":
            wt_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "presets", "water_tank_open.stl")
            x_pos, y_pos, z_pos = 40.0, 0.0, 0.0
            plates = self.config.get("plates", [])
            if 0 <= self.selected_plate_idx < len(plates):
                ref = plates[self.selected_plate_idx]
                ref_thick = sum(float(l.get("thickness", 50.0)) for l in ref.get("layers", []))
                x_pos = round(float(ref.get("x", 80.0)) - 0.5 * (ref_thick + 300.0) - 25.0, 1)
                y_pos = round(float(ref.get("y", 0.0)), 1)
                z_pos = round(float(ref.get("z", 0.0)), 1)
            tank_shell = {
                "name": "Open-Top Water Tank (10mm Al)",
                "type": "mesh",
                "mesh_file": "presets/water_tank_open.stl",
                "x": x_pos, "y": y_pos, "z": z_pos,
                "pitch": 0.0, "yaw": 0.0, "roll": 0.0,
                "height": 360.0, "width": 360.0,
                "layers": [{"material": "MAT_AL", "thickness": 10.0}],
                "is_fixed": False, "anchor_mode": "free",
            }
            if os.path.exists(wt_path):
                try:
                    norm_tris, _ = parse_3d_model_file(wt_path)
                    tank_shell["_mesh_tris"] = norm_tris
                except Exception:
                    pass
            water_fill = {
                "name": "Water Tank Fluid Fill (276mm H2O)",
                "type": "box",
                "x": x_pos, "y": round(y_pos - 6.0, 1), "z": z_pos,
                "pitch": 0.0, "yaw": 0.0, "roll": 0.0,
                "height": 330.0, "width": 336.0,
                "layers": [{"material": "MAT_WATER", "thickness": 276.0}],
                "is_fixed": False, "anchor_mode": "free",
            }
            self.config.setdefault("plates", []).append(tank_shell)
            self.config["plates"].append(water_fill)
            self.selected_plate_idx = len(self.config["plates"]) - 1
            self.refresh_ui()
            return
        if preset_key in ("ballistic_dummy", "ballistic_gel"):
            # V9.5.0 Ballistic Dummy (1:1 Low-Poly Cortical Bone Ribcage [#1] inside Ballistic Gel Torso [#2])
            x_pos, y_pos, z_pos = 140.0, 0.0, 0.0
            plates = self.config.get("plates", [])
            if 0 <= self.selected_plate_idx < len(plates):
                ref = plates[self.selected_plate_idx]
                ref_thick = sum(float(l.get("thickness", 50.0)) for l in ref.get("layers", []))
                x_pos = round(float(ref.get("x", 0.0)) + 0.5 * (ref_thick + 223.0) + 40.0, 1)
                y_pos = round(float(ref.get("y", 0.0)), 1)
                z_pos = round(float(ref.get("z", 0.0)), 1)
            rib_plate = {
                "name": "Ribcage & Spine (Cortical Bone)",
                "type": "mesh",
                "mesh_file": "presets/low_poly_ribcage.stl",
                "x": x_pos, "y": y_pos, "z": z_pos,
                "pitch": 0.0, "yaw": 0.0, "roll": 0.0,
                "height": 392.0, "width": 336.0,
                "layers": [{"material": "MAT_BONE", "thickness": 100.0}],
                "is_fixed": False, "anchor_mode": "free",
            }
            torso_plate = {
                "name": "Ballistic Gel Torso (10% Gel)",
                "type": "mesh",
                "mesh_file": "presets/low_poly_torso.stl",
                "x": x_pos, "y": y_pos, "z": z_pos,
                "pitch": 0.0, "yaw": 0.0, "roll": 0.0,
                "height": 560.0, "width": 440.0,
                "layers": [{"material": "MAT_JELLY", "thickness": 120.0}],
                "is_fixed": False, "anchor_mode": "free",
            }
            # Ensure Ribcage sits BEFORE Torso in priority order so Bone carves cleanly out of Gel!
            self.config.setdefault("plates", []).append(rib_plate)
            self.config["plates"].append(torso_plate)
            self.selected_plate_idx = len(self.config["plates"]) - 1
            self.refresh_ui()
            return
        if preset_key == "sapi_vest":
            # V9.7.0 Contoured Level IV SAPI Chest Plate (12mm SiC Ceramic + 12mm Kevlar) hugging Ballistic Dummy chest!
            x_pos, y_pos, z_pos = -140.0, 65.0, 0.0
            plates = self.config.get("plates", [])
            for p_ex in plates:
                if "torso" in str(p_ex.get("mesh_file", "")).lower():
                    x_pos = round(float(p_ex.get("x", 0.0)) - 138.0, 1)
                    y_pos = round(float(p_ex.get("y", 0.0)) + 65.0, 1)
                    z_pos = round(float(p_ex.get("z", 0.0)), 1)
                    break
            sapi_plate = {
                "name": "Level IV SAPI Chest Plate (SiC + Kevlar)",
                "type": "mesh",
                "mesh_file": "presets/sapi_chest_plate.stl",
                "x": x_pos, "y": y_pos, "z": z_pos,
                "pitch": 0.0, "yaw": 0.0, "roll": 0.0,
                "height": 300.0, "width": 250.0,
                "layers": [
                    {"material": "MAT_CERAMIC", "thickness": 12.0},
                    {"material": "MAT_KEVLAR", "thickness": 12.0},
                ],
                "is_fixed": False, "anchor_mode": "free",
            }
            # Insert at Priority #1 so SAPI plate claims chest space cleanly
            self.config.setdefault("plates", []).insert(0, sapi_plate)
            self.selected_plate_idx = 0
            self.refresh_ui()
            return
        if preset_key == "bulletproof_glass":
            # V9.5.0 Laminated Bulletproof Windshield (Glass + Rubber + Glass + Rubber + Glass = 62mm)
            x_pos, y_pos, z_pos = 0.0, 0.0, 0.0
            plates = self.config.get("plates", [])
            if 0 <= self.selected_plate_idx < len(plates):
                ref = plates[self.selected_plate_idx]
                ref_thick = sum(float(l.get("thickness", 50.0)) for l in ref.get("layers", []))
                x_pos = round(float(ref.get("x", 0.0)) - 0.5 * (ref_thick + 62.0) - 20.0, 1)
                y_pos = round(float(ref.get("y", 0.0)), 1)
                z_pos = round(float(ref.get("z", 0.0)), 1)
            bp_glass = {
                "name": "Laminated Bulletproof Glass (62mm)",
                "type": "box",
                "x": x_pos, "y": y_pos, "z": z_pos,
                "pitch": 0.0, "yaw": 0.0, "roll": 0.0,
                "height": 340.0, "width": 340.0,
                "layers": [
                    {"material": "MAT_GLASS", "thickness": 18.0},
                    {"material": "MAT_RUBBER", "thickness": 4.0},
                    {"material": "MAT_GLASS", "thickness": 18.0},
                    {"material": "MAT_RUBBER", "thickness": 4.0},
                    {"material": "MAT_GLASS", "thickness": 18.0},
                ],
                "is_fixed": False, "anchor_mode": "free",
            }
            self.config.setdefault("plates", []).append(bp_glass)
            self.selected_plate_idx = len(self.config["plates"]) - 1
            self.refresh_ui()
            return
        if preset_key == "oak_timber":
            x_pos, y_pos, z_pos = 0.0, 0.0, 0.0
            plates = self.config.get("plates", [])
            if 0 <= self.selected_plate_idx < len(plates):
                ref = plates[self.selected_plate_idx]
                ref_thick = sum(float(l.get("thickness", 50.0)) for l in ref.get("layers", []))
                x_pos = round(float(ref.get("x", 0.0)) - 0.5 * (ref_thick + 120.0) - 15.0, 1)
            oak_blk = {
                "name": "Oak Hardwood Timber Wall (120mm)",
                "type": "box",
                "x": x_pos, "y": y_pos, "z": z_pos,
                "pitch": 0.0, "yaw": 0.0, "roll": 0.0,
                "height": 360.0, "width": 360.0,
                "layers": [{"material": "MAT_WOOD", "thickness": 120.0}],
                "is_fixed": False, "anchor_mode": "free",
            }
            self.config.setdefault("plates", []).append(oak_blk)
            self.selected_plate_idx = len(self.config["plates"]) - 1
            self.refresh_ui()
            return
        if preset_key == "ice_wall":
            x_pos, y_pos, z_pos = 0.0, 0.0, 0.0
            plates = self.config.get("plates", [])
            if 0 <= self.selected_plate_idx < len(plates):
                ref = plates[self.selected_plate_idx]
                ref_thick = sum(float(l.get("thickness", 50.0)) for l in ref.get("layers", []))
                x_pos = round(float(ref.get("x", 0.0)) - 0.5 * (ref_thick + 150.0) - 15.0, 1)
            ice_blk = {
                "name": "Crystalline Ice Block (150mm, -15°C)",
                "type": "box",
                "x": x_pos, "y": y_pos, "z": z_pos,
                "pitch": 0.0, "yaw": 0.0, "roll": 0.0,
                "height": 360.0, "width": 360.0,
                "layers": [{"material": "MAT_ICE", "thickness": 150.0}],
                "is_fixed": False, "anchor_mode": "free",
            }
            self.config.setdefault("plates", []).append(ice_blk)
            self.selected_plate_idx = len(self.config["plates"]) - 1
            self.refresh_ui()
            return
        spec = presets.get(preset_key, presets["era_k5"])
        new_thick = sum(float(l["thickness"]) for l in spec["layers"])
        gap_mm = float(spec.get("gap_mm", 20.0))

        # Smart placement: if a plate is currently selected, mount the new plate in front of it matching its slope
        x_pos, y_pos, z_pos = 20.0, 0.0, 0.0
        pitch, yaw, roll = spec["pitch"], 0.0, 0.0
        height, width = spec["height"], spec["width"]

        plates = self.config.get("plates", [])
        if 0 <= self.selected_plate_idx < len(plates):
            ref = plates[self.selected_plate_idx]
            ref_thick = sum(float(l.get("thickness", 50.0)) for l in ref.get("layers", []))
            pitch = float(ref.get("pitch", spec["pitch"]))
            yaw = float(ref.get("yaw", 0.0))
            roll = float(ref.get("roll", 0.0))
            # Offset backward along the exact 3D plate normal (toward -X incoming projectile) with standoff gap
            R_ref = rotation_matrix_3d(pitch, yaw, roll)
            offset_mm = 0.5 * (ref_thick + new_thick) + gap_mm
            delta_w = R_ref @ np.array([-offset_mm, 0.0, 0.0], dtype=np.float32)
            x_pos = round(float(ref.get("x", 80.0)) + float(delta_w[0]), 1)
            y_pos = round(float(ref.get("y", 0.0)) + float(delta_w[1]), 1)
            z_pos = round(float(ref.get("z", 0.0)) + float(delta_w[2]), 1)
            if preset_key in ("era_k5", "era_k1", "era_damped", "screen_bdd", "screen_chobham", "screen_mexas"):
                height = min(float(ref.get("height", 500.0)), spec["height"])
                width = min(float(ref.get("width", 450.0)), spec["width"])
            else:
                height = float(ref.get("height", spec["height"]))
                width = float(ref.get("width", spec["width"]))

        new_p = {
            "name": spec["name"],
            "type": "box",
            "x": x_pos, "y": y_pos, "z": z_pos,
            "pitch": pitch, "yaw": yaw, "roll": roll,
            "height": height, "width": width,
            "layers": [dict(l) for l in spec["layers"]],
            "is_fixed": True, "anchor_mode": "both_edges"
        }
        self.config["plates"].append(new_p)
        self.selected_plate_idx = len(self.config["plates"]) - 1
        self.refresh_ui()

    def import_3d_model(self):
        fpath = filedialog.askopenfilename(
            title="Import 3D CAD Model for Armor Plate",
            filetypes=[
                ("3D CAD Meshes (*.stl;*.obj)", "*.stl;*.obj"),
                ("Stereolithography (*.stl)", "*.stl"),
                ("Wavefront OBJ (*.obj)", "*.obj"),
                ("All Files (*.*)", "*.*")
            ]
        )
        if not fpath:
            return
        try:
            norm_tris, bounds = parse_3d_model_file(fpath)
            plate_name = os.path.splitext(os.path.basename(fpath))[0][:22]
            new_p = {
                "name": f"3D {plate_name}",
                "type": "mesh",
                "mesh_file": fpath,
                "x": 80.0, "y": 0.0, "z": 0.0,
                "pitch": 0.0, "yaw": 0.0, "roll": 0.0,
                "height": bounds["height_mm"],
                "width": bounds["width_mm"],
                "layers": [{"material": "MAT_RHA", "thickness": bounds["thick_mm"]}],
                "is_fixed": True,
                "anchor_mode": "both_edges",
                "_mesh_tris": norm_tris
            }
            self.config.setdefault("plates", []).append(new_p)
            self.selected_plate_idx = len(self.config["plates"]) - 1
            self.refresh_ui()
            messagebox.showinfo("CAD Import Success",
                                f"Successfully imported '{os.path.basename(fpath)}':\n\n"
                                f"• Triangles: {bounds['tri_count']:,}\n"
                                f"• Dimensions: {bounds['height_mm']:.1f} x {bounds['width_mm']:.1f} x {bounds['thick_mm']:.1f} mm\n\n"
                                f"Added as 3D Armor Plate in the array.")
        except Exception as e:
            messagebox.showerror("Import Error", f"Failed to parse 3D model:\n{e}")


    def remove_plate(self):
        if len(self.config["plates"]) <= 1:
            messagebox.showwarning("Warning", "At least one plate must remain.")
            return
        del self.config["plates"][self.selected_plate_idx]
        self.selected_plate_idx = max(0, self.selected_plate_idx - 1)
        self.refresh_ui()

    def duplicate_plate(self):
        plates = self.config.get("plates", [])
        if 0 <= self.selected_plate_idx < len(plates):
            import copy
            if hasattr(self, "_push_undo_state"):
                self._push_undo_state()
            src = plates[self.selected_plate_idx]
            cloned = copy.deepcopy(src)
            cloned["name"] = f"{src.get('name', 'Plate')} (Copy)"

            pitch = float(src.get("pitch", src.get("angle", 0.0)))
            yaw = float(src.get("yaw", 0.0))
            roll = float(src.get("roll", 0.0))
            h_mm = float(src.get("height", 600.0))
            total_thick = sum(float(l.get("thickness", 50.0)) for l in src.get("layers", []))
            name_u = str(src.get("name", "")).upper()
            is_tile = (h_mm <= 380.0) or any(k in name_u for k in ("ERA", "SCREEN", "NERA", "MEXAS", "BDD", "CHOBHAM"))

            R = rotation_matrix_3d(pitch, yaw, roll)
            if is_tile:
                # Tile ERA / composite screen bricks cleanly along the sloped surface with a 6 mm seam
                delta_w = R @ np.array([0.0, h_mm + 6.0, 0.0], dtype=np.float32)
            else:
                # Offset full hull plates cleanly along their local normal with a 20 mm air gap
                delta_w = R @ np.array([total_thick + 20.0, 0.0, 0.0], dtype=np.float32)

            cloned["x"] = round(float(src.get("x", 0.0)) + float(delta_w[0]), 1)
            cloned["y"] = round(float(src.get("y", 0.0)) + float(delta_w[1]), 1)
            cloned["z"] = round(float(src.get("z", 0.0)) + float(delta_w[2]), 1)

            plates.append(cloned)
            self.selected_plate_idx = len(plates) - 1
            self.refresh_ui()

    def duplicate_plate_sideways(self):
        """V8.20 Tiles a duplicate plate/ERA brick horizontally along its local width (Z) with a 6 mm seam."""
        plates = self.config.get("plates", [])
        if 0 <= self.selected_plate_idx < len(plates):
            import copy
            if hasattr(self, "_push_undo_state"):
                self._push_undo_state()
            src = plates[self.selected_plate_idx]
            cloned = copy.deepcopy(src)
            cloned["name"] = f"{src.get('name', 'Plate')} (Z-Tile)"
            pitch = float(src.get("pitch", src.get("angle", 0.0)))
            yaw = float(src.get("yaw", 0.0))
            roll = float(src.get("roll", 0.0))
            w_mm = float(src.get("width", 320.0))
            R = rotation_matrix_3d(pitch, yaw, roll)
            delta_w = R @ np.array([0.0, 0.0, w_mm + 6.0], dtype=np.float32)
            cloned["x"] = round(float(src.get("x", 0.0)) + float(delta_w[0]), 1)
            cloned["y"] = round(float(src.get("y", 0.0)) + float(delta_w[1]), 1)
            cloned["z"] = round(float(src.get("z", 0.0)) + float(delta_w[2]), 1)
            plates.append(cloned)
            self.selected_plate_idx = len(plates) - 1
            self.refresh_ui()

    def crop_armor_to_arena(self):
        """
        Crops every armor plate to the 3D arena domain cage.
        Trims overlapping plates and prunes plates that are completely outside the arena.
        Ammunition and projectiles are completely untouched.
        """
        arena = self.config.get("arena", {})
        arena_w = float(arena.get("width_m", 1.8))
        arena_h = float(arena.get("height_m", 1.0))
        arena_d = float(arena.get("depth_m", 0.8))

        target_x = float(arena.get("target_x_m", arena_w / 2.0))
        target_y = float(arena.get("target_y_m", arena_h / 2.0))
        target_z = float(arena.get("target_z_m", arena_d / 2.0))

        x_min = -target_x
        x_max = arena_w - target_x
        y_min = -target_y
        y_max = arena_h - target_y
        z_min = -target_z
        z_max = arena_d - target_z

        orig_plates = self.config.get("plates", [])
        if not orig_plates:
            messagebox.showinfo("Crop Armor", "No armor plates found to crop.")
            return

        new_plates = []
        cropped_count = 0
        removed_count = 0

        for p in orig_plates:
            shape_type = str(p.get("shape", p.get("type", "box"))).lower()
            px = float(p.get("x", 0.0)) / 1000.0
            py = float(p.get("y", 0.0)) / 1000.0
            pz = float(p.get("z", 0.0)) / 1000.0
            base = np.array([px, py, pz], dtype=np.float32)
            pitch = float(p.get("pitch", 0.0))
            yaw = float(p.get("yaw", 0.0))
            roll = float(p.get("roll", 0.0))
            rot_p = rotation_matrix_3d(pitch, yaw, roll)
            h_m = float(p.get("height", 600.0)) / 1000.0
            w_m = float(p.get("width", 500.0)) / 1000.0

            if shape_type in (
                "tiger2_p_turret", "saukopf_mantlet", "is3_pike_nose", "is3_lower_glacis",
                "is5_pike_nose", "is5_lower_glacis", "cast_turret_dome", "is3_full_turret_dome", "is3_hull_roof"
            ):
                N = 33
                uy_vals = np.linspace(-0.5, 0.5, N)
                uz_vals = np.linspace(-0.5, 0.5, N)
                inside_mask = np.zeros((N, N), dtype=bool)

                for j, uy in enumerate(uy_vals):
                    for k, uz in enumerate(uz_vals):
                        pm, _ = eval_curved_plate_surface(shape_type, float(uy), float(uz), h_m, w_m)
                        wpt = base + rot_p @ pm
                        if (x_min <= wpt[0] <= x_max and
                            y_min <= wpt[1] <= y_max and
                            z_min <= wpt[2] <= z_max):
                            inside_mask[j, k] = True

                valid_j, valid_k = np.where(inside_mask)
                if len(valid_j) == 0:
                    removed_count += 1
                    continue

                uy_min = float(uy_vals[valid_j.min()])
                uy_max = float(uy_vals[valid_j.max()])
                uz_min = float(uz_vals[valid_k.min()])
                uz_max = float(uz_vals[valid_k.max()])

                scale_h = uy_max - uy_min
                scale_w = uz_max - uz_min
                if scale_h < 0.03 or scale_w < 0.03:
                    removed_count += 1
                    continue

                if scale_h < 0.98 or scale_w < 0.98:
                    cropped_count += 1
                    new_h = h_m * scale_h
                    new_w = w_m * scale_w
                    delta_y = ((uy_min + uy_max) / 2.0) * h_m
                    delta_z = ((uz_min + uz_max) / 2.0) * w_m
                    new_base = base + rot_p @ np.array([0.0, delta_y, delta_z], dtype=np.float32)

                    p_new = dict(p)
                    p_new["height"] = round(new_h * 1000.0, 1)
                    p_new["width"] = round(new_w * 1000.0, 1)
                    p_new["x"] = round(float(new_base[0]) * 1000.0, 1)
                    p_new["y"] = round(float(new_base[1]) * 1000.0, 1)
                    p_new["z"] = round(float(new_base[2]) * 1000.0, 1)
                    new_plates.append(p_new)
                else:
                    new_plates.append(dict(p))

            else:
                ry = rot_p[:, 1]
                rz = rot_p[:, 2]
                poly = [
                    np.array([-h_m / 2.0, -w_m / 2.0], dtype=np.float32),
                    np.array([ h_m / 2.0, -w_m / 2.0], dtype=np.float32),
                    np.array([ h_m / 2.0,  w_m / 2.0], dtype=np.float32),
                    np.array([-h_m / 2.0,  w_m / 2.0], dtype=np.float32)
                ]
                domain_faces = [
                    (x_min, x_max, 0),
                    (y_min, y_max, 1),
                    (z_min, z_max, 2)
                ]
                for mn, mx, c in domain_faces:
                    poly = clip_polygon_2d(poly, float(ry[c]), float(rz[c]), float(base[c] - mx))
                    poly = clip_polygon_2d(poly, -float(ry[c]), -float(rz[c]), float(mn - base[c]))

                if len(poly) < 3:
                    removed_count += 1
                    continue

                poly_arr = np.array(poly)
                u_min = float(poly_arr[:, 0].min())
                u_max = float(poly_arr[:, 0].max())
                v_min = float(poly_arr[:, 1].min())
                v_max = float(poly_arr[:, 1].max())

                new_h = u_max - u_min
                new_w = v_max - v_min
                if new_h < 0.02 or new_w < 0.02:
                    removed_count += 1
                    continue

                if abs(new_h - h_m) > 0.005 or abs(new_w - w_m) > 0.005 or abs((u_min + u_max)) > 0.005 or abs((v_min + v_max)) > 0.005:
                    cropped_count += 1
                    delta_u = (u_min + u_max) / 2.0
                    delta_v = (v_min + v_max) / 2.0
                    new_base = base + rot_p @ np.array([0.0, delta_u, delta_v], dtype=np.float32)

                    p_new = dict(p)
                    p_new["height"] = round(new_h * 1000.0, 1)
                    p_new["width"] = round(new_w * 1000.0, 1)
                    p_new["x"] = round(float(new_base[0]) * 1000.0, 1)
                    p_new["y"] = round(float(new_base[1]) * 1000.0, 1)
                    p_new["z"] = round(float(new_base[2]) * 1000.0, 1)
                    new_plates.append(p_new)
                else:
                    new_plates.append(dict(p))

        if not new_plates:
            messagebox.showwarning("Crop Armor", "All armor plates were entirely outside the arena domain.\nNone were retained.")
            return

        self.config["plates"] = new_plates
        self.selected_plate_idx = min(self.selected_plate_idx, len(new_plates) - 1)
        self.refresh_ui()
        messagebox.showinfo(
            "✂️ Armor Cropped to Arena",
            f"Successfully cropped armor plates to arena domain:\n\n"
            f"• Plates trimmed: {cropped_count}\n"
            f"• Plates pruned (outside arena): {removed_count}\n"
            f"• Active plates remaining: {len(new_plates)}\n\n"
            f"Ammunition & flight path were kept untouched."
        )

    def center_target_on_selected_plate(self):
        """Shifts all armor plates so that the currently selected plate is centered at (0, 0, 0)."""
        plates = self.config.get("plates", [])
        if not plates or not (0 <= self.selected_plate_idx < len(plates)):
            return
        sel_p = plates[self.selected_plate_idx]
        dx = -float(sel_p.get("x", 0.0))
        dy = -float(sel_p.get("y", 0.0))
        dz = -float(sel_p.get("z", 0.0))
        for p in plates:
            p["x"] = round(float(p.get("x", 0.0)) + dx, 1)
            p["y"] = round(float(p.get("y", 0.0)) + dy, 1)
            p["z"] = round(float(p.get("z", 0.0)) + dz, 1)
        self.refresh_ui()

    def open_shift_plates_dialog(self):
        """Opens a dialog to shift all armor plates together in 3D space."""
        dlg = tk.Toplevel(self.root)
        dlg.title("🕹️ Shift All Armor Plates")
        dlg.geometry("380x320")
        dlg.configure(bg="#111722")
        dlg.transient(self.root)
        dlg.grab_set()

        ttk.Label(dlg, text="Translate Entire Tank / Armor Array", font=("Segoe UI", 11, "bold"), foreground="#00E5FF").pack(anchor="w", padx=16, pady=(12, 6))
        ttk.Label(dlg, text="Move all armor plates together relative to the arena focal point.", foreground="#90A4AE", wraplength=340).pack(anchor="w", padx=16, pady=(0, 10))

        f_entries = ttk.Frame(dlg, style="CardInner.TFrame")
        f_entries.pack(fill=tk.X, padx=16, pady=4)

        ttk.Label(f_entries, text="Shift X (Forward/Back) [mm]:").grid(row=0, column=0, sticky="w", pady=4)
        ent_dx = tk.Entry(f_entries, width=10, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        ent_dx.insert(0, "0.0")
        ent_dx.grid(row=0, column=1, sticky="e", pady=4, padx=6)

        ttk.Label(f_entries, text="Shift Y (Up/Down) [mm]:").grid(row=1, column=0, sticky="w", pady=4)
        ent_dy = tk.Entry(f_entries, width=10, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        ent_dy.insert(0, "0.0")
        ent_dy.grid(row=1, column=1, sticky="e", pady=4, padx=6)

        ttk.Label(f_entries, text="Shift Z (Left/Right) [mm]:").grid(row=2, column=0, sticky="w", pady=4)
        ent_dz = tk.Entry(f_entries, width=10, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", relief="solid", bd=1)
        ent_dz.insert(0, "0.0")
        ent_dz.grid(row=2, column=1, sticky="e", pady=4, padx=6)

        def _apply_shift(sx, sy, sz):
            for p in self.config.get("plates", []):
                p["x"] = round(float(p.get("x", 0.0)) + sx, 1)
                p["y"] = round(float(p.get("y", 0.0)) + sy, 1)
                p["z"] = round(float(p.get("z", 0.0)) + sz, 1)
            self.refresh_ui()

        def _do_custom_shift():
            try:
                sx = float(ent_dx.get().strip() or "0")
                sy = float(ent_dy.get().strip() or "0")
                sz = float(ent_dz.get().strip() or "0")
                _apply_shift(sx, sy, sz)
            except Exception as e:
                messagebox.showerror("Error", f"Invalid shift values:\n{e}", parent=dlg)

        # Quick nudge row
        f_nudges = ttk.Frame(dlg, style="CardInner.TFrame")
        f_nudges.pack(fill=tk.X, padx=16, pady=8)

        ttk.Button(f_nudges, text="◀️ X -500mm", command=lambda: _apply_shift(-500, 0, 0)).grid(row=0, column=0, padx=2, pady=2)
        ttk.Button(f_nudges, text="▶️ X +500mm", command=lambda: _apply_shift(500, 0, 0)).grid(row=0, column=1, padx=2, pady=2)
        ttk.Button(f_nudges, text="🔽 Y -200mm", command=lambda: _apply_shift(0, -200, 0)).grid(row=0, column=2, padx=2, pady=2)
        ttk.Button(f_nudges, text="🔼 Y +200mm", command=lambda: _apply_shift(0, 200, 0)).grid(row=0, column=3, padx=2, pady=2)

        f_bottom = ttk.Frame(dlg, style="CardInner.TFrame")
        f_bottom.pack(fill=tk.X, padx=16, pady=(6, 12))
        ttk.Button(f_bottom, text="✅ Apply Custom Shift", command=_do_custom_shift).pack(side=tk.LEFT, padx=4)
        ttk.Button(f_bottom, text="Close", command=dlg.destroy).pack(side=tk.RIGHT, padx=4)

    def add_layer(self):
        plates = self.config.get("plates", [])
        if 0 <= self.selected_plate_idx < len(plates):
            layers = plates[self.selected_plate_idx].setdefault("layers", [])
            layers.append({"material": "MAT_CERAMIC", "thickness": 50.0})
            self.selected_layer_idx = len(layers) - 1
            self._populate_plate_form(self.selected_plate_idx)
            self.draw_viewport()

    def remove_layer(self):
        plates = self.config.get("plates", [])
        if 0 <= self.selected_plate_idx < len(plates):
            layers = plates[self.selected_plate_idx].get("layers", [])
            if len(layers) > 1:
                if 0 <= self.selected_layer_idx < len(layers):
                    layers.pop(self.selected_layer_idx)
                else:
                    layers.pop()
                self.selected_layer_idx = max(0, min(self.selected_layer_idx, len(layers) - 1))
                self._populate_plate_form(self.selected_plate_idx)
                self.draw_viewport()

    def shift_layer(self, direction):
        plates = self.config.get("plates", [])
        if 0 <= self.selected_plate_idx < len(plates):
            layers = plates[self.selected_plate_idx].get("layers", [])
            sel = self.layer_tree.selection()
            if sel:
                idx = int(sel[0])
                target = idx + direction
                if 0 <= target < len(layers):
                    layers[idx], layers[target] = layers[target], layers[idx]
                    self.selected_layer_idx = target
                    self._populate_plate_form(self.selected_plate_idx)
                    self.layer_tree.selection_set(str(target))
                    self.draw_viewport()

    # -----------------------------------------------------------------------
    # Projectile Callbacks
    # -----------------------------------------------------------------------
    def _on_proj_selected(self, event=None):
        sel = self.proj_tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        self.selected_proj_idx = idx
        projs = self.config.get("projectiles", [])
        if 0 <= idx < len(projs):
            pr = projs[idx]
            self.ent_proj_name.delete(0, tk.END)
            self.ent_proj_name.insert(0, pr.get("name", "Round"))
            self.cbo_proj_type.set(pr.get("type", "APFSDS"))
            self.ent_proj_speed.delete(0, tk.END)
            self.ent_proj_speed.insert(0, str(pr.get("speed", 1650.0)))
            self.ent_proj_calibre.delete(0, tk.END)
            self.ent_proj_calibre.insert(0, str(pr.get("calibre", 32.0)))
            self.ent_proj_fuze.delete(0, tk.END)
            self.ent_proj_fuze.insert(0, self._format_fuze_delay(pr.get("fuze_delay", get_default_fuze_delay(pr.get("type", "APFSDS")))))
            self.ent_proj_x.delete(0, tk.END)
            self.ent_proj_x.insert(0, str(pr.get("x", -500.0)))
            self.ent_proj_y.delete(0, tk.END)
            self.ent_proj_y.insert(0, str(pr.get("y", 0.0)))
            self.ent_proj_z.delete(0, tk.END)
            self.ent_proj_z.insert(0, str(pr.get("z", 0.0)))
            self.ent_proj_len.delete(0, tk.END)
            if "length" in pr and pr["length"]:
                self.ent_proj_len.insert(0, str(pr["length"]))
            self.ent_proj_pitch.delete(0, tk.END)
            self.ent_proj_pitch.insert(0, str(pr.get("pitch", 0.0)))
            self.ent_proj_yaw.delete(0, tk.END)
            self.ent_proj_yaw.insert(0, str(pr.get("yaw", 0.0)))
            if hasattr(self, "cbo_proj_core"):
                self.cbo_proj_core.set(str(pr.get("core_material", "AUTO")).upper())
            if hasattr(self, "ent_proj_attack_yaw"):
                self.ent_proj_attack_yaw.delete(0, tk.END)
                self.ent_proj_attack_yaw.insert(0, str(pr.get("attack_yaw", 0.0)))
            if hasattr(self, "ent_proj_spin"):
                self.ent_proj_spin.delete(0, tk.END)
                self.ent_proj_spin.insert(0, str(pr.get("spin_rpm", 0.0)))
            if hasattr(self, "ent_proj_fire_delay"):
                self.ent_proj_fire_delay.delete(0, tk.END)
                self.ent_proj_fire_delay.insert(0, str(pr.get("fire_delay_us", 0.0)))
            self._update_analytical_pen_label(pr)
            self._sync_he_and_fuze_widgets(pr)
            self.draw_viewport()

    def _sync_he_and_fuze_widgets(self, pr):
        """Populates HE Filler entry/slider/badge and Fuze travel-distance badge from projectile dict."""
        if not hasattr(self, "ent_proj_he_g"):
            return
        ptype = str(pr.get("type", "APFSDS")).upper()
        cal = float(pr.get("calibre", 88.0) or 88.0)
        spd = float(pr.get("speed", 1000.0) or 1000.0)
        fdelay = float(pr.get("fuze_delay", 0.0) or 0.0)
        length_mm = float(pr.get("length", 0.0) or 0.0) or (cal * 3.6)
        he_type = str(pr.get("he_type", DEFAULT_EXPLOSIVE_BY_SHELL.get(ptype, "RDX_WAX"))).upper()
        if he_type not in EXPLOSIVE_TYPES:
            he_type = DEFAULT_EXPLOSIVE_BY_SHELL.get(ptype, "RDX_WAX")

        has_he = ptype in ("APHE", "APHECBC", "HE", "HESH")
        self.cbo_proj_he_type.set(he_type)
        if ptype in ("APHE", "APHECBC"):
            cav = compute_aphe_cavity_geometry(cal, length_mm, pr.get("he_filler_g", None), he_type, ptype)
            max_g = max(10.0, round(cav["max_filler_g"], 0))
            cur_g = cav["he_filler_g"]
            self._updating_he_slider = True
            try:
                self.scl_proj_he.config(from_=0.0, to=max_g, state=tk.NORMAL)
                self.he_fill_var.set(cur_g)
                self.ent_proj_he_g.config(state=tk.NORMAL)
                self.ent_proj_he_g.delete(0, tk.END)
                self.ent_proj_he_g.insert(0, f"{cur_g:.1f}")
                self.cbo_proj_he_type.config(state="readonly")
            finally:
                self._updating_he_slider = False
            self.lbl_he_summary.config(
                text=f"TNT Eq: {cav['tnt_eq_g']:.1f} g ({he_type}) | Cavity: {cav['fill_pct']:.0f}% | Wall: {cav['min_wall_mm']:.1f} mm"
            )
        elif has_he:
            cur_g = float(pr.get("he_filler_g", 2000.0) or 0.0)
            max_g = max(500.0, round(cur_g * 2.0, 0), 5000.0)
            re_f = float(EXPLOSIVE_TYPES[he_type]["re_factor"])
            self._updating_he_slider = True
            try:
                self.scl_proj_he.config(from_=0.0, to=max_g, state=tk.NORMAL)
                self.he_fill_var.set(cur_g)
                self.ent_proj_he_g.config(state=tk.NORMAL)
                self.ent_proj_he_g.delete(0, tk.END)
                self.ent_proj_he_g.insert(0, f"{cur_g:.0f}")
                self.cbo_proj_he_type.config(state="readonly")
            finally:
                self._updating_he_slider = False
            self.lbl_he_summary.config(
                text=f"TNT Eq: {cur_g * re_f:.0f} g ({he_type}) | High-Capacity Explosive Round"
            )
        else:
            self._updating_he_slider = True
            try:
                self.ent_proj_he_g.config(state=tk.NORMAL)
                self.ent_proj_he_g.delete(0, tk.END)
                self.ent_proj_he_g.insert(0, "0")
                self.ent_proj_he_g.config(state=tk.DISABLED)
                self.scl_proj_he.config(state=tk.DISABLED)
                self.cbo_proj_he_type.config(state=tk.DISABLED)
            finally:
                self._updating_he_slider = False
            self.lbl_he_summary.config(text="Solid / Kinetic Round (no HE filler cavity)")

        if hasattr(self, "lbl_fuze_dist"):
            if fdelay <= 0.0:
                self.lbl_fuze_dist.config(text="Fuze: Inert / Instant")
            else:
                dist_mm = fdelay * spd * 1000.0
                self.lbl_fuze_dist.config(text=f"≈ {dist_mm:.0f} mm @ {spd:.0f} m/s")

    def _on_he_slider_moved(self, val_str):
        if getattr(self, "_updating_he_slider", False):
            return
        try:
            v = float(val_str)
            self.ent_proj_he_g.delete(0, tk.END)
            self.ent_proj_he_g.insert(0, f"{v:.1f}")
            self._on_proj_field_changed()
        except Exception:
            pass

    def _set_quick_fuze(self, delay_s: float):
        self.ent_proj_fuze.delete(0, tk.END)
        self.ent_proj_fuze.insert(0, self._format_fuze_delay(delay_s))
        self._on_proj_field_changed()

    @staticmethod
    def _format_fuze_delay(val: float) -> str:
        val_f = float(val or 0.0)
        if val_f <= 0.0:
            return "0.0"
        return f"{val_f:.6f}".rstrip("0").rstrip(".")

    def _on_proj_type_changed(self, event=None):
        """Updates the Fuze Delay [s] input to the authentic calibre/speed-scaled default whenever Shell Type changes."""
        new_type = self.cbo_proj_type.get()
        try:
            cal = float(self.ent_proj_calibre.get() or 105.0)
        except ValueError:
            cal = 105.0
        try:
            spd = float(self.ent_proj_speed.get() or 750.0)
        except ValueError:
            spd = 750.0
        default_fuze = get_default_fuze_delay(new_type, calibre_mm=cal, speed_ms=spd)
        self.ent_proj_fuze.delete(0, tk.END)
        self.ent_proj_fuze.insert(0, self._format_fuze_delay(default_fuze))
        self._on_proj_field_changed(event)
        projs = self.config.get("projectiles", [])
        if 0 <= self.selected_proj_idx < len(projs):
            self._sync_he_and_fuze_widgets(projs[self.selected_proj_idx])

    def _on_proj_calibre_or_speed_changed(self, event=None):
        """Automatically scales the default fuze delay when Calibre [mm] or Speed [m/s] is modified."""
        try:
            cal_str = self.ent_proj_calibre.get().strip()
            spd_str = self.ent_proj_speed.get().strip()
            if cal_str and spd_str:
                cal = float(cal_str)
                spd = float(spd_str)
                if cal > 0.0 and spd > 0.0:
                    cur_type = self.cbo_proj_type.get()
                    default_fuze = get_default_fuze_delay(cur_type, calibre_mm=cal, speed_ms=spd)
                    self.ent_proj_fuze.delete(0, tk.END)
                    self.ent_proj_fuze.insert(0, self._format_fuze_delay(default_fuze))
        except ValueError:
            pass
        self._on_proj_field_changed(event)

    def _on_proj_field_changed(self, event=None):
        projs = self.config.get("projectiles", [])
        if not (0 <= self.selected_proj_idx < len(projs)):
            return
        pr = projs[self.selected_proj_idx]
        try:
            pr["name"] = self.ent_proj_name.get()
            pr["type"] = self.cbo_proj_type.get()
            pr["speed"] = float(self.ent_proj_speed.get() or 1650.0)
            pr["calibre"] = float(self.ent_proj_calibre.get() or 32.0)
            pr["fuze_delay"] = float(self.ent_proj_fuze.get() or 0.0)
            pr["x"] = float(self.ent_proj_x.get() or -500.0)
            pr["y"] = float(self.ent_proj_y.get() or 0.0)
            z_s = self.ent_proj_z.get().strip()
            pr["z"] = float(z_s) if z_s else 0.0
            len_s = self.ent_proj_len.get().strip()
            if len_s:
                pr["length"] = float(len_s)
            elif "length" in pr:
                del pr["length"]
            pr["pitch"] = float(self.ent_proj_pitch.get() or 0.0)
            pr["yaw"] = float(self.ent_proj_yaw.get() or 0.0)
            if hasattr(self, "cbo_proj_core"):
                cm = self.cbo_proj_core.get().strip().upper()
                if cm and cm != "AUTO":
                    pr["core_material"] = cm
                elif "core_material" in pr:
                    del pr["core_material"]
            if hasattr(self, "ent_proj_attack_yaw"):
                ay_s = self.ent_proj_attack_yaw.get().strip()
                ay_v = float(ay_s) if ay_s else 0.0
                if abs(ay_v) > 1e-6:
                    pr["attack_yaw"] = ay_v
                elif "attack_yaw" in pr:
                    del pr["attack_yaw"]
            if hasattr(self, "ent_proj_spin"):
                sp_s = self.ent_proj_spin.get().strip()
                sp_v = float(sp_s) if sp_s else 0.0
                if abs(sp_v) > 1e-3:
                    pr["spin_rpm"] = sp_v
                elif "spin_rpm" in pr:
                    del pr["spin_rpm"]
            if hasattr(self, "ent_proj_fire_delay"):
                fd_s = self.ent_proj_fire_delay.get().strip()
                fd_v = float(fd_s) if fd_s else 0.0
                if fd_v > 1e-3:
                    pr["fire_delay_us"] = fd_v
                elif "fire_delay_us" in pr:
                    del pr["fire_delay_us"]
            self._update_analytical_pen_label(pr)
            if hasattr(self, "ent_proj_he_g") and str(pr.get("type", "")).upper() in ("APHE", "APHECBC", "HE", "HESH"):
                he_s = self.ent_proj_he_g.get().strip()
                if he_s:
                    pr["he_filler_g"] = max(0.0, float(he_s))
                pr["he_type"] = self.cbo_proj_he_type.get().strip().upper() or DEFAULT_EXPLOSIVE_BY_SHELL.get(pr["type"].upper(), "RDX_WAX")
            # Update live HE summary & Fuze distance badges without clobbering active typing
            if hasattr(self, "lbl_he_summary"):
                ptype = str(pr.get("type", "")).upper()
                cal = float(pr.get("calibre", 88.0) or 88.0)
                spd = float(pr.get("speed", 1000.0) or 1000.0)
                fdelay = float(pr.get("fuze_delay", 0.0) or 0.0)
                if ptype in ("APHE", "APHECBC"):
                    length_mm = float(pr.get("length", 0.0) or 0.0) or (cal * 3.6)
                    cav = compute_aphe_cavity_geometry(cal, length_mm, pr.get("he_filler_g", None), pr.get("he_type", "RDX_WAX"), ptype)
                    self._updating_he_slider = True
                    try:
                        self.scl_proj_he.config(from_=0.0, to=max(10.0, round(cav["max_filler_g"], 0)), state=tk.NORMAL)
                        self.he_fill_var.set(cav["he_filler_g"])
                    finally:
                        self._updating_he_slider = False
                    self.lbl_he_summary.config(
                        text=f"TNT Eq: {cav['tnt_eq_g']:.1f} g ({cav['he_type']}) | Cavity: {cav['fill_pct']:.0f}% | Wall: {cav['min_wall_mm']:.1f} mm"
                    )
                elif ptype in ("HE", "HESH"):
                    ht = str(pr.get("he_type", "TNT")).upper()
                    re_f = float(EXPLOSIVE_TYPES.get(ht, EXPLOSIVE_TYPES["TNT"])["re_factor"])
                    hg = float(pr.get("he_filler_g", 0.0) or 0.0)
                    self.lbl_he_summary.config(text=f"TNT Eq: {hg * re_f:.0f} g ({ht}) | High-Capacity Explosive Round")
                if hasattr(self, "lbl_fuze_dist"):
                    self.lbl_fuze_dist.config(text="Fuze: Inert / Instant" if fdelay <= 0.0 else f"≈ {fdelay * spd * 1000.0:.0f} mm @ {spd:.0f} m/s")
            if self.proj_tree.exists(str(self.selected_proj_idx)):
                self.proj_tree.item(str(self.selected_proj_idx), text=pr["name"],
                                    values=(pr["type"], pr["speed"], pr["calibre"]))
            self.draw_viewport()
        except ValueError:
            pass

    def _compute_live_los_summary(self):
        """Computes live impact obliquity & effective Line-of-Sight (LOS) thickness along the active shell's ray."""
        plates = self.config.get("plates", [])
        projs = self.config.get("projectiles", [])
        if not plates or not projs:
            return ""
        pr = projs[self.selected_proj_idx] if 0 <= self.selected_proj_idx < len(projs) else projs[0]
        p_rad = math.radians(float(pr.get("pitch", 0.0)))
        y_rad = math.radians(float(pr.get("yaw", 0.0)))
        ray_dir = np.array([
            math.cos(p_rad) * math.cos(y_rad),
            math.sin(p_rad) * math.cos(y_rad),
            math.sin(y_rad)
        ], dtype=np.float64)
        ray_norm = np.linalg.norm(ray_dir)
        if ray_norm < 1e-6:
            return ""
        ray_dir /= ray_norm

        total_nom = 0.0
        total_los = 0.0
        primary_ob = 0.0
        hit_cnt = 0
        for idx, pl in enumerate(plates):
            nom_thk = sum(float(l.get("thickness", 0.0)) for l in pl.get("layers", []))
            if nom_thk <= 0.0:
                continue
            R = rotation_matrix_3d(float(pl.get("pitch", pl.get("angle", 0.0))), float(pl.get("yaw", 0.0)), float(pl.get("roll", 0.0)))
            n_vec = (R @ np.array([1.0, 0.0, 0.0], dtype=np.float64))
            cos_ob = abs(float(np.dot(ray_dir, n_vec)))
            ob_deg = math.degrees(math.acos(max(0.0, min(1.0, cos_ob))))
            los_mm = nom_thk / max(0.08, cos_ob)
            total_nom += nom_thk
            total_los += los_mm
            if idx == self.selected_plate_idx or hit_cnt == 0:
                primary_ob = ob_deg
            hit_cnt += 1
        if hit_cnt == 0:
            return ""
        return f"🎯 Obliquity: {primary_ob:.1f}° | Effective LOS: {total_los:.0f} mm  ({total_nom:.0f} mm nominal across {hit_cnt} plate{'s' if hit_cnt > 1 else ''})"

    def aim_projectile_at_selected_plate(self):
        """Aligns the selected projectile straight at the selected armor plate's center with a clean standoff."""
        plates = self.config.get("plates", [])
        projs = self.config.get("projectiles", [])
        if not plates or not projs:
            return
        pl = plates[self.selected_plate_idx] if 0 <= self.selected_plate_idx < len(plates) else plates[0]
        pr = projs[self.selected_proj_idx] if 0 <= self.selected_proj_idx < len(projs) else projs[0]

        px_t = float(pl.get("x", 0.0))
        py_t = float(pl.get("y", 0.0))
        pz_t = float(pl.get("z", 0.0))
        nom_thk = sum(float(l.get("thickness", 0.0)) for l in pl.get("layers", []))
        R = rotation_matrix_3d(float(pl.get("pitch", pl.get("angle", 0.0))), float(pl.get("yaw", 0.0)), float(pl.get("roll", 0.0)))
        cos_ob = max(0.20, abs(float((R @ np.array([1.0, 0.0, 0.0]))[0])))
        half_x_span = 0.5 * (nom_thk / cos_ob)
        # Place projectile nose ~60 mm in front of the selected plate center along -X
        pr["x"] = round(px_t - half_x_span - 60.0, 1)
        pr["y"] = round(py_t, 1)
        pr["z"] = round(pz_t, 1)
        pr["pitch"] = 0.0
        pr["yaw"] = 0.0
        self.refresh_ui()
        self._commit_history_snapshot()


    def _on_plate_field_changed(self, event=None):
        plates = self.config.get("plates", [])
        if not (0 <= self.selected_plate_idx < len(plates)):
            return
        p = plates[self.selected_plate_idx]
        try:
            p["name"] = self.ent_plate_name.get()
            p["height"] = float(self.ent_plate_height.get() or 600.0)
            p["width"] = float(self.ent_plate_width.get() or 500.0)
            p["pitch"] = float(self.ent_plate_pitch.get() or 0.0)
            p["yaw"] = float(self.ent_plate_yaw.get() or 0.0)
            p["x"] = float(self.ent_plate_x.get() or 0.0)
            p["y"] = float(self.ent_plate_y.get() or 0.0)
            p["z"] = float(self.ent_plate_z.get() or 0.0)
            total_thk = sum(float(l.get("thickness", 0.0)) for l in p.get("layers", []))
            if self.plate_tree.exists(str(self.selected_plate_idx)):
                self.plate_tree.item(str(self.selected_plate_idx), text=p["name"],
                                     values=(p["height"], p["width"], p["pitch"], total_thk))
            self.update_particle_budget()
            self.draw_viewport()
        except ValueError:
            pass

    def add_projectile(self):
        new_pr = {
            "name": f"Round {len(self.config.get('projectiles', [])) + 1}",
            "type": "APFSDS",
            "x": -550.0, "y": 0.0, "z": 0.0,
            "speed": 1750.0, "pitch": 0.0, "yaw": 0.0,
            "calibre": 120.0, "fuze_delay": 0.0, "enabled": True
        }
        if "projectiles" not in self.config:
            self.config["projectiles"] = []
        self.config["projectiles"].append(new_pr)
        self.selected_proj_idx = len(self.config["projectiles"]) - 1
        self.refresh_ui()

    def remove_projectile(self):
        projs = self.config.get("projectiles", [])
        if len(projs) <= 1:
            messagebox.showwarning("Warning", "At least one round must remain.")
            return
        del projs[self.selected_proj_idx]
        self.selected_proj_idx = max(0, self.selected_proj_idx - 1)
        self.refresh_ui()

    def open_presets_library_dialog(self):
        presets_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "presets")
        fpath = filedialog.askopenfilename(
            initialdir=presets_dir,
            title="Load Preset from Library (Armor / Scenario / Ammo)",
            filetypes=[("JSON Preset (*.json)", "*.json"), ("All Files (*.*)", "*.*")]
        )
        if not fpath:
            return
        try:
            with open(fpath, "r", encoding="utf-8") as fp:
                data = json.load(fp)
            if "plates" in data:
                self.config["plates"] = data["plates"]
            if "projectiles" in data:
                self.config["projectiles"] = data["projectiles"]
            if "arena" in data:
                self.config["arena"] = data["arena"]
            self.selected_plate_idx = 0
            self.refresh_ui()
            messagebox.showinfo("Preset Loaded", f"Successfully loaded preset:\n{os.path.basename(fpath)}")
        except Exception as e:
            messagebox.showerror("Preset Load Error", f"Failed to load preset:\n{e}")

    def open_proj_presets_menu(self):
        dlg = tk.Toplevel(self.root)
        dlg.title("🚀 Authentic Ammunition Arsenal (Calibre & Gun Grouped)")
        dlg.geometry("580x620")
        dlg.minsize(480, 440)
        dlg.configure(bg="#111722")

        hdr = tk.Frame(dlg, bg="#111722")
        hdr.pack(fill=tk.X, padx=14, pady=(10, 4))
        ttk.Label(hdr, text="Authentic Ammunition Arsenal (Sorted by Calibre)", font=("Segoe UI", 11, "bold"), foreground="#00E5FF").pack(side=tk.LEFT)

        # Search + Expand/Collapse toolbar
        bar = tk.Frame(dlg, bg="#111722")
        bar.pack(fill=tk.X, padx=14, pady=(2, 6))
        ttk.Label(bar, text="Filter:", font=("Segoe UI", 9), foreground="#94A3B8").pack(side=tk.LEFT, padx=(0, 6))
        var_q = tk.StringVar()
        ent_q = tk.Entry(bar, textvariable=var_q, bg="#1E293B", fg="#E2E8F0", insertbackground="#00E5FF", relief="solid", bd=1)
        ent_q.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))

        # Dynamic read from simulation_config.json + presets/ammunition/*.json + V9.5.0 Expanded Arsenal
        from material_models_3d import load_simulation_config
        cfg = load_simulation_config()
        ammo_presets = dict(cfg.get("ammunition_presets", {}))
        ammo_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'presets', 'ammunition')
        if os.path.exists(ammo_dir):
            for f in glob.glob(os.path.join(ammo_dir, '*.json')):
                try:
                    with open(f, 'r', encoding='utf-8') as fp:
                        data = json.load(fp)
                    p_id = os.path.splitext(os.path.basename(f))[0]
                    ammo_presets[p_id] = data
                except Exception:
                    pass

        # V9.5.0 Built-in Expanded Tank & Heavy MG Arsenal (merged without overwriting custom files)
        builtin_extra = {
            "50bmg_m2_ball_fmj": {"name": ".50 BMG M2 Ball (Copper FMJ + Lead)", "type": "FMJ", "calibre": 12.7, "length_mm": 58.0, "speed": 890.0, "core_material": "MAT_LEAD", "platform": "12.7mm — M2 Browning Heavy MG"},
            "50bmg_jhp_expanding": {"name": ".50 BMG JHP (Hollow-Point Expanding)", "type": "JHP", "calibre": 12.7, "length_mm": 54.0, "speed": 870.0, "core_material": "MAT_LEAD", "platform": "12.7mm — M2 Browning Heavy MG"},
            "50bmg_m2_ap": {"name": ".50 BMG M2 AP (FMJ + Hardened Steel)", "type": "FMJ", "calibre": 12.7, "length_mm": 58.0, "speed": 885.0, "core_material": "MAT_PROJECTILE_STEEL", "platform": "12.7mm — M2 Browning Heavy MG"},
            "14_5mm_b32_api": {"name": "14.5mm B-32 API (FMJ + Steel Core)", "type": "FMJ", "calibre": 14.5, "length_mm": 66.0, "speed": 1000.0, "core_material": "MAT_PROJECTILE_STEEL", "platform": "14.5mm — KPV Heavy MG (BTR-80 / PTRS)"},
            "20mm_m53_api": {"name": "20mm M53 AP-I (Autocannon)", "type": "AP", "calibre": 20.0, "length_mm": 78.0, "speed": 1030.0, "core_material": "MAT_PROJECTILE_STEEL", "platform": "20mm — M61 Vulcan / 2cm KwK 38"},
            "20mm_jhp_demo": {"name": "20mm Copper-Jacketed Hollow-Point (Lead)", "type": "JHP", "calibre": 20.0, "length_mm": 76.0, "speed": 920.0, "core_material": "MAT_LEAD", "platform": "20mm — M61 Vulcan / 2cm KwK 38"},
            "37mm_pzgr39_aphe": {"name": "37mm PzGr 39 APHE", "type": "APHE", "calibre": 37.0, "length_mm": 99.0, "speed": 745.0, "he_filler_g": 13.0, "he_type": "TNT", "fuze_delay": 0.0004, "platform": "37mm — 3.7cm KwK 36 (Pz.III E / Pak 36)"},
            "50mm_pzgr39_apcbc": {"name": "50mm PzGr 39 APCBC-HE", "type": "APHECBC", "calibre": 50.0, "length_mm": 165.0, "speed": 835.0, "he_filler_g": 18.0, "he_type": "FP02", "fuze_delay": 0.0003, "platform": "50mm — 5cm KwK 39 L/60 (Pz.III L/M)"},
            "75mm_m61_apcbc": {"name": "75mm M61 APCBC-HE", "type": "APHECBC", "calibre": 75.0, "length_mm": 265.0, "speed": 619.0, "he_filler_g": 65.0, "he_type": "EXPLOSIVE_D", "fuze_delay": 0.0004, "platform": "75mm — M3 L/40 (M4 Sherman)"},
            "75mm_pzgr39_kwk42": {"name": "75mm PzGr 39/42 APCBC-HE", "type": "APHECBC", "calibre": 75.0, "length_mm": 270.0, "speed": 935.0, "he_filler_g": 18.0, "he_type": "FP02", "fuze_delay": 0.0003, "platform": "75mm — 7.5cm KwK 42 L/70 (Panther)"},
            "85mm_br365a_aphe": {"name": "85mm BR-365A APHEBC", "type": "APHE", "calibre": 85.0, "length_mm": 285.0, "speed": 792.0, "he_filler_g": 164.0, "he_type": "TNT", "fuze_delay": 0.0004, "platform": "85mm — ZiS-S-53 / D-5T (T-34-85)"},
            "88mm_pzgr39_kwk36": {"name": "88mm PzGr 39 APCBC-HE (KwK 36)", "type": "APHECBC", "calibre": 88.0, "length_mm": 310.0, "speed": 773.0, "he_filler_g": 59.0, "he_type": "FP02", "fuze_delay": 0.0003, "platform": "88mm — 8.8cm KwK 36 L/56 (Tiger I)"},
            "90mm_m82_apcbc": {"name": "90mm M82 APCBC-HE", "type": "APHECBC", "calibre": 90.0, "length_mm": 325.0, "speed": 853.0, "he_filler_g": 140.0, "he_type": "EXPLOSIVE_D", "fuze_delay": 0.0004, "platform": "90mm — M3 / T15E1 (M26 Pershing / Super Pershing)"},
            "90mm_t33_ap": {"name": "90mm T33 AP-T (High-Velocity)", "type": "AP", "calibre": 90.0, "length_mm": 320.0, "speed": 975.0, "platform": "90mm — M3 / T15E1 (M26 Pershing / Super Pershing)"},
            "100mm_br412d_apcbc": {"name": "100mm BR-412D APCBC-HE", "type": "APHECBC", "calibre": 100.0, "length_mm": 360.0, "speed": 887.0, "he_filler_g": 61.0, "he_type": "A_IX_2", "fuze_delay": 0.0004, "platform": "100mm — D-10T (T-54 / T-55 / SU-100)"},
            "105mm_m735_apfsds": {"name": "105mm M735 APFSDS (WHA)", "type": "APFSDS", "calibre": 105.0, "speed": 1501.0, "core_material": "MAT_TUNGSTEN", "platform": "105mm — Royal Ordnance L7 / M68 (Centurion / Leopard 1 / M60)"},
            "120mm_m829a3_apfsds": {"name": "120mm M829A3 APFSDS (DU)", "type": "APFSDS", "calibre": 120.0, "speed": 1555.0, "core_material": "MAT_DU", "platform": "120mm — Rh120 L/44-L/55 & M256 (Leopard 2A6 / M1A2 Abrams)"},
            "122mm_br471d_apcbc": {"name": "122mm BR-471D APCBC-HE", "type": "APHECBC", "calibre": 122.0, "length_mm": 435.0, "speed": 795.0, "he_filler_g": 156.0, "he_type": "A_IX_2", "fuze_delay": 0.0004, "platform": "122mm — D-25T (IS-2 / IS-3)"},
            "125mm_3bm60_svinets": {"name": "125mm 3BM60 Svinets-2 APFSDS (WHA)", "type": "APFSDS", "calibre": 125.0, "speed": 1660.0, "core_material": "MAT_TUNGSTEN", "platform": "125mm — 2A46M (T-72B3 / T-80U / T-90M)"},
            "128mm_pzgr43_apcbc": {"name": "128mm PzGr 43 APCBC-HE", "type": "APHECBC", "calibre": 128.0, "length_mm": 460.0, "speed": 920.0, "he_filler_g": 550.0, "he_type": "FP02", "fuze_delay": 0.0004, "platform": "128mm — 12.8cm PaK 44 L/55 (Jagdtiger / Maus)"},
            "152mm_br540b_aphe": {"name": "152mm BR-540B APHEBC", "type": "APHE", "calibre": 152.0, "length_mm": 510.0, "speed": 600.0, "he_filler_g": 660.0, "he_type": "TNT", "fuze_delay": 0.0005, "platform": "152mm — ML-20S / M-10T (ISU-152 / KV-2)"},
        }
        for k_b, v_b in builtin_extra.items():
            if k_b not in ammo_presets:
                ammo_presets[k_b] = v_b

        def _classify_gun_group(p_info):
            if p_info.get("platform"):
                return float(p_info.get("calibre", 75.0)), str(p_info["platform"])
            cal = float(p_info.get("calibre", 75.0))
            nm = str(p_info.get("name", "")).upper()
            if cal <= 13.5:
                return cal, "12.7mm — M2 Browning Heavy MG"
            if cal <= 16.0:
                return cal, "14.5mm — KPV Heavy MG (BTR-80 / PTRS)"
            if cal <= 22.0:
                return cal, "20mm — M61 Vulcan / 2cm KwK 38"
            if cal <= 32.0:
                return cal, "30mm — 2A42 / Bushmaster II Autocannon (BMP-2 / Bradley)"
            if cal <= 40.0:
                return cal, "37mm — 3.7cm KwK 36 (Pz.III E / Pak 36)"
            if cal <= 55.0:
                return cal, "50mm — 5cm KwK 39 L/60 (Pz.III L/M)"
            if abs(cal - 75.0) < 0.8:
                if "KWK 42" in nm or "39/42" in nm or "PANTHER" in nm:
                    return 75.2, "75mm — 7.5cm KwK 42 L/70 (Panther)"
                if "M61" in nm or "SHERMAN" in nm:
                    return 75.0, "75mm — M3 L/40 (M4 Sherman)"
                return 75.1, "75mm — 7.5cm KwK 40 L/48 (Pz.IV G/H / StuG III)"
            if abs(cal - 76.0) < 1.2:
                if "MK." in nm or "17" in nm or "FIREFLY" in nm:
                    return 76.2, "76.2mm — QF 17-Pounder (Sherman Firefly / Centurion)"
                return 76.0, "76mm — M1A2 (M4A3E8 Sherman / M18 Hellcat)"
            if abs(cal - 85.0) < 1.5:
                return 85.0, "85mm — ZiS-S-53 / D-5T (T-34-85)"
            if abs(cal - 88.0) < 1.5:
                if "43" in nm or "KING" in nm or "TIGER II" in nm or float(p_info.get("speed", 0)) >= 900:
                    return 88.1, "88mm — 8.8cm KwK 43 L/71 (Tiger II / Jagdpanther)"
                return 88.0, "88mm — 8.8cm KwK 36 L/56 (Tiger I)"
            if abs(cal - 90.0) < 1.5:
                return 90.0, "90mm — M3 / T15E1 (M26 Pershing / Super Pershing)"
            if abs(cal - 100.0) < 1.5:
                return 100.0, "100mm — D-10T (T-54 / T-55 / SU-100)"
            if abs(cal - 105.0) < 1.5:
                return 105.0, "105mm — Royal Ordnance L7 / M68 (Centurion / Leopard 1 / M60)"
            if abs(cal - 120.0) < 1.5:
                return 120.0, "120mm — Rh120 L/44-L/55 & M256 (Leopard 2A6 / M1A2 Abrams)"
            if abs(cal - 122.0) < 1.5:
                return 122.0, "122mm — D-25T (IS-2 / IS-3)"
            if abs(cal - 125.0) < 1.5:
                return 125.0, "125mm — 2A46M (T-72B3 / T-80U / T-90M)"
            if abs(cal - 128.0) < 1.5:
                return 128.0, "128mm — 12.8cm PaK 44 L/55 (Jagdtiger / Maus)"
            if abs(cal - 152.0) < 2.0:
                return 152.0, "152mm — ML-20S / M-10T (ISU-152 / KV-2)"
            if cal >= 175.0:
                return cal, f"{cal:.0f}mm — L4 Heavy Demolition Gun (FV4005 Stage II)"
            return cal, f"{cal:.0f}mm — Heavy Ordnance"

        grouped = {}
        for p_id, p_info in ammo_presets.items():
            p_type = str(p_info.get("type", "AP")).strip().upper()
            if "HEAT" in p_type:
                continue
            sort_cal, grp_name = _classify_gun_group(p_info)
            grouped.setdefault((sort_cal, grp_name), []).append((p_id, p_info))

        sorted_groups = sorted(grouped.items(), key=lambda kv: (kv[0][0], kv[0][1]))

        container = tk.Frame(dlg, bg="#111722")
        container.pack(fill=tk.BOTH, expand=True, padx=12, pady=4)
        canvas = tk.Canvas(container, bg="#111722", highlightthickness=0)
        vscroll = ttk.Scrollbar(container, orient=tk.VERTICAL, command=canvas.yview)
        sub_frame = tk.Frame(canvas, bg="#111722")
        sub_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        win_id = canvas.create_window((0, 0), window=sub_frame, anchor="nw")
        container.bind("<Configure>", lambda e: canvas.itemconfig(win_id, width=e.width - 20))
        canvas.configure(yscrollcommand=vscroll.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vscroll.pack(side=tk.RIGHT, fill=tk.Y)

        def _on_wheel(ev):
            canvas.yview_scroll(int(-1 * (ev.delta / 120)), "units")
        canvas.bind_all("<MouseWheel>", _on_wheel)
        dlg.bind("<Destroy>", lambda e: canvas.unbind_all("<MouseWheel>") if e.widget is dlg else None)

        expanded_state = {grp_name: False for (_, grp_name), _ in sorted_groups}

        def _render_groups(*_args):
            for w in sub_frame.winfo_children():
                w.destroy()
            q = var_q.get().strip().lower()
            for (_scal, grp_name), items in sorted_groups:
                items_sorted = sorted(items, key=lambda kv: (str(kv[1].get("type", "")), float(kv[1].get("speed", 0))))
                if q:
                    grp_match = q in grp_name.lower()
                    filtered = items_sorted if grp_match else [
                        kv for kv in items_sorted
                        if q in str(kv[1].get("name", kv[0])).lower()
                        or q in str(kv[1].get("type", "")).lower()
                        or q in f"{kv[1].get('calibre', '')}"
                    ]
                    if not filtered:
                        continue
                    is_open = True
                else:
                    filtered = items_sorted
                    is_open = expanded_state.get(grp_name, False)

                arrow = "▾" if is_open else "▸"
                hdr_btn = tk.Button(
                    sub_frame,
                    text=f" {arrow}  {grp_name}   ({len(filtered)} round{'s' if len(filtered)!=1 else ''})",
                    anchor="w",
                    font=("Segoe UI", 9, "bold"),
                    bg="#1E293B" if is_open else "#162032",
                    fg="#38BDF8" if is_open else "#CBD5E1",
                    activebackground="#273549",
                    activeforeground="#7DD3FC",
                    relief="flat",
                    padx=8, pady=5,
                    cursor="hand2",
                    command=lambda g=grp_name: [expanded_state.__setitem__(g, not expanded_state.get(g, False)), _render_groups()]
                )
                hdr_btn.pack(fill=tk.X, pady=(3, 1), padx=2)

                if is_open:
                    body = tk.Frame(sub_frame, bg="#0F172A")
                    body.pack(fill=tk.X, padx=(16, 4), pady=(0, 3))
                    for p_id, p_info in filtered:
                        name = p_info.get("name", p_id)
                        sp = float(p_info.get("speed", 1000))
                        cal = float(p_info.get("calibre", 75))
                        pt = str(p_info.get("type", "AP")).upper()
                        he_g = p_info.get("he_filler_g")
                        extra = f" | {he_g:.0f}g HE" if he_g else ""
                        btn_txt = f"• {name}  [{pt} | {sp:.0f} m/s | ø{cal:g}mm{extra}]"
                        b = ttk.Button(body, text=btn_txt, command=lambda p=p_info, d=dlg: [self._apply_proj_preset_from_dict(p), d.destroy()])
                        b.pack(fill=tk.X, pady=1, padx=4)

        def _set_all(val: bool):
            for k in expanded_state:
                expanded_state[k] = val
            _render_groups()

        ttk.Button(bar, text="Expand All", width=10, command=lambda: _set_all(True)).pack(side=tk.LEFT, padx=2)
        ttk.Button(bar, text="Collapse All", width=11, command=lambda: _set_all(False)).pack(side=tk.LEFT, padx=2)
        var_q.trace_add("write", _render_groups)
        _render_groups()

    def _apply_proj_preset_from_dict(self, p_data):
        projs = self.config.get("projectiles", [])
        if not (0 <= self.selected_proj_idx < len(projs)):
            if not projs:
                projs.append({})
            self.selected_proj_idx = 0
        update_dict = {
            "name": p_data.get("name", "Standard Round"),
            "type": p_data.get("type", "APFSDS"),
            "speed": float(p_data.get("speed", 1600.0)),
            "calibre": float(p_data.get("calibre", 100.0)),
            "fuze_delay": float(p_data.get("fuze_delay", 0.0)),
            "x": -550.0, "y": 0.0, "pitch": 0.0, "yaw": 0.0
        }
        if "length_mm" in p_data:
            update_dict["length"] = float(p_data["length_mm"])
        elif "length" in projs[self.selected_proj_idx]:
            del projs[self.selected_proj_idx]["length"]
        if "core_material" in p_data:
            update_dict["core_material"] = str(p_data["core_material"]).upper()
        elif "core_material" in projs[self.selected_proj_idx]:
            del projs[self.selected_proj_idx]["core_material"]
        if "he_filler_g" in p_data:
            update_dict["he_filler_g"] = float(p_data["he_filler_g"])
        elif "he_filler_g" in projs[self.selected_proj_idx]:
            del projs[self.selected_proj_idx]["he_filler_g"]
        if "he_type" in p_data:
            update_dict["he_type"] = str(p_data["he_type"]).upper()
        elif "he_type" in projs[self.selected_proj_idx]:
            del projs[self.selected_proj_idx]["he_type"]
        projs[self.selected_proj_idx].update(update_dict)
        self.refresh_ui()

    def _apply_proj_preset(self, data):
        projs = self.config.get("projectiles", [])
        if not (0 <= self.selected_proj_idx < len(projs)):
            if not projs:
                projs.append({})
            self.selected_proj_idx = 0
        projs[self.selected_proj_idx].update(data)
        self.refresh_ui()

    def _capture_history_snapshot(self):
        clean_cfg = make_json_serializable(self.config)
        cfg_json = json.dumps(
            clean_cfg, sort_keys=True,
            default=lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o) if isinstance(o, (np.floating, np.integer)) else str(o)
        )
        return (cfg_json, int(self.selected_plate_idx), int(self.selected_proj_idx))

    def _schedule_history_snapshot(self):
        if self._history_restoring or self._history_current is None:
            return
        if getattr(self, "_slope_drag_origin", None) is not None:
            return
        if self._history_after_id is not None:
            try:
                self.root.after_cancel(self._history_after_id)
            except Exception:
                pass
        self._history_after_id = self.root.after(300, self._commit_history_snapshot)

    def _commit_history_snapshot(self):
        if self._history_after_id is not None:
            try:
                self.root.after_cancel(self._history_after_id)
            except Exception:
                pass
            self._history_after_id = None
        if self._history_restoring or self._history_current is None:
            return
        snap = self._capture_history_snapshot()
        # Only push if config JSON actually changed (ignores pure camera orbit/pan/zoom)
        if snap[0] != self._history_current[0]:
            self._history_undo.append(self._history_current)
            if len(self._history_undo) > self._history_max:
                self._history_undo.pop(0)
            self._history_current = snap
            self._history_redo.clear()
            self._update_undo_redo_buttons()

    def _update_undo_redo_buttons(self):
        if hasattr(self, "btn_undo"):
            n_u = len(self._history_undo)
            self.btn_undo.config(
                text=f"↩ Undo ({n_u})" if n_u else "↩ Undo",
                state=(tk.NORMAL if n_u else tk.DISABLED)
            )
        if hasattr(self, "btn_redo"):
            n_r = len(self._history_redo)
            self.btn_redo.config(
                text=f"↪ Redo ({n_r})" if n_r else "↪ Redo",
                state=(tk.NORMAL if n_r else tk.DISABLED)
            )

    def _apply_history_snapshot(self, snap):
        cfg_json, sel_p, sel_pr = snap
        self._history_restoring = True
        try:
            self.config = json.loads(cfg_json)
            self.resolution_preset = str(self.config.get("resolution_preset", self.resolution_preset)).lower()
            plates = self.config.get("plates", [])
            projs = self.config.get("projectiles", [])
            self.selected_plate_idx = max(0, min(sel_p, len(plates) - 1)) if plates else 0
            self.selected_proj_idx = max(0, min(sel_pr, len(projs) - 1)) if projs else 0
            self._history_current = snap
            self.refresh_ui()
        finally:
            self._history_restoring = False
        self._update_undo_redo_buttons()

    def undo(self, event=None):
        self._commit_history_snapshot()
        if not self._history_undo:
            return "break"
        prev_snap = self._history_undo.pop()
        if self._history_current is not None:
            self._history_redo.append(self._history_current)
        self._apply_history_snapshot(prev_snap)
        return "break"

    def redo(self, event=None):
        self._commit_history_snapshot()
        if not self._history_redo:
            return "break"
        next_snap = self._history_redo.pop()
        if self._history_current is not None:
            self._history_undo.append(self._history_current)
        self._apply_history_snapshot(next_snap)
        return "break"

    def _on_hotkey_action(self, action):
        try:
            if not self.root.winfo_viewable():
                return None
        except Exception:
            return None
        return action()

    def _nudge_selected_plate(self, dx_mm: float, dy_mm: float):
        """Nudges the currently selected armor plate via arrow keys (ignored while typing in text inputs)."""
        try:
            if not self.root.winfo_viewable():
                return None
            foc = self.root.focus_get()
            if foc is not None and foc.winfo_class() in ("Entry", "TEntry", "TCombobox", "Spinbox", "TSpinbox", "Text"):
                return None
        except Exception:
            return None
        plates = self.config.get("plates", [])
        if not (0 <= self.selected_plate_idx < len(plates)):
            return None
        p = plates[self.selected_plate_idx]
        p["x"] = round(float(p.get("x", 0.0)) + dx_mm, 1)
        p["y"] = round(float(p.get("y", 0.0)) + dy_mm, 1)
        self._populate_plate_form(self.selected_plate_idx)
        self.draw_viewport()
        self._schedule_history_commit()
        return "break"

    def _bind_hotkeys(self):
        top = self.root.winfo_toplevel()
        top.bind("<Control-s>", lambda e: self._on_hotkey_action(self.save_config), add="+")
        top.bind("<Control-S>", lambda e: self._on_hotkey_action(self.save_config), add="+")
        top.bind("<Control-z>", lambda e: self._on_hotkey_action(self.undo), add="+")
        top.bind("<Control-Z>", lambda e: self._on_hotkey_action(self.undo), add="+")
        top.bind("<Control-y>", lambda e: self._on_hotkey_action(self.redo), add="+")
        top.bind("<Control-Y>", lambda e: self._on_hotkey_action(self.redo), add="+")
        top.bind("<Control-Shift-Z>", lambda e: self._on_hotkey_action(self.redo), add="+")
        top.bind("<Control-Shift-z>", lambda e: self._on_hotkey_action(self.redo), add="+")
        # V8.18: Arrow-key nudging for selected plate (10mm normal, 50mm with Shift)
        top.bind("<Left>", lambda e: self._nudge_selected_plate(-10.0, 0.0), add="+")
        top.bind("<Right>", lambda e: self._nudge_selected_plate(10.0, 0.0), add="+")
        top.bind("<Up>", lambda e: self._nudge_selected_plate(0.0, 10.0), add="+")
        top.bind("<Down>", lambda e: self._nudge_selected_plate(0.0, -10.0), add="+")
        top.bind("<Shift-Left>", lambda e: self._nudge_selected_plate(-50.0, 0.0), add="+")
        top.bind("<Shift-Right>", lambda e: self._nudge_selected_plate(50.0, 0.0), add="+")
        top.bind("<Shift-Up>", lambda e: self._nudge_selected_plate(0.0, 50.0), add="+")
        top.bind("<Shift-Down>", lambda e: self._nudge_selected_plate(0.0, -50.0), add="+")

    def save_config(self):
        try:
            plates = self.config.get("plates", [])
            if 0 <= self.selected_plate_idx < len(plates):
                p = plates[self.selected_plate_idx]
                p["name"] = self.ent_plate_name.get()
                p["height"] = float(self.ent_plate_height.get())
                p["width"] = float(self.ent_plate_width.get())
                p["pitch"] = float(self.ent_plate_pitch.get())
                p["yaw"] = float(self.ent_plate_yaw.get())
                p["x"] = float(self.ent_plate_x.get())
                p["y"] = float(self.ent_plate_y.get())
                z_p = self.ent_plate_z.get().strip()
                p["z"] = float(z_p) if z_p else 0.0

            projs = self.config.get("projectiles", [])
            if 0 <= self.selected_proj_idx < len(projs):
                pr = projs[self.selected_proj_idx]
                pr["name"] = self.ent_proj_name.get()
                pr["type"] = self.cbo_proj_type.get()
                pr["speed"] = float(self.ent_proj_speed.get())
                pr["calibre"] = float(self.ent_proj_calibre.get())
                pr["fuze_delay"] = float(self.ent_proj_fuze.get())
                pr["x"] = float(self.ent_proj_x.get())
                pr["y"] = float(self.ent_proj_y.get())
                z_s = self.ent_proj_z.get().strip()
                pr["z"] = float(z_s) if z_s else 0.0
                len_s = self.ent_proj_len.get().strip()
                if len_s:
                    pr["length"] = float(len_s)
                elif "length" in pr:
                    del pr["length"]
                pr["pitch"] = float(self.ent_proj_pitch.get())
                pr["yaw"] = float(self.ent_proj_yaw.get())
                if hasattr(self, "cbo_proj_core"):
                    cm = self.cbo_proj_core.get().strip().upper()
                    if cm and cm != "AUTO":
                        pr["core_material"] = cm
                    elif "core_material" in pr:
                        del pr["core_material"]
                if hasattr(self, "ent_proj_attack_yaw"):
                    ay_s = self.ent_proj_attack_yaw.get().strip()
                    ay_v = float(ay_s) if ay_s else 0.0
                    if abs(ay_v) > 1e-6:
                        pr["attack_yaw"] = ay_v
                    elif "attack_yaw" in pr:
                        del pr["attack_yaw"]
                if hasattr(self, "ent_proj_spin"):
                    sp_s = self.ent_proj_spin.get().strip()
                    sp_v = float(sp_s) if sp_s else 0.0
                    if abs(sp_v) > 1e-3:
                        pr["spin_rpm"] = sp_v
                    elif "spin_rpm" in pr:
                        del pr["spin_rpm"]
                if hasattr(self, "ent_proj_fire_delay"):
                    fd_s = self.ent_proj_fire_delay.get().strip()
                    fd_v = float(fd_s) if fd_s else 0.0
                    if fd_v > 1e-3:
                        pr["fire_delay_us"] = fd_v
                    elif "fire_delay_us" in pr:
                        del pr["fire_delay_us"]

            arena = self.config.setdefault("arena", {})
            arena["width_m"] = float(self.ent_arena_w.get() or 1.8)
            arena["height_m"] = float(self.ent_arena_h.get() or 1.0)
            arena["depth_m"] = float(self.ent_arena_d.get() or 0.8)
            tx_s = self.ent_arena_tx.get().strip()
            arena["target_x_m"] = float(tx_s) if tx_s else round(arena["width_m"] / 2.0, 2)
            ty_s = self.ent_arena_ty.get().strip()
            arena["target_y_m"] = float(ty_s) if ty_s else round(arena["height_m"] / 2.0, 2)
            tz_s = self.ent_arena_tz.get().strip()
            arena["target_z_m"] = float(tz_s) if tz_s else round(arena["depth_m"] / 2.0, 2)

            clean_config = make_json_serializable(self.config)
            with open(self.config_file, "w", encoding="utf-8") as f:
                json.dump(clean_config, f, indent=4, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
            messagebox.showinfo("Saved", f"Configuration successfully saved to:\n{self.config_file}")
            self.refresh_ui()
        except Exception as e:
            messagebox.showerror("Save Error", f"Failed to save:\n{e}")

    def move_plate_priority(self, delta: int):
        """V9.3.0 Moves selected armor plate up (-1, higher priority) or down (+1, lower priority)."""
        plates = self.config.get("plates", [])
        idx = self.selected_plate_idx
        new_idx = idx + int(delta)
        if not (0 <= idx < len(plates)) or not (0 <= new_idx < len(plates)):
            return
        if hasattr(self, "_push_undo"):
            self._push_undo()
        plates[idx], plates[new_idx] = plates[new_idx], plates[idx]
        self.selected_plate_idx = new_idx
        self.refresh_ui()

    def _on_plate_drag_start(self, event):
        iid = self.plate_tree.identify_row(event.y)
        self._drag_plate_src = int(iid) if (iid and iid.isdigit()) else None

    def _on_plate_drag_motion(self, event):
        if self._drag_plate_src is None:
            return
        iid = self.plate_tree.identify_row(event.y)
        if iid and iid.isdigit():
            self.plate_tree.selection_set(iid)

    def _on_plate_drag_drop(self, event):
        src = self._drag_plate_src
        self._drag_plate_src = None
        if src is None:
            return
        iid = self.plate_tree.identify_row(event.y)
        if not (iid and iid.isdigit()):
            return
        dst = int(iid)
        plates = self.config.get("plates", [])
        if src == dst or not (0 <= src < len(plates)) or not (0 <= dst < len(plates)):
            return
        if hasattr(self, "_push_undo"):
            self._push_undo()
        item = plates.pop(src)
        plates.insert(dst, item)
        self.selected_plate_idx = dst
        self.refresh_ui()

    def refresh_ui(self):
        self.plate_tree.delete(*self.plate_tree.get_children())
        for idx, p in enumerate(self.config.get("plates", [])):
            total_thk = sum(float(l.get("thickness", 0.0)) for l in p.get("layers", []))
            pitch = p.get("pitch", p.get("angle", 0.0))
            self.plate_tree.insert("", "end", iid=str(idx), text=f"#{idx+1}  {p.get('name', 'Plate')}",
                                   values=(p.get("height", 600.0), p.get("width", 500.0), pitch, total_thk))

        if self.config.get("plates"):
            self.selected_plate_idx = min(self.selected_plate_idx, len(self.config["plates"]) - 1)
            self.plate_tree.selection_set(str(self.selected_plate_idx))
            self._populate_plate_form(self.selected_plate_idx)

        self.proj_tree.delete(*self.proj_tree.get_children())
        for idx, pr in enumerate(self.config.get("projectiles", [])):
            self.proj_tree.insert("", "end", iid=str(idx), text=pr.get("name", "Round"),
                                  values=(pr.get("type", "APFSDS"), pr.get("speed", 1650.0), pr.get("calibre", 32.0)))

        if self.config.get("projectiles"):
            self.selected_proj_idx = min(self.selected_proj_idx, len(self.config["projectiles"]) - 1)
            self.proj_tree.selection_set(str(self.selected_proj_idx))
            self._on_proj_selected()

        arena = self.config.get("arena", {})
        lx = float(arena.get("width_m", 1.8))
        ly = float(arena.get("height_m", 1.0))
        lz = float(arena.get("depth_m", 0.8))
        self.ent_arena_w.delete(0, tk.END)
        self.ent_arena_w.insert(0, str(lx))
        self.ent_arena_h.delete(0, tk.END)
        self.ent_arena_h.insert(0, str(ly))
        self.ent_arena_d.delete(0, tk.END)
        self.ent_arena_d.insert(0, str(lz))

        tx = arena.get("target_x_m", round(lx / 2.0, 2))
        ty = arena.get("target_y_m", round(ly / 2.0, 2))
        tz = arena.get("target_z_m", round(lz / 2.0, 2))
        self.ent_arena_tx.delete(0, tk.END)
        self.ent_arena_tx.insert(0, str(tx))
        self.ent_arena_ty.delete(0, tk.END)
        self.ent_arena_ty.insert(0, str(ty))
        self.ent_arena_tz.delete(0, tk.END)
        self.ent_arena_tz.insert(0, str(tz))

        if hasattr(self, 'lbl_arena_info'):
            self.lbl_arena_info.config(text=f"Domain Volume: {lx*ly*lz:.2f} m³ | Dimensions: {lx*1000:.0f} x {ly*1000:.0f} x {lz*1000:.0f} mm")

        self.update_particle_budget()
        self.draw_viewport()



def main():
    root = tk.Tk()
    app = ArmorBuilder3DApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
