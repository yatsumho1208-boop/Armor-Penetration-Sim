"""
APS 3D Terminal Ballistics Lab — Headless Automated Regression Suite
====================================================================
Verifies syntax, imports, hybrid versioning, headless zero-Tkinter guarantee,
preset & STL asset integrity, and GPU physics smoke tests with elevation-0° GIFs.

Usage:
    python tests/run_regression.py          # Full suite (checks + GPU smoke tests + GIFs)
    python tests/run_regression.py --quick  # Fast checks only (~2 s, no GPU sims)
"""

import argparse
import glob
import json
import os
import py_compile
import re
import subprocess
import sys
import time
import numpy as np

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
SIM_DIR = os.path.abspath(os.path.join(TEST_DIR, ".."))
SCRATCH_DIR = os.path.join(SIM_DIR, "scratch")
PRESETS_DIR = os.path.join(SIM_DIR, "presets")

if SIM_DIR not in sys.path:
    sys.path.insert(0, SIM_DIR)

from version import APP_VERSION

__version__ = APP_VERSION
__module_version__ = "9.8.0"

SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")


def _resolve_py():
    cuda_py = os.path.join(os.path.expanduser("~"), ".gemini", "antigravity", "aps_cuda_venv", "Scripts", "python.exe")
    return cuda_py if os.path.exists(cuda_py) else sys.executable


def check_syntax_and_versioning():
    print("\n[CHECK 1] Syntax, Hybrid Versioning & Zero-Tkinter Headless Imports")
    errors = []
    py_files = sorted(glob.glob(os.path.join(SIM_DIR, "*.py")))
    py_files += [os.path.abspath(__file__)]

    if not SEMVER_RE.match(APP_VERSION):
        errors.append(f"Invalid APP_VERSION: {APP_VERSION!r}")

    for path in py_files:
        name = os.path.relpath(path, SIM_DIR)
        try:
            py_compile.compile(path, doraise=True)
        except Exception as exc:
            errors.append(f"py_compile failed for {name}: {exc}")
            continue

        txt = open(path, "r", encoding="utf-8", errors="ignore").read()
        m_mod = re.search(r'__module_version__\s*=\s*"([^"]+)"', txt)
        if not m_mod:
            errors.append(f"Missing __module_version__ in {name}")
        elif not SEMVER_RE.match(m_mod.group(1)):
            errors.append(f"Invalid __module_version__ ({m_mod.group(1)!r}) in {name}")
        else:
            print(f"  OK  {name:<28} __module_version__ = {m_mod.group(1)}")

    # Verify legacy files are removed
    for legacy in ("aps_v8_app.py", "smooth_frame_viewer_3d.py"):
        if os.path.exists(os.path.join(SIM_DIR, legacy)):
            errors.append(f"Legacy file still present: {legacy}")

    # Verify importing mesh_utils and simulator_v8 does NOT drag in tkinter
    probe = (
        "import sys; sys.path.insert(0, r'" + SIM_DIR + "'); "
        "import mesh_utils, simulator_v8; "
        "tk_loaded = ('tkinter' in sys.modules) or ('_tkinter' in sys.modules); "
        "print('TK_LOADED=' + str(tk_loaded)); "
        "assert not tk_loaded, 'tkinter leaked into headless import!'"
    )
    proc = subprocess.run([_resolve_py(), "-c", probe], capture_output=True, text=True, cwd=SIM_DIR)
    if proc.returncode != 0:
        errors.append(f"Headless import check failed: {proc.stdout.strip()} {proc.stderr.strip()}")
    else:
        print(f"  OK  Headless import check (mesh_utils + simulator_v8): zero tkinter loaded")

    return errors


def check_presets_and_assets():
    print("\n[CHECK 2] Preset JSON Schema, Material/Shell Keys & STL Assets")
    errors = []
    import material_models_3d as mm

    valid_mats = set()
    for k, v in vars(mm).items():
        if k.startswith("MAT_") and isinstance(v, int):
            valid_mats.add(k)
    valid_shells = set(mm.SHELL_NAME_MAP.keys())
    valid_he = set(mm.EXPLOSIVE_TYPES.keys())

    # 1. Ammunition presets
    ammo_files = sorted(glob.glob(os.path.join(PRESETS_DIR, "ammunition", "*.json")))
    seen_ammo_ids = set()
    for fp in ammo_files:
        rel = os.path.relpath(fp, SIM_DIR)
        try:
            d = json.load(open(fp, "r", encoding="utf-8"))
        except Exception as exc:
            errors.append(f"{rel}: invalid JSON ({exc})")
            continue
        aid = d.get("id") or os.path.splitext(os.path.basename(fp))[0]
        if aid in seen_ammo_ids:
            errors.append(f"{rel}: duplicate ammo id '{aid}'")
        seen_ammo_ids.add(aid)
        if not d.get("name"):
            errors.append(f"{rel}: missing name")
        stype = str(d.get("type", "")).strip().upper()
        if stype not in valid_shells:
            errors.append(f"{rel}: unknown shell type '{stype}'")
        if d.get("he_type") and str(d["he_type"]).strip().upper() not in valid_he:
            errors.append(f"{rel}: unknown he_type '{d['he_type']}'")
        if d.get("core_material") and d["core_material"] not in valid_mats:
            errors.append(f"{rel}: unknown core_material '{d['core_material']}'")

    # 2. Plate presets
    plate_files = sorted(glob.glob(os.path.join(PRESETS_DIR, "plates", "*.json")))
    for fp in plate_files:
        rel = os.path.relpath(fp, SIM_DIR)
        try:
            d = json.load(open(fp, "r", encoding="utf-8"))
        except Exception as exc:
            errors.append(f"{rel}: invalid JSON ({exc})")
            continue
        if not d.get("name"):
            errors.append(f"{rel}: missing name")
        layers = d.get("layers", [])
        if not layers:
            errors.append(f"{rel}: missing layers")
        for lyr in layers:
            if lyr.get("material") not in valid_mats:
                errors.append(f"{rel}: unknown layer material '{lyr.get('material')}'")

    # 3. Armor & Scenario presets
    combo_files = (
        sorted(glob.glob(os.path.join(PRESETS_DIR, "armor", "*.json")))
        + sorted(glob.glob(os.path.join(PRESETS_DIR, "scenarios", "*.json")))
    )
    for fp in combo_files:
        rel = os.path.relpath(fp, SIM_DIR)
        try:
            d = json.load(open(fp, "r", encoding="utf-8"))
        except Exception as exc:
            errors.append(f"{rel}: invalid JSON ({exc})")
            continue
        if not d.get("name") and not d.get("plates"):
            errors.append(f"{rel}: empty armor/scenario preset")
        for pl in d.get("plates", []):
            for lyr in pl.get("layers", []):
                mat = lyr.get("material")
                if mat not in valid_mats:
                    errors.append(f"{rel}: unknown plate layer material '{mat}'")
            mf = pl.get("mesh_file")
            if mf:
                cand = mf if os.path.isabs(mf) else os.path.join(SIM_DIR, mf)
                if not os.path.exists(cand):
                    errors.append(f"{rel}: missing mesh_file '{mf}'")
        for pr in d.get("projectiles", []):
            stype = str(pr.get("type", "AP")).strip().upper()
            if stype not in valid_shells:
                errors.append(f"{rel}: unknown projectile type '{stype}'")
            if pr.get("he_type") and str(pr["he_type"]).strip().upper() not in valid_he:
                errors.append(f"{rel}: unknown he_type '{pr['he_type']}'")
            if pr.get("core_material") and pr["core_material"] not in valid_mats:
                errors.append(f"{rel}: unknown core_material '{pr['core_material']}'")

    # Verify simulation_config.json no longer carries duplicate ammunition_presets
    sim_cfg = json.load(open(os.path.join(SIM_DIR, "simulation_config.json"), "r", encoding="utf-8"))
    if "ammunition_presets" in sim_cfg:
        errors.append("simulation_config.json still contains redundant 'ammunition_presets'")

    print(
        f"  Validated {len(ammo_files)} ammo | {len(plate_files)} plate | "
        f"{len(combo_files)} armor/scenario presets -> {len(errors)} errors"
    )
    return errors


def check_gui_imports():
    print("\n[CHECK 3] Desktop & Builder GUI Module Imports")
    errors = []
    py_exe = _resolve_py()
    for mod in ("aps_desktop_app", "armor_builder_3d", "frame_viewer_3d", "render_3d_batch"):
        probe = (
            f"import sys; sys.path.insert(0, r'{SIM_DIR}'); "
            f"import {mod} as m; print(m.__name__, m.__version__, m.__module_version__)"
        )
        proc = subprocess.run([py_exe, "-c", probe], capture_output=True, text=True, cwd=SIM_DIR)
        if proc.returncode != 0:
            errors.append(f"Import failed for {mod}: {proc.stderr.strip() or proc.stdout.strip()}")
        else:
            print(f"  OK  {proc.stdout.strip()}")
    return errors


def run_gpu_smoke_tests():
    print("\n[CHECK 4] GPU Physics Smoke Tests + Elevation-0° Verification GIFs")
    from render_3d_batch import fast_parse_vtk_3d, render_vtk_sequence_to_gif

    os.makedirs(SCRATCH_DIR, exist_ok=True)
    py_exe = _resolve_py()
    errors = []
    summaries = []

    cases = [
        {
            "id": "ap_rha",
            "preset": "balanced",
            "frames": 25,
            "dt": 2e-5,
            "translucent": False,
            "gif": "v98_reg_ap_rha.gif",
            "cfg": {
                "arena": {"width_m": 1.6, "height_m": 0.7, "depth_m": 0.6, "target_x_m": 0.85, "target_y_m": 0.35, "target_z_m": 0.30},
                "plates": [{"name": "80mm RHA Test", "type": "box", "height": 420.0, "width": 420.0, "x": 40.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "roll": 0.0, "is_fixed": False, "anchor_mode": "free", "layers": [{"material": "MAT_RHA", "thickness": 80.0}]}],
                "projectiles": [{"name": "76mm M79 AP-T", "type": "AP", "calibre": 76.0, "speed": 900.0, "x": -60.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "fuze_delay": 0.0, "enabled": True}],
            },
        },
        {
            "id": "jhp_sapi_gel",
            "preset": "hd",
            "frames": 25,
            "dt": 1.5e-5,
            "translucent": True,
            "gif": "v98_reg_jhp_sapi_gel.gif",
            "cfg": {
                "arena": {"width_m": 1.0, "height_m": 0.6, "depth_m": 0.5, "target_x_m": 0.55, "target_y_m": 0.30, "target_z_m": 0.25},
                "plates": [
                    {
                        "name": "Level IV SAPI Plate (12mm SiC + 12mm Kevlar)", "type": "mesh",
                        "mesh_file": "presets/sapi_chest_plate.stl", "thickness_mode": "solid",
                        "x": 0.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "roll": 0.0,
                        "height": 300.0, "width": 250.0, "is_fixed": False, "anchor_mode": "free",
                        "layers": [{"material": "MAT_CERAMIC", "thickness": 12.0}, {"material": "MAT_KEVLAR", "thickness": 12.0}],
                    },
                    {
                        "name": "Ballistic Gel Block (180mm)", "type": "box",
                        "x": 115.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "roll": 0.0,
                        "height": 260.0, "width": 260.0, "is_fixed": False, "anchor_mode": "free",
                        "layers": [{"material": "MAT_JELLY", "thickness": 180.0}],
                    },
                ],
                "projectiles": [{"name": ".50 BMG JHP (Hollow-Point Expanding)", "type": "JHP", "calibre": 12.7, "length": 54.0, "speed": 870.0, "core_material": "MAT_LEAD", "x": -55.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "fuze_delay": 0.0, "enabled": True}],
            },
        },
        {
            "id": "glass",
            "preset": "balanced",
            "frames": 25,
            "dt": 1.5e-5,
            "translucent": True,
            "gif": "v98_reg_glass.gif",
            "cfg": {
                "arena": {"width_m": 1.2, "height_m": 0.6, "depth_m": 0.5, "target_x_m": 0.60, "target_y_m": 0.30, "target_z_m": 0.25},
                "plates": [{
                    "name": "Laminated Bulletproof Glass (62mm)", "type": "box",
                    "x": 31.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "roll": 0.0,
                    "height": 340.0, "width": 340.0, "is_fixed": False, "anchor_mode": "free",
                    "layers": [
                        {"material": "MAT_GLASS", "thickness": 18.0},
                        {"material": "MAT_RUBBER", "thickness": 4.0},
                        {"material": "MAT_GLASS", "thickness": 18.0},
                        {"material": "MAT_RUBBER", "thickness": 4.0},
                        {"material": "MAT_GLASS", "thickness": 18.0},
                    ],
                }],
                "projectiles": [{"name": "20mm M53 AP-I (Autocannon)", "type": "AP", "calibre": 20.0, "length": 78.0, "speed": 1030.0, "core_material": "MAT_PROJECTILE_STEEL", "x": -60.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "fuze_delay": 0.0, "enabled": True}],
            },
        },
    ]

    for c in cases:
        cid = c["id"]
        cfg_p = os.path.join(SCRATCH_DIR, f"reg_cfg_{cid}.json")
        log_d = os.path.join(SCRATCH_DIR, f"reg_logs_{cid}")
        gif_p = os.path.join(SCRATCH_DIR, c["gif"])
        os.makedirs(log_d, exist_ok=True)
        for old_f in glob.glob(os.path.join(log_d, "frame_*")):
            try:
                os.remove(old_f)
            except OSError:
                pass
        with open(cfg_p, "w", encoding="utf-8") as fw:
            json.dump(c["cfg"], fw, indent=2)

        t0 = time.time()
        cmd = [
            py_exe, os.path.join(SIM_DIR, "simulator_v8.py"),
            "--device", "auto", "--preset", c["preset"],
            "--frames", str(c["frames"]), "--dt", str(c["dt"]),
            "--config", cfg_p, "--log-dir", log_d,
        ]
        proc = subprocess.run(cmd, cwd=SIM_DIR, capture_output=True, text=True)
        elapsed = time.time() - t0
        if proc.returncode != 0:
            errors.append(f"Smoke test '{cid}' failed (rc={proc.returncode}): {proc.stderr[-400:]}")
            continue

        npzs = sorted(glob.glob(os.path.join(log_d, "frame_*.npz")))
        if len(npzs) < 2:
            errors.append(f"Smoke test '{cid}' produced insufficient frames ({len(npzs)})")
            continue

        nan_cnt = 0
        max_dmg = 0.0
        for fp in (npzs[0], npzs[len(npzs) // 2], npzs[-1]):
            pos, dd = fast_parse_vtk_3d(fp, needed_keys={"velocity", "damage"})
            if pos is None or not np.all(np.isfinite(pos)):
                nan_cnt += 1
            vel = dd.get("velocity")
            if vel is not None and not np.all(np.isfinite(vel)):
                nan_cnt += 1
            dmg = dd.get("damage")
            if dmg is not None and len(dmg) > 0:
                max_dmg = max(max_dmg, float(np.max(dmg)))

        if nan_cnt > 0:
            errors.append(f"Smoke test '{cid}' had {nan_cnt} frames with NaN/Inf")
        if max_dmg <= 0.05:
            errors.append(f"Smoke test '{cid}' showed no target interaction (max_dmg={max_dmg:.3f})")

        ar = c["cfg"]["arena"]
        render_vtk_sequence_to_gif(
            log_d, gif_p, fps=12, visual_mode="mat_id",
            azimuth=0.0, elevation=0.0, slice_mode="side", plane_pos=0.0,
            domain_size=(ar["width_m"], ar["height_m"], ar["depth_m"]),
            width=960, height=480, smooth_surface=True, smooth_iters=3,
            radius_scale=0.80, proj_radius_scale=0.25, cinema_fx=True,
            translucent_media=c["translucent"],
        )
        gif_ok = os.path.exists(gif_p) and os.path.getsize(gif_p) > 1000
        if not gif_ok:
            errors.append(f"Smoke test '{cid}' failed to write valid GIF: {gif_p}")

        # Grab peak P and final V_pen from telemetry.csv
        p_max_gpa, v_end_ms = 0.0, 0.0
        tel_p = os.path.join(log_d, "telemetry.csv")
        if os.path.exists(tel_p):
            import csv
            with open(tel_p, "r", encoding="utf-8") as tf:
                for row in csv.DictReader(tf):
                    p_max_gpa = max(p_max_gpa, float(row.get("p_max_gpa", 0.0) or 0.0))
                    v_end_ms = float(row.get("v_pen_ms", 0.0) or 0.0)

        msg = (
            f"  OK  {cid:<14} | {len(npzs)} frames | D_max={max_dmg:.2f} | "
            f"P_max={p_max_gpa:.1f} GPa | V_end={v_end_ms:.1f} m/s | NaN={nan_cnt} | "
            f"{elapsed:.1f}s | GIF={c['gif']} ({os.path.getsize(gif_p)//1024} KB)"
        )
        print(msg)
        summaries.append(msg)

    return errors, summaries


def main():
    parser = argparse.ArgumentParser(description=f"APS V{APP_VERSION} Headless Regression Suite")
    parser.add_argument("--quick", action="store_true", help="Run fast checks only (no GPU sims)")
    args = parser.parse_args()

    print("=" * 72)
    print(f"APS 3D Terminal Ballistics Lab V{APP_VERSION} — Regression Suite")
    print("=" * 72)

    all_errors = []
    all_errors.extend(check_syntax_and_versioning())
    all_errors.extend(check_presets_and_assets())
    all_errors.extend(check_gui_imports())

    if not args.quick:
        gpu_errs, _ = run_gpu_smoke_tests()
        all_errors.extend(gpu_errs)

    print("\n" + "=" * 72)
    if all_errors:
        print(f"RESULT: FAILED ({len(all_errors)} error(s))")
        for e in all_errors:
            print(f"  FAIL: {e}")
        sys.exit(1)
    print(f"RESULT: ALL CHECKS PASSED (APP_VERSION={APP_VERSION})")
    print("=" * 72)


if __name__ == "__main__":
    main()
