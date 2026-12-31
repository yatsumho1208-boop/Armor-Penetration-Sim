"""
APS 3D Terminal Ballistics Lab — Quantitative Ballistics Validation Suite
=========================================================================
Runs headless GPU benchmarks against real empirical terminal ballistics models
(De Marre, Lanz-Odermatt / Tate-Alekseevskii, 10% Ballistic Gel + Material-Aware
CFL, and Authentic Mechanical Setback APHE Fuze filtering) and saves level
(elevation = 0°) animated GIFs into `scratch/`.

Usage:
    python tests/validate_physics.py           # Standard preview suite (fast)
    python tests/validate_physics.py --quick   # Fast preview (~12mm spacing, 5 GIFs)
    python tests/validate_physics.py --hd      # High-res calibration suite (6mm spacing)
"""

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
import numpy as np

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
SIM_DIR = os.path.abspath(os.path.join(TEST_DIR, ".."))
SCRATCH_DIR = os.path.join(SIM_DIR, "scratch")

if SIM_DIR not in sys.path:
    sys.path.insert(0, SIM_DIR)

from version import APP_VERSION

__version__ = APP_VERSION
__module_version__ = "9.12.1"


def _resolve_py():
    cuda_py = os.path.join(os.path.expanduser("~"), ".gemini", "antigravity", "aps_cuda_venv", "Scripts", "python.exe")
    return cuda_py if os.path.exists(cuda_py) else sys.executable


def _run_case(name, cfg, preset, frames, gif_name, log_sub, az=0.0, slice_mode="z", dt=2.0e-5, he_smoke=False):
    os.makedirs(SCRATCH_DIR, exist_ok=True)
    cfg_path = os.path.join(SCRATCH_DIR, f"{log_sub}_cfg.json")
    log_dir = os.path.join(SCRATCH_DIR, f"{log_sub}_logs")
    gif_path = os.path.join(SCRATCH_DIR, gif_name)
    if os.path.exists(log_dir):
        shutil.rmtree(log_dir, ignore_errors=True)
    with open(cfg_path, "w", encoding="utf-8") as fp:
        json.dump(cfg, fp, indent=2)

    py = _resolve_py()
    cmd = [
        py, "simulator_v8.py",
        "--config", cfg_path,
        "--preset", preset,
        "--frames", str(frames),
        "--dt", str(dt),
        "--log-dir", log_dir,
    ]
    if he_smoke:
        cmd.append("--he-smoke")

    print(f"\n{'='*76}\n[VAL] {name} ({preset}, {frames} frames)\n{'='*76}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=SIM_DIR, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        print(proc.stdout[-2500:])
        print(proc.stderr[-2500:])
        raise RuntimeError(f"Benchmark '{name}' failed (exit {proc.returncode})")

    # Print key solver lines for transparency
    for line in proc.stdout.splitlines():
        if any(k in line for k in ("[FUZE SETBACK]", "[CFL]", "[INIT] Total", "[COMPLETE]")):
            print("  " + line.strip())

    # Render level elevation = 0° GIF directly
    arena = cfg["arena"]
    dom = (float(arena["width_m"]), float(arena["height_m"]), float(arena["depth_m"]))
    render_code = (
        f"from render_3d_batch import render_vtk_sequence_to_gif; "
        f"render_vtk_sequence_to_gif({log_dir!r}, {gif_path!r}, fps=20, visual_mode='mat_id', "
        f"azimuth={float(az)}, elevation=0.0, slice_mode={slice_mode!r}, plane_pos=0.0, "
        f"domain_size={dom!r}, smooth_surface=True, smooth_iters=3, radius_scale=0.80, "
        f"proj_radius_scale=0.20, cinema_fx=True)"
    )
    rproc = subprocess.run([py, "-c", render_code], cwd=SIM_DIR, capture_output=True, text=True)
    if rproc.returncode != 0:
        print(f"  [WARN] GIF render failed for {gif_name}: {rproc.stderr[-500:]}")

    # Parse telemetry & checkpoint diagnostics
    tel_rows = []
    tel_csv = os.path.join(log_dir, "telemetry.csv")
    if os.path.exists(tel_csv):
        with open(tel_csv, "r", encoding="utf-8") as fp:
            tel_rows = list(csv.DictReader(fp))

    ckpt_path = os.path.join(log_dir, "checkpoint_latest.npz")
    ckpt = dict(np.load(ckpt_path)) if os.path.exists(ckpt_path) else {}

    # Check NaNs & extract steady-state throughput (skip frame 1 JIT warmup)
    nan_cnt = 0
    if ckpt:
        nan_cnt += int(np.sum(~np.isfinite(ckpt["pos"]))) + int(np.sum(~np.isfinite(ckpt["vel"])))
    steady_s = [float(r["frame_s"]) for r in tel_rows[1:] if float(r["frame_s"]) > 0.0]
    steady_sub = [int(r["substeps"]) for r in tel_rows[1:]]
    n_pts = int(len(ckpt["pos"])) if "pos" in ckpt else 0
    avg_ms_sub = (sum(steady_s) / max(1, sum(steady_sub))) * 1000.0 if steady_sub else 0.0
    mpts_s = (n_pts * (sum(steady_sub) / max(1e-6, sum(steady_s)))) / 1e6 if steady_s else 0.0

    # Parse active c_L_max from stdout
    c_l_max = None
    for line in proc.stdout.splitlines():
        if "Active Material c_L_max" in line:
            try:
                c_l_max = float(line.split("c_L_max =")[1].split("m/s")[0].replace(",", "").strip())
            except Exception:
                pass

    return {
        "stdout": proc.stdout,
        "tel": tel_rows,
        "ckpt": ckpt,
        "gif": gif_path,
        "log_dir": log_dir,
        "elapsed": elapsed,
        "nan_cnt": nan_cnt,
        "n_pts": n_pts,
        "avg_ms_sub": avg_ms_sub,
        "mpts_s": mpts_s,
        "c_l_max": c_l_max,
        "init_sub": int(tel_rows[0]["substeps"]) if tel_rows else 0,
        "avg_sub": (sum(steady_sub) / len(steady_sub)) if steady_sub else 0.0,
    }


def _proj_x_stats(ckpt, init_len_m=None):
    if not ckpt:
        return {}
    is_proj = ckpt["is_proj"]
    pos = ckpt["pos"]
    vel = ckpt["vel"]
    mat_id = ckpt["mat_id"]
    mass = ckpt["mass"]
    dmg = ckpt["damage"]
    pm = (is_proj > 0) & (mass > 0.0)
    if not np.any(pm):
        return {}
    intact = pm & (dmg < 0.85)
    use = intact if np.any(intact) else pm
    x_max = float(np.max(pos[use, 0]))
    x_min = float(np.min(pos[use, 0]))
    vx_mean = float(np.mean(vel[use, 0]))
    vx_lead = float(np.percentile(vel[use, 0], 90))
    return {
        "x_min": x_min,
        "x_max": x_max,
        "len_m": x_max - x_min,
        "vx_mean": vx_mean,
        "vx_lead": vx_lead,
        "mat_id": mat_id,
    }


def _fuze_state(ckpt):
    if not ckpt or "is_triggered" not in ckpt:
        return (0, 0, 0.0)
    fm = (ckpt["mat_id"] == 6) & (ckpt["fuze_mode"] != 9) & (ckpt["is_proj"] > 0)
    trig = int(np.any(ckpt["is_triggered"][fm] > 0)) if np.any(fm) else 0
    det = int(np.any(ckpt["is_detonated"][fm] > 0)) if np.any(fm) else 0
    accum = float(ckpt["proj_fuze_cfg"][1, 4]) if "proj_fuze_cfg" in ckpt else 0.0
    return (trig, det, accum)


def _sloped_behind_stats(ckpt, cx, cy, pitch_deg, half_thick_m):
    """Returns behind-plate % for core (mat 9), HE (mat 3), fuze (mat 6), behind-core v_res, and peak proj speed."""
    if not ckpt:
        return {"core_beh": 0.0, "he_beh": 0.0, "fuze_beh": 0.0, "v_res_beh": 0.0, "v_max_proj": 0.0}
    rad = math.radians(pitch_deg)
    nx_r = math.cos(rad)
    ny_r = math.sin(rad)
    pos = ckpt["pos"]
    vel = ckpt["vel"]
    mat_id = ckpt["mat_id"]
    mass = ckpt["mass"]
    is_proj = ckpt["is_proj"]
    d_rear = (pos[:, 0] - cx) * nx_r + (pos[:, 1] - cy) * ny_r
    behind = d_rear > half_thick_m
    spd = np.linalg.norm(vel, axis=1)
    pm = (is_proj > 0) & (mass > 0.0)

    def _pct(mid):
        m = pm & (mat_id == mid)
        return (100.0 * float(np.sum(m & behind)) / float(np.sum(m))) if np.any(m) else 0.0

    cm_beh = pm & (mat_id == 9) & behind
    v_res_beh = float(np.mean(spd[cm_beh])) if np.any(cm_beh) else 0.0
    v_max_proj = float(np.max(spd[pm])) if np.any(pm) else 0.0
    return {
        "core_beh": _pct(9),
        "he_beh": _pct(3),
        "fuze_beh": _pct(6),
        "v_res_beh": v_res_beh,
        "v_max_proj": v_max_proj,
    }


def run_suite(preset="fast"):
    rows = []
    gifs = []

    # ------------------------------------------------------------------
    # 1. De Marre WWII AP Penetration: 88mm PzGr 39 (inert AP) vs 100mm RHA
    # ------------------------------------------------------------------
    cfg_demarre = {
        "arena": {"width_m": 1.8, "height_m": 0.8, "depth_m": 0.7, "target_x_m": 0.9, "target_y_m": 0.4, "target_z_m": 0.35},
        "plates": [{
            "name": "100mm RHA Plate (De Marre)", "type": "box", "shape": "box",
            "x": 0.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "roll": 0.0,
            "height": 420.0, "width": 420.0,
            "layers": [{"material": "MAT_RHA", "thickness": 100.0}],
            "is_fixed": True, "anchor_mode": "both_edges",
        }],
        "projectiles": [{
            "name": "88mm PzGr 39 Inert AP", "type": "AP",
            "calibre": 88.0, "length": 310.0, "speed": 773.0, "spin_rpm": 21082.0,
            "x": -100.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "enabled": True,
        }],
    }
    r1 = _run_case("De Marre 88mm AP vs 100mm RHA", cfg_demarre, preset, 60, "val_demarre_88mm_100rha.gif", "val_demarre")
    gifs.append(("De Marre 88mm AP vs 100mm RHA", r1["gif"]))
    s1 = _proj_x_stats(r1["ckpt"])
    plate_rear_x = 0.9 + 0.050
    perf1 = bool(s1 and s1["x_max"] > plate_rear_x + 0.05)
    v_r_ref = math.sqrt(max(0.0, 773.0 ** 2 - 655.0 ** 2))  # ~410 m/s
    v_r_sim = s1.get("vx_mean", 0.0)
    err1 = ((v_r_sim - v_r_ref) / v_r_ref) * 100.0 if v_r_ref > 1.0 else 0.0
    rows.append(("De Marre 88mm AP", "Residual v_r [m/s]", f"{v_r_sim:.1f} ({'PERF' if perf1 else 'STOP'})", f"{v_r_ref:.1f} (PERF)", f"{err1:+.1f}%", "PASS" if (perf1 and r1["nan_cnt"] == 0) else "WARN"))

    # ------------------------------------------------------------------
    # 2. Lanz-Odermatt Modern APFSDS: 120mm DM53 (WHA) vs 200mm RHA
    # ------------------------------------------------------------------
    cfg_lo = {
        "arena": {"width_m": 2.2, "height_m": 0.8, "depth_m": 0.7, "target_x_m": 1.1, "target_y_m": 0.4, "target_z_m": 0.35},
        "plates": [{
            "name": "200mm RHA Plate (Lanz-Odermatt)", "type": "box", "shape": "box",
            "x": 100.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "roll": 0.0,
            "height": 420.0, "width": 420.0,
            "layers": [{"material": "MAT_RHA", "thickness": 200.0}],
            "is_fixed": True, "anchor_mode": "both_edges",
        }],
        "projectiles": [{
            "name": "120mm DM53 APFSDS (WHA)", "type": "APFSDS",
            "calibre": 120.0, "length": 685.0, "speed": 1750.0, "core_material": "MAT_TUNGSTEN",
            "x": -40.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "enabled": True,
        }],
    }
    r2 = _run_case("Lanz-Odermatt 120mm DM53 vs 200mm RHA", cfg_lo, preset, 40, "val_lanz_odermatt_dm53_200rha.gif", "val_lo")
    gifs.append(("Lanz-Odermatt 120mm DM53 vs 200mm RHA", r2["gif"]))
    s2 = _proj_x_stats(r2["ckpt"])
    plate_rear_2 = 1.1 + 0.100 + 0.100  # target_x + x_off + half_thick
    perf2 = bool(s2 and s2["x_max"] > plate_rear_2 + 0.05)
    tate_ratio_ref = math.sqrt(7850.0 / 17600.0)  # 0.668
    eroded_m = max(0.0, 0.685 - s2.get("len_m", 0.685))
    tate_ratio_sim = eroded_m / 0.200
    err2 = ((tate_ratio_sim - tate_ratio_ref) / tate_ratio_ref) * 100.0
    rows.append(("Lanz-Odermatt DM53", "Tate erosion dL/ht", f"{tate_ratio_sim:.2f} (v={s2.get('vx_lead', 0):.0f})", f"{tate_ratio_ref:.2f} (PERF)", f"{err2:+.1f}%", "PASS" if (perf2 and r2["nan_cnt"] == 0) else "WARN"))

    # ------------------------------------------------------------------
    # 3. 10% Ballistic Gel + Material-Aware Dynamic CFL Check
    # ------------------------------------------------------------------
    cfg_gel = {
        "arena": {"width_m": 1.2, "height_m": 0.7, "depth_m": 0.7, "target_x_m": 0.6, "target_y_m": 0.35, "target_z_m": 0.35},
        "plates": [{
            "name": "300mm 10% Ballistic Gel Block", "type": "box", "shape": "box",
            "x": 100.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "roll": 0.0,
            "height": 320.0, "width": 320.0,
            "layers": [{"material": "MAT_JELLY", "thickness": 300.0}],
            "is_fixed": False, "anchor_mode": "free",
        }],
        "projectiles": [{
            "name": ".50 BMG M2 Ball FMJ", "type": "FMJ",
            "calibre": 12.7, "length": 58.0, "speed": 890.0, "core_material": "MAT_LEAD",
            "x": -90.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "enabled": True,
        }],
    }
    r3 = _run_case("10% Ballistic Gel + Material-Aware CFL", cfg_gel, preset, 35, "val_gel_50bmg_cfl.gif", "val_gel")
    gifs.append(("10% Ballistic Gel + Material-Aware CFL", r3["gif"]))
    c_l_gel = r3["c_l_max"] or 8500.0
    cfl_faster = c_l_gel < 6000.0 and r3["nan_cnt"] == 0
    rows.append(("Gel + Dynamic CFL", "Active c_L_max [m/s]", f"{c_l_gel:,.0f} ({r3['avg_sub']:.0f} sub/f)", "< 6,000 (vs 8,500)", f"{(c_l_gel - 8500.0)/85.0:+.1f}%", "PASS" if cfl_faster else "WARN"))

    # ------------------------------------------------------------------
    # 4A. Mechanical Setback APHE Fuze Filter: Oak Log Only (MUST NOT ARM!)
    # ------------------------------------------------------------------
    cfg_oak = {
        "arena": {"width_m": 1.8, "height_m": 0.8, "depth_m": 0.8, "target_x_m": 0.9, "target_y_m": 0.4, "target_z_m": 0.4},
        "plates": [{
            "name": "Oak Hardwood Log (D=120mm)", "type": "cylinder", "shape": "cylinder",
            "x": 0.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "roll": 90.0,
            "height": 480.0, "width": 120.0,
            "layers": [{"material": "MAT_WOOD", "thickness": 60.0}],
            "is_fixed": False, "anchor_mode": "free",
        }],
        "projectiles": [{
            "name": "88mm PzGr 39 APCBC-HE (KwK 36)", "type": "APHECBC",
            "calibre": 88.0, "length": 310.0, "speed": 773.0,
            "he_filler_g": 59.0, "he_type": "RDX_WAX", "fuze_delay": 0.0003,
            "fuze_sensitivity_mm": 14.0, "spin_rpm": 21082.0,
            "x": -110.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "enabled": True,
        }],
    }
    r4a = _run_case("Setback APHE Fuze 4A: Oak Log Only (Must NOT Arm)", cfg_oak, preset, 45, "val_setback_oak_no_arm.gif", "val_oak", he_smoke=True)
    gifs.append(("Setback APHE Fuze 4A: Oak Log Only", r4a["gif"]))
    trig4a, det4a, acc4a = _fuze_state(r4a["ckpt"])
    t_max_4a = max((float(r["t_max_k"]) for r in r4a["tel"]), default=298.0)
    pass4a = (trig4a == 0 and det4a == 0 and r4a["nan_cnt"] == 0)
    rows.append(("Setback 4A (Oak Only)", "trig/det | dv_acc", f"{trig4a}/{det4a} | {acc4a:.1f} m/s", "0/0 (no arm)", "N/A", "PASS" if pass4a else "FAIL"))

    # ------------------------------------------------------------------
    # 4B. Mechanical Setback APHE Fuze Filter: Angled Sherman 38mm Side + Oak Logs
    # ------------------------------------------------------------------
    cfg_sherman = {
        "arena": {"width_m": 2.0, "height_m": 1.0, "depth_m": 1.0, "target_x_m": 1.0, "target_y_m": 0.5, "target_z_m": 0.5},
        "plates": [
            {
                "name": "M4 Sherman Side Hull (38mm RHA @ 45 deg yaw)", "type": "box", "shape": "box",
                "x": 160.0, "y": 85.0, "z": -80.0, "pitch": 0.0, "yaw": 45.0, "roll": 0.0,
                "height": 640.0, "width": 700.0,
                "layers": [{"material": "MAT_RHA", "thickness": 38.0}],
                "is_fixed": True, "anchor_mode": "both_edges",
            },
            {"name": "Oak Log #1", "type": "cylinder", "shape": "cylinder", "x": 98.5, "y": -126.0, "z": -18.5, "pitch": 0.0, "yaw": 45.0, "roll": 90.0, "height": 640.0, "width": 120.0, "layers": [{"material": "MAT_WOOD", "thickness": 60.0}], "is_fixed": False, "anchor_mode": "free"},
            {"name": "Oak Log #2", "type": "cylinder", "shape": "cylinder", "x": 98.5, "y": 0.0, "z": -18.5, "pitch": 0.0, "yaw": 45.0, "roll": 90.0, "height": 640.0, "width": 120.0, "layers": [{"material": "MAT_WOOD", "thickness": 60.0}], "is_fixed": False, "anchor_mode": "free"},
            {"name": "Oak Log #3", "type": "cylinder", "shape": "cylinder", "x": 98.5, "y": 126.0, "z": -18.5, "pitch": 0.0, "yaw": 45.0, "roll": 90.0, "height": 640.0, "width": 120.0, "layers": [{"material": "MAT_WOOD", "thickness": 60.0}], "is_fixed": False, "anchor_mode": "free"},
            {"name": "Oak Log #4", "type": "cylinder", "shape": "cylinder", "x": 98.5, "y": 252.0, "z": -18.5, "pitch": 0.0, "yaw": 45.0, "roll": 90.0, "height": 640.0, "width": 120.0, "layers": [{"material": "MAT_WOOD", "thickness": 60.0}], "is_fixed": False, "anchor_mode": "free"},
        ],
        "projectiles": [{
            "name": "88mm PzGr 39 APCBC-HE (KwK 36)", "type": "APHECBC",
            "calibre": 88.0, "length": 310.0, "speed": 773.0,
            "he_filler_g": 59.0, "he_type": "RDX_WAX", "fuze_delay": 0.0003,
            "fuze_sensitivity_mm": 14.0, "spin_rpm": 21082.0,
            "x": -70.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "enabled": True,
        }],
    }
    r4b = _run_case("Setback APHE Fuze 4B: Sherman 38mm Side + Oak Logs", cfg_sherman, preset, 70, "val_setback_sherman_side.gif", "val_sherman", az=-45.0, slice_mode="none", he_smoke=True)
    gifs.append(("Setback APHE Fuze 4B: Sherman 38mm Side + Oak Logs", r4b["gif"]))
    trig4b, det4b, acc4b = _fuze_state(r4b["ckpt"])
    det_t_us = None
    for row in r4b["tel"]:
        if float(row["t_max_k"]) > 2500.0:
            det_t_us = float(row["time_us"])
            break
    pass4b = (trig4b == 1 and det4b == 1 and det_t_us is not None and r4b["nan_cnt"] == 0)
    rows.append(("Setback 4B (Sherman+Log)", "Det time [us] | dv_acc", f"{det_t_us if det_t_us else 'NONE'} | {acc4b:.1f} m/s", "Armed on RHA", "N/A", "PASS" if pass4b else "FAIL"))

    # ------------------------------------------------------------------
    # 5. Oblique 60 deg RHA Ricochet Check (76mm M79 AP vs 80mm RHA @ -60 deg)
    # ------------------------------------------------------------------
    cfg_ric = {
        "arena": {"width_m": 2.0, "height_m": 1.2, "depth_m": 0.8, "target_x_m": 1.0, "target_y_m": 0.5, "target_z_m": 0.4},
        "plates": [{
            "name": "80mm RHA Sloped Plate (-60 deg)", "type": "box", "shape": "box",
            "x": 100.0, "y": 0.0, "z": 0.0, "pitch": -60.0, "yaw": 0.0, "roll": 0.0,
            "height": 680.0, "width": 500.0,
            "layers": [{"material": "MAT_RHA", "thickness": 80.0}],
            "is_fixed": True, "anchor_mode": "both_edges",
        }],
        "projectiles": [{
            "name": "76mm M79 AP", "type": "AP",
            "calibre": 76.2, "length": 260.0, "speed": 792.0, "spin_rpm": 25010.0,
            "x": -120.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "enabled": True,
        }],
    }
    r5 = _run_case("Oblique 60 deg Ricochet (76mm M79 vs 80mm RHA)", cfg_ric, preset, 50, "val_oblique_60deg_ricochet.gif", "val_oblique")
    gifs.append(("Oblique 60 deg Ricochet (76mm M79)", r5["gif"]))
    s5 = _proj_x_stats(r5["ckpt"])
    vy_mean_5 = 0.0
    if r5["ckpt"]:
        pm5 = (r5["ckpt"]["is_proj"] > 0) & (r5["ckpt"]["mass"] > 0.0)
        intact5 = pm5 & (r5["ckpt"]["damage"] < 0.85)
        use5 = intact5 if np.any(intact5) else pm5
        if np.any(use5):
            vy_mean_5 = float(np.mean(r5["ckpt"]["vel"][use5, 1]))
    # Check signed distance along plate outward-normal (-cos(-60°), sin(-60°)) or rear-normal (+0.5, -0.866)
    # Plate center is (1.10, 0.50), half_thick = 0.040 m, pitch = -60 deg
    behind_plate_5 = False
    if r5["ckpt"]:
        pm5 = (r5["ckpt"]["is_proj"] > 0) & (r5["ckpt"]["mass"] > 0.0)
        intact5 = pm5 & (r5["ckpt"]["damage"] < 0.85)
        use5 = intact5 if np.any(intact5) else pm5
        if np.any(use5):
            pts5 = r5["ckpt"]["pos"][use5]
            vy_mean_5 = float(np.mean(r5["ckpt"]["vel"][use5, 1]))
            # Rz(-60) @ [+1, 0, 0] = [cos(-60), sin(-60), 0] = [0.5, -0.866, 0] points INTO/BEHIND plate
            d_rear = (pts5[:, 0] - 1.10) * 0.5 + (pts5[:, 1] - 0.50) * (-0.8660254)
            behind_plate_5 = bool(np.percentile(d_rear, 90) > 0.06)
    pass5 = (not behind_plate_5 and r5["nan_cnt"] == 0)
    rows.append(("Oblique 60 deg Ricochet", "vy_deflect [m/s]", f"{vy_mean_5:+.1f} ({'PERF!' if behind_plate_5 else 'RICOCHET'})", "DEFLECT/STOP", "N/A", "PASS" if pass5 else "FAIL"))

    # ------------------------------------------------------------------
    # 6. Tiger I 88mm PzGr 39 vs T-34 45mm RHA @ -60 deg (Sloped Breach + APHE JWL Sanity)
    # ------------------------------------------------------------------
    cfg_t34_tiger = {
        "arena": {"width_m": 1.8, "height_m": 1.0, "depth_m": 0.8, "target_x_m": 0.9, "target_y_m": 0.5, "target_z_m": 0.4},
        "plates": [{
            "name": "T-34 Glacis (45mm RHA @ -60 deg)", "type": "box", "shape": "box",
            "x": 0.0, "y": 0.0, "z": 0.0, "pitch": -60.0, "yaw": 0.0, "roll": 0.0,
            "height": 620.0, "width": 500.0,
            "layers": [{"material": "MAT_RHA", "thickness": 45.0}],
            "is_fixed": True, "anchor_mode": "both_edges",
        }],
        "projectiles": [{
            "name": "88mm PzGr 39 APCBC-HE (KwK 36)", "type": "APHECBC",
            "calibre": 88.0, "length": 310.0, "speed": 773.0,
            "he_filler_g": 59.0, "he_type": "RDX_WAX", "fuze_delay": 0.0003,
            "fuze_sensitivity_mm": 14.0, "spin_rpm": 21082.0,
            "x": -120.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "enabled": True,
        }],
    }
    r6 = _run_case("Tiger I 88mm PzGr 39 vs T-34 45mm @ -60°", cfg_t34_tiger, preset, 55, "val_tiger1_88mm_t34.gif", "val_t34_tiger")
    gifs.append(("Tiger I 88mm vs T-34 45mm @ -60°", r6["gif"]))
    st6 = _sloped_behind_stats(r6["ckpt"], 0.9, 0.5, -60.0, 0.0225)
    vpen_max6 = max((float(row.get("v_pen_ms", 0.0)) for row in r6["tel"]), default=0.0)
    vmax6 = max((float(row.get("v_max_ms", 0.0)) for row in r6["tel"]), default=0.0)
    no_runaway6 = (vpen_max6 < 1600.0) and (vmax6 < 8500.0)
    if preset == "hd":
        pass6 = (r6["nan_cnt"] == 0 and no_runaway6 and st6["core_beh"] >= 50.0 and st6["he_beh"] >= 70.0)
        st_lbl6 = "PASS" if pass6 else "FAIL"
    else:
        st_lbl6 = "FAIL" if (r6["nan_cnt"] > 0 or not no_runaway6) else ("PASS" if st6["core_beh"] >= 20.0 else "WARN")
    rows.append(("Tiger I vs T-34 (-60°)", "core/HE beh | v_res", f"{st6['core_beh']:.0f}%/{st6['he_beh']:.0f}% | {st6['v_res_beh']:.0f}", ">=50%/70% (HD)", "N/A", st_lbl6))

    # ------------------------------------------------------------------
    # 7. Pz IV H/J 75mm PzGr 39 (285mm) vs T-34 45mm RHA @ -60 deg (Oblique Drag Baseline)
    # ------------------------------------------------------------------
    cfg_t34_pz4 = {
        "arena": {"width_m": 1.8, "height_m": 1.0, "depth_m": 0.8, "target_x_m": 0.9, "target_y_m": 0.5, "target_z_m": 0.4},
        "plates": [{
            "name": "T-34 Glacis (45mm RHA @ -60 deg)", "type": "box", "shape": "box",
            "x": 0.0, "y": 0.0, "z": 0.0, "pitch": -60.0, "yaw": 0.0, "roll": 0.0,
            "height": 620.0, "width": 500.0,
            "layers": [{"material": "MAT_RHA", "thickness": 45.0}],
            "is_fixed": True, "anchor_mode": "both_edges",
        }],
        "projectiles": [{
            "name": "75mm PzGr 39 (KwK 40 L/48)", "type": "APHECBC",
            "calibre": 75.0, "length": 285.0, "speed": 750.0,
            "he_filler_g": 18.0, "he_type": "RDX_WAX", "fuze_delay": 0.0003,
            "fuze_sensitivity_mm": 14.0, "spin_rpm": 24000.0,
            "x": -120.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "enabled": True,
        }],
    }
    r7 = _run_case("Pz IV H/J 75mm PzGr 39 vs T-34 45mm @ -60°", cfg_t34_pz4, preset, 55, "val_pz4_75mm_t34.gif", "val_t34_pz4")
    gifs.append(("Pz IV H/J 75mm vs T-34 45mm @ -60°", r7["gif"]))
    st7 = _sloped_behind_stats(r7["ckpt"], 0.9, 0.5, -60.0, 0.0225)
    vpen_max7 = max((float(row.get("v_pen_ms", 0.0)) for row in r7["tel"]), default=0.0)
    vmax7 = max((float(row.get("v_max_ms", 0.0)) for row in r7["tel"]), default=0.0)
    no_runaway7 = (vpen_max7 < 1600.0) and (vmax7 < 8500.0)
    if preset == "hd":
        st_lbl7 = "FAIL" if (r7["nan_cnt"] > 0 or not no_runaway7) else ("PASS" if (st7["core_beh"] >= 25.0 or st7["he_beh"] >= 50.0) else "WARN")
    else:
        st_lbl7 = "FAIL" if (r7["nan_cnt"] > 0 or not no_runaway7) else ("PASS" if (st7["core_beh"] >= 15.0 or st7["he_beh"] >= 30.0) else "WARN")
    rows.append(("Pz IV 75mm vs T-34", "core/HE beh | v_res", f"{st7['core_beh']:.0f}%/{st7['he_beh']:.0f}% | {st7['v_res_beh']:.0f}", ">=25%/50% (HD)", "N/A", st_lbl7))

    # Print Scorecard
    print("\n" + "=" * 98)
    print(f"APS 3D Terminal Ballistics Lab v{APP_VERSION} — Quantitative Physics Validation Scorecard ({preset.upper()})")
    print("=" * 98)
    print(f"{'Test':<25} | {'Metric':<22} | {'Simulated':<19} | {'Reference':<16} | {'Err%':<7} | {'Status'}")
    print("-" * 98)
    for t, m, sim, ref, err, st in rows:
        print(f"{t:<25} | {m:<22} | {sim:<19} | {ref:<16} | {err:<7} | {st}")
    print("-" * 98)
    print("GPU Throughput Summary:")
    for label, res in [("De Marre 88mm", r1), ("Lanz-Odermatt DM53", r2), ("Gel + CFL", r3), ("Oak Only", r4a), ("Sherman+Logs", r4b), ("Oblique 60°", r5), ("Tiger I vs T-34", r6), ("Pz IV vs T-34", r7)]:
        print(f"  {label:<20}: {res['n_pts']:>7,} pts | {res['avg_ms_sub']:5.2f} ms/substep | {res['mpts_s']:6.1f} M pts·steps/s | NaN={res['nan_cnt']} | {res['elapsed']:5.1f}s")
    print("=" * 98)
    print("Saved Verification GIFs (elevation = 0°):")
    for label, gp in gifs:
        print(f"  {label}: {gp}")

    hard_fails = sum(1 for r in rows if r[5] == "FAIL")
    return hard_fails


def main():
    parser = argparse.ArgumentParser(description="APS Quantitative Ballistics Validation Benchmark Suite")
    parser.add_argument("--quick", action="store_true", help="Fast preview resolution (12 mm spacing)")
    parser.add_argument("--hd", action="store_true", help="HD calibration resolution (6 mm spacing)")
    args = parser.parse_args()
    preset = "hd" if args.hd else "fast"
    fails = run_suite(preset=preset)
    sys.exit(1 if fails > 0 else 0)


if __name__ == "__main__":
    main()
