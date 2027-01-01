"""
APS 3D Terminal Ballistics Lab — Local Crash Reporter
=====================================================
Stdlib-only local diagnostic reporter that writes clear plain-text `.txt`
crash reports into `aps_simulator/crash_reports/` whenever:
  1. An unhandled Python exception occurs on the main thread (`sys.excepthook`)
     or any worker thread (`threading.excepthook`).
  2. A native C / Numba / CUDA / OpenGL crash (access violation / SIGSEGV / abort)
     kills the process abruptly — captured via `faulthandler` into a session
     sentinel log and promoted to a full `.txt` report on next startup.

Zero network uploads or telemetry: everything stays strictly local on disk.
"""

import atexit
import csv
import faulthandler
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import threading
import traceback
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

try:
    from version import APP_VERSION
except Exception:
    APP_VERSION = "unknown"

__version__ = APP_VERSION
__module_version__ = "9.14.2"

CRASH_DIR = os.path.join(BASE_DIR, "crash_reports")

_INSTALL_LOCK = threading.Lock()
_IN_CRASH_HANDLER = False
_FAULT_FP = None
_FAULT_PATH = None


def _scrub_user(text: str) -> str:
    """Replaces the local Windows/POSIX username in paths with `<USER>`."""
    if not text:
        return text
    try:
        home = os.path.expanduser("~")
        if home and len(home) > 3:
            text = text.replace(home, "<USER_HOME>")
            text = text.replace(home.replace("\\", "/"), "<USER_HOME>")
        user = os.environ.get("USERNAME") or os.environ.get("USER") or ""
        if user and len(user) >= 3:
            text = re.sub(rf"(?i)([\\/]+users[\\/]+){re.escape(user)}(?=[\\/]|$)", r"\1<USER>", text)
    except Exception:
        pass
    return text


def _diagnose_error(exc_text: str) -> str:
    """Returns a concise plain-English diagnosis hint for common APS failure modes."""
    low = (exc_text or "").lower()
    if any(k in low for k in ("access violation", "segmentation fault", "sigsegv", "fatal python error", "sigabrt")):
        return (
            "Native C / Numba / CUDA / OpenGL memory crash detected. Check the fault stack "
            "frame above (often a Numba bounds issue, GPU driver reset, or OpenGL context loss)."
        )
    if any(k in low for k in ("cuda_error_out_of_memory", "out of memory", "failed to allocate", "bad_alloc", "vram")):
        return (
            "GPU VRAM or system RAM was exhausted. Try a coarser resolution preset "
            "(e.g., HD instead of Ultra/Extreme) or shrink the arena domain size."
        )
    if any(k in low for k in ("nan", "non-finite", "numerical", "cfl", "overflow")):
        return (
            "Numerical instability (NaN/overflow) occurred. Check for extreme impact velocities, "
            "overlapping plates/shells, tiny particle spacing, or reduce timestep `dt`."
        )
    if any(k in low for k in ("modulenotfounderror", "importerror", "no module named", "dll load failed")):
        return (
            "Missing Python dependency or wrong Python environment. Verify you are launching "
            "with the Python 3.12 CUDA venv and that requirements are installed."
        )
    if any(k in low for k in ("permissionerror", "winerror 32", "being used by another process")):
        return (
            "A simulation output file is locked by another process (e.g., Frame Viewer or "
            "OneDrive sync). Close open viewers or pause syncing and retry."
        )
    if any(k in low for k in ("jsondecodeerror", "keyerror")):
        return (
            "A configuration or preset file appears malformed or missing an expected field. "
            "Check `armor_config_3d.json`, `simulation_config.json`, or the loaded preset JSON."
        )
    if any(k in low for k in ("wgpu", "vulkan", "dx12", "opengl", "glerror")):
        return (
            "Graphics backend error (DX12/Vulkan/OpenGL). Update GPU drivers or check if the "
            "integrated GPU hit a buffer/limit restriction."
        )
    return (
        "Unexpected error encountered. Check the traceback below for the exact file and line "
        "number where execution stopped."
    )


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return "not installed"


def _query_gpu_info() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
        ).decode("utf-8", errors="ignore").strip()
        return out if out else "No NVIDIA GPU reported"
    except Exception:
        return "nvidia-smi unavailable (CPU-only or non-NVIDIA GPU)"


def _collect_env_info() -> list:
    lines = [
        f"App Version  : V{APP_VERSION}",
        f"OS           : {platform.platform()}",
        f"Python       : {platform.python_version()} ({_scrub_user(sys.executable)})",
        f"CPU Cores    : {os.cpu_count()}",
        f"GPU          : {_query_gpu_info()}",
        "Packages     : " + ", ".join(
            f"{p}={_pkg_version(p)}"
            for p in ("taichi", "numba", "numpy", "scipy", "PySide6", "PyOpenGL", "imageio")
        ),
    ]
    return lines


def _collect_sim_context(extra_context=None) -> list:
    lines = []
    cfg_path = os.path.join(BASE_DIR, "armor_config_3d.json")
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as fp:
                cfg = json.load(fp)
            arena = cfg.get("arena", {})
            lines.append(
                f"Active Arena : {arena.get('width_m', '?')} x {arena.get('height_m', '?')} x {arena.get('depth_m', '?')} m"
            )
            plates = cfg.get("plates", [])
            lines.append(f"Plates ({len(plates)}):")
            for i, pl in enumerate(plates[:8]):
                lyrs = pl.get("layers", [])
                lyr_txt = ", ".join(f"{l.get('thickness', '?')}mm {l.get('material', '?')}" for l in lyrs)
                lines.append(f"  [{i+1}] {pl.get('name', 'Plate')} ({pl.get('shape', 'box')}, pitch={pl.get('pitch', 0)}°) -> {lyr_txt}")
            projs = cfg.get("projectiles", [])
            en_projs = [pr for pr in projs if pr.get("enabled", True)]
            lines.append(f"Projectiles ({len(en_projs)} enabled / {len(projs)} total):")
            for i, pr in enumerate(en_projs[:6]):
                lines.append(
                    f"  [{i+1}] {pr.get('name', 'Shell')} ({pr.get('type', '?')}, {pr.get('calibre', '?')}mm @ {pr.get('speed', '?')} m/s)"
                )
        except Exception as e:
            lines.append(f"Active Config: (failed to read armor_config_3d.json: {e})")

    tel_path = os.path.join(BASE_DIR, "logs_3d", "telemetry.csv")
    if os.path.exists(tel_path):
        try:
            with open(tel_path, "r", encoding="utf-8") as fp:
                rows = list(csv.DictReader(fp))
            if rows:
                r = rows[-1]
                lines.append(
                    "Last Telemetry: "
                    f"frame={r.get('frame', '?')}, time_us={r.get('time_us', '?')}, "
                    f"v_pen={r.get('v_pen_ms', '?')} m/s, v_max={r.get('v_max_ms', '?')} m/s, "
                    f"p_max={r.get('p_max_gpa', '?')} GPa, t_max={r.get('t_max_k', '?')} K"
                )
        except Exception:
            pass

    if isinstance(extra_context, dict):
        for key, val in extra_context.items():
            if val is None or val == "":
                continue
            if isinstance(val, (list, tuple)):
                lines.append(f"{key}:")
                for item in val[-40:]:
                    lines.append("  " + _scrub_user(str(item)))
            elif isinstance(val, dict):
                lines.append(f"{key}: {_scrub_user(json.dumps(val, default=str))}")
            else:
                lines.append(f"{key}: {_scrub_user(str(val))}")
    return lines or ["(No active simulation context available)"]


def write_crash_report(
    app_name: str,
    exc_type=None,
    exc_value=None,
    exc_tb=None,
    raw_text: str = None,
    extra_context: dict = None,
    tag: str = "",
) -> str:
    """Writes a structured local plain-text crash report and returns its absolute path."""
    os.makedirs(CRASH_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_app = re.sub(r"[^a-zA-Z0-9_-]", "_", str(app_name or "aps"))
    suffix = f"_{tag}" if tag else ""
    out_path = os.path.join(CRASH_DIR, f"crash_{safe_app}{suffix}_{ts}.txt")
    # Avoid overwriting if two crashes occur within the same second
    counter = 1
    while os.path.exists(out_path):
        out_path = os.path.join(CRASH_DIR, f"crash_{safe_app}{suffix}_{ts}_{counter}.txt")
        counter += 1

    if raw_text:
        details = _scrub_user(str(raw_text).strip())
        summary = details.splitlines()[0][:180] if details else "Native crash or fatal error"
    elif exc_type is not None:
        details = _scrub_user("".join(traceback.format_exception(exc_type, exc_value, exc_tb)).strip())
        summary = f"{getattr(exc_type, '__name__', str(exc_type))}: {_scrub_user(str(exc_value))}"[:180]
    else:
        details = "(No traceback captured)"
        summary = "Unknown crash"

    diagnosis = _diagnose_error(details)
    env_lines = _collect_env_info()
    ctx_lines = _collect_sim_context(extra_context=extra_context)

    report = "\n".join([
        "=" * 76,
        f"APS 3D TERMINAL BALLISTICS LAB V{APP_VERSION} — LOCAL CRASH REPORT",
        "=" * 76,
        f"Timestamp    : {datetime.now().isoformat(timespec='seconds')}",
        f"Component    : {safe_app}",
        f"Summary      : {summary}",
        "",
        "--- LIKELY CAUSE / NEXT STEP ---",
        diagnosis,
        "",
        "--- TRACEBACK / FAULT DETAILS ---",
        details,
        "",
        "--- SYSTEM & COMPUTE ENVIRONMENT ---",
        *env_lines,
        "",
        "--- SIMULATION CONTEXT ---",
        *ctx_lines,
        "",
        "=" * 76,
        "Saved locally only (no data was uploaded anywhere).",
        "=" * 76,
        "",
    ])

    with open(out_path, "w", encoding="utf-8", errors="replace") as fp:
        fp.write(report)
    return out_path


def _cleanup_fault_sentinel():
    global _FAULT_FP, _FAULT_PATH
    try:
        faulthandler.disable()
    except Exception:
        pass
    try:
        if _FAULT_FP is not None:
            _FAULT_FP.close()
            _FAULT_FP = None
    except Exception:
        pass
    try:
        if _FAULT_PATH and os.path.exists(_FAULT_PATH):
            os.remove(_FAULT_PATH)
    except Exception:
        pass


def install_crash_reporter(app_name: str, on_crash=None, extra_context_fn=None):
    """
    Installs Python exception hooks + native `faulthandler` session sentinel.
    Returns the path to a promoted native crash report if the *previous* run
    terminated abnormally with native fault output, otherwise `None`.
    """
    global _FAULT_FP, _FAULT_PATH
    os.makedirs(CRASH_DIR, exist_ok=True)
    safe_app = re.sub(r"[^a-zA-Z0-9_-]", "_", str(app_name or "aps"))
    sentinel = os.path.join(CRASH_DIR, f".fault_{safe_app}.log")

    promoted_path = None
    if os.path.exists(sentinel):
        try:
            with open(sentinel, "r", encoding="utf-8", errors="replace") as fp:
                prev_raw = fp.read().strip()
            if prev_raw:
                promoted_path = write_crash_report(
                    safe_app,
                    raw_text=prev_raw,
                    tag="native",
                    extra_context={"note": "Promoted automatically from previous session faulthandler log."},
                )
        except Exception:
            pass
        try:
            os.remove(sentinel)
        except Exception:
            pass

    with _INSTALL_LOCK:
        # Close any earlier sentinel if re-installed inside the same process
        if _FAULT_FP is not None:
            try:
                faulthandler.disable()
                _FAULT_FP.close()
            except Exception:
                pass
        _FAULT_PATH = sentinel
        try:
            _FAULT_FP = open(sentinel, "w", encoding="utf-8", errors="replace")
            faulthandler.enable(file=_FAULT_FP, all_threads=True)
            atexit.register(_cleanup_fault_sentinel)
        except Exception:
            _FAULT_FP = None

    def _handle_exception(exc_type, exc_value, exc_tb, thread_name=None):
        global _IN_CRASH_HANDLER
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        if _IN_CRASH_HANDLER:
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        _IN_CRASH_HANDLER = True
        try:
            extra = {}
            if thread_name:
                extra["thread"] = thread_name
            if callable(extra_context_fn):
                try:
                    ctx = extra_context_fn()
                    if isinstance(ctx, dict):
                        extra.update(ctx)
                except Exception:
                    pass
            report_path = write_crash_report(safe_app, exc_type, exc_value, exc_tb, extra_context=extra)
            summary = f"{getattr(exc_type, '__name__', str(exc_type))}: {exc_value}"
            try:
                sys.stderr.write(f"\n[CRASH REPORT] Saved to: {report_path}\n{summary}\n")
                sys.stderr.flush()
            except Exception:
                pass
            if callable(on_crash):
                try:
                    on_crash(report_path, summary)
                except Exception:
                    pass
        finally:
            _IN_CRASH_HANDLER = False

    def _sys_hook(exc_type, exc_value, exc_tb):
        _handle_exception(exc_type, exc_value, exc_tb)

    def _thread_hook(args):
        tname = getattr(args.thread, "name", "worker-thread")
        _handle_exception(args.exc_type, args.exc_value, args.exc_traceback, thread_name=tname)

    sys.excepthook = _sys_hook
    if hasattr(threading, "excepthook"):
        threading.excepthook = _thread_hook

    return promoted_path


if __name__ == "__main__":
    print(f"[crash_reporter] Module V{__module_version__} | Crash dir: {CRASH_DIR}")
