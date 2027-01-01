"""
APS Terminal Ballistics Lab - Persistent Warm CUDA Worker Service (V9.0)
========================================================================
Keeps Python, Numba, and the Taichi NVIDIA CUDA runtime hot in VRAM between
simulation runs so subsequent shots start in <0.4s instead of 4-5s cold starts,
while streaming live FRAME_READY events to the GPU OpenGL 3D Viewport.

Protocol (JSON lines):
  stdin  -> {"cmd": "RUN", "config": "...", "preset": "balanced", "frames": 50,
             "substeps": 20, "dt": 2e-5, "log_dir": "logs_3d", "resume": false,
             "followup": false, "device": "auto"}
         -> {"cmd": "STOP"}
         -> {"cmd": "PING"}
         -> {"cmd": "QUIT"}
  stdout -> "@@APS_IPC@@" + json.dumps({"event": "READY"|"FRAME"|"DONE"|"ERROR"|"PONG", ...})
         -> all other stdout lines are normal simulation console logs.
"""

import argparse
import json
import os
import queue
import sys
import threading
import time
import traceback

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from version import APP_VERSION
from crash_reporter import install_crash_reporter, write_crash_report

__version__ = APP_VERSION
__module_version__ = "9.14.2"

IPC_PREFIX = "@@APS_IPC@@"
_STDOUT_LOCK = threading.Lock()


def emit_ipc(payload: dict):
    line = IPC_PREFIX + json.dumps(payload, separators=(",", ":"))
    with _STDOUT_LOCK:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def main():
    install_crash_reporter("cuda_worker")
    t0 = time.time()
    emit_ipc({"event": "BOOTING", "msg": "Initializing persistent Taichi CUDA runtime..."})

    import mpm_solver_gpu as msg
    import simulator_v8 as sim

    gpu_ok = bool(msg.is_gpu_available())
    gpu_name = str(msg.get_gpu_device_name())
    boot_s = time.time() - t0
    emit_ipc({
        "event": "READY",
        "gpu_available": gpu_ok,
        "gpu_name": gpu_name,
        "boot_s": round(boot_s, 2),
        "version": APP_VERSION,
    })

    cmd_queue = queue.Queue()
    cancel_event = threading.Event()
    quit_event = threading.Event()

    def _stdin_reader():
        for raw in sys.stdin:
            raw = raw.strip()
            if not raw:
                continue
            try:
                msg_obj = json.loads(raw)
            except Exception:
                continue
            c = str(msg_obj.get("cmd", "")).upper()
            if c == "STOP":
                cancel_event.set()
            elif c == "PING":
                emit_ipc({"event": "PONG", "gpu_available": gpu_ok, "gpu_name": gpu_name})
            elif c == "QUIT":
                cancel_event.set()
                quit_event.set()
                cmd_queue.put(None)
                break
            elif c == "RUN":
                cmd_queue.put(msg_obj)
        quit_event.set()
        cmd_queue.put(None)

    reader = threading.Thread(target=_stdin_reader, daemon=True)
    reader.start()

    run_count = 0
    while not quit_event.is_set():
        item = cmd_queue.get()
        if item is None or quit_event.is_set():
            break

        cancel_event.clear()
        run_count += 1

        # Reclaim Taichi GPU VRAM cleanly between CUDA runs (skip when user explicitly chose CPU)
        req_dev = str(item.get("device", "auto")).lower()
        if run_count > 1 and req_dev != "cpu" and msg.TAICHI_CUDA_AVAILABLE:
            try:
                import taichi as ti
                ti.reset()
                ti.init(
                    arch=ti.cuda,
                    default_fp=ti.f32,
                    fast_math=True,
                    offline_cache=True,
                    offline_cache_file_path=msg._TAICHI_CACHE_DIR,
                    log_level=ti.WARN,
                )
            except Exception as e:
                print(f"[CUDA WORKER WARN] Taichi reset warning: {e}")

        args = argparse.Namespace(
            device=item.get("device", "auto"),
            preset=item.get("preset", "balanced"),
            frames=int(item.get("frames", 50)),
            substeps=int(item.get("substeps", 20)),
            dt=float(item.get("dt", 2e-5)),
            spacing=item.get("spacing", None),
            config=item.get("config", os.path.join(BASE_DIR, "armor_config_3d.json")),
            gif=item.get("gif", None),
            mp4=item.get("mp4", None),
            log_dir=item.get("log_dir", os.path.join(BASE_DIR, "logs_3d")),
            format=item.get("format", "compressed"),
            resume=bool(item.get("resume", False)),
            followup=bool(item.get("followup", False)),
            hull_mounted=bool(item.get("hull_mounted", False)),
            he_smoke=bool(item.get("he_smoke", False)),
            microstructure=bool(item.get("microstructure", False)),
            resume_frame=item.get("resume_frame", None),
        )

        emit_ipc({"event": "STARTED", "run_count": run_count, "preset": args.preset, "frames": args.frames})

        def _on_frame(info):
            emit_ipc({"event": "FRAME", **info})

        try:
            summary = sim.run_simulation(
                args,
                frame_callback=_on_frame,
                cancel_check=cancel_event.is_set,
            )
            emit_ipc({"event": "DONE", **summary})
        except Exception as exc:
            tb = traceback.format_exc()
            print(tb, flush=True)
            report_path = ""
            try:
                report_path = write_crash_report(
                    "cuda_worker", type(exc), exc, exc.__traceback__,
                    extra_context={"run_args": vars(args)},
                )
                print(f"[CRASH REPORT] Saved to: {report_path}", flush=True)
            except Exception:
                pass
            emit_ipc({"event": "ERROR", "message": str(exc), "traceback": tb, "report_path": report_path})

    emit_ipc({"event": "EXIT"})


if __name__ == "__main__":
    main()
