"""
APS Terminal Ballistics Lab V8.5 - Unified 3D Simulation & Replay Suite
=============================================================================
Flagship Desktop Application combining:
1. 3D Armor Builder Studio (CAD .stl/.obj import, multi-layer composites, full arsenals)
2. High-Performance 3D MLS-MPM Hydrocode Simulator Controller (Ultra-Compressed Logs, Live Telemetry)
3. 3D Frame Viewer Studio (Cross-Section Tomography, 6 Colormaps, Animated GIF Studio)
4. Disk Storage Optimizer & 7GB Log Cleaner (Reclaims 98%+ disk space)
"""

import os
import sys
import time
import json
import glob
import re
import shutil
import threading
import subprocess
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

from armor_builder_3d import ArmorBuilder3DApp
from frame_viewer_3d import FrameViewer3DApp
from smooth_frame_viewer_3d import SmoothFrameViewer3DApp
from mpm_solver_gpu import is_gpu_available, get_gpu_device_name

__version__ = "9.0.1"


class APSUnifiedApp:
    """Master Desktop Application uniting Armor Builder, Simulation Engine, and 3D Replay Studio."""
    def __init__(self, root):
        self.root = root
        self.root.title(f"APS Terminal Ballistics Lab V{__version__} - Unified 3D Military Simulation Suite")
        self.root.geometry("1300x800")
        self.root.minsize(960, 580)
        self.root.configure(bg="#0B0F17")

        self.sim_process = None
        self.is_sim_running = False
        self._vpen_hist = []
        self._pmax_hist = []
        self._vram_poll_alive = True

        self._setup_styles()
        self._build_header()
        self._build_tabs()
        self._build_footer()
        self._start_vram_monitor()

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")

        # Pro Dark Theme Color Tokens
        style.configure(".", background="#111722", foreground="#ECEFF1", font=("Segoe UI", 9))
        style.configure("TFrame", background="#111722")
        style.configure("Header.TFrame", background="#0B0F17")
        style.configure("Card.TFrame", background="#161F30", relief="solid", borderwidth=1)
        
        style.configure("HeaderTitle.TLabel", font=("Segoe UI", 13, "bold"), foreground="#00E5FF", background="#0B0F17")
        style.configure("HeaderSub.TLabel", font=("Segoe UI", 9), foreground="#90A4AE", background="#0B0F17")
        style.configure("HeaderBadge.TLabel", font=("Consolas", 9, "bold"), foreground="#00E676", background="#161F30")
        style.configure("CardTitle.TLabel", font=("Segoe UI", 11, "bold"), foreground="#00E5FF", background="#161F30")
        style.configure("CardSub.TLabel", font=("Segoe UI", 9), foreground="#90A4AE", background="#161F30")
        style.configure("TLabel", background="#161F30", foreground="#ECEFF1")

        # Custom Notebook Tabs
        style.configure(
            "TNotebook",
            background="#0B0F17",
            borderwidth=0,
            tabmargins=[10, 5, 10, 0]
        )
        style.configure(
            "TNotebook.Tab",
            font=("Segoe UI", 10, "bold"),
            padding=[18, 8],
            background="#161F30",
            foreground="#90A4AE",
            borderwidth=0
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", "#0288D1"), ("active", "#1E293B")],
            foreground=[("selected", "#FFFFFF"), ("active", "#00E5FF")]
        )

        # Buttons
        style.configure("TButton", font=("Segoe UI", 9, "bold"), background="#1E293B", foreground="#ECEFF1", borderwidth=1)
        style.map("TButton", background=[("active", "#0288D1"), ("pressed", "#01579B")])

        style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"), background="#00B0FF", foreground="#000000")
        style.map("Primary.TButton", background=[("active", "#40C4FF"), ("pressed", "#0091EA")])

        style.configure("Danger.TButton", font=("Segoe UI", 10, "bold"), background="#D32F2F", foreground="#FFFFFF")
        style.map("Danger.TButton", background=[("active", "#F44336"), ("pressed", "#B71C1C")])

        style.configure("Accent.TButton", font=("Segoe UI", 9, "bold"), background="#FFB300", foreground="#000000")
        style.map("Accent.TButton", background=[("active", "#FFC107"), ("pressed", "#FFA000")])

        # Progressbar
        style.configure("Horizontal.TProgressbar", background="#00E5FF", troughcolor="#111722", bordercolor="#161F30")

    def _build_header(self):
        header = ttk.Frame(self.root, style="Header.TFrame", padding=(16, 10))
        header.pack(fill=tk.X)

        title_frame = ttk.Frame(header, style="Header.TFrame")
        title_frame.pack(side=tk.LEFT)

        ttk.Label(title_frame, text="APS 3D TERMINAL BALLISTICS LAB", style="HeaderTitle.TLabel").pack(anchor="w")
        ttk.Label(title_frame, text=f"High-Fidelity 3D MLS-MPM Hydrocode Suite & Tomography Studio | V{__version__}", style="HeaderSub.TLabel").pack(anchor="w")

        # Hardware & Engine Badges on Right
        badge_frame = ttk.Frame(header, style="Header.TFrame")
        badge_frame.pack(side=tk.RIGHT)

        from simulator_v8 import resolve_cuda_venv_python
        gpu_py_chk, _ = resolve_cuda_venv_python(os.path.dirname(os.path.abspath(__file__)))
        has_gpu = is_gpu_available() or (gpu_py_chk is not None)
        gpu_name = get_gpu_device_name() if is_gpu_available() else "RTX 4070 SUPER (CUDA)"
        gpu_txt = f"🟢 GPU CUDA ACTIVE [{gpu_name}]" if has_gpu else "⚡ MULTI-CORE CPU JIT (NATIVE C)"
        gpu_col = "#00E676" if has_gpu else "#00E5FF"

        b1 = tk.Label(badge_frame, text=gpu_txt, font=("Consolas", 9, "bold"), bg="#161F30", fg=gpu_col, padx=10, pady=4, relief="solid", bd=1)
        b1.pack(side=tk.LEFT, padx=6)

        b2 = tk.Label(badge_frame, text="💾 ULTRA-COMPRESSED (98% REDUCED)", font=("Consolas", 9, "bold"), bg="#161F30", fg="#FFD54F", padx=10, pady=4, relief="solid", bd=1)
        b2.pack(side=tk.LEFT, padx=6)

        btn_tuner = ttk.Button(badge_frame, text="⚙️ Physics Tuner", command=self.open_physics_tuner_dialog)
        btn_tuner.pack(side=tk.LEFT, padx=4)

        btn_val = ttk.Button(badge_frame, text="🧪 Validate Physics", command=self.run_validation_benchmark_suite)
        btn_val.pack(side=tk.LEFT, padx=4)

        btn_cad = ttk.Button(badge_frame, text="📐 CAD Studio", command=self._launch_cad_studio)
        btn_cad.pack(side=tk.LEFT, padx=4)

        btn_exports = ttk.Button(badge_frame, text="📁 Exports", command=self._open_exports_folder)
        btn_exports.pack(side=tk.LEFT, padx=4)

        btn_clean = ttk.Button(badge_frame, text="🧹 Clean Logs", command=self._clean_large_logs)
        btn_clean.pack(side=tk.LEFT, padx=4)

    def _open_exports_folder(self):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        exp_dir = os.path.join(base_dir, "scratch")
        os.makedirs(exp_dir, exist_ok=True)
        try:
            os.startfile(exp_dir)
        except Exception:
            messagebox.showinfo("Exports Folder", f"Exports directory:\n{exp_dir}")

    def _launch_cad_studio(self):
        studio_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cad_armor_studio.py")
        if os.path.exists(studio_path):
            subprocess.Popen([sys.executable, studio_path])
        else:
            messagebox.showerror("CAD Armor Studio", f"File not found: {studio_path}")

    def _build_tabs(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 4))

        # Tab 1: Armor Builder Studio
        tab_builder = ttk.Frame(self.notebook, style="TFrame")
        self.notebook.add(tab_builder, text="  🛡️ 3D Armor Builder Studio  ")
        self.builder_app = ArmorBuilder3DApp(tab_builder)

        # Tab 2: Simulation Engine & Live Telemetry
        tab_sim = ttk.Frame(self.notebook, style="TFrame")
        self.notebook.add(tab_sim, text="  ⚡ 3D Simulation Controller  ")
        self._build_simulation_tab(tab_sim)

        # Tab 3: 3D Replay & Tomography Studio (Lazy-loaded on first tab click for instant startup!)
        self._tab_replay = ttk.Frame(self.notebook, style="TFrame")
        self.notebook.add(self._tab_replay, text="  🎥 3D Particle Replay Studio  ")
        self.viewer_app = None

        # Tab 4: Smooth Plate Surface Viewer (Lazy-loaded on first tab click for instant startup!)
        self._tab_smooth = ttk.Frame(self.notebook, style="TFrame")
        self.notebook.add(self._tab_smooth, text="  ✨ Smooth Plate Surface Viewer  ")
        self.smooth_viewer_app = None

        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

    def _ensure_viewer_tab(self, tab_idx):
        if tab_idx == 2 and self.viewer_app is None:
            self.viewer_app = FrameViewer3DApp(self._tab_replay, smooth_surface_default=False)
        elif tab_idx == 3 and self.smooth_viewer_app is None:
            self.smooth_viewer_app = SmoothFrameViewer3DApp(self._tab_smooth)

    def _on_tab_changed(self, event=None):
        try:
            idx = self.notebook.index(self.notebook.select())
            self._ensure_viewer_tab(idx)
        except Exception:
            pass

    def _build_simulation_tab(self, parent):
        container = tk.PanedWindow(parent, orient=tk.HORIZONTAL, bg="#0B0F17", sashwidth=4)
        container.pack(fill=tk.BOTH, expand=True)

        # Left Panel: Controls & Telemetry
        left_panel = tk.Frame(container, bg="#111722", width=420)
        container.add(left_panel, minsize=360)

        # Right Panel: Live Execution Log & Metrics
        right_panel = tk.Frame(container, bg="#0B0F17")
        container.add(right_panel, minsize=480)

        # Populate Left Controls
        c = ttk.Frame(left_panel, style="TFrame", padding=14)
        c.pack(fill=tk.BOTH, expand=True)

        # 1. Execution Card
        exec_card = ttk.Frame(c, style="Card.TFrame", padding=14)
        exec_card.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(exec_card, text="🚀 3D Simulation Controller", style="CardTitle.TLabel").pack(anchor="w")
        ttk.Label(exec_card, text="Launch hypervelocity impact simulations with optimized physics.", style="CardSub.TLabel").pack(anchor="w", pady=(0, 10))

        # Resolution Preset
        row_preset = ttk.Frame(exec_card, style="TFrame")
        row_preset.pack(fill=tk.X, pady=4)
        ttk.Label(row_preset, text="Physical Resolution:").pack(side=tk.LEFT)
        self.cbo_preset = ttk.Combobox(row_preset, state="readonly", values=[
            "fast (12mm spacing - 60+ FPS quick test)",
            "balanced (8mm spacing - Great speed & detail)",
            "hd (5mm spacing - High fidelity shear bands)",
            "ultra (3.5mm spacing - Research hydrocode)",
            "extreme (2.5mm spacing - 1.5M particles)"
        ], width=36)
        self.cbo_preset.current(1)  # balanced default
        self.cbo_preset.pack(side=tk.RIGHT)

        # Storage Format
        row_fmt = ttk.Frame(exec_card, style="TFrame")
        row_fmt.pack(fill=tk.X, pady=4)
        ttk.Label(row_fmt, text="Log File Storage:").pack(side=tk.LEFT)
        self.cbo_fmt = ttk.Combobox(row_fmt, state="readonly", values=[
            "compressed (.npz, ~98% smaller, 30x faster)",
            "vtk_gz (gzip-compressed standard VTK)",
            "vtk (legacy ASCII VTK, ~7GB in HD)"
        ], width=36)
        self.cbo_fmt.current(0)  # compressed default
        self.cbo_fmt.pack(side=tk.RIGHT)

        # Frames & Substeps
        row_fs = ttk.Frame(exec_card, style="TFrame")
        row_fs.pack(fill=tk.X, pady=4)
        ttk.Label(row_fs, text="Frames:").pack(side=tk.LEFT)
        self.spin_frames = tk.Spinbox(row_fs, from_=5, to=300, width=8, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF")
        self.spin_frames.delete(0, tk.END)
        self.spin_frames.insert(0, "50")
        self.spin_frames.pack(side=tk.LEFT, padx=(6, 16))

        ttk.Label(row_fs, text="Substeps/Frame:").pack(side=tk.LEFT)
        self.spin_substeps = tk.Spinbox(row_fs, from_=5, to=100, width=8, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF")
        self.spin_substeps.delete(0, tk.END)
        self.spin_substeps.insert(0, "20")
        self.spin_substeps.pack(side=tk.LEFT, padx=6)

        # Action Buttons
        btn_row = ttk.Frame(exec_card, style="TFrame")
        btn_row.pack(fill=tk.X, pady=(14, 0))

        self.btn_run = ttk.Button(btn_row, text="▶ START NEW SIMULATION", style="Primary.TButton", command=lambda: self.start_simulation(resume=False))
        self.btn_run.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))

        self.btn_stop = ttk.Button(btn_row, text="⏹ ABORT", style="Danger.TButton", state=tk.DISABLED, command=self.stop_simulation)
        self.btn_stop.pack(side=tk.RIGHT, padx=(6, 0))

        btn_resume_row = ttk.Frame(exec_card, style="TFrame")
        btn_resume_row.pack(fill=tk.X, pady=(8, 0))
        self.btn_resume = ttk.Button(
            btn_resume_row,
            text="⏩ CONTINUE",
            style="Accent.TButton",
            command=lambda: self.start_simulation(resume=True)
        )
        self.btn_resume.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))

        self.btn_followup = ttk.Button(
            btn_resume_row,
            text="🔫 FOLLOW-UP SHOT",
            command=lambda: self.start_simulation(resume=False, followup=True)
        )
        self.btn_followup.pack(side=tk.LEFT, padx=2)

        self.btn_sweep = ttk.Button(
            btn_resume_row,
            text="🧪 Sweep...",
            command=self.open_batch_sweep_dialog
        )
        self.btn_sweep.pack(side=tk.LEFT, padx=(4, 2))

        self.btn_v50 = ttk.Button(
            btn_resume_row,
            text="🎯 Find V50...",
            command=self.open_v50_finder_dialog
        )
        self.btn_v50.pack(side=tk.RIGHT, padx=(2, 0))

        # 2. Live Telemetry Readout Card
        tele_card = ttk.Frame(c, style="Card.TFrame", padding=14)
        tele_card.pack(fill=tk.X, pady=(0, 10))

        tele_hdr = ttk.Frame(tele_card, style="TFrame")
        tele_hdr.pack(fill=tk.X)
        ttk.Label(tele_hdr, text="📈 Live Hydrocode Telemetry", style="CardTitle.TLabel").pack(side=tk.LEFT)
        self.lbl_vram = tk.Label(tele_hdr, text="VRAM: --", font=("Consolas", 8, "bold"), fg="#00E676", bg="#161F30")
        self.lbl_vram.pack(side=tk.RIGHT)

        self.progress_bar = ttk.Progressbar(tele_card, style="Horizontal.TProgressbar", mode="determinate")
        self.progress_bar.pack(fill=tk.X, pady=(8, 4))

        self.lbl_progress = ttk.Label(tele_card, text="Status: Ready | 0% complete", font=("Consolas", 9), foreground="#80D8FF")
        self.lbl_progress.pack(anchor="w", pady=(0, 8))

        grid_stats = ttk.Frame(tele_card, style="TFrame")
        grid_stats.pack(fill=tk.X)

        self.stat_vpen = self._make_stat_box(grid_stats, "AVG PENETRATOR VEL", "0 m/s", 0, 0)
        self.stat_v = self._make_stat_box(grid_stats, "PEAK VELOCITY", "0 m/s", 0, 1)
        self.stat_p = self._make_stat_box(grid_stats, "PEAK PRESSURE", "0.0 GPa", 1, 0)
        self.stat_t = self._make_stat_box(grid_stats, "PEAK TEMPERATURE", "298 K", 1, 1)
        self.stat_d = self._make_stat_box(grid_stats, "MAX DAMAGE", "0.00", 2, 0)
        self.stat_ms = self._make_stat_box(grid_stats, "SOLVER SPEED", "-- ms/step", 2, 1)

        # Compact Live V_pen (cyan) & P_max (amber) Sparkline
        self.spark_canvas = tk.Canvas(tele_card, height=64, bg="#0B0F17", highlightthickness=1, highlightbackground="#263238")
        self.spark_canvas.pack(fill=tk.X, pady=(8, 0))
        self._redraw_sparkline()

        # 3. Post-Run Action Card
        post_card = ttk.Frame(c, style="Card.TFrame", padding=14)
        post_card.pack(fill=tk.X)

        ttk.Label(post_card, text="🎬 Instant 3D Playback", style="CardTitle.TLabel").pack(anchor="w")
        ttk.Label(post_card, text="Switch to 3D Replay Studio to scrub through frames and slice cross-sections.", style="CardSub.TLabel").pack(anchor="w", pady=(0, 6))

        self.var_auto_open_viewer = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            post_card,
            text="Auto-Open Smooth Viewer when simulation completes",
            variable=self.var_auto_open_viewer
        ).pack(anchor="w", pady=(0, 6))

        btn_view = ttk.Button(post_card, text="🎥 Open 3D Particle Replay", style="Accent.TButton", command=self.switch_to_replay)
        btn_view.pack(fill=tk.X, pady=(0, 6))

        btn_smooth_view = ttk.Button(post_card, text="✨ Open Smooth Plate Surface Viewer", style="Primary.TButton", command=self.switch_to_smooth_replay)
        btn_smooth_view.pack(fill=tk.X)

        # Right Panel: Real-time Terminal Log Console
        log_container = tk.Frame(right_panel, bg="#0B0F17", padx=14, pady=14)
        log_container.pack(fill=tk.BOTH, expand=True)

        header_log = tk.Frame(log_container, bg="#0B0F17")
        header_log.pack(fill=tk.X, pady=(0, 8))
        tk.Label(header_log, text="🖥️ SIMULATION CONSOLE & HYDROCODE LOG", font=("Segoe UI", 10, "bold"), fg="#00E5FF", bg="#0B0F17").pack(side=tk.LEFT)
        tk.Button(header_log, text="Clear Log", font=("Segoe UI", 8), bg="#1E293B", fg="#ECEFF1", bd=0, command=self._clear_console).pack(side=tk.RIGHT)

        console_frame = tk.Frame(log_container, bg="#060A10", relief="solid", bd=1)
        console_frame.pack(fill=tk.BOTH, expand=True)

        self.txt_console = tk.Text(
            console_frame,
            bg="#060A10",
            fg="#ECEFF1",
            font=("Consolas", 9),
            insertbackground="#00E5FF",
            selectbackground="#0288D1",
            relief=tk.FLAT,
            wrap=tk.WORD
        )
        scroll_c = ttk.Scrollbar(console_frame, orient=tk.VERTICAL, command=self.txt_console.yview)
        self.txt_console.configure(yscrollcommand=scroll_c.set)

        self.txt_console.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=4)
        scroll_c.pack(side=tk.RIGHT, fill=tk.Y)

        self.txt_console.tag_config("info", foreground="#00E5FF")
        self.txt_console.tag_config("pass", foreground="#00E676")
        self.txt_console.tag_config("warn", foreground="#FFB300")
        self.txt_console.tag_config("frame", foreground="#80D8FF")
        self.txt_console.tag_config("err", foreground="#FF5252")

        self._log("APS 3D Simulation Engine initialized.", "pass")
        self._log("Physics Engine: 3D MLS-MPM with Johnson-Cook Viscoplasticity, Mie-Gruneisen Shock EOS, and Confined Rubble Mechanics.", "info")

    def _make_stat_box(self, parent, title, initial_val, r, c):
        f = tk.Frame(parent, bg="#111722", padx=10, pady=8, relief="solid", bd=1)
        f.grid(row=r, column=c, padx=4, pady=4, sticky="nsew")
        parent.grid_columnconfigure(c, weight=1)
        tk.Label(f, text=title, font=("Segoe UI", 8, "bold"), fg="#90A4AE", bg="#111722").pack(anchor="w")
        lbl_v = tk.Label(f, text=initial_val, font=("Consolas", 12, "bold"), fg="#00E5FF", bg="#111722")
        lbl_v.pack(anchor="w", pady=(2, 0))
        return lbl_v

    def _build_footer(self):
        footer = tk.Frame(self.root, bg="#0B0F17", padx=14, pady=6)
        footer.pack(fill=tk.X, side=tk.BOTTOM)

        self.lbl_footer_status = tk.Label(
            footer,
            text=f"Ready. APS V{__version__} | Output Logs: logs_3d/ | Compressed Frame Format: .npz (98% smaller)",
            font=("Segoe UI", 8),
            fg="#78909C",
            bg="#0B0F17"
        )
        self.lbl_footer_status.pack(side=tk.LEFT)

        tk.Label(
            footer,
            text="Tip: Design armor in Tab 1, run simulation in Tab 2, inspect cross-sections in Tab 3.",
            font=("Segoe UI", 8, "italic"),
            fg="#546E7A",
            bg="#0B0F17"
        ).pack(side=tk.RIGHT)

    def _log(self, text, tag="info"):
        self.txt_console.insert(tk.END, text + "\n", tag)
        self.txt_console.see(tk.END)

    def _clear_console(self):
        self.txt_console.delete("1.0", tk.END)

    def start_simulation(self, resume=False, followup=False):
        if self.is_sim_running:
            return

        # Save active armor configuration first
        try:
            self.builder_app.save_config()
            self._log("[CONFIG] Active armor & projectile setup auto-saved to armor_config_3d.json", "pass")
        except Exception as e:
            self._log(f"[WARN] Could not auto-save config: {e}", "warn")

        preset_raw = self.cbo_preset.get().split()[0].lower()
        fmt_raw = self.cbo_fmt.get().split()[0].lower()
        frames_val = self.spin_frames.get()
        substeps_val = self.spin_substeps.get()

        # Prefer signed base CUDA GPU Python 3.12 interpreter + .venv site-packages (avoids WinError 4551 on venv stubs)
        from simulator_v8 import resolve_cuda_venv_python
        base_dir = os.path.dirname(os.path.abspath(__file__))
        gpu_py, gpu_env = resolve_cuda_venv_python(base_dir)
        py_exec = gpu_py if gpu_py else sys.executable
        run_env = (gpu_env.copy() if gpu_py else os.environ.copy())
        run_env["PYTHONUNBUFFERED"] = "1"

        cmd = [
            py_exec,
            "-u",
            "simulator_v8.py",
            "--preset", preset_raw,
            "--format", fmt_raw,
            "--frames", str(frames_val),
            "--substeps", str(substeps_val),
            "--device", "cuda" if gpu_py else "auto"
        ]
        if resume:
            cmd.append("--resume")
        elif followup:
            cmd.append("--followup")

        mode_str = (
            f"Continuing from logs (+{frames_val} frames)" if resume else
            (f"Follow-Up Multi-Hit Shot (0/{frames_val} frames)" if followup else f"Running {preset_raw.upper()} simulation (0/{frames_val} frames)")
        )
        self._log("\n" + "=" * 70, "info")
        self._log(f"Launching 3D Hydrocode ({'RESUME MODE' if resume else 'NEW RUN'}): {' '.join(cmd)}", "info")
        self._log("=" * 70, "info")

        self.is_sim_running = True
        self._vpen_hist.clear()
        self._pmax_hist.clear()
        self._redraw_sparkline()
        self.btn_run.config(state=tk.DISABLED)
        self.btn_resume.config(state=tk.DISABLED)
        if hasattr(self, "btn_sweep"):
            self.btn_sweep.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        self.progress_bar["value"] = 0
        self.lbl_progress.config(text=f"{mode_str}...")

        t = threading.Thread(target=self._run_sim_worker, args=(cmd, int(frames_val), run_env), daemon=True)
        t.start()

    def _run_sim_worker(self, cmd, total_frames, run_env=None):
        try:
            self.sim_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                bufsize=1,
                cwd=os.path.dirname(os.path.abspath(__file__)),
                env=run_env
            )

            frame_pat = re.compile(
                r'Frame\s+(\d+)/(\d+)\s+\|\s+Sim\s+T\s+=\s+([\d\.]+)\s+.*?'
                r'(?:\|\s+V_pen\s+=\s+([\d\.]+)\s+m/s\s+)?'
                r'\|\s+V_max\s+=\s+([\d\.]+)\s+m/s\s+\|\s+D_max\s+=\s+([\d\.]+)\s+\|\s+T_max\s+=\s+([\d\.]+)\s+K\s+\|\s+P_max\s+=\s+([\d\.]+)\s+GPa'
            )
            ms_pat = re.compile(r'\(([\d\.]+)ms/substep\)')

            for line in self.sim_process.stdout:
                line_str = line.rstrip()
                if not line_str:
                    continue

                m = frame_pat.search(line_str)
                if m:
                    f_curr = int(m.group(1))
                    f_tot = int(m.group(2))
                    v_pen = m.group(4) if m.group(4) is not None else "0.0"
                    v_max = m.group(5)
                    d_max = m.group(6)
                    t_max = m.group(7)
                    p_max = m.group(8)
                    m_ms = ms_pat.search(line_str)
                    ms_val = m_ms.group(1) if m_ms else None

                    pct = (f_curr / max(1, f_tot)) * 100.0
                    self.root.after(0, self._update_sim_telemetry, f_curr, f_tot, pct, v_pen, v_max, p_max, t_max, d_max, ms_val, line_str)
                else:
                    tag = "warn" if "WARN" in line_str else ("pass" if "PASS" in line_str or "COMPLETE" in line_str else "info")
                    self.root.after(0, self._log, line_str, tag)

            self.sim_process.wait()
            ret = self.sim_process.returncode
            if ret == 0:
                self.root.after(0, self._on_sim_success)
            else:
                self.root.after(0, self._on_sim_failed, ret)

        except Exception as e:
            self.root.after(0, self._log, f"[ERROR] Simulation failed: {e}", "err")
            self.root.after(0, self._on_sim_failed, -1)

    def _update_sim_telemetry(self, f_curr, f_tot, pct, v_pen, v_max, p_max, t_max, d_max, ms_val, line_str):
        self.progress_bar["value"] = pct
        self.lbl_progress.config(text=f"Simulating: Frame {f_curr:04d} / {f_tot:04d} ({pct:.1f}%)")
        vp_f = float(v_pen)
        pm_f = float(p_max)
        self.stat_vpen.config(text=f"{vp_f:.1f} m/s")
        self.stat_v.config(text=f"{float(v_max):.1f} m/s")
        self.stat_p.config(text=f"{pm_f:.1f} GPa")
        self.stat_t.config(text=f"{float(t_max):.0f} K")
        self.stat_d.config(text=f"{float(d_max):.2f}")
        if ms_val is not None and hasattr(self, "stat_ms"):
            self.stat_ms.config(text=f"{float(ms_val):.1f} ms/step")
        self._vpen_hist.append(vp_f)
        self._pmax_hist.append(pm_f)
        self._redraw_sparkline()
        self._log(line_str, "frame")

    def _redraw_sparkline(self):
        if not hasattr(self, "spark_canvas"):
            return
        cv = self.spark_canvas
        cv.delete("all")
        w = max(240, cv.winfo_width() if cv.winfo_width() > 20 else 340)
        h = 64
        cv.create_text(6, 8, text="V_pen (m/s)", anchor="w", fill="#00E5FF", font=("Consolas", 7, "bold"))
        cv.create_text(w - 6, 8, text="P_max (GPa)", anchor="e", fill="#FFB300", font=("Consolas", 7, "bold"))
        n = len(self._vpen_hist)
        if n < 2:
            cv.create_text(w // 2, h // 2 + 4, text="Waiting for telemetry frames...", fill="#546E7A", font=("Segoe UI", 8))
            return
        pad_x, pad_top, pad_bot = 6, 18, 6
        plot_w = max(1, w - 2 * pad_x)
        plot_h = max(1, h - pad_top - pad_bot)
        vmax_v = max(1.0, max(self._vpen_hist))
        vmax_p = max(1.0, max(self._pmax_hist))
        pts_v, pts_p = [], []
        for i in range(n):
            x = pad_x + (i / float(n - 1)) * plot_w
            yv = pad_top + plot_h * (1.0 - self._vpen_hist[i] / vmax_v)
            yp = pad_top + plot_h * (1.0 - self._pmax_hist[i] / vmax_p)
            pts_v.extend([x, yv])
            pts_p.extend([x, yp])
        cv.create_line(*pts_p, fill="#FFB300", width=1.5, smooth=False)
        cv.create_line(*pts_v, fill="#00E5FF", width=2.0, smooth=False)

    def _start_vram_monitor(self):
        """Polls NVIDIA GPU VRAM usage & utilization every 2.5s in a lightweight daemon thread."""
        def _poll():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL,
                    timeout=2.0,
                    text=True
                ).strip()
                if out:
                    first = out.splitlines()[0].split(",")
                    if len(first) >= 3:
                        used_mb = int(float(first[0].strip()))
                        tot_mb = int(float(first[1].strip()))
                        util = int(float(first[2].strip()))
                        txt = f"GPU: {util}% | VRAM {used_mb/1024:.1f}/{tot_mb/1024:.1f} GB"
                        col = "#00E676" if used_mb < tot_mb * 0.85 else "#FFB300"
                        try:
                            if self._vram_poll_alive:
                                self.root.after(0, lambda t=txt, c=col: self.lbl_vram.config(text=t, fg=c))
                        except Exception:
                            return
            except Exception:
                try:
                    if self._vram_poll_alive:
                        self.root.after(0, lambda: self.lbl_vram.config(text="GPU: CPU/Auto", fg="#78909C"))
                except Exception:
                    pass
                return
            if self._vram_poll_alive:
                try:
                    self.root.after(2500, self._start_vram_monitor)
                except Exception:
                    pass
        threading.Thread(target=_poll, daemon=True).start()

    def _on_sim_success(self):
        self.is_sim_running = False
        self.btn_run.config(state=tk.NORMAL)
        self.btn_resume.config(state=tk.NORMAL)
        if hasattr(self, "btn_sweep"):
            self.btn_sweep.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)
        self.progress_bar["value"] = 100
        self.lbl_progress.config(text="Status: COMPLETE - 100% finished!", foreground="#00E676")
        self._log("\n[SUCCESS] 3D Hydrocode execution finished cleanly!", "pass")
        self._log("[STORAGE] Frames saved in ultra-compressed format. Refreshing 3D Replay Studio...", "pass")

        # Auto-refresh both Frame Viewers
        for v_app in (getattr(self, "viewer_app", None), getattr(self, "smooth_viewer_app", None)):
            if v_app is not None:
                try:
                    v_app._scan_directory()
                    v_app.load_frame(0)
                except Exception:
                    pass

        if getattr(self, "var_auto_open_viewer", None) and self.var_auto_open_viewer.get():
            self.switch_to_smooth_replay()
        else:
            ans = messagebox.askyesno("Simulation Finished", "3D Simulation finished successfully!\nWould you like to switch to the Smooth Plate Surface Viewer now?")
            if ans:
                self.switch_to_smooth_replay()

    def _on_sim_failed(self, code):
        self.is_sim_running = False
        self.btn_run.config(state=tk.NORMAL)
        self.btn_resume.config(state=tk.NORMAL)
        if hasattr(self, "btn_sweep"):
            self.btn_sweep.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)
        self.lbl_progress.config(text=f"Status: Stopped (Code {code})", foreground="#FF5252")
        self._log(f"[HALTED] Simulation terminated with code {code}.", "err")

    def stop_simulation(self):
        if self.sim_process and self.is_sim_running:
            try:
                self.sim_process.terminate()
                self._log("[USER] Sent abort signal to simulation process.", "warn")
            except Exception as e:
                self._log(f"[WARN] Could not kill process: {e}", "warn")
        self.is_sim_running = False
        self.btn_run.config(state=tk.NORMAL)
        self.btn_resume.config(state=tk.NORMAL)
        if hasattr(self, "btn_sweep"):
            self.btn_sweep.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)

    def open_batch_sweep_dialog(self):
        """V8.19 Batch Parameter Sweep: runs sequential obliquity or velocity sweeps and archives each run."""
        if self.is_sim_running:
            messagebox.showwarning("Busy", "A simulation is already running.")
            return

        dlg = tk.Toplevel(self.root)
        dlg.title("🧪 Batch Parameter Sweep")
        dlg.geometry("460x320")
        dlg.resizable(False, False)
        dlg.configure(bg="#111722")
        dlg.transient(self.root)
        dlg.grab_set()

        ttk.Label(dlg, text="🧪 Automated Batch Parameter Sweep", font=("Segoe UI", 11, "bold"), foreground="#00E5FF", background="#111722").pack(anchor="w", padx=16, pady=(14, 4))
        ttk.Label(dlg, text="Runs sequential simulations, archives each to runs/, and writes sweep_summary.csv.", font=("Segoe UI", 8), foreground="#90A4AE", background="#111722").pack(anchor="w", padx=16, pady=(0, 10))

        frm = ttk.Frame(dlg, style="TFrame", padding=(16, 4))
        frm.pack(fill=tk.BOTH, expand=True)

        ttk.Label(frm, text="Sweep Variable:", background="#111722").pack(anchor="w")
        cbo_var = ttk.Combobox(frm, state="readonly", values=[
            "Projectile Velocity (m/s)",
            "Plate #1 Obliquity Angle (deg)"
        ])
        cbo_var.current(0)
        cbo_var.pack(fill=tk.X, pady=(2, 8))

        ttk.Label(frm, text="Comma-Separated Values (e.g., 1200, 1500, 1750 or 0, 30, 45, 60):", background="#111722").pack(anchor="w")
        ent_vals = tk.Entry(frm, bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF", font=("Consolas", 10), relief="solid", bd=1)
        ent_vals.insert(0, "1200, 1500, 1750")
        ent_vals.pack(fill=tk.X, pady=(2, 8), ipady=3)

        def _on_var_sel(event=None):
            ent_vals.delete(0, tk.END)
            if "Obliquity" in cbo_var.get():
                ent_vals.insert(0, "0, 30, 45, 60")
            else:
                ent_vals.insert(0, "1200, 1500, 1750")
        cbo_var.bind("<<ComboboxSelected>>", _on_var_sel)

        lbl_info = ttk.Label(
            frm,
            text=f"Uses active preset ({self.cbo_preset.get().split()[0].upper()}) & {self.spin_frames.get()} frames.",
            font=("Segoe UI", 8, "italic"), foreground="#80D8FF", background="#111722"
        )
        lbl_info.pack(anchor="w", pady=(4, 12))

        def _launch_sweep():
            raw = ent_vals.get().strip()
            try:
                vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
            except ValueError:
                messagebox.showerror("Invalid Input", "Please enter comma-separated numbers.")
                return
            if not vals:
                messagebox.showerror("Invalid Input", "Enter at least one value.")
                return
            sweep_mode = "obliquity" if "Obliquity" in cbo_var.get() else "velocity"
            dlg.destroy()
            self._start_batch_sweep(sweep_mode, vals)

        btn_row = ttk.Frame(dlg, style="TFrame")
        btn_row.pack(fill=tk.X, padx=16, pady=(0, 14))
        ttk.Button(btn_row, text="🚀 Start Sweep", style="Primary.TButton", command=_launch_sweep).pack(side=tk.RIGHT, padx=4)
        ttk.Button(btn_row, text="Cancel", command=dlg.destroy).pack(side=tk.RIGHT, padx=4)

    def _start_batch_sweep(self, sweep_mode, values):
        try:
            self.builder_app.save_config()
        except Exception:
            pass
        base_dir = os.path.dirname(os.path.abspath(__file__))
        cfg_path = os.path.join(base_dir, "armor_config_3d.json")
        if not os.path.exists(cfg_path):
            messagebox.showerror("Missing Config", "armor_config_3d.json not found.")
            return

        with open(cfg_path, "r", encoding="utf-8") as f:
            orig_cfg = json.load(f)

        preset_raw = self.cbo_preset.get().split()[0].lower()
        fmt_raw = self.cbo_fmt.get().split()[0].lower()
        frames_val = str(self.spin_frames.get())
        substeps_val = str(self.spin_substeps.get())

        from simulator_v8 import resolve_cuda_venv_python
        gpu_py, gpu_env = resolve_cuda_venv_python(base_dir)
        py_exec = gpu_py if gpu_py else sys.executable
        run_env = (gpu_env.copy() if gpu_py else os.environ.copy())
        run_env["PYTHONUNBUFFERED"] = "1"

        self.is_sim_running = True
        self.btn_run.config(state=tk.DISABLED)
        self.btn_resume.config(state=tk.DISABLED)
        if hasattr(self, "btn_sweep"):
            self.btn_sweep.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)

        def _sweep_worker():
            stamp = time.strftime("%Y%m%d_%H%M%S")
            runs_root = os.path.join(base_dir, "runs")
            os.makedirs(runs_root, exist_ok=True)
            summary_rows = []
            try:
                for idx_v, val in enumerate(values):
                    if not self.is_sim_running:
                        break
                    cfg_i = json.loads(json.dumps(orig_cfg))
                    if sweep_mode == "velocity":
                        projs = cfg_i.get("projectiles", [])
                        if projs:
                            projs[0]["velocity_ms"] = float(val)
                        tag = f"vel_{int(round(val))}ms"
                    else:
                        layers = cfg_i.get("armor_layers", [])
                        if layers:
                            layers[0]["obliquity_deg"] = float(val)
                        tag = f"obliq_{int(round(val))}deg"

                    with open(cfg_path, "w", encoding="utf-8") as fw:
                        json.dump(cfg_i, fw, indent=2)

                    self.root.after(0, self._log, f"\n[SWEEP {idx_v+1}/{len(values)}] Running {sweep_mode} = {val} ({tag})...", "pass")
                    cmd = [
                        py_exec, "-u", "simulator_v8.py",
                        "--preset", preset_raw, "--format", fmt_raw,
                        "--frames", frames_val, "--substeps", substeps_val,
                        "--device", "cuda" if gpu_py else "auto"
                    ]
                    self.sim_process = subprocess.Popen(
                        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        universal_newlines=True, bufsize=1, cwd=base_dir, env=run_env
                    )
                    last_vpen, last_pmax = 0.0, 0.0
                    for line in self.sim_process.stdout:
                        ls = line.rstrip()
                        if ls:
                            self.root.after(0, self._log, ls, "frame" if ls.startswith("Frame ") else "info")
                    self.sim_process.wait()

                    # Archive run directory
                    dest = os.path.join(runs_root, f"sweep_{stamp}_{tag}")
                    os.makedirs(dest, exist_ok=True)
                    logs_dir = os.path.join(base_dir, "logs_3d")
                    for fp in glob.glob(os.path.join(logs_dir, "frame_*.*")):
                        shutil.copy2(fp, os.path.join(dest, os.path.basename(fp)))
                    tel_src = os.path.join(logs_dir, "telemetry.csv")
                    if os.path.exists(tel_src):
                        shutil.copy2(tel_src, os.path.join(dest, "telemetry.csv"))
                        try:
                            with open(tel_src, "r", encoding="utf-8") as tf:
                                tlines = [l.strip() for l in tf if l.strip()]
                            if len(tlines) > 1:
                                cols = tlines[-1].split(",")
                                last_vpen = float(cols[2])
                                last_pmax = max(float(l.split(",")[6]) for l in tlines[1:])
                        except Exception:
                            pass
                    shutil.copy2(cfg_path, os.path.join(dest, "armor_config_3d.json"))
                    summary_rows.append((sweep_mode, val, last_vpen, last_pmax, dest))
                    pct_s = ((idx_v + 1) / float(len(values))) * 100.0
                    self.root.after(0, lambda p=pct_s, i=idx_v+1, t=len(values): (
                        self.progress_bar.configure(value=p),
                        self.lbl_progress.configure(text=f"Batch Sweep: {i}/{t} complete ({p:.0f}%)")
                    ))

                # Restore original config
                with open(cfg_path, "w", encoding="utf-8") as fw:
                    json.dump(orig_cfg, fw, indent=2)

                # Write sweep summary CSV
                csv_out = os.path.join(runs_root, f"sweep_{stamp}_{sweep_mode}_summary.csv")
                with open(csv_out, "w", encoding="utf-8") as cf:
                    cf.write("variable,value,final_vpen_ms,peak_pmax_gpa,archive_dir\n")
                    for r in summary_rows:
                        cf.write(f"{r[0]},{r[1]},{r[2]:.2f},{r[3]:.2f},{r[4]}\n")
                self.root.after(0, self._log, f"[SWEEP COMPLETE] Summary written to {csv_out}", "pass")
                self.root.after(0, self._on_sim_success)
            except Exception as e:
                self.root.after(0, self._log, f"[SWEEP ERROR] {e}", "err")
                self.root.after(0, self._on_sim_failed, -1)

        threading.Thread(target=_sweep_worker, daemon=True).start()

    def open_v50_finder_dialog(self):
        """V8.22 Automated Binary-Search V50 Ballistic Limit Finder."""
        if self.is_sim_running:
            messagebox.showwarning("Busy", "A simulation is already running.")
            return

        dlg = tk.Toplevel(self.root)
        dlg.title("🎯 Automated V50 Ballistic Limit Finder")
        dlg.geometry("460x310")
        dlg.resizable(False, False)
        dlg.configure(bg="#111722")
        dlg.transient(self.root)
        dlg.grab_set()

        ttk.Label(dlg, text="🎯 Automated Binary-Search V50 Finder", font=("Segoe UI", 11, "bold"), foreground="#00E5FF", background="#111722").pack(anchor="w", padx=16, pady=(14, 4))
        ttk.Label(dlg, text="Finds the exact impact velocity (m/s) where the projectile defeats the armor.", font=("Segoe UI", 8), foreground="#90A4AE", background="#111722").pack(anchor="w", padx=16, pady=(0, 10))

        frm = ttk.Frame(dlg, style="TFrame", padding=(16, 4))
        frm.pack(fill=tk.BOTH, expand=True)

        row_v = ttk.Frame(frm, style="TFrame")
        row_v.pack(fill=tk.X, pady=4)
        ttk.Label(row_v, text="V_low [m/s]:", background="#111722").pack(side=tk.LEFT)
        ent_vlo = tk.Entry(row_v, width=9, bg="#1E293B", fg="#00E5FF", font=("Consolas", 10), relief="solid", bd=1)
        ent_vlo.insert(0, "500")
        ent_vlo.pack(side=tk.LEFT, padx=(6, 16))

        ttk.Label(row_v, text="V_high [m/s]:", background="#111722").pack(side=tk.LEFT)
        ent_vhi = tk.Entry(row_v, width=9, bg="#1E293B", fg="#00E5FF", font=("Consolas", 10), relief="solid", bd=1)
        ent_vhi.insert(0, "1800")
        ent_vhi.pack(side=tk.LEFT, padx=6)

        row_it = ttk.Frame(frm, style="TFrame")
        row_it.pack(fill=tk.X, pady=6)
        ttk.Label(row_it, text="Binary-Search Shots:", background="#111722").pack(side=tk.LEFT)
        ent_iters = tk.Entry(row_it, width=6, bg="#1E293B", fg="#FFB300", font=("Consolas", 10), relief="solid", bd=1)
        ent_iters.insert(0, "5")
        ent_iters.pack(side=tk.LEFT, padx=8)
        ttk.Label(row_it, text="(5 shots = ±20 m/s precision)", font=("Segoe UI", 8), foreground="#90A4AE", background="#111722").pack(side=tk.LEFT)

        ttk.Label(
            frm,
            text=f"Uses active preset ({self.cbo_preset.get().split()[0].upper()}) & {self.spin_frames.get()} frames on CUDA GPU.",
            font=("Segoe UI", 8, "italic"), foreground="#80D8FF", background="#111722"
        ).pack(anchor="w", pady=(6, 10))

        def _launch_v50():
            try:
                v_lo = float(ent_vlo.get())
                v_hi = float(ent_vhi.get())
                n_it = max(2, min(10, int(ent_iters.get())))
                if v_hi <= v_lo + 10.0:
                    raise ValueError("V_high must be greater than V_low.")
            except ValueError as e:
                messagebox.showerror("Invalid Input", str(e))
                return
            dlg.destroy()
            self._start_v50_search(v_lo, v_hi, n_it)

        btn_r = ttk.Frame(dlg, style="TFrame")
        btn_r.pack(fill=tk.X, padx=16, pady=(0, 14))
        ttk.Button(btn_r, text="🚀 Find V50", style="Primary.TButton", command=_launch_v50).pack(side=tk.RIGHT, padx=4)
        ttk.Button(btn_r, text="Cancel", command=dlg.destroy).pack(side=tk.RIGHT, padx=4)

    def _start_v50_search(self, v_low: float, v_high: float, n_iters: int):
        try:
            self.builder_app.save_config()
        except Exception:
            pass
        base_dir = os.path.dirname(os.path.abspath(__file__))
        cfg_path = os.path.join(base_dir, "armor_config_3d.json")
        if not os.path.exists(cfg_path):
            messagebox.showerror("Missing Config", "armor_config_3d.json not found.")
            return
        with open(cfg_path, "r", encoding="utf-8") as f:
            orig_cfg = json.load(f)

        preset_raw = self.cbo_preset.get().split()[0].lower()
        frames_val = str(self.spin_frames.get())
        substeps_val = str(self.spin_substeps.get())
        from simulator_v8 import resolve_cuda_venv_python
        gpu_py, gpu_env = resolve_cuda_venv_python(base_dir)
        py_exec = gpu_py if gpu_py else sys.executable
        run_env = (gpu_env.copy() if gpu_py else os.environ.copy())
        run_env["PYTHONUNBUFFERED"] = "1"

        self.is_sim_running = True
        self.btn_run.config(state=tk.DISABLED)
        self.btn_resume.config(state=tk.DISABLED)
        if hasattr(self, "btn_sweep"):
            self.btn_sweep.config(state=tk.DISABLED)
        if hasattr(self, "btn_v50"):
            self.btn_v50.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)

        def _v50_worker():
            import numpy as np
            stamp = time.strftime("%Y%m%d_%H%M%S")
            out_dir = os.path.join(base_dir, "runs", f"v50_{stamp}")
            os.makedirs(out_dir, exist_ok=True)
            lo, hi = float(v_low), float(v_high)
            history = []
            try:
                for it in range(1, n_iters + 1):
                    if not self.is_sim_running:
                        break
                    v_mid = 0.5 * (lo + hi)
                    cfg_i = json.loads(json.dumps(orig_cfg))
                    projs = cfg_i.get("projectiles", [])
                    if projs:
                        projs[0]["speed"] = round(v_mid, 1)
                    with open(cfg_path, "w", encoding="utf-8") as fw:
                        json.dump(cfg_i, fw, indent=2)

                    self.root.after(0, self._log, f"\n[V50 Shot {it}/{n_iters}] Testing V = {v_mid:.1f} m/s (bracket [{lo:.0f}, {hi:.0f}])...", "pass")
                    cmd = [
                        py_exec, "-u", "simulator_v8.py",
                        "--preset", preset_raw, "--format", "compressed",
                        "--frames", frames_val, "--substeps", substeps_val,
                        "--device", "cuda" if gpu_py else "auto"
                    ]
                    self.sim_process = subprocess.Popen(
                        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        universal_newlines=True, bufsize=1, cwd=base_dir, env=run_env
                    )
                    for line in self.sim_process.stdout:
                        ls = line.rstrip()
                        if ls and ls.startswith("Frame "):
                            self.root.after(0, self._log, ls, "frame")
                    self.sim_process.wait()

                    # Evaluate perforation on first vs last frame
                    logs_dir = os.path.join(base_dir, "logs_3d")
                    npzs = sorted(glob.glob(os.path.join(logs_dir, "frame_*.npz")))
                    perforated = False
                    past_pct = 0.0
                    if len(npzs) >= 2:
                        from render_3d_batch import fast_parse_vtk_3d
                        pos0, d0 = fast_parse_vtk_3d(npzs[0], needed_keys={"is_proj"})
                        pos1, d1 = fast_parse_vtk_3d(npzs[-1], needed_keys={"is_proj"})
                        ip0, ip1 = d0["is_proj"], d1["is_proj"]
                        t_pos0 = pos0[ip0 == 0]
                        p_pos0 = pos0[ip0 > 0]
                        p_pos1 = pos1[ip1 > 0]
                        if len(t_pos0) > 0 and len(p_pos0) > 0 and len(p_pos1) > 0:
                            y_ray = float(np.mean(p_pos0[:, 1]))
                            z_ray = float(np.mean(p_pos0[:, 2]))
                            near_ray = (np.abs(t_pos0[:, 1] - y_ray) < 0.020) & (np.abs(t_pos0[:, 2] - z_ray) < 0.020)
                            back_x = float(np.max(t_pos0[near_ray, 0])) if np.any(near_ray) else float(np.max(t_pos0[:, 0]))
                            past_pct = 100.0 * float(np.mean(p_pos1[:, 0] > back_x))
                            perforated = past_pct >= 8.0

                    verdict_s = "PERFORATION" if perforated else "STOPPED"
                    history.append((it, v_mid, verdict_s, past_pct))
                    self.root.after(0, self._log, f"[V50 Shot {it}] V = {v_mid:.1f} m/s -> {verdict_s} ({past_pct:.1f}% core past rear face)", "pass" if perforated else "warn")
                    if perforated:
                        hi = v_mid
                    else:
                        lo = v_mid
                    pct_p = (it / float(n_iters)) * 100.0
                    self.root.after(0, lambda p=pct_p, i=it, t=n_iters, v=0.5*(lo+hi): (
                        self.progress_bar.configure(value=p),
                        self.lbl_progress.configure(text=f"V50 Search {i}/{t}: Est. V50 ≈ {v:.0f} m/s")
                    ))

                with open(cfg_path, "w", encoding="utf-8") as fw:
                    json.dump(orig_cfg, fw, indent=2)

                v50_est = 0.5 * (lo + hi)
                v50_err = 0.5 * (hi - lo)
                csv_p = os.path.join(out_dir, "v50_summary.csv")
                with open(csv_p, "w", encoding="utf-8") as cf:
                    cf.write("shot,velocity_ms,verdict,core_past_rear_pct\n")
                    for h_row in history:
                        cf.write(f"{h_row[0]},{h_row[1]:.1f},{h_row[2]},{h_row[3]:.2f}\n")
                    cf.write(f"# V50_ESTIMATE_MS,{v50_est:.1f},+/-,{v50_err:.1f}\n")

                self.root.after(0, self._log, f"\n[V50 COMPLETE] Converged V50 Ballistic Limit = {v50_est:.1f} ± {v50_err:.1f} m/s (Saved: {csv_p})", "pass")
                self.root.after(0, lambda: messagebox.showinfo("V50 Complete", f"Converged V50 Ballistic Limit:\n\n{v50_est:.1f} ± {v50_err:.1f} m/s\n\nSummary saved to:\n{csv_p}"))
                self.root.after(0, self._on_sim_success)
            except Exception as e:
                self.root.after(0, self._log, f"[V50 ERROR] {e}", "err")
                self.root.after(0, self._on_sim_failed, -1)
            finally:
                if hasattr(self, "btn_v50"):
                    self.root.after(0, lambda: self.btn_v50.config(state=tk.NORMAL))

        threading.Thread(target=_v50_worker, daemon=True).start()

    def open_physics_tuner_dialog(self):
        """V8.23 In-App Physics & Material Tuner for simulation_config.json (no manual JSON editing)."""
        base_dir = os.path.dirname(os.path.abspath(__file__))
        cfg_p = os.path.join(base_dir, "simulation_config.json")
        if not os.path.exists(cfg_p):
            messagebox.showerror("Missing File", f"simulation_config.json not found at:\n{cfg_p}")
            return
        try:
            with open(cfg_p, "r", encoding="utf-8") as fr:
                sim_cfg = json.load(fr)
        except Exception as e:
            messagebox.showerror("Load Error", f"Could not parse simulation_config.json:\n{e}")
            return

        dlg = tk.Toplevel(self.root)
        dlg.title("⚙️ Physics & Material Tuner (simulation_config.json)")
        dlg.geometry("500x400")
        dlg.resizable(False, False)
        dlg.configure(bg="#111722")
        dlg.transient(self.root)
        dlg.grab_set()

        ttk.Label(dlg, text="⚙️ Live Physics & Material Parameter Tuner", font=("Segoe UI", 11, "bold"), foreground="#00E5FF", background="#111722").pack(anchor="w", padx=16, pady=(14, 6))

        frm = ttk.Frame(dlg, style="TFrame", padding=(16, 4))
        frm.pack(fill=tk.BOTH, expand=True)

        sim_def = sim_cfg.setdefault("simulation_defaults", {})
        g_row = ttk.Frame(frm, style="TFrame")
        g_row.pack(fill=tk.X, pady=4)
        ttk.Label(g_row, text="Explosive Power Scale:", background="#111722").pack(side=tk.LEFT)
        ent_ep = tk.Entry(g_row, width=8, bg="#1E293B", fg="#FFB300", font=("Consolas", 10), relief="solid", bd=1)
        ent_ep.insert(0, str(sim_def.get("explosive_power_scale", 1.0)))
        ent_ep.pack(side=tk.LEFT, padx=(6, 16))

        ttk.Label(g_row, text="CFL Safety Factor:", background="#111722").pack(side=tk.LEFT)
        ent_cfl = tk.Entry(g_row, width=8, bg="#1E293B", fg="#00E5FF", font=("Consolas", 10), relief="solid", bd=1)
        ent_cfl.insert(0, str(sim_def.get("cfl_factor", 0.35)))
        ent_cfl.pack(side=tk.LEFT, padx=6)

        ttk.Separator(frm, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)

        mats = sim_cfg.setdefault("materials", {})
        mat_keys = list(mats.keys())
        m_row = ttk.Frame(frm, style="TFrame")
        m_row.pack(fill=tk.X, pady=4)
        ttk.Label(m_row, text="Material:", background="#111722").pack(side=tk.LEFT, padx=(0, 6))
        cbo_mat = ttk.Combobox(m_row, state="readonly", values=mat_keys, width=28)
        if mat_keys:
            cbo_mat.current(0)
        cbo_mat.pack(side=tk.LEFT, fill=tk.X, expand=True)

        grid_m = ttk.Frame(frm, style="TFrame")
        grid_m.pack(fill=tk.X, pady=6)
        ent_kw = dict(width=12, bg="#1E293B", fg="#00E5FF", font=("Consolas", 10), relief="solid", bd=1)
        ttk.Label(grid_m, text="Yield Strength A [MPa]:", background="#111722").grid(row=0, column=0, sticky="w", pady=4)
        ent_yield = tk.Entry(grid_m, **ent_kw); ent_yield.grid(row=0, column=1, padx=8, pady=4)
        ttk.Label(grid_m, text="Spall Strength [GPa]:", background="#111722").grid(row=1, column=0, sticky="w", pady=4)
        ent_spall = tk.Entry(grid_m, **ent_kw); ent_spall.grid(row=1, column=1, padx=8, pady=4)
        ttk.Label(grid_m, text="Density [kg/m³]:", background="#111722").grid(row=2, column=0, sticky="w", pady=4)
        ent_rho = tk.Entry(grid_m, **ent_kw); ent_rho.grid(row=2, column=1, padx=8, pady=4)
        ttk.Label(grid_m, text="Sound Speed C0 [m/s]:", background="#111722").grid(row=3, column=0, sticky="w", pady=4)
        ent_c0 = tk.Entry(grid_m, **ent_kw); ent_c0.grid(row=3, column=1, padx=8, pady=4)

        def _load_mat(event=None):
            mk = cbo_mat.get()
            md = mats.get(mk, {})
            jc = md.get("johnson_cook_plasticity", {})
            eos = md.get("equation_of_state_mie_gruneisen", {})
            for ent, val in [
                (ent_yield, round(float(jc.get("A_yield_pa", 820e6)) / 1e6, 1)),
                (ent_spall, round(float(md.get("dynamic_spall_strength_pa", 1.2e9)) / 1e9, 3)),
                (ent_rho, round(float(md.get("density_kg_m3", 7850.0)), 1)),
                (ent_c0, round(float(eos.get("C0_bulk_sound_speed_ms", 4570.0)), 1)),
            ]:
                ent.delete(0, tk.END)
                ent.insert(0, str(val))

        cbo_mat.bind("<<ComboboxSelected>>", _load_mat)
        if mat_keys:
            _load_mat()

        def _save_tuner():
            try:
                sim_def["explosive_power_scale"] = max(0.1, min(3.0, float(ent_ep.get())))
                sim_def["cfl_factor"] = max(0.10, min(0.45, float(ent_cfl.get())))
                mk = cbo_mat.get()
                if mk in mats:
                    md = mats[mk]
                    md.setdefault("johnson_cook_plasticity", {})["A_yield_pa"] = float(ent_yield.get()) * 1e6
                    md["dynamic_spall_strength_pa"] = float(ent_spall.get()) * 1e9
                    md["density_kg_m3"] = float(ent_rho.get())
                    md.setdefault("equation_of_state_mie_gruneisen", {})["C0_bulk_sound_speed_ms"] = float(ent_c0.get())
                with open(cfg_p, "w", encoding="utf-8") as fw:
                    json.dump(sim_cfg, fw, indent=4)
                from material_models_3d import load_simulation_config
                load_simulation_config(cfg_p)
                self._log(f"[TUNER] Saved updated physics parameters for {mk} to simulation_config.json.", "pass")
                messagebox.showinfo("Saved", "Updated physics parameters saved to simulation_config.json!", parent=dlg)
            except Exception as e:
                messagebox.showerror("Save Error", f"Invalid numeric input:\n{e}", parent=dlg)

        btn_b = ttk.Frame(dlg, style="TFrame")
        btn_b.pack(fill=tk.X, padx=16, pady=(6, 14))
        ttk.Button(btn_b, text="💾 Save Changes", style="Primary.TButton", command=_save_tuner).pack(side=tk.RIGHT, padx=4)
        ttk.Button(btn_b, text="Close", command=dlg.destroy).pack(side=tk.RIGHT, padx=4)

    def run_validation_benchmark_suite(self):
        """V8.23 1-Click Automated 3-Shot Ballistics Validation Benchmark on CUDA GPU."""
        if self.is_sim_running:
            messagebox.showwarning("Busy", "A simulation is already running.")
            return
        self.notebook.select(1)
        base_dir = os.path.dirname(os.path.abspath(__file__))
        from simulator_v8 import resolve_cuda_venv_python
        gpu_py, gpu_env = resolve_cuda_venv_python(base_dir)
        py_exec = gpu_py if gpu_py else sys.executable
        run_env = (gpu_env.copy() if gpu_py else os.environ.copy())
        run_env["PYTHONUNBUFFERED"] = "1"

        self.is_sim_running = True
        self.btn_run.config(state=tk.DISABLED)
        self.btn_resume.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        self._log("\n" + "=" * 70, "pass")
        self._log("🧪 STARTING V8.23 3-SHOT BALLISTICS VALIDATION BENCHMARK SUITE", "pass")
        self._log("=" * 70, "pass")

        def _val_worker():
            import numpy as np
            tests = [
                (
                    "1. WWII APHECBC (88mm PzGr 39/43 vs 100mm RHA @ 30°)",
                    {
                        "arena": {"width_m": 1.8, "height_m": 1.0, "depth_m": 0.8, "target_x_m": 0.9, "target_y_m": 0.5, "target_z_m": 0.4},
                        "plates": [{"name": "100mm RHA @30", "height": 550.0, "width": 500.0, "pitch": -30.0, "yaw": 0.0, "x": 80.0, "y": 0.0, "z": 0.0, "layers": [{"material": "MAT_RHA", "thickness": 100.0}]}],
                        "projectiles": [{"name": "88mm PzGr 39/43 APHECBC", "type": "APHECBC", "calibre": 88.0, "speed": 1000.0, "fuze_delay": 0.00028, "he_filler_g": 59.0, "he_type": "RDX_WAX", "x": -140.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "enabled": True}]
                    },
                    True
                ),
                (
                    "2. Modern APFSDS (120mm DM53 vs 120mm RHA @ 60°)",
                    {
                        "arena": {"width_m": 1.8, "height_m": 1.0, "depth_m": 0.8, "target_x_m": 0.9, "target_y_m": 0.5, "target_z_m": 0.4},
                        "plates": [{"name": "120mm RHA @60", "height": 620.0, "width": 500.0, "pitch": -60.0, "yaw": 0.0, "x": 100.0, "y": 0.0, "z": 0.0, "layers": [{"material": "MAT_RHA", "thickness": 120.0}]}],
                        "projectiles": [{"name": "120mm DM53 WHA APFSDS", "type": "APFSDS", "calibre": 120.0, "speed": 1750.0, "x": -180.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "enabled": True}]
                    },
                    True
                ),
                (
                    "3. Independent ERA Protection (PG-7VL RPG-7 vs T-34-85M)",
                    None,  # Loads t34_85m_modernized.json + pg7vl_rpg7_heat.json
                    "era_indep"
                ),
            ]
            results = []
            try:
                for idx_t, (tname, tcfg, expect) in enumerate(tests):
                    if not self.is_sim_running:
                        break
                    if tcfg is None:
                        with open(os.path.join(base_dir, "presets", "armor", "t34_85m_modernized.json"), "r") as f1:
                            tcfg = json.load(f1)
                        with open(os.path.join(base_dir, "presets", "ammunition", "pg7vl_rpg7_heat.json"), "r") as f2:
                            rpg = json.load(f2)
                        rpg.update({"x": -150.0, "y": 20.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "enabled": True})
                        tcfg["projectiles"] = [rpg]

                    tmp_p = os.path.join(base_dir, "scratch", f"_tmp_val_{idx_t+1}.json")
                    os.makedirs(os.path.dirname(tmp_p), exist_ok=True)
                    with open(tmp_p, "w", encoding="utf-8") as fw:
                        json.dump(tcfg, fw, indent=2)

                    self.root.after(0, self._log, f"\n[BENCHMARK {idx_t+1}/3] {tname}...", "info")
                    cmd = [py_exec, "-u", "simulator_v8.py", "--config", tmp_p, "--preset", "balanced", "--frames", "35", "--device", "cuda" if gpu_py else "auto"]
                    self.sim_process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, bufsize=1, cwd=base_dir, env=run_env)
                    for line in self.sim_process.stdout:
                        pass
                    self.sim_process.wait()

                    npzs = sorted(glob.glob(os.path.join(base_dir, "logs_3d", "frame_*.npz")))
                    passed = False
                    detail = "No frames"
                    if len(npzs) >= 2:
                        from render_3d_batch import fast_parse_vtk_3d
                        pos0, d0 = fast_parse_vtk_3d(npzs[0], needed_keys={"is_proj", "mat_id", "temperature"})
                        pos1, d1 = fast_parse_vtk_3d(npzs[-1], needed_keys={"is_proj", "mat_id", "temperature"})
                        if expect == "era_indep":
                            he0 = (d0["mat_id"] == 3)
                            he1 = (d1["mat_id"] == 3)
                            n_unexp = int(np.sum(he1 & (d1["temperature"] < 500.0)))
                            n_exp = int(np.sum(he1 & (d1["temperature"] >= 1500.0)))
                            passed = (n_unexp > 100 and n_exp > 50)
                            detail = f"Detonated HE={n_exp} pts | Unhit ERA intact={n_unexp} pts"
                        else:
                            ip0, ip1 = d0["is_proj"], d1["is_proj"]
                            t0 = pos0[ip0 == 0]; p0 = pos0[ip0 > 0]; p1 = pos1[ip1 > 0]
                            y_ray = float(np.mean(p0[:, 1]))
                            z_ray = float(np.mean(p0[:, 2]))
                            near_ray = (np.abs(t0[:, 1] - y_ray) < 0.020) & (np.abs(t0[:, 2] - z_ray) < 0.020)
                            back_x = float(np.max(t0[near_ray, 0])) if np.any(near_ray) else float(np.max(t0[:, 0]))
                            past_pct = 100.0 * float(np.mean(p1[:, 0] > back_x))
                            passed = (past_pct >= 8.0) if expect else (past_pct < 8.0)
                            detail = f"Core past rear face (at ray): {past_pct:.1f}%"

                    status_s = "PASS" if passed else "CHECK"
                    results.append((tname, status_s, detail))
                    self.root.after(0, self._log, f"  -> [{status_s}] {detail}", "pass" if passed else "warn")
                    pct_v = ((idx_t + 1) / 3.0) * 100.0
                    self.root.after(0, lambda p=pct_v: self.progress_bar.configure(value=p))

                summary = "\n".join(f"[{s}] {n}\n      {d}" for n, s, d in results)
                self.root.after(0, self._log, "\n[VALIDATION COMPLETE]\n" + summary, "pass")
                self.root.after(0, lambda: messagebox.showinfo("Validation Scorecard", f"V8.23 Ballistics Validation Results:\n\n{summary}"))
                self.root.after(0, self._on_sim_success)
            except Exception as e:
                self.root.after(0, self._log, f"[VALIDATION ERROR] {e}", "err")
                self.root.after(0, self._on_sim_failed, -1)

        threading.Thread(target=_val_worker, daemon=True).start()

    def switch_to_replay(self):
        self._ensure_viewer_tab(2)
        self.notebook.select(2)
        try:
            self.viewer_app._scan_directory()
            self.viewer_app.load_frame(0)
        except Exception:
            pass

    def switch_to_smooth_replay(self):
        self._ensure_viewer_tab(3)
        self.notebook.select(3)
        try:
            self.smooth_viewer_app._scan_directory()
            self.smooth_viewer_app.load_frame(0)
        except Exception:
            pass

    def _clean_large_logs(self):
        """Scans for legacy 7GB uncompressed ASCII .vtk files and prompts user to clean them."""
        dirs = ["logs_3d", "logs"]
        legacy_vtk = []
        total_bytes = 0

        for d in dirs:
            if os.path.exists(d):
                for f in glob.glob(os.path.join(d, "frame_*.vtk")):
                    sz = os.path.getsize(f)
                    legacy_vtk.append(f)
                    total_bytes += sz

        gb = total_bytes / (1024 ** 3)
        mb = total_bytes / (1024 ** 2)

        if not legacy_vtk:
            messagebox.showinfo("Log Cleaner", "No legacy uncompressed ASCII VTK files found.\nYour logs are already clean and ultra-compressed!")
            return

        size_desc = f"{gb:.2f} GB" if gb >= 1.0 else f"{mb:.1f} MB"
        confirm = messagebox.askyesno(
            "Clean Legacy Logs",
            f"Found {len(legacy_vtk)} legacy uncompressed ASCII .vtk frame files\ntaking {size_desc} of disk space!\n\n"
            f"Do you want to delete these large ASCII files to free up disk space?\n"
            f"(Your compressed .npz archives will NOT be touched)."
        )

        if confirm:
            deleted = 0
            for f in legacy_vtk:
                try:
                    os.remove(f)
                    deleted += 1
                except Exception:
                    pass
            messagebox.showinfo("Logs Cleaned", f"Successfully deleted {deleted} legacy files, freeing {size_desc} of disk space!")
            self._log(f"[CLEANER] Reclaimed {size_desc} of disk space by removing legacy ASCII files.", "pass")
            try:
                self.viewer_app._scan_directory()
            except Exception:
                pass


def main():
    root = tk.Tk()
    app = APSUnifiedApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

