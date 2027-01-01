"""
APS Terminal Ballistics Lab V9.0 - Modern GPU Desktop Application (PySide6 + OpenGL)
====================================================================================
Native dark-mode desktop suite powered by:
  - Persistent Warm Taichi NVIDIA CUDA Worker (<0.4s between runs, live streaming)
  - Hardware-Accelerated OpenGL 3.3 Core 3D Viewport (60-144 FPS on RTX GPUs)
  - 100% V8.24 feature parity: Armor Builder, Cinema PBR & Director Studio,
    Multi-Hit Follow-Up, Resume, Scenario Loader, Physics Tuner, Validation,
    Live Sparkline, VRAM Monitor, GIF/MP4 Export & Snap PNG.
"""

import copy
import csv
from collections import OrderedDict
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime

import numpy as np

from PySide6.QtCore import Qt, QProcess, QTimer, Signal, QThread
from PySide6.QtGui import QColor, QFont, QIcon, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGridLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSlider,
    QSpinBox, QSplitter, QStatusBar, QTabWidget, QVBoxLayout, QWidget,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from version import APP_VERSION
from crash_reporter import CRASH_DIR, install_crash_reporter
from gl_viewport_3d import GPUViewport3D
from render_3d_batch import fast_parse_vtk_3d

__version__ = APP_VERSION
__module_version__ = "9.14.2"
IPC_PREFIX = "@@APS_IPC@@"


DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #0b1120;
    color: #e2e8f0;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 12px;
}
QGroupBox {
    border: 1px solid #1e293b;
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 8px;
    background-color: #0f172a;
    font-weight: 600;
    color: #94a3b8;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
    color: #38bdf8;
}
QPushButton {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 5px;
    padding: 6px 10px;
    color: #f1f5f9;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #283548;
    border-color: #38bdf8;
}
QPushButton:pressed {
    background-color: #0f172a;
}
QPushButton:disabled {
    background-color: #111827;
    color: #475569;
    border-color: #1e293b;
}
QPushButton#BtnRun {
    background-color: #059669;
    border-color: #10b981;
    color: #ffffff;
    font-size: 13px;
    padding: 7px 14px;
}
QPushButton#BtnRun:hover { background-color: #10b981; }
QPushButton#BtnFollowup {
    background-color: #b45309;
    border-color: #f59e0b;
    color: #ffffff;
}
QPushButton#BtnFollowup:hover { background-color: #d97706; }
QPushButton#BtnStop {
    background-color: #991b1b;
    border-color: #ef4444;
    color: #ffffff;
}
QPushButton#BtnStop:hover { background-color: #dc2626; }
QPushButton#BtnAccent {
    background-color: #0369a1;
    border-color: #38bdf8;
    color: #ffffff;
}
QPushButton#BtnAccent:hover { background-color: #0284c7; }
QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 4px 6px;
    color: #f8fafc;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #1e293b;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #38bdf8;
    width: 14px;
    height: 14px;
    margin: -4px 0;
    border-radius: 7px;
}
QSlider::sub-page:horizontal {
    background: #0284c7;
    border-radius: 3px;
}
QPlainTextEdit {
    background-color: #060a14;
    border: 1px solid #1e293b;
    border-radius: 4px;
    color: #cbd5e1;
    font-family: "Consolas", "Cascadia Code", monospace;
    font-size: 11px;
}
QProgressBar {
    border: 1px solid #334155;
    border-radius: 4px;
    background: #0f172a;
    text-align: center;
    color: #f8fafc;
    font-weight: 600;
}
QProgressBar::chunk {
    background-color: #0ea5e9;
    border-radius: 3px;
}
QStatusBar {
    background-color: #0f172a;
    border-top: 1px solid #1e293b;
    color: #94a3b8;
}
"""

LIGHT_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #f1f5f9;
    color: #0f172a;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 12px;
}
QGroupBox {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    margin-top: 12px;
    padding: 8px 6px 6px 6px;
    font-weight: 700;
    color: #0369a1;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QPushButton {
    background-color: #e2e8f0;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 5px 10px;
    font-weight: 600;
}
QPushButton:hover { background-color: #cbd5e1; border-color: #94a3b8; }
QPushButton:pressed { background-color: #94a3b8; }
QPushButton:checked { background-color: #0284c7; color: #ffffff; border-color: #0369a1; }
QPushButton#BtnRun { background-color: #059669; color: #ffffff; border-color: #047857; font-weight: 800; }
QPushButton#BtnRun:hover { background-color: #10b981; }
QPushButton#BtnFollowup { background-color: #d97706; color: #ffffff; border-color: #b45309; font-weight: 800; }
QPushButton#BtnStop { background-color: #dc2626; color: #ffffff; border-color: #b91c1c; font-weight: 800; }
QPushButton#BtnAccent { background-color: #0284c7; color: #ffffff; border-color: #0369a1; font-weight: 700; }
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QPlainTextEdit {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    padding: 3px 6px;
}
QProgressBar {
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    background: #e2e8f0;
    text-align: center;
    color: #0f172a;
    font-weight: 600;
}
QProgressBar::chunk { background-color: #0284c7; border-radius: 3px; }
QStatusBar { background-color: #e2e8f0; border-top: 1px solid #cbd5e1; color: #334155; }
"""


# ---------------------------------------------------------------------------
# Live Telemetry Sparkline Widget (V_pen cyan + P_max amber)
# ---------------------------------------------------------------------------
class SparklineWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(74)
        self.setMaximumHeight(88)
        self.v_hist = []
        self.p_hist = []

    def clear(self):
        self.v_hist.clear()
        self.p_hist.clear()
        self.update()

    def push(self, v_pen: float, p_max: float):
        self.v_hist.append(float(v_pen))
        self.p_hist.append(float(p_max))
        if len(self.v_hist) > 180:
            self.v_hist.pop(0)
            self.p_hist.pop(0)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#060a14"))
        p.setPen(QPen(QColor("#1e293b"), 1))
        p.drawRect(0, 0, w - 1, h - 1)

        if len(self.v_hist) < 2:
            p.setPen(QColor("#475569"))
            p.drawText(8, h // 2 + 4, "Live V_pen (cyan) & P_max (amber) sparkline")
            return

        n = len(self.v_hist)
        vmax = max(100.0, max(self.v_hist))
        pmax = max(2.0, max(self.p_hist))

        def draw_series(vals, mx, col):
            p.setPen(QPen(QColor(col), 2))
            for i in range(1, n):
                x0 = int(6 + (i - 1) * (w - 12) / max(1, n - 1))
                x1 = int(6 + i * (w - 12) / max(1, n - 1))
                y0 = int((h - 8) - (vals[i - 1] / mx) * (h - 22))
                y1 = int((h - 8) - (vals[i] / mx) * (h - 22))
                p.drawLine(x0, y0, x1, y1)

        draw_series(self.p_hist, pmax, "#f59e0b")
        draw_series(self.v_hist, vmax, "#38bdf8")

        p.setFont(QFont("Consolas", 8))
        p.setPen(QColor("#38bdf8"))
        p.drawText(6, 13, f"V:{self.v_hist[-1]:.0f} m/s")
        p.setPen(QColor("#f59e0b"))
        p.drawText(w - 92, 13, f"P:{self.p_hist[-1]:.1f} GPa")


# ---------------------------------------------------------------------------
# Background Media Exporter Thread (Cinema PBR GIF / 24-bit MP4)
# ---------------------------------------------------------------------------
class ExportWorker(QThread):
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, log_dir: str, out_path: str, kind: str, domain, visual_mode: str,
                 azimuth: float = -35.0, elevation: float = 18.0, zoom: float = 1.0, spall_scale: float = 0.55,
                 slice_mode: str = "none", plane_pos: float = 0.0, invert_slice: bool = False,
                 visible_materials=None):
        super().__init__()
        self.log_dir = log_dir
        self.out_path = out_path
        self.kind = kind
        self.domain = tuple(domain)
        self.visual_mode = visual_mode
        self.azimuth = float(azimuth)
        self.elevation = float(elevation)
        self.zoom = float(zoom)
        self.spall_scale = float(spall_scale)
        self.slice_mode = slice_mode
        self.plane_pos = float(plane_pos)
        self.invert_slice = bool(invert_slice)
        self.visible_materials = visible_materials

    def run(self):
        try:
            from render_3d_batch import render_vtk_sequence_to_gif, render_vtk_sequence_to_mp4
            # Exact Frame Viewer V9.0 Cinema PBR parity (smooth_iters=4, armor 80%, shell 20%)
            common_kw = dict(
                visual_mode=self.visual_mode,
                azimuth=self.azimuth, elevation=self.elevation, zoom=self.zoom,
                slice_mode=self.slice_mode, plane_pos=self.plane_pos, invert_slice=self.invert_slice,
                visible_materials=self.visible_materials,
                domain_size=self.domain, smooth_surface=True, smooth_iters=4,
                radius_scale=0.80, proj_radius_scale=0.20, cinema_fx=True,
                spall_scale=self.spall_scale,
            )
            if self.kind == "mp4":
                render_vtk_sequence_to_mp4(self.log_dir, self.out_path, fps=24, **common_kw)
            else:
                render_vtk_sequence_to_gif(self.log_dir, self.out_path, fps=20, **common_kw)
            self.finished_ok.emit(self.out_path)
        except Exception as e:
            self.failed.emit(str(e))


# ---------------------------------------------------------------------------
# Native PySide6 Physics Tuner Dialog (edits simulation_config.json live)
# ---------------------------------------------------------------------------
class PhysicsTunerDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("⚙️ Physics & Material Parameter Tuner (simulation_config.json)")
        self.resize(520, 460)
        self.cfg_path = os.path.join(BASE_DIR, "simulation_config.json")
        with open(self.cfg_path, "r", encoding="utf-8") as f:
            self.cfg = json.load(f)

        lay = QVBoxLayout(self)
        form = QFormLayout()

        self.sp_cfl = QDoubleSpinBox()
        self.sp_cfl.setRange(0.10, 0.45)
        self.sp_cfl.setSingleStep(0.02)
        self.sp_cfl.setValue(float(self.cfg.get("cfl_factor", 0.35)))
        form.addRow("CFL Stability Factor (0.10 - 0.45):", self.sp_cfl)

        self.sp_he = QDoubleSpinBox()
        self.sp_he.setRange(0.20, 3.00)
        self.sp_he.setSingleStep(0.05)
        self.sp_he.setValue(float(self.cfg.get("explosive_power_scale", 1.0)))
        form.addRow("Explosive Power Scale:", self.sp_he)

        lay.addLayout(form)

        lay.addWidget(QLabel("Raw simulation_config.json (editable):"))
        self.txt_json = QPlainTextEdit()
        self.txt_json.setPlainText(json.dumps(self.cfg, indent=2))
        lay.addWidget(self.txt_json, 1)

        btns = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        btns.accepted.connect(self._save)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)

    def _save(self):
        try:
            data = json.loads(self.txt_json.toPlainText())
            data["cfl_factor"] = round(float(self.sp_cfl.value()), 3)
            data["explosive_power_scale"] = round(float(self.sp_he.value()), 3)
            with open(self.cfg_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            self.accept()
        except Exception as e:
            QMessageBox.critical(self, "Invalid JSON", str(e))


class CrashReportDialog(QDialog):
    """Displays a saved local plain-text crash report with copy and folder buttons."""

    def __init__(self, report_path: str, title: str = "APS Crash Report", parent=None):
        super().__init__(parent)
        self.report_path = report_path
        self.setWindowTitle(title)
        self.resize(780, 520)

        layout = QVBoxLayout(self)
        hdr = QLabel(f"Crash report saved locally to:\n{report_path}")
        hdr.setWordWrap(True)
        hdr.setStyleSheet("color: #fca5a5; font-weight: 600;")
        layout.addWidget(hdr)

        try:
            with open(report_path, "r", encoding="utf-8", errors="replace") as fp:
                content = fp.read()
        except Exception as e:
            content = f"(Failed to read report file: {e})"

        self.txt = QPlainTextEdit()
        self.txt.setReadOnly(True)
        self.txt.setFont(QFont("Consolas", 9))
        self.txt.setPlainText(content)
        layout.addWidget(self.txt, 1)

        btn_row = QHBoxLayout()
        btn_copy = QPushButton("📋 Copy Report")
        btn_copy.clicked.connect(lambda: QApplication.clipboard().setText(self.txt.toPlainText()))
        btn_open = QPushButton("📂 Open Crash Folder")
        btn_open.clicked.connect(lambda: os.startfile(os.path.dirname(report_path)) if os.path.exists(os.path.dirname(report_path)) else None)
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        btn_row.addWidget(btn_copy)
        btn_row.addWidget(btn_open)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_close)
        layout.addLayout(btn_row)


# ---------------------------------------------------------------------------
# Main Desktop Application Window
# ---------------------------------------------------------------------------
class APSDesktopApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"APS 3D Terminal Ballistics Lab V{__version__} — GPU Desktop Suite")
        self.resize(1440, 880)

        ico_path = os.path.join(BASE_DIR, "aps_lab.ico")
        if os.path.exists(ico_path):
            self.setWindowIcon(QIcon(ico_path))

        self.config_path = os.path.join(BASE_DIR, "armor_config_3d.json")
        self.log_dir = os.path.join(BASE_DIR, "logs_3d")
        self.scratch_dir = os.path.join(BASE_DIR, "scratch")
        os.makedirs(self.scratch_dir, exist_ok=True)

        # Persistent Warm CUDA Worker state
        self.worker_proc = None
        self.worker_ready = False
        self.sim_running = False
        self.live_follow_sim = True
        self._batch_job = None

        # Loaded sequence state
        self.frame_files = []
        self.cur_frame_idx = 0
        self.playing = False
        self.play_dir = 1
        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self._on_play_tick)

        # VRAM monitor timer
        self.vram_timer = QTimer(self)
        self.vram_timer.timeout.connect(self._poll_vram)
        self.vram_timer.start(3500)

        self._export_thread = None
        self._build_ui()
        self._bind_shortcuts()
        self._refresh_config_summary()
        self._refresh_scenarios()
        self._refresh_runs_list()
        self._scan_and_load_frames(load_last=False)
        self._start_cuda_worker()
        self._poll_vram()

    # --- UI Construction ---------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_lay = QVBoxLayout(central)
        root_lay.setContentsMargins(8, 8, 8, 6)
        root_lay.setSpacing(6)

        # 1. Top Command Toolbar
        self._top_bar = QFrame()
        self._top_bar.setStyleSheet("QFrame { background-color: #0f172a; border: 1px solid #1e293b; border-radius: 6px; }")
        tb_lay = QHBoxLayout(self._top_bar)
        tb_lay.setContentsMargins(10, 6, 10, 6)
        tb_lay.setSpacing(8)

        self._lbl_title = QLabel(f"⚡ APS BALLISTICS LAB V{APP_VERSION}")
        self._lbl_title.setStyleSheet("font-size: 15px; font-weight: 800; color: #38bdf8; border: none;")
        tb_lay.addWidget(self._lbl_title)

        self.lbl_cuda_pill = QLabel("🟡 Warming CUDA...")
        self.lbl_cuda_pill.setStyleSheet(
            "background-color: #1e293b; color: #fbbf24; border: 1px solid #f59e0b; "
            "border-radius: 10px; padding: 3px 10px; font-weight: 700; font-size: 11px;"
        )
        tb_lay.addWidget(self.lbl_cuda_pill)

        tb_lay.addStretch(1)

        self.btn_run = QPushButton("▶ RUN SIM")
        self.btn_run.setObjectName("BtnRun")
        self.btn_run.clicked.connect(lambda: self._run_sim(resume=False, followup=False))
        tb_lay.addWidget(self.btn_run)

        self.btn_followup = QPushButton("🔫 FOLLOW-UP")
        self.btn_followup.setObjectName("BtnFollowup")
        self.btn_followup.setToolTip("Multi-Hit Follow-Up: keep damaged armor & craters from last frame and fire a fresh shot")
        self.btn_followup.clicked.connect(lambda: self._run_sim(resume=False, followup=True))
        tb_lay.addWidget(self.btn_followup)

        self.btn_resume = QPushButton("⏩ RESUME")
        self.btn_resume.clicked.connect(lambda: self._run_sim(resume=True, followup=False))
        tb_lay.addWidget(self.btn_resume)

        self.btn_stop = QPushButton("■ STOP")
        self.btn_stop.setObjectName("BtnStop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_sim)
        tb_lay.addWidget(self.btn_stop)

        btn_builder = QPushButton("🛠️ Armor Builder")
        btn_builder.setObjectName("BtnAccent")
        btn_builder.clicked.connect(self._launch_armor_builder)
        tb_lay.addWidget(btn_builder)

        btn_pbr = QPushButton("✨ Cinema PBR & Director")
        btn_pbr.clicked.connect(self._launch_pbr_viewer)
        tb_lay.addWidget(btn_pbr)

        btn_native = QPushButton("⚡ Native Viewer")
        btn_native.setToolTip("Launch standalone Rust + wgpu (DX12) APS_FrameViewer.exe (ideal for Surface Pro 5)")
        btn_native.clicked.connect(self._launch_native_viewer)
        tb_lay.addWidget(btn_native)

        btn_exports = QPushButton("📁 Exports")
        btn_exports.clicked.connect(self._open_exports_folder)
        tb_lay.addWidget(btn_exports)

        self.light_theme = False
        self.btn_theme = QPushButton("☀️ Light")
        self.btn_theme.setCheckable(True)
        self.btn_theme.setToolTip("Toggle Light / Daylight Sky Theme")
        self.btn_theme.toggled.connect(self._toggle_theme)
        tb_lay.addWidget(self.btn_theme)

        root_lay.addWidget(self._top_bar)

        # 2. Main Horizontal Splitter (Left Controls | Center GPU 3D Viewport | Right Render/Slice Dock)
        h_split = QSplitter(Qt.Horizontal)

        # --- LEFT DOCK: Simulation Setup, Scenarios, Tools & Telemetry ---
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.NoFrame)
        left_scroll.setMinimumWidth(280)
        left_scroll.setMaximumWidth(350)
        left_w = QWidget()
        left_lay = QVBoxLayout(left_w)
        left_lay.setContentsMargins(0, 0, 4, 0)
        left_lay.setSpacing(8)

        # Scenario & Matchup Box
        gb_cfg = QGroupBox("Active Configuration & Scenarios")
        cfg_lay = QVBoxLayout(gb_cfg)
        self.lbl_cfg_summary = QLabel("Loading armor_config_3d.json...")
        self.lbl_cfg_summary.setWordWrap(True)
        self.lbl_cfg_summary.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        cfg_lay.addWidget(self.lbl_cfg_summary)

        scen_row = QHBoxLayout()
        self.cmb_scenario = QComboBox()
        scen_row.addWidget(self.cmb_scenario, 1)
        btn_load_scen = QPushButton("Load")
        btn_load_scen.clicked.connect(self._load_selected_scenario)
        scen_row.addWidget(btn_load_scen)
        cfg_lay.addLayout(scen_row)

        btn_reload_cfg = QPushButton("🔄 Refresh Config Summary")
        btn_reload_cfg.clicked.connect(self._refresh_config_summary)
        cfg_lay.addWidget(btn_reload_cfg)
        left_lay.addWidget(gb_cfg)

        # Simulation Settings Box
        gb_sim = QGroupBox("CUDA Hydrocode Settings")
        sim_form = QFormLayout(gb_sim)
        self.cmb_preset = QComboBox()
        self.cmb_preset.addItems(["fast", "balanced", "hd", "ultra", "extreme", "micro", "precision"])
        self.cmb_preset.setCurrentText("balanced")
        sim_form.addRow("Resolution:", self.cmb_preset)

        self.sp_frames = QSpinBox()
        self.sp_frames.setRange(5, 500)
        self.sp_frames.setValue(45)
        sim_form.addRow("Frames:", self.sp_frames)

        self.cmb_device = QComboBox()
        self.cmb_device.addItem("Auto (CUDA GPU)", "auto")
        self.cmb_device.addItem("CUDA GPU", "cuda")
        self.cmb_device.addItem("CPU (Numba)", "cpu")
        self.cmb_device.setToolTip(
            "Choose compute backend: Auto uses NVIDIA CUDA GPU when available, "
            "or pick CPU (Numba) to run strictly on CPU without touching the GPU."
        )
        sim_form.addRow("Compute:", self.cmb_device)

        self.chk_live_stream = QCheckBox("Live GPU Viewport Streaming")
        self.chk_live_stream.setChecked(True)
        sim_form.addRow(self.chk_live_stream)

        self.chk_hull_mounted = QCheckBox("Hull-Mounted Rim (HESH/HE Anchor)")
        self.chk_hull_mounted.setChecked(False)
        self.chk_hull_mounted.setToolTip(
            "Applies a smooth quadratic impedance border on outer plate edges (12% rim) so HESH/HE "
            "blasts don't push the whole plate backward, while keeping center steel density & free-back-face spall 100% real."
        )
        sim_form.addRow(self.chk_hull_mounted)

        self.chk_he_smoke = QCheckBox("💨 HE Smoke Plume (Cooling Gas Drag)")
        self.chk_he_smoke.setChecked(False)
        self.chk_he_smoke.setToolTip(
            "Adds late-stage atmospheric air drag, radiative fireball-to-smoke cooling (3500 K → 420 K), "
            "and gentle thermal buoyancy to expanded HE gas (< 50 MPa) so smoke lingers around the crater. "
            "Zero effect on HESH/HE shockwave or armor penetration."
        )
        sim_form.addRow(self.chk_he_smoke)

        self.chk_microstructure = QCheckBox("🪨 Material Microstructure (Jitter + Grain Flaws)")
        self.chk_microstructure.setChecked(False)
        self.chk_microstructure.setToolTip(
            "Adds ±12% interior-only sub-cell particle jitter (keeping outer plate faces flat & machined) "
            "plus a 3D grain-boundary fracture toughness octave so shattered armor breaks organically "
            "instead of in regular Cartesian grid rows. Zero runtime GPU overhead."
        )
        sim_form.addRow(self.chk_microstructure)

        self.pb_sim = QProgressBar()
        self.pb_sim.setValue(0)
        self.pb_sim.setFormat("Idle")
        sim_form.addRow(self.pb_sim)
        left_lay.addWidget(gb_sim)

        # Live Telemetry & Sparkline Box
        gb_tel = QGroupBox("Live Telemetry & RTX VRAM")
        tel_lay = QVBoxLayout(gb_tel)
        self.lbl_metrics = QLabel("Sim T: -- µs | V_pen: -- m/s\nP_max: -- GPa | T_max: -- K | D_max: --")
        self.lbl_metrics.setStyleSheet("font-family: Consolas; font-size: 11px; color: #38bdf8;")
        tel_lay.addWidget(self.lbl_metrics)

        self.sparkline = SparklineWidget()
        tel_lay.addWidget(self.sparkline)

        self.pb_vram = QProgressBar()
        self.pb_vram.setRange(0, 100)
        self.pb_vram.setFormat("VRAM: probing...")
        tel_lay.addWidget(self.pb_vram)
        left_lay.addWidget(gb_tel)

        # Advanced Ballistics Tools Box
        gb_tools = QGroupBox(f"Ballistics Analysis & V{APP_VERSION} Tools")
        tools_grid = QGridLayout(gb_tools)
        btn_plot = QPushButton("📈 Plot V / P")
        btn_plot.clicked.connect(self._plot_telemetry)
        tools_grid.addWidget(btn_plot, 0, 0)

        btn_tuner = QPushButton("⚙️ Physics Tuner")
        btn_tuner.clicked.connect(self._open_physics_tuner)
        tools_grid.addWidget(btn_tuner, 0, 1)

        btn_val = QPushButton("🧪 Validate Physics")
        btn_val.clicked.connect(self._run_validation_suite)
        btn_val.setToolTip("Runs 3 automated warm-CUDA ballistics validation benchmarks")
        tools_grid.addWidget(btn_val, 1, 0)

        btn_v50 = QPushButton("🎯 V50 & Sweep")
        btn_v50.clicked.connect(self._open_v50_sweep_dialog)
        btn_v50.setToolTip("Native Binary-Search V50 Ballistic Limit Finder & Batch Parameter Sweep (warm CUDA)")
        tools_grid.addWidget(btn_v50, 1, 1)

        left_lay.addWidget(gb_tools)
        left_lay.addStretch(1)
        left_scroll.setWidget(left_w)
        h_split.addWidget(left_scroll)

        # --- CENTER HERO: GPU OpenGL 3D Viewport + Playback Bar + Console ---
        center_vsplit = QSplitter(Qt.Vertical)

        vp_container = QWidget()
        vp_lay = QVBoxLayout(vp_container)
        vp_lay.setContentsMargins(0, 0, 0, 0)
        vp_lay.setSpacing(6)

        # Top Viewport Camera Bar
        cam_bar = QHBoxLayout()
        cam_bar.setSpacing(5)
        for vname in ["Iso", "Side", "Top", "Front", "Rear"]:
            b = QPushButton(vname)
            b.setMaximumWidth(56)
            b.clicked.connect(lambda _=False, vn=vname: self.viewport.set_view_preset(vn))
            cam_bar.addWidget(b)

        self.chk_follow_shell = QCheckBox("🎯 Follow Shell")
        self.chk_follow_shell.toggled.connect(self._on_follow_shell_toggled)
        cam_bar.addWidget(self.chk_follow_shell)

        self.chk_follow_armor = QCheckBox("🛡️ Follow Armor")
        self.chk_follow_armor.toggled.connect(self._on_follow_armor_toggled)
        cam_bar.addWidget(self.chk_follow_armor)

        cam_bar.addStretch(1)

        self.cmb_run_dir = QComboBox()
        self.cmb_run_dir.setMinimumWidth(130)
        self.cmb_run_dir.currentIndexChanged.connect(self._on_run_dir_changed)
        cam_bar.addWidget(self.cmb_run_dir)

        btn_snap = QPushButton("📸 Snap PNG")
        btn_snap.clicked.connect(self._snap_png)
        cam_bar.addWidget(btn_snap)

        btn_gif = QPushButton("🎬 GIF")
        btn_gif.clicked.connect(lambda: self._export_media("gif"))
        cam_bar.addWidget(btn_gif)

        btn_mp4 = QPushButton("🎥 MP4")
        btn_mp4.clicked.connect(lambda: self._export_media("mp4"))
        cam_bar.addWidget(btn_mp4)

        vp_lay.addLayout(cam_bar)

        # Hardware GPU OpenGL 3D Viewport
        self.viewport = GPUViewport3D()
        self.viewport.stats_updated.connect(self._on_gl_stats)
        vp_lay.addWidget(self.viewport, 1)

        # Playback Transport & Timeline Scrubber
        pb_row = QHBoxLayout()
        pb_row.setSpacing(5)
        btn_first = QPushButton("⏮")
        btn_first.setMaximumWidth(34)
        btn_first.clicked.connect(lambda: self._load_frame_index(0))
        pb_row.addWidget(btn_first)

        btn_prev = QPushButton("◀")
        btn_prev.setMaximumWidth(34)
        btn_prev.clicked.connect(lambda: self._step_frame(-1))
        pb_row.addWidget(btn_prev)

        self.btn_play = QPushButton("▶ Play")
        self.btn_play.setMinimumWidth(72)
        self.btn_play.clicked.connect(self._toggle_play)
        pb_row.addWidget(self.btn_play)

        btn_next = QPushButton("▶")
        btn_next.setMaximumWidth(34)
        btn_next.clicked.connect(lambda: self._step_frame(1))
        pb_row.addWidget(btn_next)

        btn_last = QPushButton("⏭")
        btn_last.setMaximumWidth(34)
        btn_last.clicked.connect(lambda: self._load_frame_index(max(0, len(self.frame_files) - 1)))
        pb_row.addWidget(btn_last)

        self.chk_pingpong = QCheckBox("🔁 Ping-Pong")
        pb_row.addWidget(self.chk_pingpong)

        self.live_follow = True
        self.btn_live = QPushButton("🔴 LIVE")
        self.btn_live.setMinimumWidth(68)
        self.btn_live.setToolTip("Jump to the latest simulated frame and auto-follow live CUDA output")
        self.btn_live.clicked.connect(self._jump_to_live)
        pb_row.addWidget(self.btn_live)

        self.sld_frame = QSlider(Qt.Horizontal)
        self.sld_frame.setRange(0, 0)
        self.sld_frame.valueChanged.connect(self._on_slider_frame)
        pb_row.addWidget(self.sld_frame, 1)

        self.lbl_frame_counter = QLabel("Frame 0000 / 0000")
        self.lbl_frame_counter.setStyleSheet("font-family: Consolas; font-weight: 700; color: #e2e8f0;")
        pb_row.addWidget(self.lbl_frame_counter)

        vp_lay.addLayout(pb_row)
        center_vsplit.addWidget(vp_container)

        # Bottom Live Console Drawer
        self.txt_console = QPlainTextEdit()
        self.txt_console.setReadOnly(True)
        self.txt_console.setMaximumBlockCount(1500)
        self.txt_console.setMinimumHeight(110)
        center_vsplit.addWidget(self.txt_console)
        center_vsplit.setSizes([640, 150])

        h_split.addWidget(center_vsplit)

        # --- RIGHT DOCK: GPU Shader Controls & Real-Time Cross-Section Slice ---
        right_w = QWidget()
        right_w.setMinimumWidth(220)
        right_w.setMaximumWidth(270)
        right_lay = QVBoxLayout(right_w)
        right_lay.setContentsMargins(4, 0, 0, 0)
        right_lay.setSpacing(8)

        gb_vis = QGroupBox("GPU Viewport Shading")
        vis_form = QFormLayout(gb_vis)

        self.cmb_colormap = QComboBox()
        self.cmb_colormap.addItems(["mat_id", "velocity", "damage", "temperature", "pressure"])
        self.cmb_colormap.currentTextChanged.connect(self.viewport.set_color_mode)
        vis_form.addRow("Colormap:", self.cmb_colormap)

        self.sld_pt_size = QSlider(Qt.Horizontal)
        self.sld_pt_size.setRange(40, 240)
        self.sld_pt_size.setValue(105)
        self.sld_pt_size.valueChanged.connect(lambda v: self.viewport.set_point_size(v / 100.0))
        vis_form.addRow("Point Size:", self.sld_pt_size)

        self.sld_spall = QSlider(Qt.Horizontal)
        self.sld_spall.setRange(0, 120)
        self.sld_spall.setValue(55)
        self.sld_spall.valueChanged.connect(lambda v: self.viewport.set_spall_scale(v / 100.0))
        vis_form.addRow("Spall Size:", self.sld_spall)

        self.chk_hide_he = QCheckBox("Hide Explosive (HE)")
        self.chk_hide_he.toggled.connect(self.viewport.set_hide_he)
        vis_form.addRow(self.chk_hide_he)

        self.chk_gl_trans = QCheckBox("Translucent Gel / Glass (X-Ray)")
        self.chk_gl_trans.setChecked(True)
        self.chk_gl_trans.toggled.connect(self.viewport.set_translucent_media)
        vis_form.addRow(self.chk_gl_trans)

        self.chk_box = QCheckBox("Show Domain Box & Grid")
        self.chk_box.setChecked(True)
        self.chk_box.toggled.connect(self._on_box_toggled)
        vis_form.addRow(self.chk_box)

        right_lay.addWidget(gb_vis)

        # Real-Time GPU Shader Cross-Section Slicing
        gb_slice = QGroupBox("GPU Cross-Section Slice (0-lag)")
        sl_lay = QFormLayout(gb_slice)
        self.sld_xmin = self._make_slice_slider(0)
        self.sld_xmax = self._make_slice_slider(100)
        self.sld_ymin = self._make_slice_slider(0)
        self.sld_ymax = self._make_slice_slider(100)
        self.sld_zmin = self._make_slice_slider(0)
        self.sld_zmax = self._make_slice_slider(100)
        sl_lay.addRow("X Min:", self.sld_xmin)
        sl_lay.addRow("X Max:", self.sld_xmax)
        sl_lay.addRow("Y Min:", self.sld_ymin)
        sl_lay.addRow("Y Max:", self.sld_ymax)
        sl_lay.addRow("Z Min:", self.sld_zmin)
        sl_lay.addRow("Z Max:", self.sld_zmax)

        btn_reset_slice = QPushButton("Reset Cutaway")
        btn_reset_slice.clicked.connect(self._reset_slice)
        sl_lay.addRow(btn_reset_slice)
        right_lay.addWidget(gb_slice)

        right_lay.addStretch(1)
        h_split.addWidget(right_w)
        h_split.setSizes([300, 880, 240])
        root_lay.addWidget(h_split, 1)

        # Status Bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.lbl_gl_stats = QLabel("OpenGL 3.3 Core | Ready")
        self.status_bar.addPermanentWidget(self.lbl_gl_stats)

    def _make_slice_slider(self, default_val: int) -> QSlider:
        s = QSlider(Qt.Horizontal)
        s.setRange(0, 100)
        s.setValue(default_val)
        s.valueChanged.connect(self._apply_slice_sliders)
        return s

    def _apply_slice_sliders(self):
        mn = [self.sld_xmin.value() / 100.0, self.sld_ymin.value() / 100.0, self.sld_zmin.value() / 100.0]
        mx = [self.sld_xmax.value() / 100.0, self.sld_ymax.value() / 100.0, self.sld_zmax.value() / 100.0]
        self.viewport.set_slice_bounds(mn, mx)

    def _reset_slice(self):
        for s in (self.sld_xmin, self.sld_ymin, self.sld_zmin):
            s.setValue(0)
        for s in (self.sld_xmax, self.sld_ymax, self.sld_zmax):
            s.setValue(100)

    def _bind_shortcuts(self):
        QShortcut(QKeySequence(Qt.Key_Space), self, self._toggle_play)
        QShortcut(QKeySequence(Qt.Key_Left), self, lambda: self._step_frame(-1))
        QShortcut(QKeySequence(Qt.Key_Right), self, lambda: self._step_frame(1))
        QShortcut(QKeySequence(Qt.Key_Home), self, lambda: self._load_frame_index(0))
        QShortcut(QKeySequence(Qt.Key_End), self, lambda: self._load_frame_index(max(0, len(self.frame_files) - 1)))
        QShortcut(QKeySequence("R"), self, self.viewport.reset_camera)
        QShortcut(QKeySequence(Qt.Key_F5), self, lambda: self._run_sim(False, False))

    # --- Persistent Warm CUDA Worker Management ----------------------------
    def _start_cuda_worker(self):
        self.worker_proc = QProcess(self)
        self.worker_proc.setWorkingDirectory(BASE_DIR)
        self.worker_proc.setProcessChannelMode(QProcess.MergedChannels)
        self.worker_proc.readyReadStandardOutput.connect(self._on_worker_output)
        self.worker_proc.finished.connect(self._on_worker_finished)

        worker_script = os.path.join(BASE_DIR, "cuda_worker_service.py")
        worker_py = self._resolve_worker_python()
        self.worker_proc.start(worker_py, ["-u", worker_script])
        self._append_log(f"[DESKTOP] Starting persistent warm worker ({worker_py})...")

    def _resolve_worker_python(self) -> str:
        """Auto-selects a Taichi-CUDA-capable Python venv if current sys.executable lacks Taichi,
        and cleanly falls back to sys.executable (Numba CPU) on systems without CUDA/GPU."""
        import importlib.util
        if importlib.util.find_spec("taichi") is not None:
            return sys.executable
        home = os.path.expanduser("~")
        cands = [
            os.path.join(BASE_DIR, ".venv", "Scripts", "python.exe"),
            os.path.join(os.path.dirname(BASE_DIR), ".venv", "Scripts", "python.exe"),
            os.path.join(BASE_DIR, "aps_cuda_venv", "Scripts", "python.exe"),
            os.path.join(home, ".gemini", "antigravity", "aps_cuda_venv", "Scripts", "python.exe"),
        ]
        for cand in cands:
            if os.path.isfile(cand):
                return cand
        return sys.executable

    def _send_worker_cmd(self, payload: dict):
        if self.worker_proc and self.worker_proc.state() == QProcess.Running:
            raw = (json.dumps(payload) + "\n").encode("utf-8")
            self.worker_proc.write(raw)

    def _on_worker_output(self):
        if not self.worker_proc:
            return
        data = bytes(self.worker_proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        for line in data.splitlines():
            if line.startswith(IPC_PREFIX):
                try:
                    ev = json.loads(line[len(IPC_PREFIX):])
                    self._handle_worker_event(ev)
                except Exception:
                    pass
            else:
                if line.strip():
                    self._append_log(line)

    def _handle_worker_event(self, ev: dict):
        etype = ev.get("event", "")
        if etype == "READY":
            self.worker_ready = True
            gpu_name = ev.get("gpu_name", "CUDA GPU")
            short_gpu = gpu_name.split(",")[0]
            if ev.get("gpu_available"):
                self.lbl_cuda_pill.setText(f"🟢 CUDA WARM • {short_gpu}")
                self.lbl_cuda_pill.setStyleSheet(
                    "background-color: #064e3b; color: #34d399; border: 1px solid #10b981; "
                    "border-radius: 10px; padding: 3px 10px; font-weight: 700; font-size: 11px;"
                )
            else:
                self.lbl_cuda_pill.setText("🟠 CPU MODE (No CUDA)")
            self._append_log(f"[CUDA WORKER] Ready in {ev.get('boot_s', 0):.2f}s — {gpu_name}")
        elif etype == "STARTED":
            self.sim_running = True
            self.btn_run.setEnabled(False)
            self.btn_followup.setEnabled(False)
            self.btn_resume.setEnabled(False)
            self.btn_stop.setEnabled(True)
            self.sparkline.clear()
            self._set_live_follow(True)
            if not getattr(self, "_last_run_was_resume", False):
                self.frame_files = []
            self.pb_sim.setRange(0, max(1, int(ev.get("frames", 50))))
            self.pb_sim.setValue(0)
            dev_sel = self.cmb_device.currentData() if hasattr(self, "cmb_device") else "auto"
            self.pb_sim.setFormat("Running on CPU (Numba)..." if dev_sel == "cpu" else "Running on CUDA...")
        elif etype == "FRAME":
            f_idx = int(ev.get("frame", 0))
            end_f = max(1, int(ev.get("end_frame", 1)))
            self.pb_sim.setRange(0, end_f)
            self.pb_sim.setValue(f_idx)
            self.pb_sim.setFormat(f"Frame {f_idx}/{end_f} | {ev.get('eta', '--')}")
            self.lbl_metrics.setText(
                f"Sim T: {ev.get('sim_time_us', 0):.1f} µs | V_pen: {ev.get('v_pen', 0):.1f} m/s\n"
                f"P_max: {ev.get('p_max', 0):.1f} GPa | T_max: {ev.get('t_max', 298):.0f} K | D_max: {ev.get('d_max', 0):.2f}"
            )
            if f_idx > 0:
                self.sparkline.push(ev.get("v_pen", 0.0), ev.get("p_max", 0.0))
            npz_path = ev.get("npz_path", "")
            if npz_path and os.path.exists(npz_path):
                if not self.frame_files or self.frame_files[-1] != npz_path:
                    self.frame_files.append(npz_path)
                    self.sld_frame.blockSignals(True)
                    self.sld_frame.setRange(0, max(0, len(self.frame_files) - 1))
                    self.sld_frame.blockSignals(False)
                if self.chk_live_stream.isChecked() and self.live_follow:
                    self.cur_frame_idx = len(self.frame_files) - 1
                    self.sld_frame.blockSignals(True)
                    self.sld_frame.setValue(self.cur_frame_idx)
                    self.sld_frame.blockSignals(False)
                    self._load_single_npz_into_viewport(npz_path, domain=ev.get("domain"))
                    self.lbl_frame_counter.setText(f"🔴 LIVE {f_idx:04d} / {end_f:04d}")
        elif etype == "DONE":
            tot = ev.get("total_time_s", 0.0)
            cancelled = bool(ev.get("cancelled", False))
            if self._batch_job is not None:
                self._advance_batch_job(ev, cancelled=cancelled)
                return
            self.sim_running = False
            self.btn_run.setEnabled(True)
            self.btn_followup.setEnabled(True)
            self.btn_resume.setEnabled(True)
            self.btn_stop.setEnabled(False)
            self.pb_sim.setFormat(f"Complete ({tot:.1f}s)")
            self._append_log(f"[DESKTOP] Run complete in {tot:.2f}s (CUDA engine stays warm for instant next shot!)")
            self._refresh_runs_list()
            self._scan_and_load_frames(load_last=True)
        elif etype == "ERROR":
            self.sim_running = False
            self.btn_run.setEnabled(True)
            self.btn_followup.setEnabled(True)
            self.btn_resume.setEnabled(True)
            self.btn_stop.setEnabled(False)
            self.pb_sim.setFormat("Error")
            report_path = ev.get("report_path")
            if self._batch_job is not None:
                jkind = self._batch_job.get("kind", "batch")
                self._batch_job = None
                self._append_log(f"[BATCH {jkind.upper()} ABORTED] {ev.get('message', 'Unknown error')}")
            if report_path:
                self._append_log(f"[CRASH REPORT] Saved to: {report_path}")
                if os.path.exists(report_path):
                    CrashReportDialog(report_path, title="Simulation Error — Crash Report", parent=self).exec()
                    return
            QMessageBox.warning(self, "Simulation Error", ev.get("message", "Unknown error"))

    def _on_worker_finished(self):
        self.worker_ready = False
        self.sim_running = False
        self.lbl_cuda_pill.setText("🔴 Worker Stopped")

    def _run_sim(self, resume: bool = False, followup: bool = False):
        if self.sim_running:
            return
        if not self.worker_ready:
            QMessageBox.information(self, "Warming Up", "CUDA worker is still warming up (takes ~3-4s once on launch).")
            return
        self.playing = False
        self.play_timer.stop()
        self.btn_play.setText("▶ Play")
        # Release cached playback VBOs from GPU VRAM so Taichi CUDA gets 100% of VRAM!
        if hasattr(self.viewport, "clear_vram_cache"):
            self.viewport.clear_vram_cache()
        self._last_run_was_resume = bool(resume)
        self.log_dir = os.path.join(BASE_DIR, "logs_3d")
        self._send_worker_cmd({
            "cmd": "RUN",
            "config": self.config_path,
            "preset": self.cmb_preset.currentText(),
            "frames": int(self.sp_frames.value()),
            "log_dir": self.log_dir,
            "resume": bool(resume),
            "followup": bool(followup),
            "hull_mounted": bool(self.chk_hull_mounted.isChecked()),
            "he_smoke": bool(self.chk_he_smoke.isChecked()),
            "microstructure": bool(self.chk_microstructure.isChecked()),
            "device": self.cmb_device.currentData() or "auto",
        })

    def _stop_sim(self):
        if self.sim_running:
            if self._batch_job is not None:
                self._batch_job["stop_requested"] = True
            self._send_worker_cmd({"cmd": "STOP"})
            self._append_log("[DESKTOP] Sent cooperative STOP to warm CUDA worker...")

    # --- Frame Sequence Loading & GPU Playback -----------------------------
    def _scan_and_load_frames(self, load_last: bool = False):
        files = sorted(glob.glob(os.path.join(self.log_dir, "frame_*.npz")))
        self.frame_files = files
        n = len(files)
        self.sld_frame.blockSignals(True)
        self.sld_frame.setRange(0, max(0, n - 1))
        idx = (n - 1) if (load_last and n > 0) else 0
        self.sld_frame.setValue(idx)
        self.sld_frame.blockSignals(False)
        if n > 0:
            self._load_frame_index(idx)
        else:
            self.lbl_frame_counter.setText("Frame 0000 / 0000")

    def _ensure_frame_cache(self):
        if not hasattr(self, "_frame_cache"):
            self._frame_cache = OrderedDict()  # path -> (mtime, pos, data, est_bytes)
            self._frame_cache_lock = threading.Lock()
            self._frame_cache_bytes = 0
            self._prefetch_inflight = set()

    def _cache_put_frame(self, path: str, mtime: float, pos, data: dict):
        self._ensure_frame_cache()
        est_b = pos.nbytes + sum(v.nbytes for v in data.values() if hasattr(v, "nbytes"))
        # Adaptive RAM cap: when GPU OpenGL VRAM cache is active, keep system RAM lean (400 MB / 3 frames);
        # on no-GPU CPU-only devices, allow a larger RAM cache (1.0 GB / 8 frames) for smooth scrubbing.
        has_gl_vram = bool(getattr(self.viewport, "_gl_ready", False))
        max_bytes = int((0.40 if has_gl_vram else 1.00) * 1024 * 1024 * 1024)
        max_items = 3 if has_gl_vram else 8
        with self._frame_cache_lock:
            if path in self._frame_cache:
                _, _, _, old_b = self._frame_cache.pop(path)
                self._frame_cache_bytes -= old_b
            self._frame_cache[path] = (mtime, pos, data, est_b)
            self._frame_cache_bytes += est_b
            while (len(self._frame_cache) > max_items or self._frame_cache_bytes > max_bytes) and len(self._frame_cache) > 1:
                _, (_, _, _, ev_b) = self._frame_cache.popitem(last=False)
                self._frame_cache_bytes -= ev_b

    def _prefetch_path_async(self, path: str):
        self._ensure_frame_cache()
        if not path or not os.path.exists(path):
            return
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            return
        with self._frame_cache_lock:
            cached = self._frame_cache.get(path)
            if (cached is not None and cached[0] == mtime) or (path in self._prefetch_inflight):
                return
            self._prefetch_inflight.add(path)

        def _bg():
            try:
                pos, data = fast_parse_vtk_3d(path)
                if pos is not None and len(pos) > 0:
                    self._cache_put_frame(path, mtime, pos, data)
            except Exception:
                pass
            finally:
                with self._frame_cache_lock:
                    self._prefetch_inflight.discard(path)

        threading.Thread(target=_bg, daemon=True).start()

    def _load_single_npz_into_viewport(self, path: str, domain=None):
        self._ensure_frame_cache()
        try:
            mtime = os.path.getmtime(path)
            fkey = f"{path}|{mtime:.3f}"
            # Fast path 1: 0-ms GPU VRAM VBO cache hit (zero disk, zero CPU, instant 144 FPS!)
            if hasattr(self.viewport, "try_bind_vram_frame") and self.viewport.try_bind_vram_frame(fkey):
                return
            pos, data = None, None
            with self._frame_cache_lock:
                cached = self._frame_cache.get(path)
                if cached is not None and cached[0] == mtime:
                    pos, data = cached[1], cached[2]
                    self._frame_cache.move_to_end(path)
            if pos is None:
                pos, data = fast_parse_vtk_3d(path)
                if pos is not None and len(pos) > 0:
                    self._cache_put_frame(path, mtime, pos, data)
            if pos is not None and len(pos) > 0:
                if domain is None:
                    domain = self._read_config_domain()
                self.viewport.set_frame_data(pos, data, domain=domain, frame_key=fkey)
        except Exception:
            pass

    def _set_live_follow(self, active: bool):
        self.live_follow = bool(active)
        if self.live_follow:
            self.btn_live.setText("🔴 LIVE")
            self.btn_live.setStyleSheet(
                "QPushButton { background-color: #7f1d1d; border: 1px solid #ef4444; color: #fecaca; font-weight: 700; }"
                "QPushButton:hover { background-color: #991b1b; }"
            )
        else:
            self.btn_live.setText("⚪ LIVE")
            self.btn_live.setStyleSheet(
                "QPushButton { background-color: #1e293b; border: 1px solid #475569; color: #94a3b8; font-weight: 700; }"
                "QPushButton:hover { border-color: #ef4444; color: #f8fafc; }"
            )

    def _jump_to_live(self):
        if self.playing:
            self._toggle_play()
        self._set_live_follow(True)
        if not self.sim_running:
            self._scan_and_load_frames(load_last=True)
        elif self.frame_files:
            self._load_frame_index(len(self.frame_files) - 1, from_user=False)

    def _load_frame_index(self, idx: int, from_user: bool = True):
        if not self.frame_files:
            return
        if from_user and self.sim_running and self.live_follow:
            self._set_live_follow(False)
        idx = max(0, min(len(self.frame_files) - 1, int(idx)))
        self.cur_frame_idx = idx
        self.sld_frame.blockSignals(True)
        self.sld_frame.setValue(idx)
        self.sld_frame.blockSignals(False)
        self._load_single_npz_into_viewport(self.frame_files[idx])
        self.lbl_frame_counter.setText(f"Frame {idx:04d} / {len(self.frame_files) - 1:04d}")
        # Silently prefetch next frame on a background thread so Play / Next feels instant!
        if idx + 1 < len(self.frame_files):
            self._prefetch_path_async(self.frame_files[idx + 1])

    def _on_slider_frame(self, val: int):
        self._load_frame_index(val, from_user=True)

    def _step_frame(self, delta: int):
        if not self.frame_files:
            return
        nxt = (self.cur_frame_idx + delta) % len(self.frame_files)
        self._load_frame_index(nxt, from_user=True)

    def _toggle_play(self):
        if not self.frame_files:
            return
        self.playing = not self.playing
        if self.playing:
            self.btn_play.setText("⏸ Pause")
            self.play_timer.start(33)  # ~30 FPS sequence playback
        else:
            self.btn_play.setText("▶ Play")
            self.play_timer.stop()

    def _on_play_tick(self):
        if not self.frame_files:
            return
        n = len(self.frame_files)
        if self.chk_pingpong.isChecked():
            nxt = self.cur_frame_idx + self.play_dir
            if nxt >= n:
                self.play_dir = -1
                nxt = max(0, n - 2)
            elif nxt < 0:
                self.play_dir = 1
                nxt = min(n - 1, 1)
            self._load_frame_index(nxt)
        else:
            self._load_frame_index((self.cur_frame_idx + 1) % n)

    # --- Camera & Viewport Callbacks ---------------------------------------
    def _on_follow_shell_toggled(self, checked: bool):
        if checked and self.chk_follow_armor.isChecked():
            self.chk_follow_armor.setChecked(False)
        self.viewport.follow_shell = checked
        if self.frame_files:
            self._load_frame_index(self.cur_frame_idx)

    def _on_follow_armor_toggled(self, checked: bool):
        if checked and self.chk_follow_shell.isChecked():
            self.chk_follow_shell.setChecked(False)
        self.viewport.follow_armor = checked
        if self.frame_files:
            self._load_frame_index(self.cur_frame_idx)

    def _on_box_toggled(self, checked: bool):
        self.viewport.show_box = checked
        self.viewport.update()

    def _on_gl_stats(self, fps: float, n_pts: int):
        self.lbl_gl_stats.setText(f"OpenGL 3.3 GPU | {fps:5.1f} FPS | {n_pts:,} particles")

    def _snap_png(self):
        ts = datetime.now().strftime("%H%M%S")
        out = os.path.join(self.scratch_dir, f"snap_gl_f{self.cur_frame_idx:04d}_{ts}.png")
        img = self.viewport.grabFramebuffer()
        img.save(out)
        self._append_log(f"[SNAP] Saved GPU screenshot -> {out}")
        self.status_bar.showMessage(f"Saved PNG: {os.path.basename(out)}", 4000)

    def _export_media(self, kind: str):
        if not self.frame_files:
            QMessageBox.information(self, "No Frames", "Run a simulation first to export GIF or MP4.")
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        ext = "mp4" if kind == "mp4" else "gif"
        out = os.path.join(self.scratch_dir, f"aps_v9_{ts}.{ext}")
        self._append_log(f"[EXPORT] Rendering Smooth Cinema PBR {ext.upper()} -> {out} ...")
        self.status_bar.showMessage(f"Rendering {ext.upper()} in background...")
        import math as _m
        dom = self._read_config_domain()
        diag = max(0.5, float(np.linalg.norm(dom)))
        az_deg = _m.degrees(self.viewport.azimuth)
        el_deg = _m.degrees(self.viewport.elevation)
        zoom_val = max(0.35, min(4.0, (diag * 0.98) / max(0.22, float(self.viewport.distance))))
        spall_val = self.sld_spall.value() / 100.0
        # Map active GPU cutaway sliders & Hide Explosive toggle to exact Frame Viewer export kwargs
        vis_mats = None
        if self.chk_hide_he.isChecked():
            vis_mats = [m for m in range(30) if m != 3]
        sl_mode, pl_pos, inv_sl = "none", 0.0, False
        if self.sld_zmax.value() < 100 or self.sld_zmin.value() > 0:
            sl_mode = "side"
            if self.sld_zmax.value() < 100:
                pl_pos = (self.sld_zmax.value() / 100.0 - 0.5) * dom[2]
                inv_sl = False
            else:
                pl_pos = (self.sld_zmin.value() / 100.0 - 0.5) * dom[2]
                inv_sl = True
        elif self.sld_ymax.value() < 100 or self.sld_ymin.value() > 0:
            sl_mode = "top"
            if self.sld_ymax.value() < 100:
                pl_pos = (self.sld_ymax.value() / 100.0 - 0.5) * dom[1]
                inv_sl = False
            else:
                pl_pos = (self.sld_ymin.value() / 100.0 - 0.5) * dom[1]
                inv_sl = True
        elif self.sld_xmax.value() < 100 or self.sld_xmin.value() > 0:
            sl_mode = "front"
            if self.sld_xmax.value() < 100:
                pl_pos = (self.sld_xmax.value() / 100.0 - 0.5) * dom[0]
                inv_sl = False
            else:
                pl_pos = (self.sld_xmin.value() / 100.0 - 0.5) * dom[0]
                inv_sl = True
        self._export_thread = ExportWorker(
            self.log_dir, out, kind, dom, self.cmb_colormap.currentText(),
            azimuth=az_deg, elevation=el_deg, zoom=zoom_val, spall_scale=spall_val,
            slice_mode=sl_mode, plane_pos=pl_pos, invert_slice=inv_sl,
            visible_materials=vis_mats,
        )
        self._export_thread.finished_ok.connect(
            lambda p: (self._append_log(f"[EXPORT DONE] Saved {p}"), self.status_bar.showMessage(f"Exported: {os.path.basename(p)}", 6000))
        )
        self._export_thread.failed.connect(lambda err: QMessageBox.warning(self, "Export Error", err))
        self._export_thread.start()

    # --- Config, Scenarios, Runs & V8.24 Tool Launchers --------------------
    def _read_config_domain(self):
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            a = cfg.get("arena", {})
            return [float(a.get("width_m", 1.8)), float(a.get("height_m", 1.0)), float(a.get("depth_m", 0.8))]
        except Exception:
            return [1.8, 1.0, 0.8]

    def _refresh_config_summary(self):
        if not os.path.exists(self.config_path):
            self.lbl_cfg_summary.setText("armor_config_3d.json not found.")
            return
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            plates = cfg.get("plates", [])
            projs = [p for p in cfg.get("projectiles", []) if p.get("enabled", True)]
            p_names = ", ".join(p.get("name", "Plate") for p in plates[:3])
            if len(plates) > 3:
                p_names += f" (+{len(plates) - 3})"
            s_names = ", ".join(f"{p.get('name', 'Shell')} ({p.get('speed', 0):.0f} m/s)" for p in projs[:2])
            dom = self._read_config_domain()
            self.lbl_cfg_summary.setText(
                f"🛡️ Armor ({len(plates)}): {p_names or 'None'}\n"
                f"🚀 Shell ({len(projs)}): {s_names or 'None'}\n"
                f"📦 Arena: {dom[0]:.2f} × {dom[1]:.2f} × {dom[2]:.2f} m"
            )
            self.viewport.set_domain(dom[0], dom[1], dom[2])
        except Exception as e:
            self.lbl_cfg_summary.setText(f"Config read error: {e}")

    def _refresh_scenarios(self):
        self.cmb_scenario.clear()
        scen_dir = os.path.join(BASE_DIR, "presets", "scenarios")
        if os.path.isdir(scen_dir):
            for fp in sorted(glob.glob(os.path.join(scen_dir, "*.json"))):
                self.cmb_scenario.addItem(os.path.basename(fp), fp)
        if self.cmb_scenario.count() == 0:
            self.cmb_scenario.addItem("(No saved scenarios yet)", "")

    def _load_selected_scenario(self):
        fp = self.cmb_scenario.currentData()
        if not fp or not os.path.exists(fp):
            return
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        self._refresh_config_summary()
        self._append_log(f"[SCENARIO] Loaded '{os.path.basename(fp)}' into armor_config_3d.json")

    def _refresh_runs_list(self):
        self.cmb_run_dir.blockSignals(True)
        self.cmb_run_dir.clear()
        self.cmb_run_dir.addItem("Active: logs_3d", os.path.join(BASE_DIR, "logs_3d"))
        runs_root = os.path.join(BASE_DIR, "runs")
        if os.path.isdir(runs_root):
            for name in sorted(os.listdir(runs_root), reverse=True):
                full = os.path.join(runs_root, name)
                if os.path.isdir(full):
                    self.cmb_run_dir.addItem(f"Run: {name}", full)
        self.cmb_run_dir.blockSignals(False)

    def _on_run_dir_changed(self):
        d = self.cmb_run_dir.currentData()
        if d and os.path.isdir(d):
            self.log_dir = d
            self._scan_and_load_frames(load_last=False)

    def _launch_subtool(self, script_name: str, extra_args=None):
        script = os.path.join(BASE_DIR, script_name)
        cmd = [sys.executable, script] + (extra_args or [])
        subprocess.Popen(cmd, cwd=BASE_DIR)

    def _launch_armor_builder(self):
        self._launch_subtool("armor_builder_3d.py")

    def _launch_pbr_viewer(self):
        self._launch_subtool("frame_viewer_3d.py", ["--log-dir", self.log_dir])

    def _launch_native_viewer(self):
        exe_p = os.path.join(BASE_DIR, "APS_FrameViewer.exe")
        if os.path.exists(exe_p):
            subprocess.Popen([exe_p, "--log-dir", self.log_dir], cwd=BASE_DIR)
        else:
            QMessageBox.information(
                self,
                "APS_FrameViewer.exe Not Found",
                "APS_FrameViewer.exe hasn't been placed in aps_simulator/ yet.\n\n"
                "To get it:\n"
                "1. Push native_viewer/ and .github/workflows/build_native_viewer.yml to GitHub.\n"
                "2. Open the Actions tab → 'Build Native GPU Frame Viewer (Windows)'.\n"
                "3. Download APS_FrameViewer-Windows-x64.zip and extract APS_FrameViewer.exe into aps_simulator/."
            )

    def _measure_core_perforation(self, run_dir: str):
        npzs = sorted(glob.glob(os.path.join(run_dir, "frame_*.npz")))
        if len(npzs) < 2:
            return False, 0.0, False
        pos0, d0 = fast_parse_vtk_3d(npzs[0], needed_keys={"is_proj", "mat_id"})
        pos1, d1 = fast_parse_vtk_3d(npzs[-1], needed_keys={"is_proj", "mat_id"})
        if pos0 is None or pos1 is None or len(pos0) == 0 or len(pos1) == 0:
            return False, 0.0, True
        finite_ok = bool(np.all(np.isfinite(pos0)) and np.all(np.isfinite(pos1)))
        ip0, ip1 = d0.get("is_proj"), d1.get("is_proj")
        if ip0 is None or ip1 is None or not np.any(ip0 == 0) or not np.any(ip0 > 0) or not np.any(ip1 > 0):
            return False, 0.0, (not finite_ok)
        t0 = pos0[ip0 == 0]
        p0 = pos0[ip0 > 0]
        p1 = pos1[ip1 > 0]
        y_ray = float(np.mean(p0[:, 1]))
        z_ray = float(np.mean(p0[:, 2]))
        near_ray = (np.abs(t0[:, 1] - y_ray) < 0.025) & (np.abs(t0[:, 2] - z_ray) < 0.025)
        back_x = float(np.max(t0[near_ray, 0])) if np.any(near_ray) else float(np.max(t0[:, 0]))
        past_pct = 100.0 * float(np.mean(p1[:, 0] > back_x))
        return (past_pct >= 8.0), past_pct, (not finite_ok)

    def _run_batch_shot(self, cfg_path: str, preset: str, frames: int, log_dir: str):
        if hasattr(self.viewport, "clear_vram_cache"):
            self.viewport.clear_vram_cache()
        self.log_dir = log_dir
        self._last_run_was_resume = False
        os.makedirs(log_dir, exist_ok=True)
        for old_f in glob.glob(os.path.join(log_dir, "frame_*")):
            try:
                os.remove(old_f)
            except OSError:
                pass
        self._send_worker_cmd({
            "cmd": "RUN",
            "config": cfg_path,
            "preset": preset,
            "frames": int(frames),
            "log_dir": log_dir,
            "resume": False,
            "followup": False,
            "hull_mounted": bool(self.chk_hull_mounted.isChecked()),
            "he_smoke": bool(self.chk_he_smoke.isChecked()),
            "microstructure": bool(self.chk_microstructure.isChecked()),
            "device": self.cmb_device.currentData() or "auto",
        })

    def _finish_batch_ui(self, status_msg: str):
        self.sim_running = False
        self.btn_run.setEnabled(True)
        self.btn_followup.setEnabled(True)
        self.btn_resume.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.pb_sim.setFormat(status_msg)
        self._refresh_runs_list()
        self._scan_and_load_frames(load_last=True)

    def _run_validation_suite(self):
        if self.sim_running:
            return
        if not self.worker_ready:
            QMessageBox.information(self, "Warming Up", "CUDA worker is still warming up.")
            return
        tests = [
            {
                "name": "1. WWII APHECBC (88mm PzGr 39/43 vs 100mm RHA @ 30°)",
                "preset": "balanced", "frames": 35, "mode": "perforate",
                "cfg": {
                    "arena": {"width_m": 1.8, "height_m": 1.0, "depth_m": 0.8, "target_x_m": 0.9, "target_y_m": 0.5, "target_z_m": 0.4},
                    "plates": [{"name": "100mm RHA @30", "height": 550.0, "width": 500.0, "pitch": -30.0, "yaw": 0.0, "x": 80.0, "y": 0.0, "z": 0.0, "layers": [{"material": "MAT_RHA", "thickness": 100.0}]}],
                    "projectiles": [{"name": "88mm PzGr 39/43 APHECBC", "type": "APHECBC", "calibre": 88.0, "speed": 1000.0, "fuze_delay": 0.00028, "he_filler_g": 59.0, "he_type": "RDX_WAX", "x": -140.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "enabled": True}],
                },
            },
            {
                "name": "2. Modern APFSDS (120mm DM53 vs 120mm RHA @ 60°)",
                "preset": "balanced", "frames": 35, "mode": "perforate",
                "cfg": {
                    "arena": {"width_m": 1.8, "height_m": 1.0, "depth_m": 0.8, "target_x_m": 0.9, "target_y_m": 0.5, "target_z_m": 0.4},
                    "plates": [{"name": "120mm RHA @60", "height": 620.0, "width": 500.0, "pitch": -60.0, "yaw": 0.0, "x": 100.0, "y": 0.0, "z": 0.0, "layers": [{"material": "MAT_RHA", "thickness": 120.0}]}],
                    "projectiles": [{"name": "120mm DM53 WHA APFSDS", "type": "APFSDS", "calibre": 120.0, "speed": 1750.0, "x": -180.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "enabled": True}],
                },
            },
            {
                "name": "3. Level IV SAPI Chest Plate (.50 BMG JHP vs SiC+Kevlar STL)",
                "preset": "hd", "frames": 25, "mode": "finite_ok",
                "cfg": {
                    "arena": {"width_m": 1.0, "height_m": 0.6, "depth_m": 0.5, "target_x_m": 0.55, "target_y_m": 0.30, "target_z_m": 0.25},
                    "plates": [{
                        "name": "Level IV SAPI Plate (12mm SiC + 12mm Kevlar)", "type": "mesh",
                        "mesh_file": "presets/sapi_chest_plate.stl", "thickness_mode": "solid",
                        "x": 40.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "roll": 0.0,
                        "height": 300.0, "width": 250.0,
                        "layers": [{"material": "MAT_CERAMIC", "thickness": 12.0}, {"material": "MAT_KEVLAR", "thickness": 12.0}],
                        "is_fixed": False, "anchor_mode": "free",
                    }],
                    "projectiles": [{"name": ".50 BMG JHP (Hollow-Point Expanding)", "type": "JHP", "calibre": 12.7, "length": 54.0, "speed": 870.0, "core_material": "MAT_LEAD", "x": -40.0, "y": 0.0, "z": 0.0, "pitch": 0.0, "yaw": 0.0, "enabled": True}],
                },
            },
        ]
        self._batch_job = {"kind": "validate", "tests": tests, "idx": 0, "results": [], "stop_requested": False}
        self._append_log("\n" + "=" * 68)
        self._append_log(f"🧪 STARTING V{APP_VERSION} 3-SHOT WARM-CUDA VALIDATION SUITE")
        self._append_log("=" * 68)
        self._dispatch_current_batch_shot()

    def _open_v50_sweep_dialog(self):
        if self.sim_running:
            QMessageBox.information(self, "Busy", "Wait for the current simulation to finish first.")
            return
        if not self.worker_ready:
            QMessageBox.information(self, "Warming Up", "CUDA worker is still warming up.")
            return
        dlg = QDialog(self)
        dlg.setWindowTitle(f"🎯 V50 Finder & Batch Sweep — V{APP_VERSION} (Warm CUDA)")
        dlg.resize(480, 320)
        lay = QVBoxLayout(dlg)
        tabs = QTabWidget()

        # Tab 1: Binary-Search V50 Finder
        t_v50 = QWidget()
        f1 = QFormLayout(t_v50)
        sp_vlo = QDoubleSpinBox(); sp_vlo.setRange(50, 3000); sp_vlo.setValue(400); sp_vlo.setSuffix(" m/s")
        sp_vhi = QDoubleSpinBox(); sp_vhi.setRange(100, 3500); sp_vhi.setValue(1400); sp_vhi.setSuffix(" m/s")
        sp_nit = QSpinBox(); sp_nit.setRange(2, 10); sp_nit.setValue(5)
        sp_vf = QSpinBox(); sp_vf.setRange(15, 120); sp_vf.setValue(35)
        cb_vp = QComboBox(); cb_vp.addItems(["fast", "balanced", "hd", "ultra"]); cb_vp.setCurrentText("balanced")
        f1.addRow("Lower Velocity Bound:", sp_vlo)
        f1.addRow("Upper Velocity Bound:", sp_vhi)
        f1.addRow("Binary-Search Shots:", sp_nit)
        f1.addRow("Frames per Shot:", sp_vf)
        f1.addRow("Resolution Preset:", cb_vp)
        tabs.addTab(t_v50, "🎯 Find V50")

        # Tab 2: Batch Parameter Sweep
        t_sw = QWidget()
        f2 = QFormLayout(t_sw)
        cb_var = QComboBox(); cb_var.addItems(["Obliquity Pitch [deg]", "Impact Velocity [m/s]"])
        ed_vals = QLineEdit("0, 30, 45, 60")
        sp_sf = QSpinBox(); sp_sf.setRange(15, 120); sp_sf.setValue(35)
        cb_sp = QComboBox(); cb_sp.addItems(["fast", "balanced", "hd", "ultra"]); cb_sp.setCurrentText("balanced")
        f2.addRow("Sweep Variable:", cb_var)
        f2.addRow("Values (comma-sep):", ed_vals)
        f2.addRow("Frames per Shot:", sp_sf)
        f2.addRow("Resolution Preset:", cb_sp)
        tabs.addTab(t_sw, "🧪 Batch Sweep")

        lay.addWidget(tabs)
        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.button(QDialogButtonBox.Ok).setText("🚀 Start Warm-CUDA Batch")
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)

        if dlg.exec() != QDialog.Accepted:
            return
        if not os.path.exists(self.config_path):
            QMessageBox.warning(self, "Missing Config", f"Config not found:\n{self.config_path}")
            return
        with open(self.config_path, "r", encoding="utf-8") as f:
            base_cfg = json.load(f)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if tabs.currentIndex() == 0:
            v_lo, v_hi = float(sp_vlo.value()), float(sp_vhi.value())
            if v_hi <= v_lo:
                QMessageBox.warning(self, "Invalid Range", "Upper velocity must exceed lower velocity.")
                return
            out_dir = os.path.join(BASE_DIR, "runs", f"v50_{stamp}")
            os.makedirs(out_dir, exist_ok=True)
            self._batch_job = {
                "kind": "v50", "base_cfg": base_cfg, "out_dir": out_dir,
                "lo": v_lo, "hi": v_hi, "cur_v": 0.5 * (v_lo + v_hi),
                "iter": 0, "n_iters": int(sp_nit.value()),
                "frames": int(sp_vf.value()), "preset": cb_vp.currentText(),
                "rows": [], "stop_requested": False,
            }
            self._append_log(f"\n[V50 FINDER] Starting {sp_nit.value()}-shot binary search [{v_lo:.0f}, {v_hi:.0f}] m/s -> {out_dir}")
        else:
            raw_vals = [x.strip() for x in ed_vals.text().split(",") if x.strip()]
            try:
                vals = [float(x) for x in raw_vals]
            except ValueError:
                QMessageBox.warning(self, "Invalid Values", "Enter comma-separated numeric values.")
                return
            if not vals:
                return
            mode = "obliquity" if cb_var.currentIndex() == 0 else "velocity"
            out_dir = os.path.join(BASE_DIR, "runs", f"sweep_{stamp}_{mode}")
            os.makedirs(out_dir, exist_ok=True)
            self._batch_job = {
                "kind": "sweep", "base_cfg": base_cfg, "out_dir": out_dir,
                "mode": mode, "values": vals, "idx": 0,
                "frames": int(sp_sf.value()), "preset": cb_sp.currentText(),
                "rows": [], "stop_requested": False,
            }
            self._append_log(f"\n[BATCH SWEEP] Starting {len(vals)} shots ({mode}={vals}) -> {out_dir}")
        self._dispatch_current_batch_shot()

    def _dispatch_current_batch_shot(self):
        job = self._batch_job
        if job is None:
            return
        os.makedirs(self.scratch_dir, exist_ok=True)
        if job["kind"] == "validate":
            idx = job["idx"]
            t = job["tests"][idx]
            cfg_p = os.path.join(self.scratch_dir, f"_tmp_val_{idx+1}.json")
            with open(cfg_p, "w", encoding="utf-8") as fw:
                json.dump(t["cfg"], fw, indent=2)
            log_d = os.path.join(self.scratch_dir, f"_tmp_val_log_{idx+1}")
            job["cur_log_dir"] = log_d
            self._append_log(f"\n[VALIDATE {idx+1}/{len(job['tests'])}] {t['name']}...")
            self._run_batch_shot(cfg_p, t["preset"], t["frames"], log_d)
        elif job["kind"] == "v50":
            it = job["iter"] + 1
            v_mid = 0.5 * (job["lo"] + job["hi"])
            job["cur_v"] = v_mid
            cfg = copy.deepcopy(job["base_cfg"])
            for pr in cfg.get("projectiles", []):
                if pr.get("enabled", True):
                    pr["speed"] = float(v_mid)
            cfg_p = os.path.join(job["out_dir"], f"shot_{it:02d}_cfg.json")
            with open(cfg_p, "w", encoding="utf-8") as fw:
                json.dump(cfg, fw, indent=2)
            log_d = os.path.join(job["out_dir"], f"shot_{it:02d}_{int(round(v_mid))}ms")
            job["cur_log_dir"] = log_d
            self._append_log(f"\n[V50 Shot {it}/{job['n_iters']}] V = {v_mid:.1f} m/s (bracket [{job['lo']:.0f}, {job['hi']:.0f}])...")
            self._run_batch_shot(cfg_p, job["preset"], job["frames"], log_d)
        elif job["kind"] == "sweep":
            idx = job["idx"]
            val = job["values"][idx]
            cfg = copy.deepcopy(job["base_cfg"])
            if job["mode"] == "velocity":
                for pr in cfg.get("projectiles", []):
                    if pr.get("enabled", True):
                        pr["speed"] = float(val)
                tag = f"{int(round(val))}ms"
            else:
                for pl in cfg.get("plates", []):
                    pl["pitch"] = -abs(float(val)) if val != 0 else 0.0
                tag = f"{int(round(val))}deg"
            cfg_p = os.path.join(job["out_dir"], f"sweep_{idx+1:02d}_{tag}.json")
            with open(cfg_p, "w", encoding="utf-8") as fw:
                json.dump(cfg, fw, indent=2)
            log_d = os.path.join(job["out_dir"], f"shot_{idx+1:02d}_{tag}")
            job["cur_log_dir"] = log_d
            job["cur_tag"] = tag
            self._append_log(f"\n[SWEEP {idx+1}/{len(job['values'])}] {job['mode']} = {val} ({tag})...")
            self._run_batch_shot(cfg_p, job["preset"], job["frames"], log_d)

    def _advance_batch_job(self, ev: dict, cancelled: bool = False):
        job = self._batch_job
        if job is None:
            return
        if cancelled or job.get("stop_requested"):
            jkind = job["kind"]
            self._batch_job = None
            self._append_log(f"[BATCH {jkind.upper()}] Stopped by user.")
            self._finish_batch_ui("Stopped")
            return

        log_d = job.get("cur_log_dir", self.log_dir)
        if job["kind"] == "validate":
            t = job["tests"][job["idx"]]
            perforated, past_pct, had_nan = self._measure_core_perforation(log_d)
            if t["mode"] == "perforate":
                passed = perforated and (not had_nan)
                detail = f"Core past rear face: {past_pct:.1f}% | NaN={had_nan}"
            else:
                passed = (not had_nan)
                detail = f"Curved SAPI STL + JHP ran cleanly | Core past rear: {past_pct:.1f}% | NaN={had_nan}"
            status_s = "PASS" if passed else "CHECK"
            job["results"].append((t["name"], status_s, detail))
            self._append_log(f"  -> [{status_s}] {detail}")
            job["idx"] += 1
            if job["idx"] < len(job["tests"]):
                self._dispatch_current_batch_shot()
                return
            summary = "\n".join(f"[{s}] {n}\n      {d}" for n, s, d in job["results"])
            self._batch_job = None
            self._append_log("\n[VALIDATION COMPLETE]\n" + summary)
            self._finish_batch_ui("Validation complete")
            QMessageBox.information(self, "Validation Scorecard", f"APS V{APP_VERSION} Ballistics Validation Results:\n\n{summary}")

        elif job["kind"] == "v50":
            perforated, past_pct, had_nan = self._measure_core_perforation(log_d)
            v_mid = job["cur_v"]
            job["iter"] += 1
            if perforated:
                job["hi"] = v_mid
            else:
                job["lo"] = v_mid
            verdict_s = "PERFORATION" if perforated else "STOPPED"
            job["rows"].append((job["iter"], v_mid, verdict_s, past_pct, had_nan))
            self._append_log(f"  -> V={v_mid:.1f} m/s: {verdict_s} ({past_pct:.1f}% past rear face)")
            if job["iter"] < job["n_iters"]:
                self._dispatch_current_batch_shot()
                return
            v50_est = 0.5 * (job["lo"] + job["hi"])
            v50_err = 0.5 * (job["hi"] - job["lo"])
            csv_p = os.path.join(job["out_dir"], "v50_summary.csv")
            with open(csv_p, "w", newline="", encoding="utf-8") as cf:
                w = csv.writer(cf)
                w.writerow(["shot", "velocity_ms", "verdict", "core_past_rear_pct", "had_nan"])
                w.writerows(job["rows"])
                w.writerow(["V50_EST", f"{v50_est:.1f}", f"+/- {v50_err:.1f}", "", ""])
            self._batch_job = None
            self._append_log(f"\n[V50 COMPLETE] V50 = {v50_est:.1f} ± {v50_err:.1f} m/s (Saved: {csv_p})")
            self._finish_batch_ui(f"V50: {v50_est:.0f} m/s")
            QMessageBox.information(self, "V50 Complete", f"Converged V50 Ballistic Limit:\n\n{v50_est:.1f} ± {v50_err:.1f} m/s\n\nSummary saved to:\n{csv_p}")

        elif job["kind"] == "sweep":
            val = job["values"][job["idx"]]
            perforated, past_pct, had_nan = self._measure_core_perforation(log_d)
            tel_p = os.path.join(log_d, "telemetry.csv")
            last_vpen, peak_p = 0.0, 0.0
            if os.path.exists(tel_p):
                with open(tel_p, "r", encoding="utf-8") as tf:
                    for row in csv.DictReader(tf):
                        try:
                            last_vpen = float(row.get("v_pen_ms", 0.0) or 0.0)
                            peak_p = max(peak_p, float(row.get("p_max_gpa", 0.0) or 0.0))
                        except Exception:
                            pass
            job["rows"].append((job["mode"], val, job.get("cur_tag", ""), "PERF" if perforated else "STOP", f"{past_pct:.1f}", f"{last_vpen:.1f}", f"{peak_p:.1f}", log_d))
            self._append_log(f"  -> {job['mode']}={val}: {'PERF' if perforated else 'STOP'} ({past_pct:.1f}%), V_end={last_vpen:.1f} m/s, P_max={peak_p:.1f} GPa")
            job["idx"] += 1
            if job["idx"] < len(job["values"]):
                self._dispatch_current_batch_shot()
                return
            csv_p = os.path.join(job["out_dir"], "sweep_summary.csv")
            with open(csv_p, "w", newline="", encoding="utf-8") as cf:
                w = csv.writer(cf)
                w.writerow(["variable", "value", "tag", "verdict", "core_past_rear_pct", "v_end_ms", "p_max_gpa", "log_dir"])
                w.writerows(job["rows"])
            self._batch_job = None
            self._append_log(f"\n[SWEEP COMPLETE] Summary saved to {csv_p}")
            self._finish_batch_ui("Sweep complete")
            QMessageBox.information(self, "Batch Sweep Complete", f"Completed {len(job['values'])} shots.\n\nSummary saved to:\n{csv_p}")

    def _open_physics_tuner(self):
        dlg = PhysicsTunerDialog(self)
        if dlg.exec() == QDialog.Accepted:
            self._append_log("[PHYSICS TUNER] Updated simulation_config.json (applies on next shot).")

    def _plot_telemetry(self):
        csv_p = os.path.join(self.log_dir, "telemetry.csv")
        if not os.path.exists(csv_p):
            QMessageBox.information(self, "No Telemetry", f"No telemetry.csv found in {self.log_dir}.")
            return
        code = (
            "import csv, matplotlib.pyplot as plt\n"
            f"rows = list(csv.DictReader(open(r'{csv_p}', encoding='utf-8')))\n"
            "t = [float(r['time_us']) for r in rows]\n"
            "v = [float(r['v_pen_ms']) for r in rows]\n"
            "p = [float(r['p_max_gpa']) for r in rows]\n"
            "fig, ax1 = plt.subplots(figsize=(9, 4.8), facecolor='#0f172a')\n"
            "ax1.set_facecolor('#0b1120')\n"
            "ax1.plot(t, v, color='#38bdf8', lw=2, label='V_pen (m/s)')\n"
            "ax1.set_xlabel('Time (µs)', color='#e2e8f0'); ax1.set_ylabel('Velocity (m/s)', color='#38bdf8')\n"
            "ax1.tick_params(colors='#cbd5e1')\n"
            "ax2 = ax1.twinx()\n"
            "ax2.plot(t, p, color='#f59e0b', lw=1.8, alpha=0.85, label='P_max (GPa)')\n"
            "ax2.set_ylabel('Peak Pressure (GPa)', color='#f59e0b'); ax2.tick_params(colors='#fbbf24')\n"
            "plt.title('APS Terminal Ballistics — Velocity & Shock Pressure', color='#f8fafc')\n"
            "plt.tight_layout(); plt.show()\n"
        )
        subprocess.Popen([sys.executable, "-c", code], cwd=BASE_DIR)

    def _open_exports_folder(self):
        os.startfile(self.scratch_dir)

    def _poll_vram(self):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL, timeout=1.5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).decode("utf-8", errors="ignore").strip().splitlines()
            if out:
                used, tot = [int(x.strip()) for x in out[0].split(",")[:2]]
                pct = int(round(100.0 * used / max(1, tot)))
                self.pb_vram.setValue(pct)
                self.pb_vram.setFormat(f"RTX VRAM: {used:,} / {tot:,} MiB ({pct}%)")
        except Exception:
            pass

    def _toggle_theme(self, enabled: bool):
        self.light_theme = bool(enabled)
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(LIGHT_STYLESHEET if self.light_theme else DARK_STYLESHEET)
        if self.light_theme:
            self.btn_theme.setText("🌙 Dark")
            self._top_bar.setStyleSheet("QFrame { background-color: #ffffff; border: 1px solid #cbd5e1; border-radius: 6px; }")
            self._lbl_title.setStyleSheet("font-size: 15px; font-weight: 800; color: #0284c7; border: none;")
        else:
            self.btn_theme.setText("☀️ Light")
            self._top_bar.setStyleSheet("QFrame { background-color: #0f172a; border: 1px solid #1e293b; border-radius: 6px; }")
            self._lbl_title.setStyleSheet("font-size: 15px; font-weight: 800; color: #38bdf8; border: none;")
        if hasattr(self, "viewport") and self.viewport is not None:
            self.viewport.set_light_theme(self.light_theme)

    def _append_log(self, msg: str):
        sb = self.txt_console.verticalScrollBar()
        at_bottom = (sb.value() >= sb.maximum() - 4) if sb is not None else True
        self.txt_console.appendPlainText(msg)
        if sb is not None and at_bottom:
            sb.setValue(sb.maximum())

    def closeEvent(self, event):
        if self.worker_proc and self.worker_proc.state() == QProcess.Running:
            self._send_worker_cmd({"cmd": "QUIT"})
            self.worker_proc.waitForFinished(2000)
            if self.worker_proc.state() == QProcess.Running:
                self.worker_proc.kill()
        super().closeEvent(event)


def main():
    win_ref = {"win": None}

    def _ctx():
        w = win_ref["win"]
        if w is not None and hasattr(w, "console_box"):
            lines = w.console_box.toPlainText().splitlines()
            return {"recent_console_log": lines[-40:]}
        return {}

    def _on_crash(report_path: str, _summary: str):
        app_inst = QApplication.instance()
        if app_inst is not None and QThread.currentThread() == app_inst.thread():
            CrashReportDialog(report_path, title="APS Unexpected Error — Crash Report", parent=win_ref["win"]).exec()

    prev_crash = install_crash_reporter("desktop_app", on_crash=_on_crash, extra_context_fn=_ctx)

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_STYLESHEET)
    win = APSDesktopApp()
    win_ref["win"] = win
    win.show()
    if prev_crash and os.path.exists(prev_crash):
        QTimer.singleShot(
            350,
            lambda: CrashReportDialog(
                prev_crash, title="Previous Native Crash Detected", parent=win
            ).exec(),
        )
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
