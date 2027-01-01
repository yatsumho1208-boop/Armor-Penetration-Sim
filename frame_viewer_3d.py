"""
APS Terminal Ballistics Lab V8.0 - Interactive 3D Frame Viewer Studio
=============================================================================
High-performance 3D frame inspector, cross-section tomographic analyzer,
and animated GIF exporter for 3D hypervelocity terminal ballistics simulations.
"""

import shutil
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, colorchooser, simpledialog
import os
import glob
import re
import time
import math
import threading
import json
import numpy as np
from PIL import Image, ImageTk, ImageDraw

from render_3d_batch import (
    fast_parse_vtk_3d, render_3d_frame, fast_render_3d_viewport, apply_cross_section_slice,
    render_vtk_sequence_to_gif, render_vtk_sequence_to_mp4, _eval_director_camera, VISUAL_MODES
)
from material_models_3d import MATERIAL_NAMES, MATERIAL_PALETTE, MAT_EXPLOSIVE

from version import APP_VERSION

__version__ = APP_VERSION
__module_version__ = "9.14.2"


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


class FrameViewer3DApp:
    """Interactive desktop GUI for 3D particle ballistics inspection, cross-section slicing, and GIF generation."""
    def __init__(self, root, smooth_surface_default=True):
        self.root = root
        self.smooth_surface = bool(smooth_surface_default)
        self.smooth_iters = 4
        self.radius_scale = 0.80
        self.proj_radius_scale = 0.20
        self.spall_scale = 0.38
        self.hide_spall_dust = True
        self.translucent_media = True
        self.show_hud = True
        self.sidebar_visible = True
        self._telemetry_csv_map = {}
        self._refine_job = None
        self._precache_running = False
        self.cinema_fx = True
        self.light_theme = False
        self.temporal_interp = bool(smooth_surface_default)
        self.subframe_alpha = 0.0
        if isinstance(self.root, (tk.Tk, tk.Toplevel)):
            mode_title = "Smooth Plate Surface Viewer" if self.smooth_surface else "Cross-Section & GIF Studio"
            self.root.title(f"APS 3D Frame Viewer Studio V{__version__} - {mode_title}")
            self.root.geometry("1300x800")
            self.root.minsize(960, 600)
            self.root.configure(bg="#0B0F17")

        self._initializing = True

        # Active state (defaults to Material Types view)
        self.dir_path = "logs_3d" if os.path.exists("logs_3d") else "logs"
        self.files = []
        self._seq_ref_pts = None
        self.current_frame_idx = 0
        self.visual_mode = "mat_id"

        # Material visibility filter & temporary session-only color overrides
        self.present_materials = {}     # {mat_id: count}
        self.mat_vars = {}              # {mat_id: tk.BooleanVar}
        self.mat_swatch_btns = {}       # {mat_id: tk.Button}
        self.material_color_overrides = {}  # Temporary {mat_id: (r, g, b)} uint8 overrides (not saved)
        self.visible_materials = None   # None (all shown) or frozenset of enabled mat_id ints

        # 3D Camera orientation, zoom & pan (no tilt angle by default)
        self.azimuth = 45.0
        self.elevation = 0.0
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.follow_shell = False
        self._bookmarks_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer_bookmarks.json")
        self.camera_bookmarks = self._load_camera_bookmarks()
        # V8.20/V8.21 Director Mode multi-view camera keyframes, live preview, 2-point mm caliper & particle probe
        self.camera_keyframes = []
        self.preview_director = False
        self.ruler_active = False
        self.ruler_pts = []
        self.probe_active = False
        self._probe_callout = None
        self._last_pil_img = None

        # Cross-section slicing state
        self.slice_mode = "none"       # "none", "xz", "xy", "yz", "quarter", "slab_xz"
        self.plane_offset_m = 0.0      # Offset from center in meters
        self.slab_thickness_m = 0.05   # 50 mm slab
        self.invert_slice = False

        # Domain size default
        self.domain_size = [1.8, 1.0, 0.8]
        self.dt_us = 20.0

        # Playback animation state
        self.is_playing = False
        self.playback_fps = 15
        self._play_thread = None
        self.ping_pong = False
        self._play_dir = 1
        self.follow_armor = False

        # Render cache: (frame_idx, visual_mode, azim, elev, slice_mode, plane_pos, invert) -> PIL.Image
        self.cache = {}
        self.parsed_cache = {}
        self._lock = threading.Lock()

        # Mouse drag rotation state
        self.mouse_drag = {"active": False, "x": 0, "y": 0}

        # Build UI layout
        self._setup_styles()
        self._build_ui()
        self._scan_directory()
        self._initializing = False
        # Flush initial dark-theme paint, then warm/load Frame 1 on a background thread so
        # one-time Numba JIT compiles never freeze the Tkinter UI window!
        self.root.update_idletasks()
        self.root.after(60, self._start_nonblocking_initial_load)

        # Keyboard frame navigation shortcuts
        self.root.bind("<Left>", lambda e: self.step_frame(-1))
        self.root.bind("<Right>", lambda e: self.step_frame(1))
        self.root.bind("<Up>", lambda e: self.step_frame(1))
        self.root.bind("<Down>", lambda e: self._viewer_hotkey(lambda: self.step_frame(-1)))
        self.root.bind("<space>", lambda e: self._viewer_hotkey(self.toggle_play))
        self.root.bind("<Shift-Left>", lambda e: self._viewer_hotkey(lambda: self.step_frame(-5)))
        self.root.bind("<Shift-Right>", lambda e: self._viewer_hotkey(lambda: self.step_frame(5)))
        self.root.bind("<Home>", lambda e: self._viewer_hotkey(lambda: self.load_frame(0) if self.files else None))
        self.root.bind("<End>", lambda e: self._viewer_hotkey(lambda: self.load_frame(len(self.files) - 1) if self.files else None))
        self.root.bind("s", lambda e: self._viewer_hotkey(self._toggle_smooth_surface_quick))
        self.root.bind("S", lambda e: self._viewer_hotkey(self._toggle_smooth_surface_quick))
        self.root.bind("r", lambda e: self._viewer_hotkey(self.reset_camera_view))
        self.root.bind("R", lambda e: self._viewer_hotkey(self.reset_camera_view))
        self.root.bind("h", lambda e: self._viewer_hotkey(self._toggle_hud))
        self.root.bind("H", lambda e: self._viewer_hotkey(self._toggle_hud))
        self.root.bind("t", lambda e: self._viewer_hotkey(self._toggle_translucent_quick))
        self.root.bind("T", lambda e: self._viewer_hotkey(self._toggle_translucent_quick))
        self.root.bind("<Tab>", lambda e: self._viewer_hotkey(self._toggle_sidebar_zen))
        self.root.bind("<F11>", lambda e: self._viewer_hotkey(self._toggle_sidebar_zen))
        self.root.bind("1", lambda e: self._viewer_hotkey(lambda: self._load_camera_bookmark(1, silent=True)))
        self.root.bind("2", lambda e: self._viewer_hotkey(lambda: self._load_camera_bookmark(2, silent=True)))
        self.root.bind("3", lambda e: self._viewer_hotkey(lambda: self._load_camera_bookmark(3, silent=True)))

    def _viewer_hotkey(self, action):
        """Runs a Frame Viewer keyboard shortcut unless a text input widget currently has focus."""
        try:
            foc = self.root.focus_get()
            if foc is not None and foc.winfo_class() in ("Entry", "TEntry", "TCombobox", "Spinbox", "TSpinbox", "Text"):
                return None
        except Exception:
            pass
        action()
        return "break"

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")

        # Dark theme color tokens
        style.configure(".", background="#111722", foreground="#ECEFF1", font=("Segoe UI", 9))
        style.configure("TFrame", background="#111722")
        style.configure("Card.TFrame", background="#161F30", relief="solid", borderwidth=1)
        style.configure("Header.TLabel", font=("Segoe UI", 11, "bold"), foreground="#00E5FF", background="#161F30")
        style.configure("SubHeader.TLabel", font=("Segoe UI", 9, "bold"), foreground="#90A4AE", background="#161F30")
        style.configure("TLabel", background="#161F30", foreground="#ECEFF1")

        style.configure("TButton", font=("Segoe UI", 9, "bold"), background="#1E293B", foreground="#ECEFF1", borderwidth=1)
        style.map("TButton", background=[("active", "#0288D1"), ("pressed", "#01579B")])

        style.configure("Action.TButton", font=("Segoe UI", 10, "bold"), background="#00B0FF", foreground="#000000")
        style.map("Action.TButton", background=[("active", "#40C4FF"), ("pressed", "#0091EA")])

        style.configure("Gif.TButton", font=("Segoe UI", 10, "bold"), background="#FFB300", foreground="#000000")
        style.map("Gif.TButton", background=[("active", "#FFC107"), ("pressed", "#FFA000")])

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

        # Dropdown popup listbox dark theme options
        self.root.option_add("*TCombobox*Listbox.background", "#1E293B")
        self.root.option_add("*TCombobox*Listbox.foreground", "#ECEFF1")
        self.root.option_add("*TCombobox*Listbox.selectBackground", "#0288D1")
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#FFFFFF")
        self.root.option_add("*TCombobox*Listbox.font", ("Segoe UI", 9))

        # Scrollbar dark styling
        style.configure("Vertical.TScrollbar", background="#1E293B", troughcolor="#111722", bordercolor="#111722", arrowcolor="#00E5FF")
        style.map("Vertical.TScrollbar", background=[("active", "#0288D1")])

        style.configure("Horizontal.TScale", background="#161F30")

    def _build_ui(self):
        # Main split container
        self.main_pane = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, bg="#0B0F17", sashwidth=4)
        self.main_pane.pack(fill=tk.BOTH, expand=True)

        # Left Sidebar: Controls & Inspector
        self.sidebar_frame = tk.Frame(self.main_pane, bg="#111722", width=360)
        self.main_pane.add(self.sidebar_frame, minsize=320)

        # Right Area: 3D Viewport Canvas + Bottom Transport Bar
        self.right_frame = tk.Frame(self.main_pane, bg="#0B0F17")
        self.main_pane.add(self.right_frame, minsize=600)

        # Scrollable container for sidebar with smooth mouse-wheel scrolling
        self.sb_canvas = tk.Canvas(self.sidebar_frame, bg="#111722", highlightthickness=0)
        sb_scrollbar = ttk.Scrollbar(self.sidebar_frame, orient=tk.VERTICAL, command=self.sb_canvas.yview)
        self.sb_content = ttk.Frame(self.sb_canvas, style="TFrame")

        self.sb_content.bind("<Configure>", lambda e: self.sb_canvas.configure(scrollregion=self.sb_canvas.bbox("all")))
        sb_window = self.sb_canvas.create_window((0, 0), window=self.sb_content, anchor="nw")
        self.sidebar_frame.bind("<Configure>", lambda e: self.sb_canvas.itemconfig(sb_window, width=e.width - 20))

        self.sb_canvas.configure(yscrollcommand=sb_scrollbar.set)
        self.sb_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        def _on_sb_wheel(ev):
            self.sb_canvas.yview_scroll(int(-1 * (ev.delta / 120)), "units")
            return "break"

        def _bind_sb_wheel_recursive(widget):
            widget.bind("<MouseWheel>", _on_sb_wheel, add="+")
            for ch in widget.winfo_children():
                _bind_sb_wheel_recursive(ch)

        self._populate_sidebar()
        self._populate_viewport(self.right_frame)
        _bind_sb_wheel_recursive(self.sidebar_frame)

    def _populate_sidebar(self):
        c = self.sb_content
        pad = {"padx": 8, "pady": 4}

        # 1. Directory Selection Card (Collapsible)
        sec_dir = CollapsibleSection(c, title="📁 Simulation Data Source", collapsed=False)
        sec_dir.pack(fill=tk.X, **pad)
        dir_card = sec_dir.body

        dir_sub = ttk.Frame(dir_card, style="TFrame")
        dir_sub.pack(fill=tk.X, pady=(4, 0))
        self.lbl_dir = ttk.Label(dir_sub, text=os.path.abspath(self.dir_path), wraplength=220, font=("Segoe UI", 8))
        self.lbl_dir.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(dir_sub, text="Browse", command=self._choose_directory).pack(side=tk.RIGHT)

        # V8.18: One-Click Archived Run Switcher
        run_row = ttk.Frame(dir_card, style="TFrame")
        run_row.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(run_row, text="📂 Run:", font=("Segoe UI", 8), foreground="#90A4AE").pack(side=tk.LEFT, padx=(0, 4))
        self.cbo_run_switch = ttk.Combobox(run_row, state="readonly", width=24)
        self.cbo_run_switch.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))
        self.cbo_run_switch.bind("<<ComboboxSelected>>", self._on_run_switched)
        ttk.Button(run_row, text="↻", width=3, command=self._refresh_runs_dropdown).pack(side=tk.RIGHT)
        self._run_switch_map = {}
        self._refresh_runs_dropdown()

        info_row = ttk.Frame(dir_card, style="TFrame")
        info_row.pack(fill=tk.X, pady=(4, 0))
        self.lbl_frame_count = ttk.Label(info_row, text="Found: 0 frames", font=("Segoe UI", 8, "italic"), foreground="#80D8FF")
        self.lbl_frame_count.pack(side=tk.LEFT)
        ttk.Button(info_row, text="🧹 Clean", width=7, command=self._clean_large_logs).pack(side=tk.RIGHT, padx=(2, 0))
        ttk.Button(info_row, text="💾 Archive", width=8, command=self._archive_current_run).pack(side=tk.RIGHT, padx=(2, 2))

        # 2. 3D Camera Fine Controls Card (Collapsible - 1-click view presets live in Top Bar!)
        sec_cam = CollapsibleSection(c, title="🎥 3D Camera Fine Controls & Bookmarks", collapsed=True)
        sec_cam.pack(fill=tk.X, **pad)
        cam_card = sec_cam.body

        ttk.Label(cam_card, text="Azimuth (Orbit Rotation)").pack(anchor="w", pady=(2, 0))
        self.scale_azim = ttk.Scale(cam_card, from_=0, to=360, orient=tk.HORIZONTAL, command=self._on_camera_slider)
        self.scale_azim.set(self.azimuth)
        self.scale_azim.pack(fill=tk.X, pady=2)

        ttk.Label(cam_card, text="Elevation (Tilt Angle)").pack(anchor="w", pady=(2, 0))
        self.scale_elev = ttk.Scale(cam_card, from_=-90, to=90, orient=tk.HORIZONTAL, command=self._on_camera_slider)
        self.scale_elev.set(self.elevation)
        self.scale_elev.pack(fill=tk.X, pady=2)

        self.lbl_zoom_val = ttk.Label(cam_card, text="Camera Zoom: 100%  |  Pan: (0, 0) px")
        self.lbl_zoom_val.pack(anchor="w", pady=(2, 0))
        self.scale_zoom = ttk.Scale(cam_card, from_=25, to=400, orient=tk.HORIZONTAL, command=self._on_zoom_slider)
        self.scale_zoom.set(100)
        self.scale_zoom.pack(fill=tk.X, pady=2)

        self.var_follow_shell = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            cam_card, text="🎯 Follow Shell (Auto-Track Penetrator)",
            variable=self.var_follow_shell, command=self._on_follow_shell_toggled
        ).pack(anchor="w", pady=(4, 1))
        self.var_follow_armor = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            cam_card, text="🛡️ Follow Armor (Auto-Track Target)",
            variable=self.var_follow_armor, command=self._on_follow_armor_toggled
        ).pack(anchor="w", pady=(0, 2))

        bm_row = ttk.Frame(cam_card, style="TFrame")
        bm_row.pack(fill=tk.X, pady=(2, 2))
        ttk.Label(bm_row, text="Views (1/2/3):", font=("Segoe UI", 8, "bold"), foreground="#90A4AE").pack(side=tk.LEFT, padx=(0, 3))
        for slot in ("1", "2", "3"):
            ttk.Button(bm_row, text=f"★{slot}", width=3, command=lambda s=slot: self._load_camera_bookmark(s)).pack(side=tk.LEFT, padx=1)
        ttk.Button(bm_row, text="💾1", width=3, command=lambda: self._save_camera_bookmark("1")).pack(side=tk.RIGHT, padx=1)
        ttk.Button(bm_row, text="💾2", width=3, command=lambda: self._save_camera_bookmark("2")).pack(side=tk.RIGHT, padx=1)
        ttk.Button(bm_row, text="💾3", width=3, command=lambda: self._save_camera_bookmark("3")).pack(side=tk.RIGHT, padx=1)

        ttk.Label(
            cam_card,
            text="💡 Drag: Orbit | Ctrl/R-Drag: Pan | Ctrl+Scroll: Zoom | 1/2/3: Views",
            font=("Segoe UI", 8, "italic"),
            foreground="#80D8FF"
        ).pack(anchor="w", pady=(1, 0))

        # 4. Cross-Section Slicing Engine Card (Collapsible - default collapsed for small screens)
        sec_slice = CollapsibleSection(c, title="🔪 3D Cross-Section Slicing", collapsed=True)
        sec_slice.pack(fill=tk.X, **pad)
        slice_card = sec_slice.body

        # 1-Click Cutaway Presets Grid
        ttk.Label(slice_card, text="Quick 1-Click Cutaways:", style="SubHeader.TLabel").pack(anchor="w", pady=(2, 2))
        btn_slice_grid = ttk.Frame(slice_card, style="TFrame")
        btn_slice_grid.pack(fill=tk.X, pady=(0, 4))

        ttk.Button(btn_slice_grid, text="🔪 Side Cut", command=lambda: self.set_slice_preset("side")).grid(row=0, column=0, sticky="ew", padx=1, pady=1)
        ttk.Button(btn_slice_grid, text="🔪 Top Cut", command=lambda: self.set_slice_preset("top")).grid(row=0, column=1, sticky="ew", padx=1, pady=1)
        ttk.Button(btn_slice_grid, text="🍰 90° Wedge", command=lambda: self.set_slice_preset("quarter")).grid(row=1, column=0, sticky="ew", padx=1, pady=1)
        ttk.Button(btn_slice_grid, text="📏 2D Slab", command=lambda: self.set_slice_preset("slab")).grid(row=1, column=1, sticky="ew", padx=1, pady=1)
        btn_slice_grid.columnconfigure(0, weight=1)
        btn_slice_grid.columnconfigure(1, weight=1)

        ttk.Button(slice_card, text="📦 Full 3D Solid Volume", command=lambda: self.set_slice_preset("none")).pack(fill=tk.X, pady=(2, 4))

        ttk.Label(slice_card, text="Slicing Plane Mode:").pack(anchor="w", pady=(2, 0))
        self.cbo_slice = ttk.Combobox(slice_card, state="readonly", values=[
            "None (Full 3D Volume)",
            "Side Centerline Cut (Expose Penetration Tunnel)",
            "Top Centerline Cut (Expose Horizontal Cavity)",
            "90° Quarter-Wedge Cutaway (CAD Cut)",
            "Thin Centerline Slab (2D Planar Slice)",
            "Transverse Axial Cut (Crater Depth Cut)"
        ])
        self.cbo_slice.current(0)
        self.cbo_slice.bind("<<ComboboxSelected>>", self._on_slice_mode_changed)
        self.cbo_slice.pack(fill=tk.X, pady=2)

        self.lbl_plane_val = ttk.Label(slice_card, text="Plane Offset Position: 0 mm")
        self.lbl_plane_val.pack(anchor="w", pady=(2, 0))
        self.scale_plane = ttk.Scale(slice_card, from_=-300, to=300, orient=tk.HORIZONTAL, command=self._on_slice_slider)
        self.scale_plane.set(0)
        self.scale_plane.pack(fill=tk.X, pady=2)

        self.lbl_slab_val = ttk.Label(slice_card, text="Slab Thickness: 50 mm")
        self.lbl_slab_val.pack(anchor="w", pady=(2, 0))
        self.scale_slab = ttk.Scale(slice_card, from_=10, to=150, orient=tk.HORIZONTAL, command=self._on_slab_slider)
        self.scale_slab.set(50)
        self.scale_slab.pack(fill=tk.X, pady=2)

        self.var_invert = tk.BooleanVar(value=False)
        chk_invert = ttk.Checkbutton(slice_card, text="Invert Cut Direction (Flip Slice Side)", variable=self.var_invert, command=self._on_slice_slider)
        chk_invert.pack(anchor="w", pady=(2, 0))

        # 5. Colormap, Material Types & Material Visibility Checklist Card (Collapsible)
        sec_color = CollapsibleSection(c, title="🎨 View Mode & Material Filter", collapsed=False)
        sec_color.pack(fill=tk.X, **pad)
        color_card = sec_color.body

        modes_list = [f"{v['label']}" for k, v in VISUAL_MODES.items()]
        self.cbo_color = ttk.Combobox(color_card, state="readonly", values=modes_list)
        self.cbo_color.current(0)  # Defaults to 🎨 Material Types
        self.cbo_color.bind("<<ComboboxSelected>>", self._on_colormap_changed)
        self.cbo_color.pack(fill=tk.X, pady=(4, 0))

        # 1-Click Visual Look Presets (V8.19)
        ttk.Label(color_card, text="1-Click Visual Look Presets:", font=("Segoe UI", 8), foreground="#90A4AE").pack(anchor="w", pady=(6, 2))
        preset_row1 = ttk.Frame(color_card, style="CardInner.TFrame")
        preset_row1.pack(fill=tk.X, pady=(0, 2))
        ttk.Button(preset_row1, text="✨ Studio Metal", command=lambda: self._apply_visual_preset("studio_metal")).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))
        ttk.Button(preset_row1, text="🔥 Thermal", command=lambda: self._apply_visual_preset("thermal_stress")).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 0))
        preset_row2 = ttk.Frame(color_card, style="CardInner.TFrame")
        preset_row2.pack(fill=tk.X, pady=(0, 2))
        ttk.Button(preset_row2, text="🩻 X-Ray Damage", command=lambda: self._apply_visual_preset("xray_damage")).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))
        ttk.Button(preset_row2, text="⚪ Clean Raw", command=lambda: self._apply_visual_preset("clean_raw")).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 0))

        # Dynamic checklist of materials present in the log and simulation
        self.mat_checklist_container = tk.Frame(color_card, bg="#161F30")
        self.mat_checklist_container.pack(fill=tk.X, pady=(6, 0))

        # 5B. Surface Reconstruction & Smooth Plate Controls Card (Collapsible)
        sec_smooth = CollapsibleSection(c, title="✨ Smooth Plate & Surface Fusion", collapsed=not self.smooth_surface)
        sec_smooth.pack(fill=tk.X, **pad)
        smooth_card = sec_smooth.body

        self.var_smooth_surface = tk.BooleanVar(value=self.smooth_surface)
        chk_smooth = ttk.Checkbutton(
            smooth_card,
            text="Solid Metallic Plate Fusion (Screen-Space Surface)",
            variable=self.var_smooth_surface,
            command=self._on_smooth_settings_changed
        )
        chk_smooth.pack(anchor="w", pady=(2, 4))

        self.lbl_smooth_iters = ttk.Label(smooth_card, text=f"Surface Smoothing Passes: {self.smooth_iters}")
        self.lbl_smooth_iters.pack(anchor="w", pady=(2, 0))
        self.scale_smooth_iters = ttk.Scale(smooth_card, from_=1, to=6, orient=tk.HORIZONTAL, command=self._on_smooth_settings_changed)
        self.scale_smooth_iters.set(self.smooth_iters)
        self.scale_smooth_iters.pack(fill=tk.X, pady=2)

        self.lbl_radius_scale = ttk.Label(smooth_card, text=f"Armor Fusion Overlap: {int(self.radius_scale*100)}%")
        self.lbl_radius_scale.pack(anchor="w", pady=(2, 0))
        self.scale_radius_scale = ttk.Scale(smooth_card, from_=0, to=180, orient=tk.HORIZONTAL, command=self._on_smooth_settings_changed)
        self.scale_radius_scale.set(int(self.radius_scale * 100))
        self.scale_radius_scale.pack(fill=tk.X, pady=2)

        self.lbl_proj_radius_scale = ttk.Label(smooth_card, text=f"Shell Fusion Overlap: {int(self.proj_radius_scale*100)}%")
        self.lbl_proj_radius_scale.pack(anchor="w", pady=(2, 0))
        self.scale_proj_radius_scale = ttk.Scale(smooth_card, from_=0, to=180, orient=tk.HORIZONTAL, command=self._on_smooth_settings_changed)
        self.scale_proj_radius_scale.set(int(self.proj_radius_scale * 100))
        self.scale_proj_radius_scale.pack(fill=tk.X, pady=2)

        self.lbl_spall_scale = ttk.Label(smooth_card, text=f"Broken Spall Size: {int(self.spall_scale*100)}%")
        self.lbl_spall_scale.pack(anchor="w", pady=(2, 0))
        self.scale_spall_scale = ttk.Scale(smooth_card, from_=0, to=100, orient=tk.HORIZONTAL, command=self._on_smooth_settings_changed)
        self.scale_spall_scale.set(int(self.spall_scale * 100))
        self.scale_spall_scale.pack(fill=tk.X, pady=2)

        self.var_hide_spall_dust = tk.BooleanVar(value=self.hide_spall_dust)
        chk_hide_dust = ttk.Checkbutton(
            smooth_card,
            text="Hide Pulverized Spall Dust (Keep Solid Chunks)",
            variable=self.var_hide_spall_dust,
            command=self._on_smooth_settings_changed
        )
        chk_hide_dust.pack(anchor="w", pady=(2, 2))

        self.var_translucent_media = tk.BooleanVar(value=self.translucent_media)
        chk_trans = ttk.Checkbutton(
            smooth_card,
            text="Translucent Gel / Glass / Water (X-Ray Interior)",
            variable=self.var_translucent_media,
            command=self._on_smooth_settings_changed
        )
        chk_trans.pack(anchor="w", pady=(2, 2))

        self.var_temporal_interp = tk.BooleanVar(value=self.temporal_interp)
        chk_interp = ttk.Checkbutton(
            smooth_card,
            text="Smooth Sub-Frame Motion Transition (2x Interpolation)",
            variable=self.var_temporal_interp,
            command=self._on_smooth_settings_changed
        )
        chk_interp.pack(anchor="w", pady=(4, 2))

        # 6. Prominent Animated GIF / MP4 Export Card (Collapsible - default collapsed)
        sec_gif = CollapsibleSection(c, title="🎬 Animated GIF / MP4 Studio", collapsed=True)
        sec_gif.pack(fill=tk.X, **pad)
        gif_card = sec_gif.body

        btn_gif = ttk.Button(gif_card, text="🎬 Export GIF / MP4 Video...", style="Gif.TButton", command=self.open_gif_export_dialog)
        btn_gif.pack(fill=tk.X, pady=(4, 4))
        ttk.Button(gif_card, text="⚖️ A/B Split-Screen Compare...", command=self.open_ab_comparison_dialog).pack(fill=tk.X, pady=(0, 2))

        # 7. Telemetry & Particle Stats Card (Collapsible - collapsed by default so Smooth/Translucent fits cleanly!)
        self.sec_stats = CollapsibleSection(c, title="📈 Live Telemetry Readout", collapsed=True)
        self.sec_stats.pack(fill=tk.X, **pad)
        stats_card = self.sec_stats.body

        self.lbl_stats = ttk.Label(stats_card, text="Particles: 0\nAvg Penetrator Vel: 0 m/s\nMax Velocity: 0 m/s\nMax Pressure: 0 GPa\nMax Damage: 0.00",
                                   font=("Consolas", 8), foreground="#80D8FF", justify=tk.LEFT)
        self.lbl_stats.pack(anchor="w", pady=(2, 4))
        ttk.Button(stats_card, text="📊 Penetration Verdict Report", command=self.open_verdict_report).pack(fill=tk.X, pady=(2, 2))
        ttk.Button(stats_card, text="📈 Plot Velocity & Pressure Curve", command=self.open_ballistics_plot).pack(fill=tk.X, pady=(2, 2))
        ttk.Button(stats_card, text="📄 Export HTML Ballistics Report...", command=self.export_html_report).pack(fill=tk.X, pady=(2, 0))

    def _populate_viewport(self, parent):
        # Top quick-action camera bar above 3D viewport (single source of truth — zero sidebar duplicates!)
        top_bar = tk.Frame(parent, bg="#161F30", height=38)
        top_bar.pack(fill=tk.X, side=tk.TOP, padx=6, pady=(6, 0))

        self.btn_zen = ttk.Button(top_bar, text="⛶ Zen", width=6, command=self._toggle_sidebar_zen)
        self.btn_zen.pack(side=tk.LEFT, padx=(6, 4), pady=4)
        ttk.Button(top_bar, text="🎯 Reset", width=7, command=self.reset_camera_view).pack(side=tk.LEFT, padx=2, pady=4)
        ttk.Button(top_bar, text="0° Tilt", width=6, command=self.reset_tilt_angle).pack(side=tk.LEFT, padx=2, pady=4)
        ttk.Button(top_bar, text="100%", width=5, command=self.reset_zoom_only).pack(side=tk.LEFT, padx=2, pady=4)
        ttk.Button(top_bar, text="XZ", width=4, command=lambda: self.set_camera(0, 0)).pack(side=tk.LEFT, padx=(8, 1), pady=4)
        ttk.Button(top_bar, text="Iso", width=4, command=lambda: self.set_camera(45, 0)).pack(side=tk.LEFT, padx=1, pady=4)
        ttk.Button(top_bar, text="Top", width=4, command=lambda: self.set_camera(0, 90)).pack(side=tk.LEFT, padx=1, pady=4)
        ttk.Button(top_bar, text="Front", width=5, command=lambda: self.set_camera(90, 0)).pack(side=tk.LEFT, padx=1, pady=4)
        self.btn_add_kf = ttk.Button(top_bar, text="📌 +KF(0)", command=self._add_director_keyframe_current)
        self.btn_add_kf.pack(side=tk.LEFT, padx=(8, 2), pady=4)
        self.var_preview_director = tk.BooleanVar(value=False)
        ttk.Checkbutton(top_bar, text="Prev KF", variable=self.var_preview_director, command=self._toggle_preview_director).pack(side=tk.LEFT, padx=2, pady=4)
        self.btn_ruler = ttk.Button(top_bar, text="📏 Ruler", command=self._toggle_ruler_mode)
        self.btn_ruler.pack(side=tk.LEFT, padx=2, pady=4)
        self.btn_probe = ttk.Button(top_bar, text="🔍 Probe", command=self._toggle_probe_mode)
        self.btn_probe.pack(side=tk.LEFT, padx=2, pady=4)
        ttk.Button(top_bar, text="📸 PNG", width=7, command=self.save_quick_snapshot).pack(side=tk.LEFT, padx=2, pady=4)
        self.btn_smooth_toggle = ttk.Button(
            top_bar,
            text=("✨ Solid" if self.smooth_surface else "⚪ Raw"),
            command=self._toggle_smooth_surface_quick
        )
        self.btn_smooth_toggle.pack(side=tk.RIGHT, padx=(3, 6), pady=4)
        self.btn_cinema_toggle = ttk.Button(
            top_bar,
            text=("🎬 FX: ON" if self.cinema_fx else "🎬 FX: OFF"),
            command=self._toggle_cinema_fx
        )
        self.btn_cinema_toggle.pack(side=tk.RIGHT, padx=3, pady=4)
        self.btn_hud_toggle = ttk.Button(
            top_bar,
            text="HUD: ON",
            width=8,
            command=self._toggle_hud
        )
        self.btn_hud_toggle.pack(side=tk.RIGHT, padx=3, pady=4)
        self.btn_theme_toggle = ttk.Button(
            top_bar,
            text=("🌙 Dark" if self.light_theme else "☀️ Sky"),
            width=7,
            command=self._toggle_light_theme
        )
        self.btn_theme_toggle.pack(side=tk.RIGHT, padx=3, pady=4)

        # Bottom Transport & Timeline Bar (Video-Editor Ergonomics — Always Visible Even in Zen Mode!)
        bot_bar = tk.Frame(parent, bg="#161F30")
        bot_bar.pack(fill=tk.X, side=tk.BOTTOM, padx=6, pady=(0, 6))

        # Top strip inside bottom bar: Timeline markers + Frame slider
        self.timeline_markers_canvas = tk.Canvas(bot_bar, height=10, bg="#0B0F17", highlightthickness=0)
        self.timeline_markers_canvas.pack(fill=tk.X, padx=8, pady=(4, 0))
        self._peak_pressure_frame = None

        self.scale_frame = ttk.Scale(bot_bar, from_=0, to=1, orient=tk.HORIZONTAL, command=self._on_slider_scrub)
        self.scale_frame.pack(fill=tk.X, padx=8, pady=(1, 2))
        self.scale_frame.bind("<MouseWheel>", self._on_mouse_wheel)
        self.scale_frame.bind("<Button-4>", lambda e: self.step_frame(1))
        self.scale_frame.bind("<Button-5>", lambda e: self.step_frame(-1))

        ctrl_row = tk.Frame(bot_bar, bg="#161F30")
        ctrl_row.pack(fill=tk.X, padx=8, pady=(0, 5))

        ttk.Button(ctrl_row, text="⏮", width=3, command=lambda: self.load_frame(0)).pack(side=tk.LEFT, padx=1)
        ttk.Button(ctrl_row, text="◀", width=3, command=lambda: self.step_frame(-1)).pack(side=tk.LEFT, padx=1)
        self.btn_play = ttk.Button(ctrl_row, text="▶ Play", style="Action.TButton", width=8, command=self.toggle_play)
        self.btn_play.pack(side=tk.LEFT, padx=4)
        ttk.Button(ctrl_row, text="▶", width=3, command=lambda: self.step_frame(1)).pack(side=tk.LEFT, padx=1)
        ttk.Button(ctrl_row, text="⏭", width=3, command=lambda: self.load_frame(len(self.files) - 1)).pack(side=tk.LEFT, padx=1)

        self.lbl_current_frame = ttk.Label(ctrl_row, text="Frame 0000 / 0000 (0.0 µs)", font=("Segoe UI", 9, "bold"), foreground="#00E5FF")
        self.lbl_current_frame.pack(side=tk.LEFT, padx=(12, 8))

        self.btn_precache = ttk.Button(ctrl_row, text="⚡ Cache Playback", command=self._start_precache_all)
        self.btn_precache.pack(side=tk.RIGHT, padx=(6, 0))

        self.var_ping_pong = tk.BooleanVar(value=False)
        ttk.Checkbutton(ctrl_row, text="🔁 Loop", variable=self.var_ping_pong, command=lambda: setattr(self, "ping_pong", bool(self.var_ping_pong.get()))).pack(side=tk.RIGHT, padx=6)

        self.cbo_speed = ttk.Combobox(ctrl_row, state="readonly", width=6, values=["0.25x", "0.5x", "1.0x", "2.0x"])
        self.cbo_speed.set("1.0x")
        self.cbo_speed.pack(side=tk.RIGHT, padx=4)
        self.cbo_speed.bind("<<ComboboxSelected>>", self._on_speed_changed)
        ttk.Label(ctrl_row, text="Speed:", font=("Segoe UI", 8), foreground="#90A4AE").pack(side=tk.RIGHT, padx=(4, 2))

        # 3D Viewport canvas container
        self.canvas_container = tk.Frame(parent, bg="#0B0F17")
        self.canvas_container.pack(fill=tk.BOTH, expand=True)

        self.lbl_viewport = tk.Label(self.canvas_container, bg="#0B0F17")
        self.lbl_viewport.pack(fill=tk.BOTH, expand=True)

        # Mouse drag event bindings for 3D orbital rotation, camera panning (Ctrl+Drag / R-Drag / M-Drag), and zooming (Ctrl+Scroll)
        self.lbl_viewport.bind("<ButtonPress-1>", self._on_mouse_down)
        self.lbl_viewport.bind("<B1-Motion>", self._on_mouse_drag)
        self.lbl_viewport.bind("<ButtonRelease-1>", self._on_mouse_up)
        self.lbl_viewport.bind("<ButtonPress-2>", self._on_pan_down)
        self.lbl_viewport.bind("<B2-Motion>", self._on_pan_drag)
        self.lbl_viewport.bind("<ButtonRelease-2>", self._on_mouse_up)
        self.lbl_viewport.bind("<ButtonPress-3>", self._on_pan_down)
        self.lbl_viewport.bind("<B3-Motion>", self._on_pan_drag)
        self.lbl_viewport.bind("<ButtonRelease-3>", self._on_mouse_up)
        self.lbl_viewport.bind("<MouseWheel>", self._on_mouse_wheel)
        self.lbl_viewport.bind("<Control-MouseWheel>", self._on_ctrl_mouse_wheel)
        self.lbl_viewport.bind("<Button-4>", lambda e: self.step_frame(1))
        self.lbl_viewport.bind("<Button-5>", lambda e: self.step_frame(-1))

        self.canvas_container.bind("<MouseWheel>", self._on_mouse_wheel)
        self.canvas_container.bind("<Control-MouseWheel>", self._on_ctrl_mouse_wheel)
        self.canvas_container.bind("<Button-4>", lambda e: self.step_frame(1))
        self.canvas_container.bind("<Button-5>", lambda e: self.step_frame(-1))

    # -----------------------------------------------------------------------
    # Directory & File Scanning
    # -----------------------------------------------------------------------
    def _choose_directory(self):
        chosen = filedialog.askdirectory(initialdir=self.dir_path, title="Select Simulation Output Directory")
        if chosen:
            self.dir_path = chosen
            self.lbl_dir.config(text=os.path.abspath(chosen))
            self._scan_directory()
            self.load_frame(0)

    def _scan_directory(self):
        # Load arena domain size from armor_config_3d.json if available
        cfg_candidates = [
            os.path.join(self.dir_path, "armor_config_3d.json"),
            "armor_config_3d.json",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "armor_config_3d.json")
        ]
        for cp in cfg_candidates:
            if os.path.exists(cp):
                try:
                    with open(cp, "r") as f:
                        cfg = json.load(f)
                    arena = cfg.get("arena", {})
                    if arena:
                        self.domain_size = [
                            float(arena.get("width_m", 1.8)),
                            float(arena.get("height_m", 1.0)),
                            float(arena.get("depth_m", 0.8))
                        ]
                    break
                except Exception:
                    pass

        # Scan for ultra-compressed archives (.npz / .v8z), compressed VTK (.vtk.gz), or legacy ASCII (.vtk)
        found = []
        for ext in ("*.npz", "*.v8z", "*.vtk.gz", "*.vtk"):
            found.extend(glob.glob(os.path.join(self.dir_path, f"frame_{ext}")))

        # Group and deduplicate frames by frame index, preferring compressed binary
        frame_dict = {}
        for f in found:
            m = re.search(r'frame_(\d+)', os.path.basename(f))
            if m:
                idx = int(m.group(1))
                if idx not in frame_dict:
                    frame_dict[idx] = f
                elif f.endswith(".npz") or f.endswith(".v8z"):
                    frame_dict[idx] = f  # Prioritize ultra-fast compressed binary
        self.files = [frame_dict[k] for k in sorted(frame_dict.keys())]
        self._seq_ref_pts = None

        num_f = len(self.files)
        self.lbl_frame_count.config(text=f"Found: {num_f} simulation frames")

        if num_f > 0:
            self.scale_frame.config(to=num_f - 1)
        else:
            self.scale_frame.config(to=1)

        # Clear memory caches
        with self._lock:
            self.cache.clear()
            self.parsed_cache.clear()

        # Inspect materials present in the log and simulation
        mat_counts = {}
        if self.files:
            try:
                pos0, data0 = fast_parse_vtk_3d(self.files[0])
                with self._lock:
                    self.parsed_cache[0] = (pos0, data0)
                if "mat_id" in data0 and len(data0["mat_id"]) > 0:
                    u_mats, u_cnts = np.unique(data0["mat_id"], return_counts=True)
                    for mid, cnt in zip(u_mats, u_cnts):
                        mat_counts[int(mid)] = int(cnt)
            except Exception:
                pass

        self._rebuild_material_checklist(mat_counts)
        self._load_telemetry_csv()
        self._detect_peak_pressure_frame()

    def _load_telemetry_csv(self):
        """V9.6.0 O(1) Telemetry Loader: parses telemetry.csv once so frame scrubbing never scans 2M particles."""
        self._telemetry_csv_map = {}
        csv_path = os.path.join(self.dir_path, "telemetry.csv")
        if not os.path.exists(csv_path):
            return
        try:
            with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
                hdr = f.readline()
                if not hdr:
                    return
                for line in f:
                    parts = line.strip().split(",")
                    if len(parts) >= 7:
                        try:
                            f_num = int(float(parts[0]))
                            v_pen = float(parts[2])
                            v_max = float(parts[3])
                            d_max = float(parts[4])
                            p_max = float(parts[6])
                            self._telemetry_csv_map[f_num] = (v_max, f"{v_pen:6.1f} m/s", p_max, d_max)
                        except Exception:
                            pass
        except Exception:
            pass
        self._redraw_timeline_markers()

    def _detect_peak_pressure_frame(self):
        self._peak_pressure_frame = None
        tel_csv = os.path.join(self.dir_path, "telemetry.csv")
        if not os.path.exists(tel_csv):
            return
        try:
            best_f, best_p = None, -1.0
            with open(tel_csv, "r", encoding="utf-8") as cf:
                hdr = cf.readline().strip().split(",")
                idx_f = hdr.index("frame") if "frame" in hdr else 0
                idx_p = hdr.index("p_max_gpa") if "p_max_gpa" in hdr else 6
                for line in cf:
                    ps = [x.strip() for x in line.strip().split(",")]
                    if len(ps) > max(idx_f, idx_p):
                        pv = float(ps[idx_p])
                        if pv > best_p:
                            best_p = pv
                            best_f = int(ps[idx_f])
            self._peak_pressure_frame = best_f
        except Exception:
            pass

    def _redraw_timeline_markers(self):
        if not hasattr(self, "timeline_markers_canvas"):
            return
        cv = self.timeline_markers_canvas
        cv.delete("all")
        n_f = max(1, len(self.files))
        w = max(160, cv.winfo_width() if cv.winfo_width() > 20 else 260)
        pad_x = 8
        span = max(1, w - 2 * pad_x)
        # Peak shock pressure marker (red triangle)
        if self._peak_pressure_frame is not None and n_f > 1:
            fx = pad_x + ((self._peak_pressure_frame - 1) / float(n_f - 1)) * span
            cv.create_polygon(fx - 4, 2, fx + 4, 2, fx, 11, fill="#FF5252", outline="")
        # Director Mode keyframe markers (gold ticks)
        for kf in self.camera_keyframes:
            fn = max(1, min(n_f, int(kf.get("frame", 1))))
            kx = pad_x + ((fn - 1) / float(max(1, n_f - 1))) * span
            cv.create_rectangle(kx - 2, 3, kx + 2, 12, fill="#FFD54F", outline="")

    def _rebuild_material_checklist(self, mat_counts):
        """Populates the checklist of materials present in the log/simulation when multiple types exist."""
        self.present_materials = dict(mat_counts)
        self.mat_vars.clear()
        self.mat_swatch_btns.clear()
        self.visible_materials = None

        if not hasattr(self, "mat_checklist_container"):
            return

        for child in self.mat_checklist_container.winfo_children():
            child.destroy()

        if len(mat_counts) <= 1:
            if len(mat_counts) == 1:
                mid = next(iter(mat_counts.keys()))
                mname = MATERIAL_NAMES.get(mid, f"Material {mid}")
                tk.Label(
                    self.mat_checklist_container,
                    text=f"Single Material: {mname} ({mat_counts[mid]:,} pts)",
                    font=("Segoe UI", 8, "italic"),
                    fg="#90A4AE",
                    bg="#161F30"
                ).pack(anchor="w")
            return

        # Header + Select All / Deselect All quick buttons for multi-material logs
        hdr_row = tk.Frame(self.mat_checklist_container, bg="#161F30")
        hdr_row.pack(fill=tk.X, pady=(2, 4))

        tk.Label(
            hdr_row,
            text=f"🧱 Materials Present ({len(mat_counts)} types):",
            font=("Segoe UI", 8, "bold"),
            fg="#80D8FF",
            bg="#161F30"
        ).pack(side=tk.LEFT)

        tk.Button(
            hdr_row, text="None", font=("Segoe UI", 7, "bold"),
            bg="#1E293B", fg="#ECEFF1", activebackground="#0288D1", activeforeground="#FFFFFF",
            bd=1, relief="solid", padx=5, pady=0,
            command=lambda: self._set_all_materials(False)
        ).pack(side=tk.RIGHT, padx=(2, 0))

        tk.Button(
            hdr_row, text="All", font=("Segoe UI", 7, "bold"),
            bg="#1E293B", fg="#00E5FF", activebackground="#0288D1", activeforeground="#FFFFFF",
            bd=1, relief="solid", padx=5, pady=0,
            command=lambda: self._set_all_materials(True)
        ).pack(side=tk.RIGHT, padx=(2, 2))

        tk.Button(
            hdr_row, text="Reset 🎨", font=("Segoe UI", 7, "bold"),
            bg="#1E293B", fg="#FFB300", activebackground="#0288D1", activeforeground="#FFFFFF",
            bd=1, relief="solid", padx=4, pady=0,
            command=self._reset_material_colors
        ).pack(side=tk.RIGHT, padx=(2, 2))

        list_box = tk.Frame(self.mat_checklist_container, bg="#111722", bd=1, relief="solid", padx=6, pady=4)
        list_box.pack(fill=tk.X)

        for mid in sorted(mat_counts.keys()):
            cnt = mat_counts[mid]
            # Hide High Explosive (MAT_EXPLOSIVE) by default so blast clouds don't obscure armor/penetrator
            var = tk.BooleanVar(value=(mid != MAT_EXPLOSIVE))
            self.mat_vars[mid] = var

            pal_idx = mid if 0 <= mid < len(MATERIAL_PALETTE) else 0
            if mid in self.material_color_overrides:
                ov = self.material_color_overrides[mid]
                hex_col = f"#{int(ov[0]):02X}{int(ov[1]):02X}{int(ov[2]):02X}"
            else:
                rgb = MATERIAL_PALETTE[pal_idx]
                hex_col = f"#{int(rgb[0]*255):02X}{int(rgb[1]*255):02X}{int(rgb[2]*255):02X}"
            mname = MATERIAL_NAMES.get(mid, f"Material {mid}")

            row = tk.Frame(list_box, bg="#111722")
            row.pack(fill=tk.X, pady=1)

            btn_swatch = tk.Button(
                row, text="", width=2, height=1,
                bg=hex_col, activebackground=hex_col,
                relief="solid", bd=1, cursor="hand2",
                command=lambda m=mid: self._pick_material_color(m)
            )
            btn_swatch.pack(side=tk.LEFT, padx=(0, 5))
            self.mat_swatch_btns[mid] = btn_swatch

            chk = tk.Checkbutton(
                row,
                text=f"{mname} ({cnt:,})",
                variable=var,
                command=self._on_material_filter_changed,
                bg="#111722",
                fg="#ECEFF1",
                selectcolor="#0B0F17",
                activebackground="#1E293B",
                activeforeground="#00E5FF",
                highlightthickness=0,
                bd=0,
                font=("Segoe UI", 8),
                anchor="w"
            )
            chk.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Apply initial default visibility filter (with MAT_EXPLOSIVE unchecked)
        checked = frozenset(mid for mid, var in self.mat_vars.items() if var.get())
        self.visible_materials = None if len(checked) == len(self.mat_vars) else checked

    def _set_all_materials(self, state: bool):
        for var in self.mat_vars.values():
            var.set(state)
        self._on_material_filter_changed()

    def _pick_material_color(self, mid):
        """Opens a color picker to temporarily override a material's display color for this session only."""
        pal_idx = mid if 0 <= mid < len(MATERIAL_PALETTE) else 0
        if mid in self.material_color_overrides:
            cur = self.material_color_overrides[mid]
            init_hex = f"#{int(cur[0]):02X}{int(cur[1]):02X}{int(cur[2]):02X}"
        else:
            rgb = MATERIAL_PALETTE[pal_idx]
            init_hex = f"#{int(rgb[0]*255):02X}{int(rgb[1]*255):02X}{int(rgb[2]*255):02X}"
        mname = MATERIAL_NAMES.get(mid, f"Material {mid}")
        picked_rgb, picked_hex = colorchooser.askcolor(
            color=init_hex,
            title=f"Temporary Color for {mname} (Session Only)",
            parent=self.root
        )
        if picked_rgb is not None and picked_hex is not None:
            r, g, b = int(round(picked_rgb[0])), int(round(picked_rgb[1])), int(round(picked_rgb[2]))
            self.material_color_overrides[mid] = (r, g, b)
            btn = self.mat_swatch_btns.get(mid)
            if btn is not None:
                btn.config(bg=picked_hex, activebackground=picked_hex)
            with self._lock:
                self.cache.clear()
            self.load_frame(self.current_frame_idx)

    def _reset_material_colors(self):
        """Resets all temporary material color overrides back to their default palette colors."""
        if not self.material_color_overrides:
            return
        self.material_color_overrides.clear()
        for mid, btn in self.mat_swatch_btns.items():
            pal_idx = mid if 0 <= mid < len(MATERIAL_PALETTE) else 0
            rgb = MATERIAL_PALETTE[pal_idx]
            hex_col = f"#{int(rgb[0]*255):02X}{int(rgb[1]*255):02X}{int(rgb[2]*255):02X}"
            btn.config(bg=hex_col, activebackground=hex_col)
        with self._lock:
            self.cache.clear()
        self.load_frame(self.current_frame_idx)

    def _on_material_filter_changed(self):
        if not self.mat_vars:
            self.visible_materials = None
        else:
            checked = frozenset(mid for mid, var in self.mat_vars.items() if var.get())
            if len(checked) == len(self.mat_vars):
                self.visible_materials = None
            else:
                self.visible_materials = checked
        self.load_frame(self.current_frame_idx)

    def _clean_large_logs(self):
        """Scans for legacy uncompressed ASCII .vtk files and prompts user to clean them."""
        target_dir = self.dir_path
        legacy_vtk = glob.glob(os.path.join(target_dir, "frame_*.vtk"))
        if not legacy_vtk:
            messagebox.showinfo("Log Cleaner", f"No uncompressed ASCII .vtk files found in:\n{target_dir}\n\nYour logs are already clean and ultra-compressed!")
            return

        total_bytes = sum(os.path.getsize(f) for f in legacy_vtk)
        gb = total_bytes / (1024 ** 3)
        mb = total_bytes / (1024 ** 2)
        size_desc = f"{gb:.2f} GB" if gb >= 1.0 else f"{mb:.1f} MB"

        confirm = messagebox.askyesno(
            "Clean Legacy Logs",
            f"Found {len(legacy_vtk)} uncompressed ASCII .vtk files in:\n{target_dir}\n"
            f"taking {size_desc} of disk space!\n\n"
            f"Do you want to permanently delete these files to free up disk space?\n"
            f"(Any compressed .npz archives will NOT be touched)."
        )

        if confirm:
            deleted = 0
            for f in legacy_vtk:
                try:
                    os.remove(f)
                    deleted += 1
                except Exception:
                    pass
            messagebox.showinfo("Logs Cleaned", f"Successfully deleted {deleted} files, reclaiming {size_desc} of disk space!")
            self._scan_directory()
            self.load_frame(0)

    # -----------------------------------------------------------------------
    # Frame Loading & Caching Pipeline
    # -----------------------------------------------------------------------
    def _toggle_light_theme(self):
        self.light_theme = not self.light_theme
        if hasattr(self, "btn_theme_toggle"):
            self.btn_theme_toggle.config(
                text=("🌙 Dark" if self.light_theme else "☀️ Light / Sky")
            )
        with self._lock:
            self.cache.clear()
        self.load_frame(self.current_frame_idx)

    def _toggle_cinema_fx(self):
        self.cinema_fx = not self.cinema_fx
        if hasattr(self, "btn_cinema_toggle"):
            self.btn_cinema_toggle.config(
                text=("🎬 Cinema FX: ON" if self.cinema_fx else "🎬 Cinema FX: OFF")
            )
        self.load_frame(self.current_frame_idx)

    def _toggle_smooth_surface_quick(self):
        self.smooth_surface = not self.smooth_surface
        if hasattr(self, "var_smooth_surface"):
            self.var_smooth_surface.set(self.smooth_surface)
        if hasattr(self, "btn_smooth_toggle"):
            self.btn_smooth_toggle.config(
                text=("✨ Solid Plate/Shell" if self.smooth_surface else "⚪ Raw Particles")
            )
        self.load_frame(self.current_frame_idx)

    def _on_smooth_settings_changed(self, val=None):
        if getattr(self, "_initializing", False):
            return
        if hasattr(self, "var_smooth_surface"):
            self.smooth_surface = bool(self.var_smooth_surface.get())
        if hasattr(self, "btn_smooth_toggle"):
            self.btn_smooth_toggle.config(
                text=("✨ Solid Plate/Shell" if self.smooth_surface else "⚪ Raw Particles")
            )
        if hasattr(self, "scale_smooth_iters"):
            self.smooth_iters = max(1, int(round(float(self.scale_smooth_iters.get()))))
            self.lbl_smooth_iters.config(text=f"Surface Smoothing Passes: {self.smooth_iters}")
        if hasattr(self, "scale_radius_scale"):
            self.radius_scale = float(self.scale_radius_scale.get()) / 100.0
            ov_pct = int(round(self.radius_scale * 100))
            self.lbl_radius_scale.config(text=f"Armor Fusion Overlap: {ov_pct}%" + (" (None)" if ov_pct == 0 else ""))
        if hasattr(self, "scale_proj_radius_scale"):
            self.proj_radius_scale = float(self.scale_proj_radius_scale.get()) / 100.0
            pov_pct = int(round(self.proj_radius_scale * 100))
            self.lbl_proj_radius_scale.config(text=f"Shell Fusion Overlap: {pov_pct}%" + (" (None)" if pov_pct == 0 else ""))
        if hasattr(self, "scale_spall_scale"):
            self.spall_scale = float(self.scale_spall_scale.get()) / 100.0
            sp_pct = int(round(self.spall_scale * 100))
            self.lbl_spall_scale.config(text=f"Broken Spall Size: {sp_pct}%" + (" (Hidden)" if sp_pct == 0 else ""))
        if hasattr(self, "var_hide_spall_dust"):
            self.hide_spall_dust = bool(self.var_hide_spall_dust.get())
        if hasattr(self, "var_translucent_media"):
            self.translucent_media = bool(self.var_translucent_media.get())
        if hasattr(self, "var_temporal_interp"):
            self.temporal_interp = bool(self.var_temporal_interp.get())
        self.load_frame(self.current_frame_idx)

    def _needed_keys_for_view(self):
        """Returns the minimal set of .npz arrays needed for the current visual mode (~2x faster loads!)."""
        mode = getattr(self, "visual_mode", "mat_id")
        keys = {"mat_id", "damage", "is_proj"}
        if mode == "velocity" or getattr(self, "cinema_fx", False):
            keys.add("velocity")
        if mode in ("temp", "temperature") or getattr(self, "cinema_fx", False):
            keys.add("temperature")
        if mode == "pressure":
            keys.add("pressure")
        if mode in ("stress", "stress_eff"):
            keys.add("stress_eff")
        return keys

    def _get_parsed_frame(self, idx):
        fpath = self.files[idx]
        need = self._needed_keys_for_view()
        with self._lock:
            parsed = self.parsed_cache.get(idx)
        # Re-read only if cache miss OR user switched to a colormap needing an unloaded array
        if parsed is not None:
            pos, data = parsed
            missing = [k for k in need if k not in data]
            if not missing:
                self._last_particle_count = len(pos)
                return pos, data
        pos, data = fast_parse_vtk_3d(fpath, needed_keys=need)
        n_pts = max(1, len(pos))
        self._last_particle_count = n_pts
        # RAM-budgeted cache (~900 MB max): holds 120 frames for 100k pts, or 4-6 frames for 7.8M pts
        est_bytes = n_pts * (12 + 4 * len(data))
        max_parsed = max(3, min(120, int(900_000_000 // max(1, est_bytes))))
        with self._lock:
            while len(self.parsed_cache) >= max_parsed:
                self.parsed_cache.pop(next(iter(self.parsed_cache)))
            self.parsed_cache[idx] = (pos, data)
        return pos, data

    def _get_drag_subsample(self):
        """Auto-scales interactive drag LOD so even 2-3M particle scenes orbit at 60 FPS, then snaps to 100% on release."""
        n_pts = getattr(self, "_last_particle_count", 0)
        if n_pts > 400_000:
            return max(2, min(12, int(n_pts // 220_000)))
        return 2

    def _prefetch_frame_async(self, idx):
        """Pre-decompresses AND pre-renders the next frame in a background thread so playback stays silky smooth."""
        if not self.files or idx < 0 or idx >= len(self.files):
            return
        with self._lock:
            if getattr(self, "_prefetch_inflight", None) == idx:
                return
            self._prefetch_inflight = idx

        # Capture current view parameters on UI thread
        vp_w = max(400, self.lbl_viewport.winfo_width())
        vp_h = max(300, self.lbl_viewport.winfo_height())
        snap = dict(
            visual_mode=self.visual_mode, azimuth=self.azimuth, elevation=self.elevation,
            slice_mode=self.slice_mode, plane_pos=self.plane_offset_m, invert_slice=self.invert_slice,
            thickness=self.slab_thickness_m, domain_size=tuple(self.domain_size),
            width=vp_w, height=vp_h, visible_materials=self.visible_materials,
            zoom=self.zoom, pan_x=self.pan_x, pan_y=self.pan_y,
            smooth_surface=self.smooth_surface, smooth_iters=self.smooth_iters,
            radius_scale=self.radius_scale, proj_radius_scale=self.proj_radius_scale,
            spall_scale=self.spall_scale, hide_spall_dust=self.hide_spall_dust,
            translucent_media=self.translucent_media, cinema_fx=self.cinema_fx,
            light_theme=self.light_theme, show_hud=self.show_hud,
            follow_shell=bool(self.follow_shell), follow_armor=bool(self.follow_armor),
            overrides=dict(self.material_color_overrides) if self.material_color_overrides else None,
            ref_pts=self._seq_ref_pts, dt_us=self.dt_us,
        )

        def _worker():
            try:
                ck = (
                    idx, 0.0, snap["visual_mode"], round(snap["azimuth"], 1), round(snap["elevation"], 1),
                    snap["slice_mode"], round(snap["plane_pos"], 3), round(snap["thickness"], 3),
                    snap["invert_slice"], snap["visible_materials"],
                    round(snap["zoom"], 2), round(snap["pan_x"], 1), round(snap["pan_y"], 1), 1,
                    snap["smooth_surface"], snap["smooth_iters"], round(snap["radius_scale"], 2),
                    round(snap["proj_radius_scale"], 2), round(snap["spall_scale"], 2), bool(snap["hide_spall_dust"]),
                    bool(snap["translucent_media"]), snap["cinema_fx"], bool(snap["light_theme"]),
                    bool(snap["show_hud"]), snap["follow_shell"], snap["follow_armor"],
                    tuple(sorted((snap["overrides"] or {}).items())), snap["width"], snap["height"]
                )
                with self._lock:
                    if ck in self.cache:
                        return
                pos, data = self._get_parsed_frame(idx)
                if snap["follow_shell"] or snap["follow_armor"] or len(pos) == 0:
                    return
                im = fast_render_3d_viewport(
                    pos, data, visual_mode=snap["visual_mode"], azimuth=snap["azimuth"], elevation=snap["elevation"],
                    slice_mode=snap["slice_mode"], plane_pos=snap["plane_pos"], invert_slice=snap["invert_slice"],
                    thickness=snap["thickness"], domain_size=snap["domain_size"],
                    width=snap["width"], height=snap["height"], frame_idx=idx + 1,
                    sim_time_us=(idx + 1) * snap["dt_us"], visible_materials=snap["visible_materials"],
                    zoom=snap["zoom"], pan_x=snap["pan_x"], pan_y=snap["pan_y"], subsample=1,
                    smooth_surface=snap["smooth_surface"], smooth_iters=snap["smooth_iters"],
                    radius_scale=snap["radius_scale"], proj_radius_scale=snap["proj_radius_scale"],
                    spall_scale=snap["spall_scale"], hide_spall_dust=snap["hide_spall_dust"],
                    translucent_media=snap["translucent_media"], cinema_fx=snap["cinema_fx"],
                    ref_num_pts=snap["ref_pts"] or len(pos), material_color_overrides=snap["overrides"],
                    light_theme=snap["light_theme"], show_hud=snap["show_hud"]
                ).convert("RGB")
                with self._lock:
                    if len(self.cache) > 120:
                        self.cache.pop(next(iter(self.cache)))
                    self.cache[ck] = im
            except Exception:
                pass
            finally:
                with self._lock:
                    if getattr(self, "_prefetch_inflight", None) == idx:
                        self._prefetch_inflight = None

        threading.Thread(target=_worker, daemon=True).start()

    def _start_precache_all(self):
        """V9.6.0 Background RAM Pre-Cache: renders all frames at current angle for instant 30-60 FPS playback!"""
        if not self.files or self._precache_running:
            return
        self._precache_running = True
        total_f = len(self.files)
        vp_w = max(400, self.lbl_viewport.winfo_width())
        vp_h = max(300, self.lbl_viewport.winfo_height())
        snap = dict(
            visual_mode=self.visual_mode, azimuth=self.azimuth, elevation=self.elevation,
            slice_mode=self.slice_mode, plane_pos=self.plane_offset_m, invert_slice=self.invert_slice,
            thickness=self.slab_thickness_m, domain_size=tuple(self.domain_size),
            width=vp_w, height=vp_h, visible_materials=self.visible_materials,
            zoom=self.zoom, pan_x=self.pan_x, pan_y=self.pan_y,
            smooth_surface=self.smooth_surface, smooth_iters=self.smooth_iters,
            radius_scale=self.radius_scale, proj_radius_scale=self.proj_radius_scale,
            spall_scale=self.spall_scale, hide_spall_dust=self.hide_spall_dust,
            translucent_media=self.translucent_media, cinema_fx=self.cinema_fx,
            light_theme=self.light_theme, show_hud=self.show_hud,
            follow_shell=bool(self.follow_shell), follow_armor=bool(self.follow_armor),
            overrides=dict(self.material_color_overrides) if self.material_color_overrides else None,
            ref_pts=self._seq_ref_pts, dt_us=self.dt_us,
        )

        def _worker():
            try:
                for i in range(total_f):
                    if not self._precache_running:
                        break
                    self.root.after(0, lambda k=i: self.btn_precache.config(text=f"⚡ {k+1}/{total_f}..."))
                    ck = (
                        i, 0.0, snap["visual_mode"], round(snap["azimuth"], 1), round(snap["elevation"], 1),
                        snap["slice_mode"], round(snap["plane_pos"], 3), round(snap["thickness"], 3),
                        snap["invert_slice"], snap["visible_materials"],
                        round(snap["zoom"], 2), round(snap["pan_x"], 1), round(snap["pan_y"], 1), 1,
                        snap["smooth_surface"], snap["smooth_iters"], round(snap["radius_scale"], 2),
                        round(snap["proj_radius_scale"], 2), round(snap["spall_scale"], 2), bool(snap["hide_spall_dust"]),
                        bool(snap["translucent_media"]), snap["cinema_fx"], bool(snap["light_theme"]),
                        bool(snap["show_hud"]), snap["follow_shell"], snap["follow_armor"],
                        tuple(sorted((snap["overrides"] or {}).items())), snap["width"], snap["height"]
                    )
                    with self._lock:
                        if ck in self.cache:
                            continue
                    pos, data = self._get_parsed_frame(i)
                    if len(pos) == 0:
                        continue
                    im = fast_render_3d_viewport(
                        pos, data, visual_mode=snap["visual_mode"], azimuth=snap["azimuth"], elevation=snap["elevation"],
                        slice_mode=snap["slice_mode"], plane_pos=snap["plane_pos"], invert_slice=snap["invert_slice"],
                        thickness=snap["thickness"], domain_size=snap["domain_size"],
                        width=snap["width"], height=snap["height"], frame_idx=i + 1,
                        sim_time_us=(i + 1) * snap["dt_us"], visible_materials=snap["visible_materials"],
                        zoom=snap["zoom"], pan_x=snap["pan_x"], pan_y=snap["pan_y"], subsample=1,
                        smooth_surface=snap["smooth_surface"], smooth_iters=snap["smooth_iters"],
                        radius_scale=snap["radius_scale"], proj_radius_scale=snap["proj_radius_scale"],
                        spall_scale=snap["spall_scale"], hide_spall_dust=snap["hide_spall_dust"],
                        translucent_media=snap["translucent_media"], cinema_fx=snap["cinema_fx"],
                        ref_num_pts=snap["ref_pts"] or len(pos), material_color_overrides=snap["overrides"],
                        light_theme=snap["light_theme"], show_hud=snap["show_hud"]
                    ).convert("RGB")
                    with self._lock:
                        if len(self.cache) > 140:
                            self.cache.pop(next(iter(self.cache)))
                        self.cache[ck] = im
            finally:
                self._precache_running = False
                self.root.after(0, lambda: self.btn_precache.config(text="⚡ Cache Playback"))

        threading.Thread(target=_worker, daemon=True).start()

    def _schedule_drag_render(self, idx=None, subsample=2, auto_refine=False):
        """Coalesces high-frequency mouse drag / slider events so 1000Hz mice never flood Tkinter."""
        target_idx = self.current_frame_idx if idx is None else idx
        self._pending_drag_args = (target_idx, subsample)
        if getattr(self, "_pending_drag_job", None) is None:
            self._pending_drag_job = self.root.after(14, self._flush_drag_render)
        if auto_refine:
            if getattr(self, "_refine_job", None) is not None:
                try:
                    self.root.after_cancel(self._refine_job)
                except Exception:
                    pass
            self._refine_job = self.root.after(120, lambda: self._run_refine_render(target_idx))

    def _run_refine_render(self, idx):
        self._refine_job = None
        if not self.mouse_drag.get("active", False):
            self.load_frame(self.current_frame_idx if idx is None else idx, subsample=1)

    def _flush_drag_render(self):
        self._pending_drag_job = None
        args = getattr(self, "_pending_drag_args", None)
        if args is not None:
            self._pending_drag_args = None
            idx, sub = args
            self.load_frame(idx, subsample=sub)

    def load_frame(self, index, subsample=1, alpha=0.0):
        if not self.files:
            return

        index = max(0, min(index, len(self.files) - 1))
        self.current_frame_idx = index
        self.subframe_alpha = float(alpha)
        self._initializing = True
        try:
            self.scale_frame.set(index)
        finally:
            self._initializing = False

        sim_t = (index + 1 + alpha) * self.dt_us
        self.lbl_current_frame.config(text=f"Frame {index+1:04d} / {len(self.files):04d} ({sim_t:.1f} µs)")

        # V8.21 Live Director Mode Preview: drives camera/slice/colormap from captured keyframes!
        if self.preview_director and self.camera_keyframes:
            cam_def = dict(
                visual_mode=self.visual_mode, azimuth=self.azimuth, elevation=self.elevation,
                slice_mode=self.slice_mode, plane_pos=self.plane_offset_m, zoom=self.zoom,
                pan_x=self.pan_x, pan_y=self.pan_y, smooth_surface=self.smooth_surface,
            )
            st_p = _eval_director_camera(float(index + 1 + alpha), self.camera_keyframes, cam_def)
            self.azimuth = float(st_p["azimuth"])
            self.elevation = float(st_p["elevation"])
            self.zoom = float(st_p["zoom"])
            self.pan_x = float(st_p["pan_x"])
            self.pan_y = float(st_p["pan_y"])
            self.slice_mode = str(st_p["slice_mode"])
            self.plane_offset_m = float(st_p["plane_pos"])
            self.visual_mode = str(st_p["visual_mode"])
            self.smooth_surface = bool(st_p["smooth_surface"])

        # Fetch or render 3D view
        vp_w = max(400, self.lbl_viewport.winfo_width())
        vp_h = max(300, self.lbl_viewport.winfo_height())
        cache_key = (
            index, round(alpha, 2), self.visual_mode, round(self.azimuth, 1), round(self.elevation, 1),
            self.slice_mode, round(self.plane_offset_m, 3), round(self.slab_thickness_m, 3),
            self.invert_slice, self.visible_materials,
            round(self.zoom, 2), round(self.pan_x, 1), round(self.pan_y, 1), subsample,
            self.smooth_surface, self.smooth_iters, round(self.radius_scale, 2),
            round(self.proj_radius_scale, 2), round(self.spall_scale, 2), bool(self.hide_spall_dust),
            bool(self.translucent_media), self.cinema_fx, bool(self.light_theme), bool(self.show_hud),
            bool(self.follow_shell), bool(self.follow_armor), tuple(sorted(self.material_color_overrides.items())), vp_w, vp_h
        )

        with self._lock:
            cached_img = self.cache.get(cache_key)

        if cached_img is not None:
            self._display_image(cached_img)
            if self.is_playing:
                self._prefetch_frame_async((index + 1) % len(self.files))
            return

        pos, data = self._get_parsed_frame(index)

        # Sub-frame temporal particle interpolation between index and index + 1
        if alpha > 0.01 and index + 1 < len(self.files):
            pos_next, data_next = self._get_parsed_frame(index + 1)
            if len(pos) == len(pos_next):
                pos = (1.0 - alpha) * pos + alpha * pos_next
                data_interp = {}
                for k, va in data.items():
                    if k.startswith("_"):
                        continue
                    vb = data_next.get(k)
                    if (
                        isinstance(va, np.ndarray) and isinstance(vb, np.ndarray)
                        and len(va) == len(vb) and k not in ("mat_id", "is_proj")
                    ):
                        data_interp[k] = (1.0 - alpha) * va + alpha * vb
                    else:
                        data_interp[k] = va
                data = data_interp

        # Ensure material checklist is populated if not yet initialized
        if not self.present_materials and "mat_id" in data and len(data["mat_id"]) > 0:
            u_mats, u_cnts = np.unique(data["mat_id"], return_counts=True)
            self._rebuild_material_checklist({int(m): int(c) for m, c in zip(u_mats, u_cnts)})

        # Update telemetry stats (skip expensive norms during interactive drag subsample)
        if subsample == 1:
            self._update_telemetry(pos, data)

        # Lock splat radius reference count to the first loaded frame so smooth surface never pops mid-playback
        if self._seq_ref_pts is None and len(pos) > 0:
            self._seq_ref_pts = len(pos)

        # Auto-Track Penetrator (Follow Shell) or Auto-Track Target (Follow Armor) pan override
        eff_pan_x = self.pan_x
        eff_pan_y = self.pan_y
        if (getattr(self, "follow_shell", False) or getattr(self, "follow_armor", False)) and len(pos) > 0:
            p_ip = data.get("is_proj")
            track_mask = None
            if p_ip is not None and len(p_ip) == len(pos):
                if getattr(self, "follow_shell", False) and np.any(p_ip > 0):
                    track_mask = (p_ip > 0)
                elif getattr(self, "follow_armor", False) and np.any(p_ip == 0):
                    dmg_a = data.get("damage")
                    if dmg_a is not None and len(dmg_a) == len(pos):
                        intact_a = (p_ip == 0) & (dmg_a < 0.70)
                        track_mask = intact_a if np.any(intact_a) else (p_ip == 0)
                    else:
                        track_mask = (p_ip == 0)
            if track_mask is not None and np.any(track_mask):
                p_cent = np.mean(pos[track_mask], axis=0)
                dom_c = np.array([self.domain_size[0] * 0.5, self.domain_size[1] * 0.5, self.domain_size[2] * 0.5], dtype=np.float32)
                dp = p_cent - dom_c
                rad_p = math.radians(self.elevation)
                rad_y = math.radians(self.azimuth)
                cp, sp = math.cos(rad_p), math.sin(rad_p)
                cy, sy = math.cos(rad_y), math.sin(rad_y)
                rx = cy * (cp * dp[0] - sp * dp[1]) + sy * dp[2]
                ry = sp * dp[0] + cp * dp[1]
                sc_px = min(vp_w, vp_h) * 0.88 * max(0.15, min(10.0, float(self.zoom)))
                eff_pan_x = -float(rx) * sc_px
                eff_pan_y = float(ry) * sc_px
        self._last_eff_pan = (float(eff_pan_x), float(eff_pan_y))

        # V9.6.0 Adaptive Interactive LOD: render fast half-res preview during drags/scrubs, full-res on settle!
        is_preview = (subsample > 1)
        ren_w = max(320, vp_w // 2) if is_preview else vp_w
        ren_h = max(200, vp_h // 2) if is_preview else vp_h
        ren_pan_x = (eff_pan_x * 0.5) if is_preview else eff_pan_x
        ren_pan_y = (eff_pan_y * 0.5) if is_preview else eff_pan_y

        # Render 3D frame via multi-core parallel rasterizer
        img = fast_render_3d_viewport(
            pos, data, visual_mode=self.visual_mode, azimuth=self.azimuth, elevation=self.elevation,
            slice_mode=self.slice_mode, plane_pos=self.plane_offset_m, invert_slice=self.invert_slice,
            thickness=self.slab_thickness_m,
            domain_size=self.domain_size, width=ren_w, height=ren_h,
            frame_idx=index+1, sim_time_us=sim_t,
            visible_materials=self.visible_materials,
            zoom=self.zoom, pan_x=ren_pan_x, pan_y=ren_pan_y,
            subsample=subsample,
            smooth_surface=self.smooth_surface,
            smooth_iters=(1 if is_preview else self.smooth_iters),
            radius_scale=self.radius_scale,
            proj_radius_scale=self.proj_radius_scale,
            spall_scale=self.spall_scale,
            hide_spall_dust=self.hide_spall_dust,
            translucent_media=(self.translucent_media and not is_preview),
            cinema_fx=(self.cinema_fx and not is_preview),
            ref_num_pts=self._seq_ref_pts,
            material_color_overrides=self.material_color_overrides or None,
            light_theme=self.light_theme,
            show_hud=self.show_hud
        ).convert("RGB")

        if subsample == 1:
            with self._lock:
                if len(self.cache) > 120:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[cache_key] = img

        self._display_image(img)
        if self.is_playing:
            self._prefetch_frame_async((index + 1) % len(self.files))

    def _display_image(self, pil_img):
        vp_w = max(400, self.lbl_viewport.winfo_width())
        vp_h = max(300, self.lbl_viewport.winfo_height())

        img_w, img_h = pil_img.size
        if img_w != vp_w or img_h != vp_h:
            scale = min(vp_w / float(img_w), vp_h / float(img_h))
            new_w = max(1, int(img_w * scale))
            new_h = max(1, int(img_h * scale))
            pil_img = pil_img.resize((new_w, new_h), Image.Resampling.BILINEAR)

        self._last_pil_img = pil_img
        if self.ruler_pts or self._probe_callout is not None:
            pil_img = pil_img.copy()
            dr = ImageDraw.Draw(pil_img)
            w_cur, h_cur = pil_img.size
            if self.ruler_pts:
                # Match render_3d_batch.py exact orthographic projection scale (px per meter)
                px_per_m = min(w_cur, h_cur) * 0.88 * max(0.15, min(10.0, float(self.zoom)))
                for (rx, ry) in self.ruler_pts:
                    dr.ellipse([rx - 5, ry - 5, rx + 5, ry + 5], outline=(0, 229, 255), fill=(255, 213, 79), width=2)
                if len(self.ruler_pts) >= 2:
                    x1, y1 = self.ruler_pts[0]
                    x2, y2 = self.ruler_pts[1]
                    dr.line([(x1, y1), (x2, y2)], fill=(0, 229, 255), width=2)
                    dist_px = math.hypot(x2 - x1, y2 - y1)
                    dist_mm = (dist_px / max(1e-6, px_per_m)) * 1000.0
                    mx, my = int((x1 + x2) / 2), int((y1 + y2) / 2) - 16
                    lbl_mm = f"{dist_mm:.1f} mm"
                    dr.rectangle([mx - 36, my - 4, mx + 44, my + 14], fill=(12, 18, 30), outline=(0, 229, 255), width=1)
                    dr.text((mx - 30, my), lbl_mm, fill=(255, 213, 79))
            if self._probe_callout is not None:
                px_c, py_c, lines_c = self._probe_callout
                dr.ellipse([px_c - 6, py_c - 6, px_c + 6, py_c + 6], outline=(255, 213, 79), width=2)
                bx = min(w_cur - 235, max(8, px_c + 12))
                box_h = 16 + 14 * len(lines_c)
                by = min(h_cur - box_h - 8, max(8, py_c - 40))
                dr.rectangle([bx, by, bx + 225, by + box_h], fill=(12, 18, 30), outline=(255, 213, 79), width=1)
                for li, ltxt in enumerate(lines_c):
                    dr.text((bx + 8, by + 6 + li * 14), ltxt, fill=((0, 229, 255) if li == 0 else (236, 239, 241)))

        tk_img = ImageTk.PhotoImage(pil_img)
        self.lbl_viewport.configure(image=tk_img)
        self.lbl_viewport.image = tk_img

    def _update_telemetry(self, pos, data):
        # V9.6.0 Zero-Lag Telemetry: skip O(N) scan when card is collapsed; prefer O(1) telemetry.csv lookup!
        if hasattr(self, "sec_stats") and getattr(self.sec_stats, "collapsed", False):
            return
        n_total = len(pos)
        tel = self._telemetry_csv_map.get(self.current_frame_idx + 1) or data.get("_tel")
        if tel is None:
            vel = data.get("velocity", np.zeros((n_total, 3), dtype=np.float32))
            if len(vel) > 0:
                v_sq = vel[:, 0] * vel[:, 0] + vel[:, 1] * vel[:, 1] + vel[:, 2] * vel[:, 2]
                max_v = float(math.sqrt(float(np.max(v_sq))))
            else:
                v_sq = np.zeros(0, dtype=np.float32)
                max_v = 0.0

            pen_mask = None
            if "is_proj" in data and len(data["is_proj"]) == n_total:
                pen_mask = np.asarray(data["is_proj"]) > 0
            elif "mat_id" in data and len(data["mat_id"]) == n_total:
                pen_lut = np.zeros(256, dtype=np.bool_)
                for pm in (1, 4, 5, 6, 7, 9, 13):
                    pen_lut[pm] = True
                pen_mask = pen_lut[np.clip(data["mat_id"], 0, 255)]

            if pen_mask is not None and np.any(pen_mask):
                avg_pen_v = float(np.mean(np.sqrt(v_sq[pen_mask])))
                avg_pen_vx = float(np.mean(vel[pen_mask, 0]))
                pen_vel_str = f"{avg_pen_v:6.1f} m/s (Vx {avg_pen_vx:+6.1f})"
            else:
                pen_vel_str = "   N/A"

            p = data.get("pressure", None)
            if p is not None and len(p) > 0:
                p_abs_max = float(np.max(np.abs(p)))
                max_p = p_abs_max / 1e9 if p_abs_max > 1e6 else p_abs_max
            else:
                max_p = 0.0

            d = data.get("damage", None)
            max_d = float(np.max(d)) if (d is not None and len(d) > 0) else 0.0

            tel = (max_v, pen_vel_str, max_p, max_d)
            data["_tel"] = tel
        else:
            max_v, pen_vel_str, max_p, max_d = tel

        if self.visible_materials is not None and "mat_id" in data and len(data["mat_id"]) == n_total:
            if len(self.visible_materials) == 0:
                n_shown = 0
            else:
                vis_lut = np.zeros(256, dtype=np.bool_)
                for m_id in self.visible_materials:
                    im = int(m_id)
                    if 0 <= im < 256:
                        vis_lut[im] = True
                n_shown = int(np.sum(vis_lut[np.clip(data["mat_id"], 0, 255)]))
            pts_str = f"{n_shown:,} / {n_total:,}"
        else:
            pts_str = f"{n_total:,}"

        stats_txt = (
            f"Particles (Shown):  {pts_str}\n"
            f"Avg Penetrator Vel: {pen_vel_str}\n"
            f"Max Velocity:       {max_v:6.1f} m/s\n"
            f"Peak Hydro Shock:   {max_p:6.2f} GPa\n"
            f"Peak Damage Metric: {max_d:6.2f}\n"
            f"Camera:             {self.azimuth:.0f}° azim, {self.elevation:.0f}° elev\n"
            f"Zoom / Pan:         {self.zoom*100:.0f}% | ({self.pan_x:+.0f}, {self.pan_y:+.0f}) px"
        )
        self.lbl_stats.config(text=stats_txt)

    # -----------------------------------------------------------------------
    # Interactive 3D Orbit, Pan, Zoom, Slider & Slicing Controls
    # -----------------------------------------------------------------------
    def _update_zoom_pan_label(self):
        if hasattr(self, "lbl_zoom_val"):
            self.lbl_zoom_val.config(
                text=f"Camera Zoom: {self.zoom*100:.0f}%  |  Pan: ({self.pan_x:+.0f}, {self.pan_y:+.0f}) px"
            )

    def set_camera(self, azim, elev):
        self.azimuth = float(azim)
        self.elevation = float(elev)
        self.scale_azim.set(self.azimuth)
        self.scale_elev.set(self.elevation)
        self.load_frame(self.current_frame_idx)

    def reset_tilt_angle(self):
        """Resets camera elevation (tilt angle) to 0° without losing azimuth or zoom."""
        self.elevation = 0.0
        self._initializing = True
        try:
            if hasattr(self, "scale_elev"):
                self.scale_elev.set(0.0)
        finally:
            self._initializing = False
        self.load_frame(self.current_frame_idx)

    def reset_zoom_only(self):
        """Resets camera zoom to 100% and centers pan offset (0, 0) without changing camera angle."""
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._initializing = True
        try:
            if hasattr(self, "scale_zoom"):
                self.scale_zoom.set(100.0)
        finally:
            self._initializing = False
        self._update_zoom_pan_label()
        self.load_frame(self.current_frame_idx)

    def reset_camera_view(self):
        """Resets camera orbit, zoom (100%), and pan (0, 0) to default center."""
        self.azimuth = 45.0
        self.elevation = 0.0
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._initializing = True
        try:
            if hasattr(self, "scale_azim"):
                self.scale_azim.set(self.azimuth)
            if hasattr(self, "scale_elev"):
                self.scale_elev.set(self.elevation)
            if hasattr(self, "scale_zoom"):
                self.scale_zoom.set(100.0)
        finally:
            self._initializing = False
        self._update_zoom_pan_label()
        self.load_frame(self.current_frame_idx)

    def _on_camera_slider(self, val=None):
        if getattr(self, "_initializing", False) or not hasattr(self, "scale_elev") or not hasattr(self, "scale_azim"):
            return
        self.azimuth = float(self.scale_azim.get())
        self.elevation = float(self.scale_elev.get())
        self._schedule_drag_render(self.current_frame_idx, subsample=self._get_drag_subsample(), auto_refine=True)

    def _on_zoom_slider(self, val=None):
        if getattr(self, "_initializing", False) or not hasattr(self, "scale_zoom"):
            return
        self.zoom = max(0.20, min(6.0, float(self.scale_zoom.get()) / 100.0))
        self._update_zoom_pan_label()
        self._schedule_drag_render(self.current_frame_idx, subsample=self._get_drag_subsample(), auto_refine=True)

    def _toggle_sidebar_zen(self):
        """V9.6.0 Zen Mode (Tab / F11): hides/shows left sidebar so the 3D canvas fills 100% of the window."""
        self.sidebar_visible = not self.sidebar_visible
        try:
            if self.sidebar_visible:
                self.main_pane.add(self.sidebar_frame, before=self.right_frame, minsize=320)
                if hasattr(self, "btn_zen"):
                    self.btn_zen.config(text="⛶ Zen")
            else:
                self.main_pane.forget(self.sidebar_frame)
                if hasattr(self, "btn_zen"):
                    self.btn_zen.config(text="☰ Panel")
        except Exception:
            pass
        self.root.after(40, lambda: self.load_frame(self.current_frame_idx))

    def _toggle_hud(self):
        """V9.6.0 HUD Toggle (H key): shows/hides top-left & top-right overlays for clean screenshots."""
        self.show_hud = not self.show_hud
        if hasattr(self, "btn_hud_toggle"):
            self.btn_hud_toggle.config(text=("HUD: ON" if self.show_hud else "HUD: OFF"))
        self.load_frame(self.current_frame_idx)

    def _toggle_translucent_quick(self):
        """V9.6.0 Translucent Hotkey (T key): toggles Gel/Glass/Water X-Ray Interior mode."""
        self.translucent_media = not self.translucent_media
        if hasattr(self, "var_translucent_media"):
            self.var_translucent_media.set(self.translucent_media)
        self.load_frame(self.current_frame_idx)

    def _on_speed_changed(self, event=None):
        if not hasattr(self, "cbo_speed"):
            return
        txt = self.cbo_speed.get().replace("x", "").strip()
        try:
            mul = float(txt)
            self.playback_fps = max(2.0, min(60.0, 15.0 * mul))
        except Exception:
            self.playback_fps = 15.0

    def _toggle_preview_director(self):
        self.preview_director = bool(self.var_preview_director.get())
        if self.preview_director and self.files:
            self.load_frame(self.current_frame_idx)

    def _toggle_probe_mode(self):
        self.probe_active = not self.probe_active
        if self.probe_active:
            self.ruler_active = False
            self.ruler_pts.clear()
            if hasattr(self, "btn_ruler"):
                self.btn_ruler.config(text="📏 Ruler: OFF")
        else:
            self._probe_callout = None
        if hasattr(self, "btn_probe"):
            self.btn_probe.config(text=("🔍 Probe: ON" if self.probe_active else "🔍 Probe: OFF"))
        if self._last_pil_img is not None:
            self._display_image(self._last_pil_img)

    def _inspect_particle_at(self, click_x, click_y):
        """V9.0.1 Click-to-Inspect Particle Probe: exact camera/slice/material parity with fast_render_3d_viewport."""
        if not self.files or self._last_pil_img is None:
            return
        pos, data = self._get_parsed_frame(self.current_frame_idx)
        if len(pos) == 0:
            return
        w_cur, h_cur = self._last_pil_img.size

        # Convert Tkinter label click coordinates into exact PIL viewport image coordinates
        lbl_w = max(w_cur, self.lbl_viewport.winfo_width())
        lbl_h = max(h_cur, self.lbl_viewport.winfo_height())
        ix_click = float(click_x) - (lbl_w - w_cur) * 0.5
        iy_click = float(click_y) - (lbl_h - h_cur) * 0.5

        # Apply exact same cross-section slice & visible_materials filter as fast_render_3d_viewport
        cx, cy, cz = self.domain_size[0] * 0.5, self.domain_size[1] * 0.5, self.domain_size[2] * 0.5
        pos_vis, data_vis = apply_cross_section_slice(
            pos, data,
            slice_mode=self.slice_mode,
            plane_pos=self.plane_offset_m,
            thickness=self.slab_thickness_m,
            invert=self.invert_slice,
            domain_center=(cx, cy, cz),
            visible_materials=self.visible_materials,
        )
        if len(pos_vis) == 0:
            return

        # Exact same camera projection as render_3d_batch.fast_render_3d_viewport (rot_cam = Ry @ Rz)
        rad_p = math.radians(self.elevation)
        rad_y = math.radians(self.azimuth)
        Rz = np.array([
            [math.cos(rad_p), -math.sin(rad_p), 0.0],
            [math.sin(rad_p),  math.cos(rad_p), 0.0],
            [0.0,              0.0,             1.0],
        ], dtype=np.float32)
        Ry = np.array([
            [ math.cos(rad_y), 0.0, math.sin(rad_y)],
            [ 0.0,             1.0, 0.0],
            [-math.sin(rad_y), 0.0, math.cos(rad_y)],
        ], dtype=np.float32)
        rot_cam = Ry @ Rz
        zoom_clamped = max(0.15, min(10.0, float(self.zoom)))
        scale = min(w_cur, h_cur) * 0.88 * zoom_clamped
        eff_px, eff_py = getattr(self, "_last_eff_pan", (float(self.pan_x), float(self.pan_y)))
        cx_s = w_cur * 0.5 + eff_px
        cy_s = h_cur * 0.5 + eff_py

        step = max(1, len(pos_vis) // 160000)
        p_sub = pos_vis[::step]
        rel = p_sub - np.array([cx, cy, cz], dtype=np.float32)
        pr = rel @ rot_cam.T
        sx = cx_s + pr[:, 0] * scale
        sy = cy_s - pr[:, 1] * scale
        d2 = (sx - ix_click) ** 2 + (sy - iy_click) ** 2
        near = np.where(d2 <= 6.0 ** 2)[0]
        if len(near) == 0:
            near = np.where(d2 <= 14.0 ** 2)[0]
        if len(near) == 0:
            best_sub = int(np.argmin(d2))
        else:
            # Pick front-most (largest depth pr[:, 2]) among visible particles right under the cursor
            best_sub = int(near[np.argmax(pr[near, 2])])
        idx_p = best_sub * step
        mid = int(data_vis["mat_id"][idx_p]) if "mat_id" in data_vis else 0
        mname = MATERIAL_NAMES.get(mid, f"Mat {mid}")
        vel = data_vis.get("velocity")
        vmag = float(np.linalg.norm(vel[idx_p])) if (vel is not None and len(vel) > idx_p) else 0.0
        vx_val = float(vel[idx_p, 0]) if (vel is not None and len(vel) > idx_p) else 0.0
        pres = data_vis.get("pressure")
        pval = float(pres[idx_p]) if (pres is not None and len(pres) > idx_p) else 0.0
        pgpa = pval * 1e-9
        tmp = data_vis.get("temperature")
        tval = float(tmp[idx_p]) if (tmp is not None and len(tmp) > idx_p) else 298.0
        dmg = data_vis.get("damage")
        dval = float(dmg[idx_p]) if (dmg is not None and len(dmg) > idx_p) else 0.0
        self._probe_callout = (
            int(round(ix_click)), int(round(iy_click)),
            [
                f"{mname[:26]}",
                f"Vel:  {vmag:7.1f} m/s",
                f"Vx:   {vx_val:+7.1f} m/s",
                f"Pres: {pgpa:+7.2f} GPa",
                f"Temp: {tval:7.0f} K",
                f"Dmg:  {dval*100:6.1f} %",
            ]
        )
        self._display_image(self._last_pil_img)

    def _toggle_ruler_mode(self):
        self.ruler_active = not self.ruler_active
        self.ruler_pts.clear()
        if self.ruler_active:
            self.probe_active = False
            self._probe_callout = None
            if hasattr(self, "btn_probe"):
                self.btn_probe.config(text="🔍 Probe: OFF")
        if hasattr(self, "btn_ruler"):
            self.btn_ruler.config(text=("📏 Ruler: ON" if self.ruler_active else "📏 Ruler: OFF"))
        if self._last_pil_img is not None:
            self._display_image(self._last_pil_img)

    def _add_director_keyframe_current(self, transition="smooth"):
        """Captures current frame + camera/slice/colormap state as a Director Mode keyframe."""
        f_num = int(self.current_frame_idx) + 1
        kf = {
            "frame": f_num,
            "azimuth": round(float(self.azimuth), 1),
            "elevation": round(float(self.elevation), 1),
            "zoom": round(float(self.zoom), 2),
            "pan_x": round(float(self.pan_x), 1),
            "pan_y": round(float(self.pan_y), 1),
            "slice_mode": str(self.slice_mode),
            "plane_pos": round(float(self.plane_offset_m), 4),
            "visual_mode": str(self.visual_mode),
            "smooth_surface": bool(self.smooth_surface),
            "transition": str(transition),
        }
        # Replace existing keyframe at the same frame index, otherwise append & sort
        self.camera_keyframes = [k for k in self.camera_keyframes if int(k.get("frame", -1)) != f_num]
        self.camera_keyframes.append(kf)
        self.camera_keyframes.sort(key=lambda k: int(k.get("frame", 1)))
        if hasattr(self, "btn_add_kf"):
            self.btn_add_kf.config(text=f"📌 + KF ({len(self.camera_keyframes)})")
        self._redraw_timeline_markers()

    def _on_mouse_down(self, event):
        if self.probe_active:
            self._inspect_particle_at(event.x, event.y)
            return
        if self.ruler_active:
            if len(self.ruler_pts) >= 2:
                self.ruler_pts.clear()
            self.ruler_pts.append((int(event.x), int(event.y)))
            if self._last_pil_img is not None:
                self._display_image(self._last_pil_img)
            return
        ctrl_held = (event.state & 0x0004) != 0
        self.mouse_drag["active"] = True
        self.mouse_drag["x"] = event.x
        self.mouse_drag["y"] = event.y
        self.mouse_drag["mode"] = "pan" if ctrl_held else "orbit"

    def _on_pan_down(self, event):
        self.mouse_drag["active"] = True
        self.mouse_drag["x"] = event.x
        self.mouse_drag["y"] = event.y
        self.mouse_drag["mode"] = "pan"

    def _on_mouse_drag(self, event):
        if not self.mouse_drag["active"]:
            return
        dx = event.x - self.mouse_drag["x"]
        dy = event.y - self.mouse_drag["y"]

        self.mouse_drag["x"] = event.x
        self.mouse_drag["y"] = event.y

        ctrl_held = (event.state & 0x0004) != 0
        if self.mouse_drag.get("mode") == "pan" or ctrl_held:
            self.pan_x += dx
            self.pan_y += dy
            self._update_zoom_pan_label()
            self._schedule_drag_render(self.current_frame_idx, subsample=self._get_drag_subsample())
            return

        # Orbit sensitivity
        self.azimuth = (self.azimuth - dx * 0.6) % 360.0
        self.elevation = max(-89.0, min(89.0, self.elevation + dy * 0.5))

        self._initializing = True
        try:
            self.scale_azim.set(self.azimuth)
            self.scale_elev.set(self.elevation)
        finally:
            self._initializing = False
        self._schedule_drag_render(self.current_frame_idx, subsample=self._get_drag_subsample())

    def _on_pan_drag(self, event):
        if not self.mouse_drag["active"]:
            return
        dx = event.x - self.mouse_drag["x"]
        dy = event.y - self.mouse_drag["y"]

        self.mouse_drag["x"] = event.x
        self.mouse_drag["y"] = event.y

        self.pan_x += dx
        self.pan_y += dy
        self._update_zoom_pan_label()
        self._schedule_drag_render(self.current_frame_idx, subsample=self._get_drag_subsample())

    def _on_mouse_up(self, event):
        was_active = self.mouse_drag.get("active", False)
        self.mouse_drag["active"] = False
        if getattr(self, "_pending_drag_job", None) is not None:
            try:
                self.root.after_cancel(self._pending_drag_job)
            except Exception:
                pass
            self._pending_drag_job = None
            self._pending_drag_args = None
        if was_active:
            # Re-render in full native resolution when drag finishes
            self.load_frame(self.current_frame_idx, subsample=1)

    def _on_ctrl_mouse_wheel(self, event):
        """Ctrl + Scroll zooms the 3D camera in or out."""
        factor = 1.15 if event.delta > 0 else (1.0 / 1.15)
        self.zoom = max(0.20, min(6.0, self.zoom * factor))
        if hasattr(self, "scale_zoom"):
            self._initializing = True
            try:
                self.scale_zoom.set(min(400.0, max(25.0, self.zoom * 100.0)))
            finally:
                self._initializing = False
        self._update_zoom_pan_label()
        self._schedule_drag_render(self.current_frame_idx, subsample=self._get_drag_subsample(), auto_refine=True)
        return "break"

    def _on_mouse_wheel(self, event):
        """Ctrl + Scroll zooms the camera; normal Scroll steps the timeline up or down by one frame."""
        if (event.state & 0x0004) != 0:
            return self._on_ctrl_mouse_wheel(event)

        if not self.files:
            return
        if self.is_playing:
            self.toggle_play()

        # On Windows, event.delta is positive (+120) for scroll up, negative (-120) for scroll down
        if event.delta > 0:
            self.step_frame(1)
        elif event.delta < 0:
            self.step_frame(-1)

    def _on_slider_scrub(self, val):
        if getattr(self, "_initializing", False):
            return
        idx = int(float(val))
        if idx != self.current_frame_idx:
            self._schedule_drag_render(idx, subsample=self._get_drag_subsample(), auto_refine=True)

    def step_frame(self, delta):
        self.load_frame(self.current_frame_idx + delta)

    def set_slice_preset(self, preset_name):
        self.slice_mode = preset_name
        if preset_name == "side":
            self.cbo_slice.current(1)
            self.azimuth = 35.0
            self.elevation = 15.0
        elif preset_name == "top":
            self.cbo_slice.current(2)
            self.azimuth = 30.0
            self.elevation = 65.0
        elif preset_name == "quarter":
            self.cbo_slice.current(3)
            self.azimuth = 45.0
            self.elevation = 28.0
        elif preset_name == "slab":
            self.cbo_slice.current(4)
            self.azimuth = 0.0
            self.elevation = 0.0
        elif preset_name == "axial":
            self.cbo_slice.current(5)
            self.azimuth = 90.0
            self.elevation = 0.0
        else:
            self.cbo_slice.current(0)
            self.azimuth = 45.0
            self.elevation = 0.0

        if hasattr(self, "scale_azim"):
            self.scale_azim.set(self.azimuth)
        if hasattr(self, "scale_elev"):
            self.scale_elev.set(self.elevation)

        self.load_frame(self.current_frame_idx)

    def _on_slice_mode_changed(self, event=None):
        raw = self.cbo_slice.get().lower()
        if "side" in raw or "tunnel" in raw or "xz" in raw:
            self.slice_mode = "side"
        elif "top" in raw or "cavity" in raw or "xy" in raw:
            self.slice_mode = "top"
        elif "quarter" in raw or "wedge" in raw or "90" in raw:
            self.slice_mode = "quarter"
        elif "slab" in raw or "2d" in raw:
            self.slice_mode = "slab"
        elif "axial" in raw or "crater" in raw or "yz" in raw:
            self.slice_mode = "axial"
        else:
            self.slice_mode = "none"

        self.load_frame(self.current_frame_idx)

    def _on_slice_slider(self, val=None):
        if getattr(self, "_initializing", False) or not hasattr(self, "scale_plane") or not hasattr(self, "var_invert"):
            return
        offset_val = float(self.scale_plane.get())
        self.plane_offset_m = offset_val / 1000.0
        if hasattr(self, "lbl_plane_val"):
            self.lbl_plane_val.config(text=f"Plane Offset Position: {offset_val:+.0f} mm")
        self.invert_slice = bool(self.var_invert.get())
        self.load_frame(self.current_frame_idx)

    def _on_slab_slider(self, val=None):
        if getattr(self, "_initializing", False) or not hasattr(self, "scale_slab"):
            return
        thk_val = float(self.scale_slab.get())
        self.slab_thickness_m = thk_val / 1000.0
        if hasattr(self, "lbl_slab_val"):
            self.lbl_slab_val.config(text=f"Slab Thickness: {thk_val:.0f} mm")
        self.load_frame(self.current_frame_idx)

    def _on_colormap_changed(self, event=None):
        idx = self.cbo_color.current()
        modes = list(VISUAL_MODES.keys())
        if 0 <= idx < len(modes):
            self.visual_mode = modes[idx]
            self.load_frame(self.current_frame_idx)

    def _apply_visual_preset(self, preset_key):
        """V8.19 1-Click Visual Look Presets: instantly configures mode, surface fusion, and Cinema FX."""
        presets = {
            "studio_metal": dict(visual_mode="mat_id", smooth_surface=True, cinema_fx=True, radius_scale=0.80, proj_radius_scale=0.20, spall_scale=0.38, smooth_iters=3),
            "thermal_stress": dict(visual_mode="temperature", smooth_surface=True, cinema_fx=False, radius_scale=0.80, proj_radius_scale=0.25, spall_scale=0.45, smooth_iters=2),
            "xray_damage": dict(visual_mode="damage", smooth_surface=False, cinema_fx=False, radius_scale=0.90, proj_radius_scale=0.20, spall_scale=0.50, smooth_iters=2),
            "clean_raw": dict(visual_mode="mat_id", smooth_surface=False, cinema_fx=False, radius_scale=1.00, proj_radius_scale=0.20, spall_scale=0.45, smooth_iters=2),
        }
        p = presets.get(preset_key)
        if not p:
            return
        self._initializing = True
        try:
            self.visual_mode = p["visual_mode"]
            self.smooth_surface = p["smooth_surface"]
            self.cinema_fx = p["cinema_fx"]
            self.radius_scale = p["radius_scale"]
            self.proj_radius_scale = p["proj_radius_scale"]
            self.spall_scale = p["spall_scale"]
            self.smooth_iters = p["smooth_iters"]

            modes = list(VISUAL_MODES.keys())
            if self.visual_mode in modes and hasattr(self, "cbo_color"):
                self.cbo_color.current(modes.index(self.visual_mode))
            if hasattr(self, "var_smooth_surface"):
                self.var_smooth_surface.set(self.smooth_surface)
            if hasattr(self, "btn_smooth_toggle"):
                self.btn_smooth_toggle.config(text=("✨ Solid Plate/Shell" if self.smooth_surface else "⚪ Raw Particles"))
            if hasattr(self, "btn_cinema_toggle"):
                self.btn_cinema_toggle.config(text=("🎬 Cinema FX: ON" if self.cinema_fx else "🎬 Cinema FX: OFF"))
            if hasattr(self, "scale_smooth_iters"):
                self.scale_smooth_iters.set(self.smooth_iters)
                self.lbl_smooth_iters.config(text=f"Surface Smoothing Passes: {self.smooth_iters}")
            if hasattr(self, "scale_radius_scale"):
                self.scale_radius_scale.set(int(round(self.radius_scale * 100)))
                self.lbl_radius_scale.config(text=f"Armor Fusion Overlap: {int(round(self.radius_scale*100))}%")
            if hasattr(self, "scale_proj_radius_scale"):
                self.scale_proj_radius_scale.set(int(round(self.proj_radius_scale * 100)))
                self.lbl_proj_radius_scale.config(text=f"Shell Fusion Overlap: {int(round(self.proj_radius_scale*100))}%")
            if hasattr(self, "scale_spall_scale"):
                self.scale_spall_scale.set(int(round(self.spall_scale * 100)))
                self.lbl_spall_scale.config(text=f"Broken Spall Size: {int(round(self.spall_scale*100))}%")
        finally:
            self._initializing = False
        self.load_frame(self.current_frame_idx)

    # -----------------------------------------------------------------------
    # Non-Blocking Startup, Run Archiving, Camera Bookmarks & Penetration Verdict
    # -----------------------------------------------------------------------
    def _start_nonblocking_initial_load(self):
        """Renders Frame 1 on a background worker thread so Numba JIT compiles never freeze the UI."""
        if not self.files:
            return
        vp_w = max(400, self.lbl_viewport.winfo_width())
        vp_h = max(300, self.lbl_viewport.winfo_height())
        try:
            self.lbl_viewport.config(
                text="⏳ Loading Frame 1 / Warming 3D Renderer...\n(First launch after an update may take ~20s to cache)",
                fg="#00E5FF", font=("Segoe UI", 11, "bold")
            )
        except Exception:
            pass

        def _bg_worker():
            try:
                pos, data = self._get_parsed_frame(0)
                if self._seq_ref_pts is None and len(pos) > 0:
                    self._seq_ref_pts = len(pos)
                sim_t = self.dt_us
                img = fast_render_3d_viewport(
                    pos, data, visual_mode=self.visual_mode, azimuth=self.azimuth, elevation=self.elevation,
                    slice_mode=self.slice_mode, plane_pos=self.plane_offset_m, invert_slice=self.invert_slice,
                    thickness=self.slab_thickness_m,
                    domain_size=self.domain_size, width=vp_w, height=vp_h,
                    frame_idx=1, sim_time_us=sim_t,
                    visible_materials=self.visible_materials,
                    zoom=self.zoom, pan_x=self.pan_x, pan_y=self.pan_y,
                    subsample=1,
                    smooth_surface=self.smooth_surface,
                    smooth_iters=self.smooth_iters,
                    radius_scale=self.radius_scale,
                    proj_radius_scale=self.proj_radius_scale,
                    spall_scale=self.spall_scale,
                    hide_spall_dust=self.hide_spall_dust,
                    translucent_media=self.translucent_media,
                    cinema_fx=self.cinema_fx,
                    ref_num_pts=self._seq_ref_pts,
                    material_color_overrides=self.material_color_overrides or None,
                    light_theme=self.light_theme
                ).convert("RGB")
                cache_key = (
                    0, 0.0, self.visual_mode, round(self.azimuth, 1), round(self.elevation, 1),
                    self.slice_mode, round(self.plane_offset_m, 3), round(self.slab_thickness_m, 3),
                    self.invert_slice, self.visible_materials,
                    round(self.zoom, 2), round(self.pan_x, 1), round(self.pan_y, 1), 1,
                    self.smooth_surface, self.smooth_iters, round(self.radius_scale, 2),
                    round(self.proj_radius_scale, 2), round(self.spall_scale, 2), bool(self.hide_spall_dust),
                    bool(self.translucent_media), self.cinema_fx, bool(self.light_theme),
                    bool(self.follow_shell), bool(self.follow_armor), tuple(sorted(self.material_color_overrides.items())), vp_w, vp_h
                )
                with self._lock:
                    self.cache[cache_key] = img
                def _finish():
                    try:
                        self.lbl_viewport.config(text="")
                        self.load_frame(0)
                    except Exception:
                        pass
                self.root.after(0, _finish)
            except Exception:
                self.root.after(0, lambda: self.load_frame(0))

        threading.Thread(target=_bg_worker, daemon=True).start()

    def _archive_current_run(self):
        """Copies the current logs directory and armor_config_3d.json into a named folder under runs/."""
        if not self.files:
            messagebox.showwarning("No Data", "No simulation frames to archive!")
            return
        name = simpledialog.askstring(
            "Archive Simulation Run",
            "Enter a label for this archived run (e.g., m829a3_vs_k5):",
            parent=self.root
        )
        if not name:
            return
        safe_name = re.sub(r"[^A-Za-z0-9_\-]+", "_", name.strip()).strip("_") or "run"
        stamp = time.strftime("%Y%m%d_%H%M%S")
        base_dir = os.path.dirname(os.path.abspath(__file__))
        dest_dir = os.path.join(base_dir, "runs", f"{stamp}_{safe_name}")
        try:
            os.makedirs(dest_dir, exist_ok=True)
            for fp in self.files:
                shutil.copy2(fp, os.path.join(dest_dir, os.path.basename(fp)))
            for extra in ("telemetry.csv", "armor_config_3d.json"):
                src_extra = os.path.join(self.dir_path, extra)
                if not os.path.exists(src_extra) and extra == "armor_config_3d.json":
                    src_extra = os.path.join(base_dir, extra)
                if os.path.exists(src_extra):
                    shutil.copy2(src_extra, os.path.join(dest_dir, extra))
            self._refresh_runs_dropdown()
            messagebox.showinfo("Run Archived", f"Archived {len(self.files)} frames to:\n{dest_dir}")
        except Exception as e:
            messagebox.showerror("Archive Error", f"Failed to archive run:\n{e}")

    def _refresh_runs_dropdown(self):
        """Scans logs_3d + runs/ folders and populates the 1-click Run Switcher dropdown."""
        if not hasattr(self, "cbo_run_switch"):
            return
        base_dir = os.path.dirname(os.path.abspath(__file__))
        latest_dir = os.path.join(base_dir, "logs_3d")
        runs_dir = os.path.join(base_dir, "runs")
        self._run_switch_map = {}
        labels = []
        if os.path.isdir(latest_dir):
            lbl = "logs_3d (Latest)"
            labels.append(lbl)
            self._run_switch_map[lbl] = latest_dir
        if os.path.isdir(runs_dir):
            subdirs = sorted(
                [d for d in os.listdir(runs_dir) if os.path.isdir(os.path.join(runs_dir, d))],
                reverse=True
            )
            for d in subdirs:
                labels.append(d)
                self._run_switch_map[d] = os.path.join(runs_dir, d)
        self.cbo_run_switch["values"] = labels
        cur_abs = os.path.abspath(self.dir_path)
        matched = next((k for k, v in self._run_switch_map.items() if os.path.abspath(v) == cur_abs), None)
        if matched:
            self.cbo_run_switch.set(matched)
        elif labels:
            self.cbo_run_switch.set(labels[0])

    def _on_run_switched(self, event=None):
        sel = self.cbo_run_switch.get()
        target_dir = self._run_switch_map.get(sel)
        if target_dir and os.path.isdir(target_dir):
            self.is_playing = False
            if hasattr(self, "btn_play"):
                self.btn_play.config(text="▶ Play")
            self.dir_path = target_dir
            self.lbl_dir.config(text=os.path.abspath(self.dir_path))
            self._scan_directory()
            if self.files:
                self.scale_frame.set(0)
                self.load_frame(0)
            else:
                self.lbl_current_frame.config(text="Frame 0000 / 0000 (0.0 µs)")

    def _load_camera_bookmarks(self):
        try:
            if os.path.exists(self._bookmarks_file):
                with open(self._bookmarks_file, "r", encoding="utf-8") as f:
                    return json.load(f)
        except Exception:
            pass
        return {}

    def _save_camera_bookmark(self, slot):
        self.camera_bookmarks[str(slot)] = {
            "azimuth": round(self.azimuth, 1),
            "elevation": round(self.elevation, 1),
            "zoom": round(self.zoom, 2),
            "pan_x": round(self.pan_x, 1),
            "pan_y": round(self.pan_y, 1),
        }
        try:
            with open(self._bookmarks_file, "w", encoding="utf-8") as f:
                json.dump(self.camera_bookmarks, f, indent=2)
        except Exception:
            pass

    def _load_camera_bookmark(self, slot, silent=False):
        bm = self.camera_bookmarks.get(str(slot))
        if not bm:
            if not silent:
                messagebox.showinfo("Empty Slot", f"Camera bookmark ★{slot} is empty. Click 💾{slot} to save the current view.")
            return
        self.azimuth = float(bm.get("azimuth", 45.0))
        self.elevation = float(bm.get("elevation", 0.0))
        self.zoom = float(bm.get("zoom", 1.0))
        self.pan_x = float(bm.get("pan_x", 0.0))
        self.pan_y = float(bm.get("pan_y", 0.0))
        self._initializing = True
        try:
            if hasattr(self, "scale_azim"):
                self.scale_azim.set(self.azimuth)
            if hasattr(self, "scale_elev"):
                self.scale_elev.set(self.elevation)
            if hasattr(self, "scale_zoom"):
                self.scale_zoom.set(self.zoom * 100.0)
            self._update_zoom_pan_label()
        finally:
            self._initializing = False
        self.load_frame(self.current_frame_idx)

    def _on_follow_shell_toggled(self):
        self.follow_shell = bool(self.var_follow_shell.get())
        if self.follow_shell and getattr(self, "follow_armor", False):
            self.follow_armor = False
            if hasattr(self, "var_follow_armor"):
                self.var_follow_armor.set(False)
        self.load_frame(self.current_frame_idx)

    def _on_follow_armor_toggled(self):
        self.follow_armor = bool(self.var_follow_armor.get())
        if self.follow_armor and getattr(self, "follow_shell", False):
            self.follow_shell = False
            if hasattr(self, "var_follow_shell"):
                self.var_follow_shell.set(False)
        self.load_frame(self.current_frame_idx)

    def save_quick_snapshot(self):
        """V8.24 Saves a crisp PNG screenshot of the current 3D viewport to scratch/."""
        if self._last_pil_img is None:
            messagebox.showwarning("No Frame", "Load a frame first to take a snapshot.")
            return
        base_dir = os.path.dirname(os.path.abspath(__file__))
        out_dir = os.path.join(base_dir, "scratch")
        os.makedirs(out_dir, exist_ok=True)
        fname = f"snap_f{self.current_frame_idx+1:04d}_{time.strftime('%H%M%S')}.png"
        out_p = os.path.join(out_dir, fname)
        try:
            self._last_pil_img.save(out_p)
            messagebox.showinfo("Snapshot Saved", f"Viewport snapshot saved to:\n{out_p}")
        except Exception as e:
            messagebox.showerror("Snapshot Error", f"Failed to save snapshot:\n{e}")

    def open_verdict_report(self):
        """Computes an automatic terminal ballistics penetration verdict & post-impact report."""
        if not self.files:
            messagebox.showwarning("No Data", "Load a simulation sequence first.")
            return
        try:
            pos0, d0 = self._get_parsed_frame(0)
            pos1, d1 = self._get_parsed_frame(len(self.files) - 1)
            ip0 = d0.get("is_proj")
            ip1 = d1.get("is_proj")
            if ip0 is None or ip1 is None or not np.any(ip0 > 0) or not np.any(ip0 == 0):
                messagebox.showinfo("Verdict Unavailable", "This log does not contain both armor and projectile tags (`is_proj`).")
                return

            t_pos0 = pos0[ip0 == 0]
            p_pos0 = pos0[ip0 > 0]
            p_vel0 = d0.get("velocity", np.zeros_like(pos0))[ip0 > 0]
            p_pos1 = pos1[ip1 > 0]
            p_vel1 = d1.get("velocity", np.zeros_like(pos1))[ip1 > 0]
            p_dmg1 = d1.get("damage", np.zeros(len(pos1)))[ip1 > 0]
            t_dmg1 = d1.get("damage", np.zeros(len(pos1)))[ip1 == 0]

            # Armor front/back X along initial projectile centerline
            y_ray = float(np.mean(p_pos0[:, 1]))
            z_ray = float(np.mean(p_pos0[:, 2]))
            near_ray = (np.abs(t_pos0[:, 1] - y_ray) < 0.020) & (np.abs(t_pos0[:, 2] - z_ray) < 0.020)
            if np.any(near_ray):
                front_x = float(np.min(t_pos0[near_ray, 0]))
                back_x = float(np.max(t_pos0[near_ray, 0]))
            else:
                front_x = float(np.min(t_pos0[:, 0]))
                back_x = float(np.max(t_pos0[:, 0]))
            los_mm = max(1.0, (back_x - front_x) * 1000.0)

            v0_ms = float(np.mean(np.linalg.norm(p_vel0, axis=1))) if len(p_vel0) > 0 else 0.0
            v1_ms = float(np.mean(np.linalg.norm(p_vel1, axis=1))) if len(p_vel1) > 0 else 0.0
            vx1_ms = float(np.mean(p_vel1[:, 0])) if len(p_vel1) > 0 else 0.0
            vy1_ms = float(np.mean(p_vel1[:, 1])) if len(p_vel1) > 0 else 0.0
            intact_pct = 100.0 * float(np.mean(p_dmg1 < 0.70)) if len(p_dmg1) > 0 else 0.0

            max_pen_x = float(np.percentile(p_pos1[:, 0], 95)) if len(p_pos1) > 0 else front_x
            pen_mm = max(0.0, (max_pen_x - front_x) * 1000.0)
            past_back_pct = 100.0 * float(np.mean(p_pos1[:, 0] > back_x)) if len(p_pos1) > 0 else 0.0
            spall_cnt = int(np.sum(t_dmg1 > 0.70))
            deflection_deg = math.degrees(math.atan2(abs(vy1_ms), max(1.0, abs(vx1_ms))))

            # V8.21 Behind-Armor Spall Cone & Lethality Analytics
            t_pos1 = pos1[ip1 == 0]
            t_vel1 = d1.get("velocity", np.zeros_like(pos1))[ip1 == 0]
            behind_t = t_pos1[:, 0] > (back_x + 0.015)
            behind_p = p_pos1[:, 0] > (back_x + 0.015)
            bt_spd = np.linalg.norm(t_vel1[behind_t], axis=1) if np.any(behind_t) else np.zeros(0)
            bp_spd = np.linalg.norm(p_vel1[behind_p], axis=1) if np.any(behind_p) else np.zeros(0)
            lethal_frags = int(np.sum(bt_spd > 250.0)) + int(np.sum(bp_spd > 250.0))
            if np.any(behind_t) and np.any(bt_spd > 150.0):
                bv = t_vel1[behind_t][bt_spd > 150.0]
                radial_v = np.sqrt(bv[:, 1] ** 2 + bv[:, 2] ** 2)
                cone_angles = np.degrees(np.arctan2(radial_v, np.maximum(1.0, np.abs(bv[:, 0]))))
                spall_cone_deg = float(np.percentile(cone_angles, 90))
            else:
                spall_cone_deg = 0.0
            ke_retained_pct = ((v1_ms / v0_ms) ** 2 * 100.0) if v0_ms > 1.0 else 0.0
            ke_absorbed_pct = max(0.0, 100.0 - ke_retained_pct)

            if past_back_pct >= 8.0 or pen_mm >= los_mm * 0.98:
                verdict = "✅ FULL PERFORATION"
                v_col = "#00E676"
            elif deflection_deg >= 28.0 and pen_mm < los_mm * 0.35 and v1_ms > v0_ms * 0.25:
                verdict = "↗️ OBLIQUE RICOCHET"
                v_col = "#FFB300"
            elif intact_pct < 25.0 and pen_mm < los_mm * 0.45:
                verdict = "💥 SHATTERED / DEFEATED"
                v_col = "#FF5252"
            else:
                verdict = "⚠️ PARTIAL PENETRATION"
                v_col = "#40C4FF"

            dlg = tk.Toplevel(self.root)
            dlg.title("📊 Terminal Ballistics Verdict & Spall Lethality Report")
            dlg.geometry("500x390")
            dlg.configure(bg="#111722")
            dlg.transient(self.root)

            tk.Label(dlg, text=verdict, font=("Segoe UI", 14, "bold"), fg=v_col, bg="#111722").pack(pady=(14, 6))
            body = (
                f"Armor LOS Thickness (at ray):    {los_mm:6.1f} mm\n"
                f"Achieved Penetration Depth:      {pen_mm:6.1f} mm ({min(100.0, 100.0*pen_mm/los_mm):.0f}% LOS)\n"
                f"Core Mass Past Rear Face:        {past_back_pct:6.1f} %\n"
                f"Initial -> Residual Velocity:    {v0_ms:6.0f} -> {v1_ms:6.0f} m/s\n"
                f"Final Velocity Vector (Vx,Vy):   ({vx1_ms:+.0f}, {vy1_ms:+.0f}) m/s  (Defl {deflection_deg:.1f}°)\n"
                f"Energy Absorbed by Armor:        {ke_absorbed_pct:6.1f} %\n"
                f"Retained Intact Core Mass:       {intact_pct:6.1f} %\n"
                f"Behind-Armor Spall Cone (90%):   {spall_cone_deg:6.1f} deg half-angle\n"
                f"Lethal Behind-Armor Frags:       {lethal_frags:,} pts (v > 250 m/s)\n"
                f"Total Fractured Target Pts:      {spall_cnt:,} particles\n"
                f"Frames Analyzed:                 1 -> {len(self.files)} ({len(self.files)*self.dt_us:.0f} µs)"
            )
            tk.Label(
                dlg, text=body, font=("Consolas", 9), fg="#ECEFF1", bg="#161F30",
                justify=tk.LEFT, padx=14, pady=12, relief="solid", bd=1
            ).pack(fill=tk.BOTH, expand=True, padx=16, pady=(4, 12))
            ttk.Button(dlg, text="Close", command=dlg.destroy).pack(pady=(0, 14))
        except Exception as e:
            messagebox.showerror("Verdict Error", f"Could not compute ballistics verdict:\n{e}")

    # -----------------------------------------------------------------------
    # Continuous Animation Playback (Self-Pacing, Zero Queue Flood)
    # -----------------------------------------------------------------------
    def toggle_play(self):
        if self.is_playing:
            self.is_playing = False
            if getattr(self, "_play_after_id", None) is not None:
                try:
                    self.root.after_cancel(self._play_after_id)
                except Exception:
                    pass
                self._play_after_id = None
            self.btn_play.config(text="▶ Play", style="Action.TButton")
        else:
            self.is_playing = True
            self._play_sub_i = 0
            self.btn_play.config(text="⏸ Pause", style="Action.TButton")
            self._play_tick()

    def _play_tick(self):
        self._play_after_id = None
        if not self.is_playing or not self.files:
            return
        t0 = time.perf_counter()
        sub_steps = 2 if self.temporal_interp else 1
        s_i = getattr(self, "_play_sub_i", 0) % sub_steps
        alpha = float(s_i) / float(sub_steps)
        curr_idx = self.current_frame_idx
        if s_i == 0:
            if getattr(self, "ping_pong", False) and len(self.files) > 1:
                nxt = self.current_frame_idx + self._play_dir
                if nxt >= len(self.files):
                    self._play_dir = -1
                    nxt = len(self.files) - 2
                elif nxt < 0:
                    self._play_dir = 1
                    nxt = 1
                curr_idx = nxt
            else:
                curr_idx = (self.current_frame_idx + 1) % len(self.files)
        self._play_sub_i = (s_i + 1) % sub_steps

        self.load_frame(curr_idx, subsample=1, alpha=alpha)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        target_ms = 1000.0 / max(1.0, float(self.playback_fps * sub_steps))
        delay_ms = max(1, int(round(target_ms - elapsed_ms)))
        if self.is_playing:
            self._play_after_id = self.root.after(delay_ms, self._play_tick)

    def open_ballistics_plot(self):
        """
        Non-blocking Velocity & Peak Shock Pressure plotter.
        Fast-path reads `telemetry.csv` in <5 ms; legacy runs without CSV scan `.npz` files
        on a background thread and embed Matplotlib cleanly via FigureCanvasTkAgg (zero UI freeze!).
        """
        if not self.files:
            messagebox.showwarning("No Data", "No simulation frames loaded to plot!")
            return
        try:
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        except Exception as e:
            messagebox.showerror("Plot Error", f"Matplotlib Tk backend unavailable: {e}")
            return

        dlg = tk.Toplevel(self.root)
        dlg.title("📈 Terminal Ballistics Velocity & Shock Pressure Telemetry")
        dlg.geometry("880x600")
        dlg.configure(bg="#0B0F17")
        dlg.transient(self.root)

        lbl_loading = tk.Label(
            dlg, text="⏳ Loading ballistics telemetry...", font=("Segoe UI", 11, "bold"),
            fg="#00E5FF", bg="#0B0F17"
        )
        lbl_loading.pack(expand=True)

        def _render_plot(times_us, v_pen_list, p_max_list, source_tag):
            if not dlg.winfo_exists():
                return
            lbl_loading.destroy()
            if not times_us:
                tk.Label(dlg, text="No telemetry data available.", fg="#FF5252", bg="#0B0F17", font=("Segoe UI", 10)).pack(expand=True)
                return

            fig = Figure(figsize=(8.6, 5.4), dpi=100)
            fig.patch.set_facecolor("#0B0F17")
            ax1 = fig.add_subplot(211)
            ax2 = fig.add_subplot(212, sharex=ax1)
            for ax in (ax1, ax2):
                ax.set_facecolor("#111722")
                ax.tick_params(colors="#B0BEC5")
                ax.grid(True, color="#263238", linestyle="--", alpha=0.6)
                for sp in ax.spines.values():
                    sp.set_color("#37474F")

            v0 = v_pen_list[0] if v_pen_list else 0.0
            vf = v_pen_list[-1] if v_pen_list else 0.0
            ke_ret = ((vf / v0) ** 2 * 100.0) if v0 > 1.0 else 0.0
            base_lbl = os.path.basename(os.path.abspath(self.dir_path))
            ax1.plot(times_us, v_pen_list, color="#00E5FF", linewidth=2.2, marker="o", markersize=3, label=base_lbl)
            ax1.set_ylabel("Avg Penetrator Vel (m/s)", color="#ECEFF1", fontweight="bold")
            ax1.set_title(
                f"Terminal Ballistics Telemetry ({source_tag})  |  V0 = {v0:.0f} -> Vf = {vf:.0f} m/s  ({ke_ret:.1f}% KE Retained)",
                color="#00E5FF", fontweight="bold", fontsize=10
            )

            ax2.plot(times_us, p_max_list, color="#FFB300", linewidth=2.2, marker="o", markersize=3, label=base_lbl)
            ax2.set_xlabel("Simulation Time (µs)", color="#ECEFF1", fontweight="bold")
            ax2.set_ylabel("Peak Shock Pressure (GPa)", color="#ECEFF1", fontweight="bold")
            fig.tight_layout()

            # V8.21 Multi-Run Telemetry Overlay Bar
            ov_bar = tk.Frame(dlg, bg="#161F30", padx=8, pady=4)
            ov_bar.pack(side=tk.TOP, fill=tk.X)
            tk.Label(ov_bar, text="Overlay Run:", fg="#90A4AE", bg="#161F30", font=("Segoe UI", 8, "bold")).pack(side=tk.LEFT, padx=(0, 6))
            base_dir_p = os.path.dirname(os.path.abspath(__file__))
            ov_map = {}
            if os.path.isdir(os.path.join(base_dir_p, "runs")):
                for d_n in sorted(os.listdir(os.path.join(base_dir_p, "runs")), reverse=True):
                    p_csv = os.path.join(base_dir_p, "runs", d_n, "telemetry.csv")
                    if os.path.exists(p_csv):
                        ov_map[d_n] = p_csv
            cbo_ov = ttk.Combobox(ov_bar, state="readonly", values=list(ov_map.keys()), width=36)
            if ov_map:
                cbo_ov.current(0)
            cbo_ov.pack(side=tk.LEFT, padx=4)
            ov_colors = ["#00E676", "#FF5252", "#E040FB", "#40C4FF", "#FFD740"]
            ov_idx = [0]

            canvas = FigureCanvasTkAgg(fig, master=dlg)
            canvas.draw()

            def _add_overlay():
                sel_k = cbo_ov.get()
                csv_p = ov_map.get(sel_k)
                if not csv_p or not os.path.exists(csv_p):
                    return
                ot, ov, op = [], [], []
                try:
                    with open(csv_p, "r", encoding="utf-8") as cf2:
                        h2 = cf2.readline().strip().split(",")
                        it2 = h2.index("time_us") if "time_us" in h2 else 1
                        iv2 = h2.index("v_pen_ms") if "v_pen_ms" in h2 else 2
                        ip2 = h2.index("p_max_gpa") if "p_max_gpa" in h2 else 6
                        for l2 in cf2:
                            ps2 = [x.strip() for x in l2.strip().split(",")]
                            if len(ps2) > max(it2, iv2, ip2):
                                ot.append(float(ps2[it2]))
                                ov.append(float(ps2[iv2]))
                                op.append(float(ps2[ip2]))
                    if ot:
                        col_i = ov_colors[ov_idx[0] % len(ov_colors)]
                        ov_idx[0] += 1
                        ax1.plot(ot, ov, color=col_i, linewidth=1.9, linestyle="--", label=sel_k[:28])
                        ax2.plot(ot, op, color=col_i, linewidth=1.9, linestyle="--", label=sel_k[:28])
                        ax1.legend(facecolor="#161F30", edgecolor="#37474F", labelcolor="#ECEFF1", fontsize=8)
                        ax2.legend(facecolor="#161F30", edgecolor="#37474F", labelcolor="#ECEFF1", fontsize=8)
                        fig.tight_layout()
                        canvas.draw()
                except Exception:
                    pass

            ttk.Button(ov_bar, text="+ Overlay Curve", command=_add_overlay).pack(side=tk.LEFT, padx=4)

            toolbar_frame = tk.Frame(dlg, bg="#111722")
            toolbar_frame.pack(side=tk.TOP, fill=tk.X)
            toolbar = NavigationToolbar2Tk(canvas, toolbar_frame)
            toolbar.update()
            canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Fast path: read telemetry.csv directly (< 5 ms, zero .npz decompression!)
        tel_csv = os.path.join(self.dir_path, "telemetry.csv")
        if os.path.exists(tel_csv):
            try:
                times_us, v_pen_list, p_max_list = [], [], []
                with open(tel_csv, "r", encoding="utf-8") as cf:
                    hdr = cf.readline().strip().split(",")
                    idx_t = hdr.index("time_us") if "time_us" in hdr else 1
                    idx_v = hdr.index("v_pen_ms") if "v_pen_ms" in hdr else 2
                    idx_p = hdr.index("p_max_gpa") if "p_max_gpa" in hdr else 6
                    for line in cf:
                        parts = [x.strip() for x in line.strip().split(",")]
                        if len(parts) > max(idx_t, idx_v, idx_p):
                            times_us.append(float(parts[idx_t]))
                            v_pen_list.append(float(parts[idx_v]))
                            p_max_list.append(float(parts[idx_p]))
                if times_us:
                    _render_plot(times_us, v_pen_list, p_max_list, "telemetry.csv")
                    return
            except Exception:
                pass

        # Fallback for legacy runs without telemetry.csv: scan frames on a background thread
        files_snap = list(self.files)
        dt_us_snap = float(self.dt_us)

        def _scan_worker():
            times_us, v_pen_list, p_max_list = [], [], []
            step = max(1, len(files_snap) // 40)
            pen_lut = np.zeros(256, dtype=np.bool_)
            for pm in (1, 4, 5, 6, 7, 9, 13):
                pen_lut[pm] = True

            total_samples = len(range(0, len(files_snap), step))
            for s_i, idx in enumerate(range(0, len(files_snap), step)):
                if not dlg.winfo_exists():
                    return
                dlg.after(0, lambda i=s_i + 1, t=total_samples: lbl_loading.config(text=f"⏳ Scanning frames ({i}/{t})...") if dlg.winfo_exists() else None)
                pos, data = fast_parse_vtk_3d(files_snap[idx], needed_keys={"velocity", "pressure", "mat_id", "is_proj"})
                n_t = len(pos)
                if n_t == 0:
                    continue
                times_us.append((idx + 1) * dt_us_snap)
                vel = data.get("velocity")
                if vel is not None and len(vel) == n_t:
                    if "is_proj" in data and len(data["is_proj"]) == n_t:
                        pmask = data["is_proj"] > 0
                    elif "mat_id" in data and len(data["mat_id"]) == n_t:
                        pmask = pen_lut[np.clip(data["mat_id"], 0, 255)]
                    else:
                        pmask = None
                    if pmask is not None and np.any(pmask):
                        v_pen_list.append(float(np.mean(np.linalg.norm(vel[pmask], axis=1))))
                    else:
                        v_pen_list.append(0.0)
                else:
                    v_pen_list.append(0.0)

                p = data.get("pressure")
                if p is not None and len(p) > 0:
                    pmx = float(np.max(np.abs(p)))
                    p_max_list.append(pmx / 1e9 if pmx > 1e6 else pmx)
                else:
                    p_max_list.append(0.0)

            dlg.after(0, _render_plot, times_us, v_pen_list, p_max_list, "frame scan")

        threading.Thread(target=_scan_worker, daemon=True).start()

    # -----------------------------------------------------------------------
    # Animated GIF Export Modal Dialog
    # -----------------------------------------------------------------------
    def open_gif_export_dialog(self):
        if not self.files:
            messagebox.showwarning("No Data", "No simulation frames found to export!")
            return

        dlg = tk.Toplevel(self.root)
        dlg.title("🎬 Export 3D Animated GIF / MP4 Video (Director Mode)")
        dlg.geometry("560x695")
        dlg.resizable(False, True)
        dlg.configure(bg="#111722")
        dlg.transient(self.root)
        dlg.grab_set()

        pad = {"padx": 16, "pady": 6}

        ttk.Label(dlg, text="🎬 Render Simulation to GIF or 24-bit MP4 Video", font=("Segoe UI", 12, "bold"), foreground="#00E5FF").pack(anchor="w", padx=16, pady=(14, 6))

        # Format Selector Row (V8.19)
        fmt_frame = ttk.Frame(dlg, style="TFrame")
        fmt_frame.pack(fill=tk.X, **pad)
        ttk.Label(fmt_frame, text="Output Format:").pack(side=tk.LEFT, padx=(0, 8))
        var_fmt = tk.StringVar(value="mp4")

        def _on_fmt_change():
            cur = txt_path.get().strip()
            ext = ".mp4" if var_fmt.get() == "mp4" else ".gif"
            if cur:
                base, _ = os.path.splitext(cur)
                txt_path.delete(0, tk.END)
                txt_path.insert(0, base + ext)
            btn_start.config(text="🚀 Render MP4" if var_fmt.get() == "mp4" else "🚀 Render GIF")

        ttk.Radiobutton(fmt_frame, text="MP4 24-bit H.264 (Recommended)", variable=var_fmt, value="mp4", command=_on_fmt_change).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Radiobutton(fmt_frame, text="Animated GIF", variable=var_fmt, value="gif", command=_on_fmt_change).pack(side=tk.LEFT)

        # Output Path Row
        path_frame = ttk.Frame(dlg, style="TFrame")
        path_frame.pack(fill=tk.X, **pad)
        ttk.Label(path_frame, text="Output File Path:").pack(anchor="w")

        p_sub = ttk.Frame(path_frame, style="TFrame")
        p_sub.pack(fill=tk.X, pady=(2, 0))
        txt_path = tk.Entry(
            p_sub, font=("Segoe UI", 9),
            bg="#1E293B", fg="#00E5FF", insertbackground="#00E5FF",
            selectbackground="#0288D1", selectforeground="#FFFFFF",
            relief="solid", bd=1
        )
        default_out = os.path.join(self.dir_path, "ballistics_3d.mp4")
        txt_path.insert(0, os.path.abspath(default_out))
        txt_path.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=2)

        def browse_out():
            if var_fmt.get() == "mp4":
                p = filedialog.asksaveasfilename(defaultextension=".mp4", filetypes=[("MP4 Video", "*.mp4")], initialfile="ballistics_3d.mp4")
            else:
                p = filedialog.asksaveasfilename(defaultextension=".gif", filetypes=[("GIF Files", "*.gif")], initialfile="ballistics_3d.gif")
            if p:
                txt_path.delete(0, tk.END)
                txt_path.insert(0, p)
        ttk.Button(p_sub, text="Browse", width=7, command=browse_out).pack(side=tk.RIGHT, padx=(4, 0))

        # Frame Range Row
        range_frame = ttk.Frame(dlg, style="TFrame")
        range_frame.pack(fill=tk.X, **pad)
        ttk.Label(range_frame, text="Frame Range (Start - End):").pack(anchor="w")

        r_sub = ttk.Frame(range_frame, style="TFrame")
        r_sub.pack(fill=tk.X, pady=(2, 0))
        spin_kw = dict(
            bg="#1E293B", fg="#00E5FF", buttonbackground="#263238",
            insertbackground="#00E5FF", selectbackground="#0288D1",
            selectforeground="#FFFFFF", relief="solid", bd=1, font=("Segoe UI", 9)
        )
        spin_start = tk.Spinbox(r_sub, from_=1, to=len(self.files), width=8, **spin_kw)
        spin_start.delete(0, tk.END)
        spin_start.insert(0, "1")
        spin_start.pack(side=tk.LEFT, ipady=2)
        ttk.Label(r_sub, text=" to ").pack(side=tk.LEFT)
        spin_end = tk.Spinbox(r_sub, from_=1, to=len(self.files), width=8, **spin_kw)
        spin_end.delete(0, tk.END)
        spin_end.insert(0, str(len(self.files)))
        spin_end.pack(side=tk.LEFT, ipady=2)

        # FPS & Resolution Row
        opt_frame = ttk.Frame(dlg, style="TFrame")
        opt_frame.pack(fill=tk.X, **pad)

        f_left = ttk.Frame(opt_frame, style="TFrame")
        f_left.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Label(f_left, text="Playback FPS:").pack(anchor="w")
        spin_fps = tk.Spinbox(f_left, from_=5, to=60, width=8, **spin_kw)
        spin_fps.delete(0, tk.END)
        spin_fps.insert(0, "20")
        spin_fps.pack(anchor="w", pady=(2, 0), ipady=2)

        f_right = ttk.Frame(opt_frame, style="TFrame")
        f_right.pack(side=tk.RIGHT, fill=tk.X, expand=True)
        ttk.Label(f_right, text="Export Resolution:").pack(anchor="w")
        cbo_res = ttk.Combobox(f_right, state="readonly", values=[
            "HD 720p (1280x720)",
            "Full HD 1080p (1920x1080)",
            "Compact (1024x600)",
            "4K UHD (3840x2160)"
        ], width=22)
        cbo_res.current(0)
        cbo_res.pack(anchor="w", pady=(2, 0))

        # Current Camera and Slicing Info
        info_txt = f"Current View: Azim {self.azimuth:.0f}°, Elev {self.elevation:.0f}° | Slice: {self.slice_mode.upper()} | Mode: {self.visual_mode}"
        ttk.Label(dlg, text=info_txt, font=("Segoe UI", 8, "italic"), foreground="#80D8FF").pack(anchor="w", padx=16, pady=(2, 4))

        # V8.20 Director Mode: Multi-View Camera Keyframes Panel
        kf_card = ttk.Frame(dlg, style="Card.TFrame", padding=8)
        kf_card.pack(fill=tk.X, padx=16, pady=(4, 4))

        kf_hdr = ttk.Frame(kf_card, style="CardInner.TFrame")
        kf_hdr.pack(fill=tk.X)
        var_use_director = tk.BooleanVar(value=bool(self.camera_keyframes))
        ttk.Checkbutton(kf_hdr, text="🎬 Director Mode: Multi-View Camera Keyframes", variable=var_use_director).pack(side=tk.LEFT)

        # V8.21 1-Click Director Templates
        tpl_row = ttk.Frame(kf_card, style="CardInner.TFrame")
        tpl_row.pack(fill=tk.X, pady=(3, 2))
        ttk.Label(tpl_row, text="Templates:", font=("Segoe UI", 8), foreground="#90A4AE").pack(side=tk.LEFT, padx=(0, 4))

        def _apply_dir_tpl(tpl_name):
            n_tot = max(4, len(self.files))
            mid_f = max(2, int(round(n_tot * 0.45)))
            if tpl_name == "orbit":
                self.camera_keyframes = [
                    {"frame": 1,     "azimuth": 0.0,  "elevation": 6.0,  "zoom": 1.05, "pan_x": 0.0, "pan_y": 0.0, "slice_mode": "none", "plane_pos": 0.0, "visual_mode": "mat_id", "smooth_surface": True, "transition": "smooth"},
                    {"frame": n_tot, "azimuth": 85.0, "elevation": 22.0, "zoom": 1.25, "pan_x": 0.0, "pan_y": 0.0, "slice_mode": "none", "plane_pos": 0.0, "visual_mode": "mat_id", "smooth_surface": True, "transition": "smooth"},
                ]
            elif tpl_name == "cutaway":
                self.camera_keyframes = [
                    {"frame": 1,         "azimuth": 0.0,  "elevation": 0.0,  "zoom": 1.05, "pan_x": 0.0, "pan_y": 0.0, "slice_mode": "none",    "plane_pos": 0.0, "visual_mode": "mat_id", "smooth_surface": True, "transition": "smooth"},
                    {"frame": mid_f,     "azimuth": 32.0, "elevation": 12.0, "zoom": 1.20, "pan_x": 0.0, "pan_y": 0.0, "slice_mode": "none",    "plane_pos": 0.0, "visual_mode": "mat_id", "smooth_surface": True, "transition": "cut"},
                    {"frame": mid_f + 1, "azimuth": 40.0, "elevation": 20.0, "zoom": 1.30, "pan_x": 0.0, "pan_y": 0.0, "slice_mode": "quarter", "plane_pos": 0.0, "visual_mode": "mat_id", "smooth_surface": True, "transition": "smooth"},
                    {"frame": n_tot,     "azimuth": 55.0, "elevation": 24.0, "zoom": 1.35, "pan_x": 0.0, "pan_y": 0.0, "slice_mode": "quarter", "plane_pos": 0.0, "visual_mode": "mat_id", "smooth_surface": True, "transition": "smooth"},
                ]
            elif tpl_name == "thermal":
                self.camera_keyframes = [
                    {"frame": 1,         "azimuth": 15.0, "elevation": 6.0,  "zoom": 1.10, "pan_x": 0.0, "pan_y": 0.0, "slice_mode": "none",    "plane_pos": 0.0, "visual_mode": "mat_id",      "smooth_surface": True, "transition": "cut"},
                    {"frame": mid_f,     "azimuth": 38.0, "elevation": 16.0, "zoom": 1.25, "pan_x": 0.0, "pan_y": 0.0, "slice_mode": "quarter", "plane_pos": 0.0, "visual_mode": "temperature", "smooth_surface": True, "transition": "smooth"},
                    {"frame": n_tot,     "azimuth": 62.0, "elevation": 22.0, "zoom": 1.35, "pan_x": 0.0, "pan_y": 0.0, "slice_mode": "quarter", "plane_pos": 0.0, "visual_mode": "temperature", "smooth_surface": True, "transition": "smooth"},
                ]
            var_use_director.set(True)
            _refresh_kf_list()

        ttk.Button(tpl_row, text="🎥 90° Orbit", width=11, command=lambda: _apply_dir_tpl("orbit")).pack(side=tk.LEFT, padx=2)
        ttk.Button(tpl_row, text="🔪 Impact Cutaway", width=15, command=lambda: _apply_dir_tpl("cutaway")).pack(side=tk.LEFT, padx=2)
        ttk.Button(tpl_row, text="🔥 Thermal Reveal", width=15, command=lambda: _apply_dir_tpl("thermal")).pack(side=tk.LEFT, padx=2)

        lst_kf = tk.Listbox(
            kf_card, height=4, bg="#0B0F17", fg="#00E5FF", selectbackground="#0288D1",
            selectforeground="#FFFFFF", font=("Consolas", 8), relief="solid", bd=1
        )
        lst_kf.pack(fill=tk.X, pady=(4, 4))

        def _refresh_kf_list():
            lst_kf.delete(0, tk.END)
            self.camera_keyframes.sort(key=lambda k: int(k.get("frame", 1)))
            for kf in self.camera_keyframes:
                tr_lbl = "GLIDE" if str(kf.get("transition", "smooth")).lower() == "smooth" else "CUT"
                lst_kf.insert(
                    tk.END,
                    f"F{int(kf['frame']):03d} | Az {kf['azimuth']:+.0f}° El {kf['elevation']:+.0f}° | Z{kf['zoom']:.2f}x | {str(kf['slice_mode']).upper()[:6]} | {kf['visual_mode']} | {tr_lbl}"
                )
            if hasattr(self, "btn_add_kf"):
                self.btn_add_kf.config(text=f"📌 + KF ({len(self.camera_keyframes)})")

        def _kf_add_curr():
            self._add_director_keyframe_current("smooth")
            var_use_director.set(True)
            _refresh_kf_list()

        def _kf_toggle_trans():
            sel = lst_kf.curselection()
            if not sel:
                return
            idx_k = sel[0]
            if 0 <= idx_k < len(self.camera_keyframes):
                cur_t = str(self.camera_keyframes[idx_k].get("transition", "smooth")).lower()
                self.camera_keyframes[idx_k]["transition"] = "cut" if cur_t == "smooth" else "smooth"
                _refresh_kf_list()
                lst_kf.selection_set(idx_k)

        def _kf_del():
            sel = lst_kf.curselection()
            if not sel:
                return
            idx_k = sel[0]
            if 0 <= idx_k < len(self.camera_keyframes):
                self.camera_keyframes.pop(idx_k)
                _refresh_kf_list()

        def _kf_clear():
            self.camera_keyframes.clear()
            var_use_director.set(False)
            _refresh_kf_list()

        def _kf_save():
            p = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")], initialfile="camera_keyframes.json", parent=dlg)
            if p:
                with open(p, "w", encoding="utf-8") as fw:
                    json.dump(self.camera_keyframes, fw, indent=2)

        def _kf_load():
            p = filedialog.askopenfilename(filetypes=[("JSON", "*.json")], parent=dlg)
            if p:
                try:
                    with open(p, "r", encoding="utf-8") as fr:
                        loaded = json.load(fr)
                    if isinstance(loaded, list):
                        self.camera_keyframes = loaded
                        var_use_director.set(bool(loaded))
                        _refresh_kf_list()
                except Exception as e:
                    messagebox.showerror("Load Error", f"Failed to load keyframes:\n{e}", parent=dlg)

        kf_btns = ttk.Frame(kf_card, style="CardInner.TFrame")
        kf_btns.pack(fill=tk.X)
        ttk.Button(kf_btns, text="+ Current", width=9, command=_kf_add_curr).pack(side=tk.LEFT, padx=1)
        ttk.Button(kf_btns, text="Cut↔Glide", width=9, command=_kf_toggle_trans).pack(side=tk.LEFT, padx=1)
        ttk.Button(kf_btns, text="Delete", width=7, command=_kf_del).pack(side=tk.LEFT, padx=1)
        ttk.Button(kf_btns, text="Clear", width=6, command=_kf_clear).pack(side=tk.LEFT, padx=1)
        ttk.Button(kf_btns, text="💾", width=3, command=_kf_save).pack(side=tk.RIGHT, padx=1)
        ttk.Button(kf_btns, text="📂", width=3, command=_kf_load).pack(side=tk.RIGHT, padx=1)
        _refresh_kf_list()

        # Optional Impact Slow-Mo Window Row
        slomo_row = ttk.Frame(dlg, style="TFrame")
        slomo_row.pack(fill=tk.X, padx=16, pady=(2, 4))
        var_slomo = tk.BooleanVar(value=False)
        ttk.Checkbutton(slomo_row, text="⏱️ Impact Slow-Mo:", variable=var_slomo).pack(side=tk.LEFT)
        ttk.Label(slomo_row, text=" F").pack(side=tk.LEFT)
        spin_sw_s = tk.Spinbox(slomo_row, from_=1, to=len(self.files), width=5, **spin_kw)
        spin_sw_s.delete(0, tk.END); spin_sw_s.insert(0, str(max(1, len(self.files) // 4)))
        spin_sw_s.pack(side=tk.LEFT, padx=2)
        ttk.Label(slomo_row, text="to").pack(side=tk.LEFT)
        spin_sw_e = tk.Spinbox(slomo_row, from_=1, to=len(self.files), width=5, **spin_kw)
        spin_sw_e.delete(0, tk.END); spin_sw_e.insert(0, str(max(2, len(self.files) // 2)))
        spin_sw_e.pack(side=tk.LEFT, padx=2)
        ttk.Label(slomo_row, text="Subframes:").pack(side=tk.LEFT, padx=(6, 2))
        spin_sw_m = tk.Spinbox(slomo_row, from_=2, to=4, width=4, **spin_kw)
        spin_sw_m.delete(0, tk.END); spin_sw_m.insert(0, "3")
        spin_sw_m.pack(side=tk.LEFT)

        # Progress bar
        prog_bar = ttk.Progressbar(dlg, orient=tk.HORIZONTAL, mode='determinate')
        prog_bar.pack(fill=tk.X, padx=16, pady=4)
        lbl_status = ttk.Label(dlg, text="Ready to export.", font=("Segoe UI", 8))
        lbl_status.pack(anchor="w", padx=16)

        # Action Buttons
        btn_box = ttk.Frame(dlg, style="TFrame")
        btn_box.pack(fill=tk.X, padx=16, pady=(8, 12))

        def start_render():
            out_file = txt_path.get().strip()
            if not out_file:
                messagebox.showerror("Error", "Please provide a valid output file path.")
                return

            try:
                s_f = int(spin_start.get())
                e_f = int(spin_end.get())
                fps = int(spin_fps.get())
            except ValueError:
                messagebox.showerror("Error", "Invalid numeric range or FPS.")
                return

            res_sel = cbo_res.get()
            if "1080" in res_sel:
                gif_w, gif_h = 1920, 1080
            elif "3840" in res_sel or "4K" in res_sel:
                gif_w, gif_h = 3840, 2160
            elif "600" in res_sel:
                gif_w, gif_h = 1024, 600
            else:
                gif_w, gif_h = 1280, 720

            vp_w_cur = max(400, self.lbl_viewport.winfo_width())
            vp_h_cur = max(300, self.lbl_viewport.winfo_height())
            pan_scale = min(gif_w / float(vp_w_cur), gif_h / float(vp_h_cur))
            gif_pan_x = self.pan_x * pan_scale
            gif_pan_y = self.pan_y * pan_scale

            scaled_kfs = None
            if var_use_director.get() and self.camera_keyframes:
                scaled_kfs = []
                for kf in self.camera_keyframes:
                    k_copy = dict(kf)
                    k_copy["pan_x"] = float(kf.get("pan_x", 0.0)) * pan_scale
                    k_copy["pan_y"] = float(kf.get("pan_y", 0.0)) * pan_scale
                    scaled_kfs.append(k_copy)

            slomo_win = None
            if var_slomo.get():
                try:
                    slomo_win = (int(spin_sw_s.get()), int(spin_sw_e.get()), int(spin_sw_m.get()))
                except ValueError:
                    slomo_win = None

            btn_start.config(state="disabled")
            lbl_status.config(text="Rendering frames, please wait...")

            def worker():
                def progress(curr, tot):
                    pct = (curr / float(tot)) * 100.0
                    dlg.after(0, lambda: prog_bar.config(value=pct))
                    dlg.after(0, lambda: lbl_status.config(text=f"Rendered {curr}/{tot} frames ({pct:.0f}%)..."))

                is_mp4 = (var_fmt.get() == "mp4") or out_file.lower().endswith(".mp4")
                common_kw = dict(
                    log_dir=self.dir_path,
                    fps=fps,
                    visual_mode=self.visual_mode,
                    azimuth=self.azimuth,
                    elevation=self.elevation,
                    slice_mode=self.slice_mode,
                    plane_pos=self.plane_offset_m,
                    invert_slice=self.invert_slice,
                    thickness=self.slab_thickness_m,
                    domain_size=self.domain_size,
                    frame_range=(s_f, e_f),
                    width=gif_w,
                    height=gif_h,
                    progress_callback=progress,
                    visible_materials=self.visible_materials,
                    zoom=self.zoom,
                    pan_x=gif_pan_x,
                    pan_y=gif_pan_y,
                    smooth_surface=self.smooth_surface,
                    smooth_iters=self.smooth_iters,
                    radius_scale=self.radius_scale,
                    proj_radius_scale=self.proj_radius_scale,
                    spall_scale=self.spall_scale,
                    temporal_subframes=(2 if self.temporal_interp else 1),
                    cinema_fx=self.cinema_fx,
                    light_theme=self.light_theme,
                    hide_spall_dust=self.hide_spall_dust,
                    translucent_media=self.translucent_media,
                    material_color_overrides=dict(self.material_color_overrides) if self.material_color_overrides else None,
                    camera_keyframes=scaled_kfs,
                    slowmo_window=slomo_win,
                )
                if is_mp4:
                    success = render_vtk_sequence_to_mp4(output_mp4_path=out_file, **common_kw)
                else:
                    success = render_vtk_sequence_to_gif(output_gif_path=out_file, **common_kw)

                def finish():
                    btn_start.config(state="normal")
                    fmt_lbl = "MP4 video" if is_mp4 else "Animated GIF"
                    if success:
                        lbl_status.config(text=f"Done! Saved: {os.path.basename(out_file)}")
                        messagebox.showinfo("Export Complete", f"{fmt_lbl} successfully exported to:\n{out_file}")
                        dlg.destroy()
                    else:
                        lbl_status.config(text="Export failed.")
                        messagebox.showerror("Export Failed", f"Could not export {fmt_lbl}. Check directory.")

                dlg.after(0, finish)

            threading.Thread(target=worker, daemon=True).start()

        btn_start = ttk.Button(btn_box, text="🚀 Render MP4", style="Gif.TButton", command=start_render)
        btn_start.pack(side=tk.RIGHT, padx=4)
        ttk.Button(btn_box, text="Cancel", command=dlg.destroy).pack(side=tk.RIGHT, padx=4)

    def open_ab_comparison_dialog(self):
        """V8.20 1-Click A/B Split-Screen Run Comparison (side-by-side PNG snapshot at matching frame & camera)."""
        base_dir = os.path.dirname(os.path.abspath(__file__))
        run_map = {}
        latest = os.path.join(base_dir, "logs_3d")
        if os.path.isdir(latest):
            run_map["logs_3d (Latest)"] = latest
        runs_dir = os.path.join(base_dir, "runs")
        if os.path.isdir(runs_dir):
            for d in sorted(os.listdir(runs_dir), reverse=True):
                dp = os.path.join(runs_dir, d)
                if os.path.isdir(dp):
                    run_map[d] = dp
        if not run_map:
            messagebox.showwarning("No Runs", "No simulation runs found to compare.")
            return

        dlg = tk.Toplevel(self.root)
        dlg.title("⚖️ A/B Split-Screen Run Comparison")
        dlg.geometry("480x270")
        dlg.resizable(False, False)
        dlg.configure(bg="#111722")
        dlg.transient(self.root)
        dlg.grab_set()

        ttk.Label(dlg, text="⚖️ Side-by-Side A/B Split-Screen Studio (PNG & MP4 Video)", font=("Segoe UI", 11, "bold"), foreground="#00E5FF").pack(anchor="w", padx=16, pady=(14, 4))
        ttk.Label(dlg, text="Renders Run A and Run B at the exact same camera angle — single PNG or synchronized MP4.", font=("Segoe UI", 8), foreground="#90A4AE").pack(anchor="w", padx=16, pady=(0, 8))

        keys = list(run_map.keys())
        frm = ttk.Frame(dlg, style="TFrame", padding=(16, 4))
        frm.pack(fill=tk.BOTH, expand=True)

        ttk.Label(frm, text="Run A (Left / Top):").pack(anchor="w")
        cbo_a = ttk.Combobox(frm, state="readonly", values=keys)
        cbo_a.current(0)
        cbo_a.pack(fill=tk.X, pady=(2, 6))

        ttk.Label(frm, text="Run B (Right / Bottom):").pack(anchor="w")
        cbo_b = ttk.Combobox(frm, state="readonly", values=keys)
        cbo_b.current(min(1, len(keys) - 1))
        cbo_b.pack(fill=tk.X, pady=(2, 6))

        row_f = ttk.Frame(frm, style="TFrame")
        row_f.pack(fill=tk.X, pady=(4, 6))
        ttk.Label(row_f, text="PNG Frame:").pack(side=tk.LEFT)
        ent_f = tk.Entry(row_f, width=6, bg="#1E293B", fg="#00E5FF", font=("Consolas", 9), relief="solid", bd=1)
        ent_f.insert(0, str(self.current_frame_idx + 1))
        ent_f.pack(side=tk.LEFT, padx=(4, 12))

        ttk.Label(row_f, text="Video FPS:").pack(side=tk.LEFT)
        ent_fps = tk.Entry(row_f, width=5, bg="#1E293B", fg="#00E5FF", font=("Consolas", 9), relief="solid", bd=1)
        ent_fps.insert(0, "15")
        ent_fps.pack(side=tk.LEFT, padx=(4, 12))

        ttk.Label(row_f, text="End Hold (s):").pack(side=tk.LEFT)
        ent_hold = tk.Entry(row_f, width=5, bg="#1E293B", fg="#00E5FF", font=("Consolas", 9), relief="solid", bd=1)
        ent_hold.insert(0, "3")
        ent_hold.pack(side=tk.LEFT, padx=4)

        row_lay = ttk.Frame(frm, style="TFrame")
        row_lay.pack(fill=tk.X, pady=(2, 6))
        ttk.Label(row_lay, text="Layout:").pack(side=tk.LEFT, padx=(0, 6))
        cbo_layout = ttk.Combobox(row_lay, state="readonly", width=28, values=[
            "16:9 Side-by-Side (1600x600)",
            "9:16 Vertical Short (720x1280)"
        ])
        cbo_layout.current(0)
        cbo_layout.pack(side=tk.LEFT)

        lbl_ab_status = ttk.Label(frm, text="", font=("Segoe UI", 8, "italic"), foreground="#80D8FF")
        lbl_ab_status.pack(anchor="w", pady=(2, 4))

        def _compose_ab(img_a, img_b, is_vert, name_a, name_b):
            pw, ph = img_a.size
            if is_vert:
                combo = Image.new("RGB", (pw, ph * 2 + 4), (0, 229, 255))
                combo.paste(img_a, (0, 0))
                combo.paste(img_b, (0, ph + 4))
                dr = ImageDraw.Draw(combo)
                dr.rectangle([10, ph - 30, min(pw - 10, 360), ph - 6], fill=(12, 18, 30), outline=(0, 229, 255))
                dr.text((18, ph - 24), f"A: {name_a[:40]}", fill=(0, 229, 255))
                dr.rectangle([10, ph * 2 - 26, min(pw - 10, 360), ph * 2 - 2], fill=(12, 18, 30), outline=(255, 213, 79))
                dr.text((18, ph * 2 - 20), f"B: {name_b[:40]}", fill=(255, 213, 79))
            else:
                combo = Image.new("RGB", (pw * 2 + 4, ph), (0, 229, 255))
                combo.paste(img_a, (0, 0))
                combo.paste(img_b, (pw + 4, 0))
                dr = ImageDraw.Draw(combo)
                dr.rectangle([10, ph - 32, min(pw - 10, 350), ph - 8], fill=(12, 18, 30), outline=(0, 229, 255))
                dr.text((18, ph - 26), f"A: {name_a[:36]}", fill=(0, 229, 255))
                dr.rectangle([pw + 14, ph - 32, min(pw * 2 - 6, pw + 354), ph - 8], fill=(12, 18, 30), outline=(255, 213, 79))
                dr.text((pw + 22, ph - 26), f"B: {name_b[:36]}", fill=(255, 213, 79))
            return combo

        def _do_compare_png():
            dir_a = run_map.get(cbo_a.get())
            dir_b = run_map.get(cbo_b.get())
            is_vert = (cbo_layout.current() == 1)
            try:
                f_idx = max(1, int(ent_f.get()))
            except ValueError:
                f_idx = 1
            out_png = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG Image", "*.png")], initialfile=f"ab_compare_f{f_idx:04d}.png", parent=dlg)
            if not out_png:
                return

            def _find_frame(d_path, fnum):
                for ext in (".npz", ".v8z", ".vtk.gz", ".vtk"):
                    cand = os.path.join(d_path, f"frame_{fnum:04d}{ext}")
                    if os.path.exists(cand):
                        return cand
                all_f = sorted(glob.glob(os.path.join(d_path, "frame_*.npz")))
                return all_f[min(fnum - 1, len(all_f) - 1)] if all_f else None

            fa = _find_frame(dir_a, f_idx)
            fb = _find_frame(dir_b, f_idx)
            if not fa or not fb:
                messagebox.showerror("Missing Frames", "Could not find matching frame in one of the selected runs.", parent=dlg)
                return

            try:
                pa, da = fast_parse_vtk_3d(fa)
                pb, db = fast_parse_vtk_3d(fb)
                pw, ph = (720, 638) if is_vert else (800, 600)
                r_kw = dict(
                    visual_mode=self.visual_mode, azimuth=self.azimuth, elevation=self.elevation,
                    slice_mode=self.slice_mode, plane_pos=self.plane_offset_m, invert_slice=self.invert_slice,
                    thickness=self.slab_thickness_m, domain_size=self.domain_size, width=pw, height=ph,
                    frame_idx=f_idx, sim_time_us=f_idx * self.dt_us, visible_materials=self.visible_materials,
                    zoom=self.zoom, smooth_surface=self.smooth_surface, smooth_iters=self.smooth_iters,
                    radius_scale=self.radius_scale, proj_radius_scale=self.proj_radius_scale,
                    spall_scale=self.spall_scale, cinema_fx=self.cinema_fx, light_theme=self.light_theme,
                    hide_spall_dust=self.hide_spall_dust, translucent_media=self.translucent_media,
                    show_hud=self.show_hud,
                    material_color_overrides=dict(self.material_color_overrides) if self.material_color_overrides else None
                )
                img_a = fast_render_3d_viewport(pa, da, **r_kw).convert("RGB")
                img_b = fast_render_3d_viewport(pb, db, **r_kw).convert("RGB")
                combo = _compose_ab(img_a, img_b, is_vert, cbo_a.get(), cbo_b.get())
                combo.save(out_png)
                messagebox.showinfo("A/B Comparison Saved", f"Saved side-by-side comparison to:\n{out_png}", parent=dlg)
                dlg.destroy()
            except Exception as e:
                messagebox.showerror("Compare Error", f"Failed to generate A/B comparison:\n{e}", parent=dlg)

        def _do_compare_mp4():
            dir_a = run_map.get(cbo_a.get())
            dir_b = run_map.get(cbo_b.get())
            name_a, name_b = cbo_a.get(), cbo_b.get()
            is_vert = (cbo_layout.current() == 1)
            try:
                fps_v = max(4, min(60, int(ent_fps.get())))
            except ValueError:
                fps_v = 15
            try:
                hold_s = max(0.0, min(20.0, float(ent_hold.get())))
            except ValueError:
                hold_s = 3.0
            files_a = sorted(glob.glob(os.path.join(dir_a, "frame_*.npz")))
            files_b = sorted(glob.glob(os.path.join(dir_b, "frame_*.npz")))
            if not files_a or not files_b:
                messagebox.showerror("Missing Frames", "Both runs must have .npz frames to export an A/B video.", parent=dlg)
                return
            out_mp4 = filedialog.asksaveasfilename(defaultextension=".mp4", filetypes=[("MP4 Video", "*.mp4")], initialfile="ab_comparison.mp4", parent=dlg)
            if not out_mp4:
                return

            n_frames = max(len(files_a), len(files_b))
            pw, ph = (720, 638) if is_vert else (800, 600)
            btn_mp4.config(state="disabled")
            btn_png.config(state="disabled")

            def _worker():
                try:
                    import imageio
                    writer = imageio.get_writer(out_mp4, fps=fps_v, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=None)
                    ref_a, ref_b = None, None
                    last_arr = None
                    for i in range(n_frames):
                        self.root.after(0, lambda k=i: lbl_ab_status.config(text=f"Rendering A/B frame {k+1}/{n_frames}..."))
                        fa = files_a[min(i, len(files_a) - 1)]
                        fb = files_b[min(i, len(files_b) - 1)]
                        pa, da = fast_parse_vtk_3d(fa, needed_keys={"mat_id", "damage", "is_proj", "temperature", "velocity"})
                        pb, db = fast_parse_vtk_3d(fb, needed_keys={"mat_id", "damage", "is_proj", "temperature", "velocity"})
                        if ref_a is None:
                            ref_a = len(pa)
                        if ref_b is None:
                            ref_b = len(pb)
                        base_kw = dict(
                            visual_mode=self.visual_mode, azimuth=self.azimuth, elevation=self.elevation,
                            slice_mode=self.slice_mode, plane_pos=self.plane_offset_m, invert_slice=self.invert_slice,
                            thickness=self.slab_thickness_m, domain_size=self.domain_size, width=pw, height=ph,
                            frame_idx=i + 1, sim_time_us=(i + 1) * self.dt_us, visible_materials=self.visible_materials,
                            zoom=self.zoom, smooth_surface=self.smooth_surface, smooth_iters=self.smooth_iters,
                            radius_scale=self.radius_scale, proj_radius_scale=self.proj_radius_scale,
                            spall_scale=self.spall_scale, cinema_fx=self.cinema_fx, light_theme=self.light_theme,
                            hide_spall_dust=self.hide_spall_dust, translucent_media=self.translucent_media,
                            show_hud=self.show_hud,
                            material_color_overrides=dict(self.material_color_overrides) if self.material_color_overrides else None
                        )
                        img_a = fast_render_3d_viewport(pa, da, ref_num_pts=ref_a, **base_kw).convert("RGB")
                        img_b = fast_render_3d_viewport(pb, db, ref_num_pts=ref_b, **base_kw).convert("RGB")
                        combo = _compose_ab(img_a, img_b, is_vert, name_a, name_b)
                        last_arr = np.asarray(combo, dtype=np.uint8)
                        writer.append_data(last_arr)
                    if hold_s > 0.0 and last_arr is not None:
                        black = np.zeros_like(last_arr)
                        for _ in range(int(round(hold_s * fps_v))):
                            writer.append_data(black)
                    writer.close()
                    self.root.after(0, lambda: [
                        lbl_ab_status.config(text=f"Saved: {os.path.basename(out_mp4)}"),
                        messagebox.showinfo("A/B Video Saved", f"Synchronized A/B MP4 exported to:\n{out_mp4}", parent=dlg),
                        dlg.destroy()
                    ])
                except Exception as exc:
                    self.root.after(0, lambda e=exc: [
                        btn_mp4.config(state="normal"),
                        btn_png.config(state="normal"),
                        messagebox.showerror("A/B Video Error", f"Export failed:\n{e}", parent=dlg)
                    ])

            threading.Thread(target=_worker, daemon=True).start()

        btn_r = ttk.Frame(dlg, style="TFrame")
        btn_r.pack(fill=tk.X, padx=16, pady=(0, 12))
        btn_mp4 = ttk.Button(btn_r, text="🎬 Export A/B MP4", style="Gif.TButton", command=_do_compare_mp4)
        btn_mp4.pack(side=tk.RIGHT, padx=4)
        btn_png = ttk.Button(btn_r, text="📸 Export PNG", command=_do_compare_png)
        btn_png.pack(side=tk.RIGHT, padx=4)
        ttk.Button(btn_r, text="Cancel", command=dlg.destroy).pack(side=tk.RIGHT, padx=4)

    def export_html_report(self):
        """V8.22 1-Click Self-Contained Dark-Themed HTML Ballistics Report (snapshots + metrics + telemetry chart)."""
        if not self.files:
            messagebox.showwarning("No Data", "No simulation frames loaded to export!")
            return
        out_html = filedialog.asksaveasfilename(
            defaultextension=".html",
            filetypes=[("HTML Report", "*.html")],
            initialfile="ballistics_report.html",
            title="Save Ballistics Report (HTML)"
        )
        if not out_html:
            return
        try:
            import io, base64
            from matplotlib.figure import Figure

            def _img_to_b64(pil_im):
                buf = io.BytesIO()
                pil_im.convert("RGB").save(buf, format="PNG")
                return base64.b64encode(buf.getvalue()).decode("ascii")

            n_f = len(self.files)
            idx_mid = (self._peak_pressure_frame - 1) if (self._peak_pressure_frame and 1 <= self._peak_pressure_frame <= n_f) else (n_f // 2)
            snaps_b64 = []
            for label_s, fi in [("Start (Frame 1)", 0), (f"Peak Impact (Frame {idx_mid+1})", idx_mid), (f"Final (Frame {n_f})", n_f - 1)]:
                pos_s, dat_s = self._get_parsed_frame(fi)
                im_s = fast_render_3d_viewport(
                    pos_s, dat_s, visual_mode=self.visual_mode, azimuth=self.azimuth, elevation=self.elevation,
                    slice_mode=self.slice_mode, plane_pos=self.plane_offset_m, invert_slice=self.invert_slice,
                    thickness=self.slab_thickness_m, domain_size=self.domain_size, width=720, height=405,
                    frame_idx=fi + 1, sim_time_us=(fi + 1) * self.dt_us, visible_materials=self.visible_materials,
                    zoom=self.zoom, smooth_surface=self.smooth_surface, smooth_iters=self.smooth_iters,
                    radius_scale=self.radius_scale, proj_radius_scale=self.proj_radius_scale,
                    spall_scale=self.spall_scale, cinema_fx=self.cinema_fx,
                    hide_spall_dust=self.hide_spall_dust, translucent_media=self.translucent_media,
                    material_color_overrides=dict(self.material_color_overrides) if self.material_color_overrides else None
                )
                snaps_b64.append((label_s, _img_to_b64(im_s)))

            # Build telemetry chart PNG from telemetry.csv if available
            chart_html = ""
            tel_csv = os.path.join(self.dir_path, "telemetry.csv")
            if os.path.exists(tel_csv):
                ts, vs, ps = [], [], []
                with open(tel_csv, "r", encoding="utf-8") as cf:
                    hdr = cf.readline().strip().split(",")
                    it, iv, ip = hdr.index("time_us"), hdr.index("v_pen_ms"), hdr.index("p_max_gpa")
                    for l in cf:
                        cols = [x.strip() for x in l.strip().split(",")]
                        if len(cols) > max(it, iv, ip):
                            ts.append(float(cols[it])); vs.append(float(cols[iv])); ps.append(float(cols[ip]))
                if ts:
                    fig = Figure(figsize=(9.0, 4.2), dpi=100)
                    fig.patch.set_facecolor("#0B0F17")
                    ax1 = fig.add_subplot(121); ax2 = fig.add_subplot(122)
                    for ax in (ax1, ax2):
                        ax.set_facecolor("#111722"); ax.tick_params(colors="#B0BEC5"); ax.grid(True, color="#263238", linestyle="--", alpha=0.6)
                    ax1.plot(ts, vs, color="#00E5FF", lw=2); ax1.set_title("Penetrator Velocity (m/s)", color="#00E5FF"); ax1.set_xlabel("Time (µs)", color="#ECEFF1")
                    ax2.plot(ts, ps, color="#FFB300", lw=2); ax2.set_title("Peak Shock Pressure (GPa)", color="#FFB300"); ax2.set_xlabel("Time (µs)", color="#ECEFF1")
                    fig.tight_layout()
                    cbuf = io.BytesIO()
                    fig.savefig(cbuf, format="png", facecolor="#0B0F17")
                    chart_b64 = base64.b64encode(cbuf.getvalue()).decode("ascii")
                    chart_html = f'<h2>📈 Velocity &amp; Shock Pressure Telemetry</h2><img src="data:image/png;base64,{chart_b64}" style="width:100%;border:1px solid #263238;border-radius:6px;"/>'

            snap_cards = "".join(
                f'<div class="card"><h3>{lbl}</h3><img src="data:image/png;base64,{b64}"/></div>'
                for lbl, b64 in snaps_b64
            )
            html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>APS 3D Ballistics Report</title>
<style>
body {{ background:#0B0F17; color:#ECEFF1; font-family:'Segoe UI',sans-serif; margin:24px auto; max-width:1180px; }}
h1 {{ color:#00E5FF; border-bottom:1px solid #263238; padding-bottom:8px; }}
h2 {{ color:#FFD54F; margin-top:24px; }}
.grid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:14px; }}
.card {{ background:#161F30; border:1px solid #263238; border-radius:6px; padding:10px; }}
.card h3 {{ margin:0 0 8px 0; font-size:13px; color:#80D8FF; }}
.card img {{ width:100%; border-radius:4px; }}
.meta {{ background:#111722; border:1px solid #263238; padding:12px; border-radius:6px; font-family:Consolas,monospace; font-size:13px; }}
</style></head><body>
<h1>APS 3D Terminal Ballistics Lab — Simulation Report</h1>
<div class="meta">Run Directory: {os.path.abspath(self.dir_path)} &nbsp;|&nbsp; Frames: {n_f} ({n_f*self.dt_us:.0f} µs) &nbsp;|&nbsp; Peak Pressure Frame: {self._peak_pressure_frame or 'N/A'}</div>
<h2>📸 Key Impact Snapshots</h2>
<div class="grid">{snap_cards}</div>
{chart_html}
</body></html>"""
            with open(out_html, "w", encoding="utf-8") as fw:
                fw.write(html)
            messagebox.showinfo("Report Exported", f"HTML Ballistics Report saved to:\n{out_html}")
        except Exception as e:
            messagebox.showerror("Export Error", f"Failed to export HTML report:\n{e}")


def main():
    from crash_reporter import install_crash_reporter
    install_crash_reporter("frame_viewer")
    root = tk.Tk()
    app = FrameViewer3DApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
