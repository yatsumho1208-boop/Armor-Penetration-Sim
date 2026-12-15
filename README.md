# APS Terminal Ballistics Lab V9.0 (3D CUDA GPU Desktop & Hydrocode Suite)

A high-performance **3D GPU/Multi-Core Hydrocode and Terminal Ballistics Simulation Suite** powered by **NVIDIA CUDA (`TaichiMPMCore`) & Red-Black Parallel Numba CPU**, **3-Field Bardenhagen Multi-Body Frictional Contact**, **Coherent Metal Chunk Fracture & Multi-Metal Pyrophoricity (DU/Ti/Al)**, **JH-2 Ceramic & Hyperelastic NERA Armor Physics**, **ERA Chapman-Jouguet Detonation Wave Propagation**, **Cinema PBR 6-Pass Smooth Solid Plate/Shell Rendering**, **Curved Tank Armor Shot-Trap Presets**, and a **Unified 4-Tab Responsive Desktop Application (`aps_v8_app.py`)**.

Version 8.16 introduces **emergent coherent metal chunk & rear-face spall scab fracture** (spatially correlated 3D Weibull flaws + narrow crack-band localization), **realistic multi-metal pyrophoric ignition** (`MAT_DU` behind-armor `3,100 K` fireball, `MAT_TITANIUM` white-hot sparks, `MAT_AL` spall-flash, non-pyrophoric `WHA`), and **true hypervelocity vaporisation EOS (`T ≥ T_vapor`)** with 100% CPU + NVIDIA CUDA GPU parity — building on V8.15's **Red-Black parallel P2G, vectorized spawner, async logger & Numba disk caching** and V8.14's **Cinema PBR 6-pass smooth renderer**.

---

## 📑 Table of Contents
1. [Architecture & File Reference](#-architecture--file-reference)
2. [Quickstart & Launching the Suite](#-quickstart--launching-the-suite)
3. [🖥️ Unified 3D Desktop Application (`aps_v8_app.py`)](#️-unified-3d-desktop-application-aps_v8_apppy)
4. [🛡️ 3D Armor Builder Studio (`armor_builder_3d.py`)](#️-3d-armor-builder-studio-armor_builder_3dpy)
5. [⚡ 3D Simulation Controller & Resume Mode (`simulator_v8.py`)](#-3d-simulation-controller--resume-mode-simulator_v8py)
6. [🎥 Interactive 3D Frame Viewer & Tomography Studio (`frame_viewer_3d.py`)](#-interactive-3d-frame-viewer--tomography-studio-frame_viewer_3dpy)
7. [🚀 3D CUDA GPU MLS-MPM Physics Engine (`mpm_solver_gpu.py`)](#-3d-cuda-gpu-mls-mpm-physics-engine-mpm_solver_gpupy)
8. [💣 Ammunition Types & Automatic Calibre-Scaled Fuze Delays](#-ammunition-types--automatic-calibre-scaled-fuze-delays)
9. [💾 Log Compression & Legacy 7GB Log Cleaner](#-log-compression--legacy-7gb-log-cleaner)
10. [🔧 Core Functions & API Reference](#-core-functions--api-reference)

---

## 🏛️ Architecture & File Reference

```text
v8_simulator/
├── aps_v8_app.py            # Unified 4-Tab Desktop App (Armor Builder + Sim Controller + Particle & Smooth Viewers)
├── cad_armor_studio.py      # Standalone CAD Mesh to Armor Plate Studio (Triangles & Rectangles Mode)
├── simulator_v8.py          # Primary 3D MLS-MPM terminal ballistics simulation engine & CLI runner
├── mpm_solver_gpu.py        # NVIDIA CUDA GPU (Taichi) & Multi-Core CPU (Numba) 3-Field MLS-MPM solver
├── material_models_3d.py    # 14-material library (incl. MAT_WC cermet), Johnson-Cook, Mie-Grüneisen, JWL & fuze scaling
├── frame_viewer_3d.py       # Interactive 3D particle frame scrubber, material checklist, slicer & GIF studio
├── smooth_frame_viewer_3d.py# Standalone Smooth Plate Surface 3D Viewer (Screen-Space Surface Reconstruction + 2× Interp)
├── armor_builder_3d.py      # 3D CAD armor designer, custom material creator, STL/OBJ mesh importer
├── render_3d_batch.py       # Numba-accelerated 3D z-buffer sphere splatting, smooth surface renderer & GIF encoder
├── data_logger_3d.py        # Ultra-compressed (.npz / .v8z), gzip VTK (.vtk.gz) & ASCII VTK streamer
├── simulation_config.json   # Master centralized configuration (material properties, HB hardness, fuze, projectiles)
├── armor_config_3d.json     # Active 3D armor setup (arena dimensions, plates, ammunition positions)
├── presets/                 # Centralized presets library
│   ├── armor/               # Saved multi-layer & compound armor presets (.json)
│   ├── scenarios/           # Complete ballistics engagement scenarios (.json)
│   └── ammunition/          # Custom shell profiles and projectile setups (.json)
├── CHANGELOG.md             # Release history and physics/UI upgrade log
├── requirements.txt         # Python package dependencies
└── README.md                # Full user guide & function reference
```

---

## 📦 Quickstart & Launching the Suite

### 1. Launch the Unified Desktop App (Recommended)
The easiest way to design armor, run GPU simulations, continue from existing logs, and inspect 3D results is the all-in-one desktop suite:
```powershell
python aps_v8_app.py
```
*(Note: When running simulations, the suite automatically detects and uses `.venv` with Taichi CUDA GPU acceleration on your NVIDIA GPU if installed, and falls back seamlessly to Multi-Core Red-Black Parallel Numba CPU otherwise.)*

### 🚀 Setting Up NVIDIA CUDA GPU Acceleration (On Any Windows or Linux PC)
Taichi's CUDA GPU engine (`TaichiMPMCore`) requires **Python 3.10–3.12** (Python 3.13/3.14 do not have Taichi CUDA wheels yet) and an **NVIDIA GPU with up-to-date Game Ready / Studio Drivers** (no full CUDA Toolkit install required — Taichi bundles its own runtime!).

#### Option A — Using `uv` (Fastest, 30 seconds, Works Even If System Python Is 3.14)
1. Install `uv` once (if not installed):
   ```powershell
   pip install uv
   ```
2. Inside `v8_simulator/`, create a Python 3.12 `.venv` and install all dependencies + `taichi`:
   ```powershell
   cd v8_simulator
   uv venv --python 3.12 .venv
   uv pip install --python .venv taichi numpy numba pillow matplotlib
   ```
3. Verify CUDA GPU detection:
   ```powershell
   .\.venv\Scripts\python.exe -c "import taichi as ti; ti.init(arch=ti.cuda); print('CUDA GPU READY!')"
   ```
4. Launch the app normally (`python aps_v8_app.py` or `.\.venv\Scripts\python.exe aps_v8_app.py`) — `simulator_v8.py` automatically detects `.venv` and runs the MPM hydrocode on your NVIDIA GPU!

#### Option B — Standard Python 3.12 (Without `uv`)
1. Download & install **Python 3.12 (64-bit)** from [python.org](https://www.python.org/downloads/).
2. Inside `v8_simulator/`:
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\pip install taichi numpy numba pillow matplotlib
   ```
3. On **Linux**:
   ```bash
   python3.12 -m venv .venv
   .venv/bin/pip install taichi numpy numba pillow matplotlib
   .venv/bin/python aps_v8_app.py
   ```

> [!TIP]
> **Windows Smart App Control / OneDrive Note:** If Windows reports `WinError 4551` or `DLL load failed while importing taichi_python: An Application Control policy has blocked this file`, Windows Smart App Control is blocking unsigned `.pyd` extensions inside `.venv` (or inside OneDrive). Running on a PC without Smart App Control enforcement — or keeping the repo in a local folder like `C:\Projects\APS` — lets Taichi CUDA run at full RTX speed (~130+ substeps/sec on Ultra-HD 550k particles).

### 2. Launch Standalone Modules
- **Standalone CAD to Armor Plate Studio**:
  ```powershell
  python cad_armor_studio.py
  ```
- **Standalone 3D Armor Builder Studio**:
  ```powershell
  python armor_builder_3d.py
  ```
- **Standalone 3D Frame Viewer & Slicing Studio**:
  ```powershell
  python frame_viewer_3d.py
  ```
- **Standalone Smooth Plate Surface 3D Frame Viewer**:
  ```powershell
  python smooth_frame_viewer_3d.py
  ```
- **Command-Line 3D Hydrocode Simulator**:
  ```powershell
  python simulator_v8.py --preset balanced --frames 50 --device auto --format compressed
  ```
- **Continue / Resume Simulation from Existing Logs (`logs_3d/`)**:
  ```powershell
  python simulator_v8.py --resume --frames 50
  ```

---

## 🖥️ Unified 3D Desktop Application (`aps_v8_app.py`)

`aps_v8_app.py` combines the entire workflow into four integrated tabs plus a top toolbar:
1. **Tab 1 — `🛡️ 3D Armor & Ammo Builder`**:
   - Design multi-layer armor plates, import 3D CAD meshes (`.stl`/`.obj`), configure projectiles, and set the 3D arena size.
2. **Tab 2 — `⚡ 3D Simulation Controller`**:
   - Choose **Physical Resolution** (`fast`, `balanced`, `hd`, `ultra`, `extreme`), **Log File Storage** (`compressed .npz`, `vtk_gz`, `vtk`), **Frames**, and **Substeps/Frame**.
   - Click **`▶ START NEW SIMULATION`** to start a fresh simulation from Frame `0000`.
   - Click **`⏩ CONTINUE FROM LOG (+Frames)`** to resume from the last frame in `logs_3d/` and simulate `+Frames` additional frames.
   - Monitor live telemetry cards (**Peak Velocity**, **Peak Pressure**, **Peak Temperature**, **Max Damage**) and the real-time console log.
3. **Tab 3 — `🎥 3D Particle Replay Studio`**:
   - Scrub through frames in discrete 3D Blinn-Phong particle mode, toggle individual materials on/off, orbit/pan/zoom the 3D camera, slice cross-sections, and export animated GIFs.
4. **Tab 4 — `✨ Smooth Plate Surface Viewer`**:
   - Identical controls and slicing/GIF capabilities with **Screen-Space Surface Reconstruction** (bilateral depth/albedo smoothing, 3D surface normals, SSAO) and **2× Sub-Frame Temporal Interpolation** enabled by default so MPM particles fuse into a continuous metallic plate.
5. **Top Header Utilities**:
   - **`🧹 Clean Old 7GB Logs`**: Scans `logs_3d/` and `logs/` for legacy uncompressed `.vtk` files and deletes them while keeping compressed `.npz` archives intact.

---

## 🛡️ 3D Armor Builder Studio (`armor_builder_3d.py`)

### Key Features & How to Use Them
- **🛡️ Complete Tank, Whole Turret & Whole Hull Armor Presets (`self.cbo_armor_preset`)**:
  - Located right at the top of the **🛡️ Armor Plates** tab (and in **`📚 Ballistic Presets`**), select any preset from the dropdown to immediately populate the 3D scene with authentic whole-tank enclosures, full turrets, whole hulls, or compound glacis arrays:
    - **🐾 Jagdpanther G1 Full Enclosure (13 Plates)**: Full 13-plate watertight enclosed hull and casemate directly extracted from the authentic 3D CAD mesh (`3,270 mm` width, `2,725 mm` height, `1:1` scale):
      - `80 mm FHA @ 55°` upper casemate glacis (German E-22 face-hardened armor steel)
      - `50 mm RHA @ -55°` lower hull glacis
      - `100 mm` cast Saukopf mantlet collar
      - `50 mm RHA @ 30°` left & right upper casemate sides
      - `16 mm RHA` horizontal overtrack sponson floor shelves
      - `40 mm RHA` vertical lower hull sides
      - `25 mm RHA` horizontal roof deck and belly floor
      - `40 mm RHA @ 35°` upper rear casemate plate & `40 mm RHA @ -30°` lower rear hull plate
    - **🐯 Tiger II (H) Whole Turret**: Full 6-plate Henschel production turret (`185 mm @ 10°` front plate, `150 mm` curved cast Saukopf mantlet collar, `80 mm @ 21°` port & starboard side plates, `80 mm @ 20°` rear bustle, and `44 mm` horizontal roof).
    - **🐯 Tiger II (P) Whole Turret**: Full 7-plate early Porsche/Krupp Vorserien-Turm (`100 mm` continuous 3D curved front with overhanging shot-trap chin, `100 mm` cast mantlet collar, `80 mm @ 20°` sides, `80 mm @ 20°` rear, `40 mm` roof, plus hull roof deck below the shot trap).
    - **🐯 Tiger II Whole Hull**: Full 10-plate enclosed hull (`150 mm @ 50°` upper glacis, `100 mm @ -50°` lower glacis, `40 mm` roof deck & `40 mm` floor belly, `80 mm @ 25°` upper sponsons, `80 mm` vertical lower sides, `80 mm @ ±30°` upper/lower rear).
    - **🐯 Tiger II Complete Tank**: 16 interlocking plates combining the Whole Hull + Whole Henschel Turret assembly into a complete vehicle.
    - **🚩 IS-3 Complete Pike-Nose Hull**: Full 12-plate watertight welded pike hull (`110 mm @ 56°/43°` continuous 3D V-prow welded pike nose glacis, `110 mm @ -55°` seamlessly mating lower glacis, `90 mm @ 31°` inverted-trough sponsons, `30 mm` horizontal sponson floors, `90 mm` vertical lower sides, `20 mm` roof deck & belly floor, `60 mm @ -48°` upper rear & `60 mm @ 45°` lower rear).
    - **🚩 IS-3 Whole Turret**: Full 6-plate "Frying Pan" cast turret (`220 mm` continuous 3D curved cast dome front, `250 mm` cast mantlet collar, `130 mm @ 30°` compound-curved sides, `90 mm @ 25°` rear bustle, `20 mm` cast roof).
    - **🚩 IS-3 Complete Tank**: 18 interlocking plates combining the Pike Nose Hull + Cast Dome Turret seated directly on the hull deck ring with zero elevation gap.
    - **🚩 IS-5 / T-10 Complete Tank**: 18 interlocking plates combining the `120 mm` Pike Nose Hull + `250 mm` Low-Profile Cast Turret.
    - **💥 T-90A / T-80U Complete Tank**: 17 interlocking plates featuring a Composite Hull Glacis (`60 mm RHA + 70 mm Ceramic + 50 mm RHA @ 68°`) + Kontakt-5 (4S22) Heavy ERA array, `80 mm` side skirts with ERA bricks, welded turret with composite cheeks + Kontakt-5 wedge flyer array, `250 mm` mantlet, and roof ERA tiles.
    - **💥 Kontakt-5 Heavy ERA + T-80U / T-90A Composite Glacis (`68°`)**: Free-flying reactive cassette (`16 mm` FHA flyer + `14 mm` 4S22 explosive + `6 mm` RHA backing) mounted ahead of a `60 mm RHA + 70 mm Ceramic + 50 mm RHA` main glacis.
    - **💥 Kontakt-1 Light 4S20 ERA Brick + 100mm Sloped RHA Glacis (`60°`)**: `8 mm` flyer + `14 mm` PVV-5A explosive + `8 mm` inner plate ahead of a `100 mm @ 60°` RHA glacis.
    - **💥 Relikt 3rd-Gen Dual-Flyer Heavy ERA + T-90M Composite Glacis (`68°`)**: Dual moving flyers (`18 mm` outer flyer + `16 mm` 4S23 explosive + `12 mm` counter-flyer + `14 mm` elastomer damper) over a `195 mm @ 68°` composite glacis.
    - **🐾 Panther Ausf. G Full Hull**: 10-plate enclosed hull (`80 mm FHA @ 55°` upper glacis, `50 mm @ -55°` lower, `16 mm` deck & floor, `50 mm @ 30°` sponsons, `40 mm` lower sides, `40 mm @ ±30°` rear).
    - **🐯 Tiger I Ausf. E Stepped Front Hull (`100 mm FHA @ 10°` + `100 mm @ -24°`)**, **🚩 T-34-85 Glacis (`45 mm @ 60°`)**, **🦅 M1A2 Abrams HAP-2 Heavy DU Turret Cheek (`55° Pitch / 20° Yaw`)**, **🛡️ Chobham Glacis (`55°`)**, **🛡️ Heavy NERA Sandwich (`68°`)**, **🛡️ Krupp FHA Belt (`120 mm @ 30°`)**, and **🛡️ Standard NATO RHA (`100 mm @ 45°`)**.
- **🎨 Parametric 3D Curved & Mitered Armor Engine**:
  - The simulator includes built-in continuous 3D mathematical surfaces:
    - `"tiger2_p_turret"`: Continuous J-curved plate from $+44^\circ$ brow through $0^\circ$ vertical to $-62^\circ$ overhanging downward shot-trap chin with barrel collar curvature.
    - `"saukopf_mantlet"`: 3D cast bell-shaped mantlet collar.
    - `"is3_pike_nose"` & `"is5_pike_nose"`: Watertight 3D V-prow welded pike nose meeting at a sharp prow spine ($z = 0$) with compound pitch and sweep angles.
    - `"is3_lower_glacis"` & `"is5_lower_glacis"`: Precision swept 3D lower glacis plates that mate seamlessly with the upper pike nose prow ($< 0.012\text{ mm}$ error across the entire swept 3D prow seam), smoothly transitioning from the sharp V-prow at the top to a straight belly edge at the floor.
    - `"cast_turret_dome"`: 3D compound-curved hemispherical "frying pan" cast dome turret ($18^\circ$ to $64^\circ$ elevation, $\pm 48^\circ$ azimuth).
  - You do **not** need to supply external 3D models to get authentic curves; however, you **can** import any `.stl` / `.obj` file via **`📥 Import 3D CAD`** if desired.
- **✂️ Vehicle Positioning & Domain Cropping Tools**:
  - **`🕹️ Shift All Plates`**: Shifts every armor plate in the scene by $(\Delta X, \Delta Y, \Delta Z)$ in millimeters, allowing you to freely position full-scale tanks anywhere in the arena without altering relative plate geometry.
  - **`🎯 Center on Selected Plate`**: Centers the entire vehicle assembly on the currently selected plate's position.
  - **`✂️ Crop Armor to Arena`**: Truncates any armor plates that extend beyond the simulation arena boundaries `[0, lx] × [0, ly] × [0, lz]`, removing out-of-bounds segments while preserving all in-bounds armor and **never touching ammunition or projectiles**.
- **Multi-Plate & Multi-Layer Composite Stacks**:
  - Add, duplicate, or remove plates in the **3D Armor Plates** tree.
  - Each plate has configurable **Height (Y)**, **Width (Z)**, **Pitch Tilt (`0°` default)**, **Yaw Angle (`0°` default)**, **Position (`X, Y, Z` offsets in mm)**, and **Boundary Anchor Mode** (`both_edges`, `all`, `back`, `bottom`, `top`, `free`).
  - Add multiple layers per plate (`MAT_RHA`, `MAT_FHA`, `MAT_CERAMIC`, `MAT_RUBBER`, `MAT_AL`, `MAT_TITANIUM`, `MAT_DU`, `MAT_TUNGSTEN`, `MAT_COPPER`, `MAT_SOFT_STEEL`, `MAT_EXPLOSIVE`) or create custom materials in the **🧪 Custom Materials** tab.
  - Adjust layer thickness using the numeric box or quick stepper buttons (`-20`, `-10`, `-5`, `+5`, `+10`, `+20` mm).
- **📥 Import 3D CAD Models (`.stl` / `.obj`)**:
  - Click **`📥 Import 3D CAD (.stl/.obj)`** to voxelize any ASCII/Binary STL or Wavefront OBJ 3D mesh into an armor plate.
- **🚀 3D Ammunition & Automatic Fuze Delay**:
  - Select from **`APFSDS`**, **`HEAT`**, **`APHE`**, **`APHECBC`**, **`HESH`**, **`HE`**, **`APCR`**, **`APCR_HOLLOW`**, **`APCBC`**, **`APC`**, or **`AP`**.
  - **Automatic Fuze Delay Calculation**: Changing **Shell Type**, **Calibre [mm]**, or **Speed [m/s]** automatically updates **Fuze Delay [s]** to the calibrated default for that shell and calibre (while still allowing manual override).
  - Click **`🚀 Round Presets`** for 1-click historical and modern munitions (including `120mm DM53 APFSDS`, `120mm DM12 HEAT`, `88mm PzGr 39 APHECBC`, `105mm L35 HESH`, `183mm FV4005 L4A1 Heavy HESH`, `122mm BR-471B APHE`, `105mm M1 HE Frag`).
- **🎥 3D Viewport Navigation & Reset Buttons**:
  - **Left-Drag**: 3D Orbit rotation (`Azimuth` & `Elevation`).
  - **`Ctrl + Left-Drag` / `Right-Drag`**: Pan / move camera across the canvas.
  - **Mouse Wheel**: Zoom in and out.
  - **Top Viewport Toolbar**:
    - **`🎯 Reset Tilt & Zoom`**: Resets tilt to `0°`, centers pan, and resets zoom to `100%`.
    - **`📐 Reset Tilt (0°)`**: Resets only the tilt/elevation angle to `0°` while keeping your current zoom and orbit azimuth.
    - **`🔍 Reset Zoom`**: Resets zoom and pan offset to default while keeping your current camera orientation.
    - **`🔪 Cutaway: ON/OFF`**: Slices open projectiles and multi-layer plates along the centerline.

---

## ⚡ 3D Simulation Controller & Resume Mode (`simulator_v8.py`)

### CLI Arguments Reference

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--device` | `auto` \| `cuda` \| `cpu` | `auto` | Compute backend (`auto` automatically switches to `.venv` CUDA GPU if available) |
| `--preset` | `fast` \| `balanced` \| `hd` \| `ultra` \| `extreme` | `None` (uses config or `balanced`) | Particle spacing preset: `fast` (12mm), `balanced` (8mm), `hd` (5mm), `ultra` (3.5mm), `extreme` (2.5mm) |
| `--frames` | `int` | `50` | Number of frames to simulate (or additional frames when `--resume` is used) |
| `--substeps` | `int` | `20` | Minimum MPM substeps per frame (auto-increased by Adaptive 3D CFL Protection when needed) |
| `--dt` | `float` | `2e-5` | Simulated time per frame in seconds (`20 µs` per frame) |
| `--spacing` | `float` | `None` | Explicit particle spacing in meters (overrides `--preset`) |
| `--format` | `compressed` \| `vtk_gz` \| `vtk` | `compressed` | Output format: `compressed` (`.npz`, 98% smaller), `vtk_gz`, or `vtk` |
| `--resume` | flag | `False` | **Continue simulating** from the latest frame/checkpoint in `--log-dir` |
| `--resume-frame` | `int` | `None` | Optional specific frame number in `--log-dir` to rewind and resume from |
| `--config` | `str` | `armor_config_3d.json` | Path to the 3D configuration JSON file |
| `--log-dir` | `str` | `logs_3d` | Output directory for frame logs and checkpoints |
| `--gif` | `str` | `None` | Optional output file path to automatically render an animated GIF upon completion |

### How Continue / Resume Mode (`--resume`) Works
1. **Exact Checkpoint Fast-Path (`logs_3d/checkpoint_latest.npz`)**:
   - Every 10 frames—and automatically when a simulation finishes or is aborted—the solver writes `checkpoint_latest.npz` containing the complete GPU state (`pos`, `vel`, affine matrix `C`, deviatoric `stress`, relative volume `J`, plastic strain `ep_pl`, fuze timers, and anchor flags).
   - Running with `--resume` (or clicking **`⏩ CONTINUE FROM LOG (+Frames)`** in the GUI) loads `checkpoint_latest.npz` directly into GPU VRAM without re-spawning particles, continuing seamlessly from `last_frame + 1` to `last_frame + frames`.
2. **Direct Frame Reconstruction Fallback (`frame_XXXX.npz`)**:
   - Even if `checkpoint_latest.npz` is not present, `--resume` automatically detects the particle spacing from `frame_0000.npz`, reconstructs the hydrocode state from the last `frame_XXXX.npz` / `.vtk`, and continues simulating.

---

## 🎥 Interactive 3D Frame Viewer & Tomography Studio (`frame_viewer_3d.py`)

### 1. Camera Movement, Orbit, Pan & Zoom Controls
- **Left-Click + Drag**: Orbit camera in 3D (`Azimuth` and `Elevation / Tilt Angle`, defaulting to `0.0°` tilt).
- **`Ctrl + Mouse Wheel`** (or **Camera Zoom Slider**): Smoothly zoom in and out (`20%` to `600%`), automatically scaling particle sphere splat radius with zoom.
- **`Ctrl + Left-Drag`**, **`Right-Click + Drag`**, or **`Middle-Click + Drag`**: Pan / move the camera across the viewport (`pan_x, pan_y`).
- **Mouse Wheel** (without `Ctrl`): Step forward/backward through simulation frames (`+1` / `-1`).
- **Reset Buttons (Top Viewport Bar & Left Sidebar)**:
  - **`🎯 Reset Tilt & Zoom`**: Resets tilt angle to `0°`, zoom to `100%`, pan to `(0, 0)`, and azimuth to `45°`.
  - **`📐 Reset Tilt (0°)`**: Resets only the tilt/elevation angle to `0°` while keeping your current zoom and pan.
  - **`🔍 Reset Zoom (100%)`**: Resets only zoom (`100%`) and pan (`0, 0`) while keeping your current camera angle.

### 2. Default Material Types View & Interactive Material Checklist
- **Default View Mode**: Starts in **`🎨 Material Types (`mat_id`)`** with an on-screen **ACTIVE MATERIALS** legend in the top-right corner of the 3D viewport.
- **Interactive Material Visibility Checklist**:
  - Whenever multiple materials are present in the log, a **`🧱 Materials Present`** checklist appears directly beneath the View Mode dropdown.
  - Check or uncheck any material (e.g., `RHA Armor Steel`, `Mechanical Fuze`, `Soft Steel Cap`, `High Explosive`) to show or hide it in real time (and in exported GIFs).
  - **High Explosive (`MAT_EXPLOSIVE`) is unchecked (hidden) by default** so expanding blast gas clouds do not obscure armor penetration and spall fragments—simply check its box anytime you want to visualize the explosive filler or blast cloud.
  - Includes **`All`** and **`None`** quick-selection buttons.

### 3. Dynamic 3D Cross-Section Slicing & Animated GIF Studio
- **1-Click Cutaway Presets**: `🔪 Side Cut`, `🔪 Top Cut`, `🍰 90° Wedge`, `📏 2D Slab`, and `📦 Full 3D Solid Volume`.
- **🎬 Export Animated GIF**: Renders your selected frame range and FPS using the **exact active camera angle, zoom, pan offset, cross-section slice, view mode, and material visibility checklist**.

---

## 🚀 3D CUDA GPU MLS-MPM Physics Engine (`mpm_solver_gpu.py`)

- **Hardware-Accelerated Taichi CUDA Engine (`TaichiMPMCore`)**:
  - Executes all 4 MPM substep kernels (`reset_grid`, `p2g`, `grid_op`, `handle_explosives`, `g2p_and_constitutive`) entirely inside NVIDIA GPU VRAM with zero PCIe host-device transfers during substeps.
- **🌌 Open Void Scene Boundaries**:
  - The Eulerian background grid includes a 3-cell padding margin (`+6` cells per axis, `px_n = pos * inv_dx + 3.0`) so particles inside the arena `[0, lx] × [0, ly] × [0, lz]` never experience B-spline stencil truncation near the boundary.
  - Any particle (spall, ejecta, or blast gas) that crosses outside `[0, lx] × [0, ly] × [0, lz]` enters the **open void** and is immediately deactivated (`mass = 0`, `volume = 0`) and removed from subsequent frame exports.
- **CFL & Thermodynamic Stability Guards**:
  - Velocity gradient components (`C`) and volumetric strain rates (`tr_d`) are clamped to physical CFL limits (`|tr_d| <= 0.15 / dt`), with bounded von Neumann-Richtmyer shock viscosity (`q_bulk <= 20 GPa`) and damage-attenuated solid thermal pressure so boundary or high-shock particles never trigger numerical pressure runaways.

---

## 💣 Ammunition Types & Automatic Calibre-Scaled Fuze Delays

`get_default_fuze_delay(shell_type, calibre_mm, speed_ms)` in [`material_models_3d.py`](file:///c:/Users/yatsu/OneDrive/python/APS%20overhaul/v8_simulator/material_models_3d.py) automatically calculates the default fuze delay whenever you change the shell type, calibre, or speed:

| Shell Type | Default Fuze Delay `[s]` | Scaling Behavior & Fuze Mode |
| :--- | :--- | :--- |
| **`HE`** | **`0.00002 s`** (`20 µs`) | Point-detonating nose contact fuze (`FUZE_CONTACT`) |
| **`HESH`** | **`0.00018 s`** (`180 µs` @ 105mm)<br>**`0.00028 s`** (`280 µs` @ 183mm) | Scales with `(calibre / 105)^0.75 * (730 / speed)` (`FUZE_INERTIAL_DECEL`) so large-calibre thin-walled HESH shells mushroom into a wide explosive pat before detonation |
| **`APHE`** | **`0.00025 s`** (`250 µs` @ 88mm)<br>**`0.00029 s`** (`290 µs` @ 122mm) | Scales with `(calibre / 88)^0.5` (`FUZE_TIME_DELAY`) for internal/post-perforation burst |
| **`APHECBC`** | **`0.00030 s`** (`300 µs` @ 88mm) | Scales with `(calibre / 88)^0.5` (`FUZE_TIME_DELAY`) to account for piercing + ballistic caps |
| **`HEAT`** | **`0.0 s`** | Instantaneous piezoelectric nose probe (`FUZE_CONTACT`) + Munroe-Neumann copper liner jet (`LINER_CONE`) |
| **`APFSDS`** | **`0.0 s`** | Sub-calibre long-rod kinetic penetrator (`compute_apfsds_geometry`) with multi-particle cross-section sub-sampling (`~57–121` DU particles per cross-sectional disc), 6 swept delta stabilizing fins, extruded Al fin collar over DU rear stem + tracer pellet, sabot buttress driving grooves + copper obturator collar, stepped anti-ricochet frustum shoulder, hardened WHA nose core, and ballistic windscreen |
| **`HVAP`, `APCR`, `APCR_HOLLOW`** | **`0.0 s`** | Sub-calibre Sintered Tungsten Carbide (`MAT_WC`) cermet core (Field `c`) inside a sacrificial aluminum carrier/windshield (Field `s`) that strips radially on impact; rigid flat punch with brittle oblique bending fracture & deflection |
| **`APCBC`, `APC`, `AP`** | **`0.0 s`** | Hardened `MAT_PROJECTILE_STEEL` kinetic penetrators; `APCBC` adds a `1.5 mm` stamped sheet-steel windscreen (`THIN_WINDSCREEN`) that shatters on contact and a soft steel AP cap (Field `s`) that cushions the nose against Face-Hardened Armor (`MAT_FHA`) |

---

## 💾 Log Compression & Legacy 7GB Log Cleaner

- **Ultra-Compressed `.npz` Archives (`98%` Disk Reduction)**:
  - Frame logs default to compressed binary `.npz` archives (`DataLogger3D.export_compressed`), shrinking a 7 GB HD/Ultra-HD run down to ~100–150 MB while loading 30× faster.
- **How to Clean Up Old Uncompressed `.vtk` Logs**:
  - **In the Desktop App (`aps_v8_app.py`)**: Click **`🧹 Clean Old 7GB Logs`** in the top-right header bar.
  - **In the 3D Frame Viewer (`frame_viewer_3d.py`)**: Click **`🧹 Clean Legacy 7GB Logs`** in the top-left folder card.

---

## 🔧 Core Functions & API Reference

| Module | Function / Class | Purpose |
| :--- | :--- | :--- |
| [`aps_v8_app.py`](file:///c:/Users/yatsu/OneDrive/python/APS%20overhaul/v8_simulator/aps_v8_app.py) | `APSUnifiedApp.start_simulation(resume=False)` | Auto-saves config and launches `simulator_v8.py` in new or `--resume` mode on a background thread with live telemetry. |
| [`simulator_v8.py`](file:///c:/Users/yatsu/OneDrive/python/APS%20overhaul/v8_simulator/simulator_v8.py) | `create_3d_armor_plate(solver, plate_dict, spacing, target_pos)` | Spawns a 3D multi-layer composite box plate or voxelized `.stl`/`.obj` CAD mesh into the MPM solver. |
| [`simulator_v8.py`](file:///c:/Users/yatsu/OneDrive/python/APS%20overhaul/v8_simulator/simulator_v8.py) | `create_3d_shell_projectile(solver, proj_dict, spacing, target_pos)` | Spawns an authentic 3D axisymmetric projectile (`APFSDS`, `HEAT`, `HESH`, `APHECBC`, `APHE`, `APCR`, `HE`, etc.) with multi-mode fuzes. |
| [`mpm_solver_gpu.py`](file:///c:/Users/yatsu/OneDrive/python/APS%20overhaul/v8_simulator/mpm_solver_gpu.py) | `MPMSolver3D.step(dt)` | Advances one MPM substep on the Taichi CUDA GPU (`TaichiMPMCore`) or multi-core Numba CPU backend. |
| [`mpm_solver_gpu.py`](file:///c:/Users/yatsu/OneDrive/python/APS%20overhaul/v8_simulator/mpm_solver_gpu.py) | `MPMSolver3D.save_checkpoint(path, frame_idx, spacing)` | Saves a complete compressed hydrocode checkpoint (`checkpoint_latest.npz`) for instant resume. |
| [`mpm_solver_gpu.py`](file:///c:/Users/yatsu/OneDrive/python/APS%20overhaul/v8_simulator/mpm_solver_gpu.py) | `MPMSolver3D.resume_from_log(log_dir, target_frame_idx, frame_path, spacing)` | Restores solver state from `checkpoint_latest.npz` or reconstructs directly from any `frame_XXXX.npz`/`.vtk` file. |
| [`material_models_3d.py`](file:///c:/Users/yatsu/OneDrive/python/APS%20overhaul/v8_simulator/material_models_3d.py) | `get_default_fuze_delay(shell_type, calibre_mm, speed_ms)` | Returns the calibrated default fuze delay in seconds scaled by shell type, calibre, and impact speed. |
| [`material_models_3d.py`](file:///c:/Users/yatsu/OneDrive/python/APS%20overhaul/v8_simulator/material_models_3d.py) | `compute_apfsds_geometry(calibre_mm, custom_length_mm, name)` | Computes authentic 3D APFSDS dimensions (`length_m`, `dart_r`, `r_fin_tip`, `r_hub`) for tank bores (`105–125mm`), autocannon darts (`30mm`), and direct rod diameters (`26–32mm`). |
| [`render_3d_batch.py`](file:///c:/Users/yatsu/OneDrive/python/APS%20overhaul/v8_simulator/render_3d_batch.py) | `fast_render_3d_viewport(...)` | Numba-accelerated 3D z-buffer sphere splatting renderer with camera orbit, `zoom`, `pan_x`, `pan_y`, cross-section slicing, and `visible_materials` filtering. |
| [`frame_viewer_3d.py`](file:///c:/Users/yatsu/OneDrive/python/APS%20overhaul/v8_simulator/frame_viewer_3d.py) | `FrameViewer3DApp.reset_tilt_angle()` / `reset_zoom_only()` / `reset_camera_view()` | Resets camera tilt (`0°`), zoom (`100%`), or full camera orientation/pan in the 3D Frame Viewer. |
| [`armor_builder_3d.py`](file:///c:/Users/yatsu/OneDrive/python/APS%20overhaul/v8_simulator/armor_builder_3d.py) | `ArmorBuilder3DApp.reset_tilt_only()` / `reset_zoom_only()` / `center_view()` | Resets camera tilt (`0°`), zoom (`100%`), or full 3D view in the Armor Builder Studio. |
#   A r m o r - P e n e t r a t i o n - S i m  
 