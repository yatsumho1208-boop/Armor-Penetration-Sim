# APS 3D Terminal Ballistics Lab — V9.15

[![Version](https://img.shields.io/badge/version-9.15.0-0ea5e9.svg)](#)
[![Engine](https://img.shields.io/badge/compute-NVIDIA%20CUDA%20%2B%20Numba%20CPU-10b981.svg)](#)
[![UI](https://img.shields.io/badge/desktop-PySide6%20%2B%20OpenGL%203.3-6366f1.svg)](#)
[![Python](https://img.shields.io/badge/python-3.12-f59e0b.svg)](#)
[![YouTube](https://img.shields.io/badge/YouTube-%40APSBallistics-ef4444.svg?logo=youtube&logoColor=white)](https://www.youtube.com/@APSBallistics)

A high-fidelity **3D GPU/CPU MLS-MPM Hydrocode & Terminal Ballistics Simulation Suite** built for simulating modern and WWII armor-penetration physics in full 3D — complete with a native Windows desktop app (`APS_Ballistics_Lab.exe`), a **60–144 FPS hardware OpenGL 3.3 viewport**, a **persistent warm Taichi NVIDIA CUDA engine**, **Cinema PBR smooth-surface rendering**, and **Director Mode** 24-bit MP4/GIF video export.

> **Why I built this:** I'm a huge tank enthusiast and couldn't find an armor penetration simulator that was both accurate enough and easy to use. I made a [2D version](https://github.com/yatsumho1208-boop/Armor-Penetration-Sim-2D) about a year ago, felt it could be much better, so I rebuilt it from the ground up in 3D :)
>
> **Try the Live 2D Web Demo:** https://yatsumho1208-boop.github.io/Armor-Penetration-Sim/sim/
>
> **Watch 3D Impact Shorts on YouTube:** https://www.youtube.com/@APSBallistics

---

## Table of Contents

- [Key Highlights (V9.15)](#key-highlights-v915)
- [Quickstart](#quickstart)
- [NVIDIA CUDA GPU Setup (Recommended)](#nvidia-cuda-gpu-setup-recommended)
- [Desktop Suite & Tools](#desktop-suite--tools)
- [3D Hydrocode Physics Engine](#3d-hydrocode-physics-engine)
- [Material Library (30 Materials)](#material-library-30-materials)
- [Ammunition Types & Presets](#ammunition-types--presets)
- [CLI Usage](#cli-usage)
- [Project Architecture](#project-architecture)

---

## Key Highlights (V9.15)

- **Cinema Visual Overhaul, Zero-Flicker Z-Buffer & Native Rust GPU Viewer Parity+ (`v9.15.0`)**: Added **CAD flat cutaway planes** (machined rim bevels & satin brushing), **deterministic zero-flicker Z-buffering** with tangent-plane grazing-slope filtering, **3-point studio lighting**, and turbulent volumetric **HE fire/smoke clouds** in `render_3d_batch.py` — plus full **WGSL parity+** in **`APS_FrameViewer.exe` v9.15.0** (inline GPU pinhole closing, wide plane-fit normals, world-locked 3D micro-grain, CAS edge sharpening, GPU spall spark streaks, optional studio floor shadow, live lighting controls, `1080p`/`1080×1920` Shorts/`4K` @ `60 FPS` export, 1-click **2-View Export**, and burn-in telemetry HUD).

- **Mott Stave Shell Fragmentation & Multi-Mode Armor Failure (`v9.14.0`)**: Wandering longitudinal seams + staggered transverse rings (`8` staves on `SAPHE-CBC`/`HE`, `6` heavy staves on low-filler `APHE`) with Field 4 crack-seam decoupling, `Field 1` early-expansion impulse coupling for small-cavity `APHE` (`88 mm PzGr 39` bursts into heavy curved chunks + intact nose), `dt`-scaled asymmetric HE gas→metal thermal cap (`< 0.85·Tm`), and tension-exempt armor ASB softening + weak-seam petal localization + hydrostatic plug-core suppression (CPU & GPU parity, HESH preserved, `NaN = 0` at Ultra `3.5 mm`).

- **Modular Hydrocode, Oblique Drag Calibration, `SAPHECBC` (SU-100Y) & Opt-In `HEAT v2`**: Split `mpm_solver_gpu.py` (`4,199 → 916` lines) into `mpm_cpu_kernels.py` + `mpm_gpu_core.py` (fixing a latent `--device cpu` crash), calibrated steel oblique bite (`De Marre -0.8%`, `60°` ricochet `471 m/s`, `Pz IV` T-34 `81.8%` HE, `Tiger II` SP `+55.4°`), added **`SAPHECBC`** naval shell + **`130mm PB-46A` (SU-100Y, `2,350 g TNT`)**, added opt-in pure JWL-driven **`--heat-model v2`** sandbox study, expanded `validate_physics.py`, and brought **`APS_FrameViewer.exe` v9.13.0** to parity with **Volumetric HE Fire/Smoke Plumes** & **A/B Split-Screen Compare**.

- **Mesh-Convergent Fracture, Shock Thermodynamics & 4-Case HD Calibration**: Two-stage Bažant crack-band scaling (`dx/7.5 mm`), Grüneisen adiabatic shock heating with latent melt arrest (`Cp_eff`), `rho0` Taylor-Quinney debris-heating fix (`1,669 K → 727 K`), true adiabatic JWL `V^(1+ω)` tail & projectile HE venting (HESH preserved), zero tensile glue on shattered APHE casings (`dmg >= 0.90`), distinct `RHA`/`CHA`/`HHS`/`FHA`/`SOFT_STEEL` petaling & shear-plugging bounds, assembly-level APHE `DUD_SHATTERED` & spaced-plate setback fix, realistic driving bands (`r > 0.92R`), and verified `HD` De Marre (`-1.0%` / `+1.9%`), `60°` ricochet, T-34 & Super Pershing benchmarks.

- **Authentic Mechanical Setback APHE Base-Fuze & Material-Aware Dynamic CFL**: Rigid-body axial deceleration striker integrator (`fuze_sensitivity_mm`, zero false arming on Oak logs/sandbags), **sparse `2×2×2` sub-block GPU `grid_op`** (**8× fewer threads**, **`0.9–1.0 ms/substep`** @ 153k HD on RTX 4070 SUPER), hoisted `p2g` block marking, and live `c_L_max` + shock-pressure dynamic CFL scaling.
- **Quantitative Ballistics Validation Suite (`tests/validate_physics.py`)**: Automated GPU benchmarks against **De Marre**, **Lanz-Odermatt / Tate-Alekseevskii**, **10% Ballistic Gel + Dynamic CFL**, and **Setback APHE Fuze filtering** with printed scorecard & `elevation = 0°` GIFs.

- **Native GPU Desktop App (`APS_Ballistics_Lab.exe`) & Standalone Rust Viewer (`APS_FrameViewer.exe`)**: Modern dark-mode **PySide6** suite + standalone **Rust / `wgpu` / `egui`** GPU viewer with **Smooth Surface Fusion**, **Cinema FX**, **PNG/MP4/GIF GPU export**, **Director Mode keyframes**, **2-point `mm` Caliper Ruler**, **persistent material color pickers**, and **GitHub Releases auto-publish**.
- **Persistent Warm NVIDIA CUDA Worker**: Keeps Taichi CUDA warm in VRAM between shots (`~1.1s` boot, `~0.4–4 ms/substep` on RTX 4070 SUPER) with cooperative `STOP` and active `4×4×4` sparse block bitmask acceleration.
- **6-Field Bardenhagen Multi-Body Contact**: Independently resolves sliding, friction, and hydrodynamic oblique bite across **Main Armor (`Field 0` / alternating `Field 5: t2`)**, **Penetrator Core (`Field 1`)**, **Sacrificial Cap/Jacket (`Field 2`)**, **ERA Reactive Flyers (`Field 3`)**, and **Fractured Debris (`Field 4`)**.
- **APIC-Synced Rifling Spin, Hollow Pipes & Slat Cage Arrays**: Body-axis COM spin (`C = W_spin`, `⚡ Auto Spin`), separate `Attack Pitch` / `Attack Yaw`, solid/concentric/hollow **`cylinder` / `rod`** armor (`thickness = radius`, `inner_radius`, `Roll [°]`), plus 1-click **`🔩 + Rod`**, **`🛢️ + Pipe`**, and **`🧱 + Slat Cage`** presets.
- **True Multi-Hit Follow-Up Mode (`--followup` / `🔫 FOLLOW-UP`)**: Preserves the full continuum state (`pos`, `vel`, `C`, `stress`, `pressure`, `damage`, `temp`, `ep_pl`, `J`, and per-plate ERA detonation) from the previous shot so flying spall keeps moving and damaged armor/ceramic weakens realistically against follow-up rounds.
- **Cinema PBR Smooth Surface & Director Mode**: 6-pass screen-space smooth solid reconstruction with 3D spatial-isolation detached-spall hiding, studio HDRI reflections, cast shadows, HDR thermal bloom, keyframed camera choreography (`Cut` / `Smooth Glide` + Impact Slow-Mo), and 24-bit H.264 `.mp4` / `.gif` export.
- **Full Ballistics Analytics**: Live `Lanz-Odermatt` & `De Marre` analytical penetration predictor, engagement range aerodynamic drag (`0–3,000 m`), automated binary-search `V50` Ballistic Limit Finder, Batch Parameter Sweep, 1-click `Validate Physics` benchmark suite, and self-contained HTML Ballistics Reports.

---

## Quickstart

### Option 1: Launch the Windows Desktop App (Easiest)
Double-click **`APS_Ballistics_Lab.exe`** inside `aps_simulator/` (zero terminal window, auto-connects to your CUDA environment).

### Option 2: Launch via Python
```bash
# Install dependencies (Python 3.12 recommended for Taichi CUDA)
pip install -r requirements.txt
pip install PySide6 PyOpenGL

# Launch V9.10 Modern GPU Desktop App (includes native V50 Finder, Batch Sweep & Validation):
python aps_desktop_app.py

# Or launch individual studio tools & regression checks directly:
python armor_builder_3d.py      # 3D Armor & Shell Builder Studio
python frame_viewer_3d.py       # Cinema PBR & Director Mode Viewer
python tests/run_regression.py  # Automated headless checks + GPU smoke tests (--quick for 2s check)
```

---

## NVIDIA CUDA GPU Setup (Recommended)

Taichi CUDA requires **Python 3.12** (64-bit) on Windows/Linux with an NVIDIA GPU (driver supporting CUDA 12+).

```powershell
# Example using uv (fast isolated Python 3.12 CUDA environment)
uv venv --python 3.12 "$env:USERPROFILE\.gemini\antigravity\aps_cuda_venv"
uv pip install --python "$env:USERPROFILE\.gemini\antigravity\aps_cuda_venv\Scripts\python.exe" `
    taichi numba numpy scipy matplotlib pillow imageio imageio-ffmpeg PySide6 PyOpenGL
```

> **Note:** `simulator_v8.py` and `APS_Ballistics_Lab.exe` automatically detect `.venv/` or `%USERPROFILE%\.gemini\antigravity\aps_cuda_venv` and switch to CUDA GPU automatically. If no NVIDIA GPU is present, the solver seamlessly falls back to the **Multi-Core Numba JIT CPU** engine.

---

## Desktop Suite & Tools

| Tool | Launch | Purpose |
| :--- | :--- | :--- |
| **V9.8 GPU Desktop App** | `APS_Ballistics_Lab.exe` / `aps_desktop_app.py` | Warm CUDA runner, 60–144 FPS OpenGL 3D live viewport (with translucent X-Ray), GPU X/Y/Z slicing, Follow Shell / Follow Armor, Follow-Up / Resume, Physics Tuner, native warm-CUDA `Validate Physics`, `V50 Finder` & `Batch Sweep`, GIF/MP4 export |
| **3D Armor & Shell Builder** | `armor_builder_3d.py` | Multi-layer angled & curved armor plates, STL/OBJ CAD import, compact ERA/composite screens, contoured SAPI plate, 2-axis tile duplication, APHE explosive filler cutaway, Range drag (`0–3,000 m`), Weight/LOS HUD, `Lanz-Odermatt`/`De Marre` predictor, 60-step Undo/Redo |
| **Native Rust GPU Viewer** | `APS_FrameViewer.exe` | Zero-lag `wgpu`/DX12 viewer with CAD flat cutaway planes, 3-point lighting & rim/yaw sliders, world-locked 3D grain, CAS sharpening, GPU spark streaks, studio floor shadow, A/B split compare, Director keyframes, `1080p`/`1080×1920`/`4K` @ `60 FPS` export, 1-click **2-View Export**, and burn-in telemetry HUD |
| **Cinema PBR & Director Viewer** | `frame_viewer_3d.py` | 6-pass Cinema PBR smooth surface, CAD flat cutaway & 3-point lighting, turbulent HE fire/smoke clouds, translucent Gel/Glass/Water mode, Director Mode camera keyframes + templates, 2-point `mm` Caliper Ruler, Particle Probe, A/B Split-Screen PNG & MP4 exporter, Session Color Picker, HTML Ballistics Report |
| **Headless Regression Suite** | `tests/run_regression.py` | Syntax, hybrid versioning, zero-Tkinter headless import check, preset/STL schema validation, and GPU smoke tests (`--quick` for fast checks) |

### Viewer Keyboard Shortcuts
- `Space`: Play / Pause
- `←` / `→`: Step backward / forward 1 frame
- `Home` / `End`: Jump to first / last frame
- `R`: Reset 3D camera
- `F5`: Run simulation (in Desktop App)

---

## 3D Hydrocode Physics Engine

Implemented with CPU + CUDA GPU parity in `mpm_solver_gpu.py` and `material_models_3d.py`:

- **Kinematics & EOS**: Exact exponential volume Jacobian (`J · exp(dt · tr D)`), 2nd-order midpoint Jaumann objective stress rotation, true Mie-Grüneisen Shock Hugoniot (`μ = 1/J − 1`), physical von Neumann–Richtmyer shock-front entropy heating, and hypervelocity metal vaporisation (`T ≥ T_vapor`).
- **Strength & Fracture**: Johnson-Cook viscoplasticity + 5-parameter triaxial fracture (`D1–D5`), spatially correlated 3D Weibull toughness flaws (coherent metal chunking), Maximum Principal Tensile Stress spallation (`σ₁ = −P + ⅔σ_eff`), and DU adiabatic shear banding (self-sharpening vs. WHA mushrooming).
- **Special Armor Mechanics**:
  - **ERA**: Per-plate independent detonation isolation (`plate_id` bitmask), Chapman-Jouguet detonation wave (`~7,800 m/s`), and Field-3 reactive flyer sliding contact.
  - **Ceramics (`SiC`)**: Johnson-Holmquist-2 (`JH-2`) pressure-dependent dwell hardening & comminution bulking.
  - **NERA & Composite**: Hyperelastic Mooney-Rivlin elastomer rebound, crushable Aluminum Foam blast attenuator, Soviet STEF Textolite, and tension–compression asymmetric Kevlar aramid spall blankets.
- **Pyrophoricity**: Multi-metal behind-armor ignition (`MAT_DU` 3,100 K fireball, `MAT_TITANIUM` white-hot sparks, `MAT_AL` spall-flash).

---

## Material Library (30 Materials)

| ID | Key | Material | Density (`kg/m³`) | Yield (`MPa`) | Hardness |
| :-: | :--- | :--- | --: | --: | --: |
| 0 | `MAT_RHA` | RHA Armor Steel (MIL-A-12560) | 7,850 | 820 | 300 HB |
| 1 | `MAT_TUNGSTEN` | Tungsten Heavy Alloy (WHA) | 17,600 | 1,750 | 420 HB |
| 2 | `MAT_AL` | Aluminum 7075 Alloy | 2,700 | 520 | 150 HB |
| 3 | `MAT_EXPLOSIVE` | High Explosive (Comp B / JWL) | 1,700 | 2 | — |
| 4 | `MAT_SOFT_STEEL` | Structural / Mild Steel (A36) | 7,850 | 250 | 120 HB |
| 5 | `MAT_COPPER` | Copper Shaped-Charge Liner | 8,960 | 90 | 80 HB |
| 6 | `MAT_FUZE` | Mechanical Base/Nose Fuze | 1,800 | 10 | — |
| 7 | `MAT_DU` | Depleted Uranium (U-0.75Ti) | 18,600 | 1,050 | 450 HB |
| 8 | `MAT_CERAMIC` | Silicon Carbide Ceramic (`SiC`) | 3,200 | 2,800 | 1,800 HB |
| 9 | `MAT_PROJECTILE_STEEL` | Hardened Cr-Mo Projectile Steel | 7,850 | 1,550 | 500 HB |
| 10 | `MAT_RUBBER` | NERA Hyperelastic Elastomer | 1,100 | 15 | — |
| 11 | `MAT_TITANIUM` | Titanium Ti-6Al-4V | 4,430 | 1,050 | 360 HB |
| 12 | `MAT_FHA` | Face-Hardened Steel (`FHA`) | 7,850 | 2,000 | 650 HB |
| 13 | `MAT_WC` | Sintered Tungsten Carbide (`WC-Co`) | 14,800 | 2,850 | 1,350 HB |
| 14 | `MAT_KEVLAR` | Kevlar 29 Aramid Spall Liner | 1,440 | 320* | 40 HB |
| 15 | `MAT_AL_FOAM` | Crushable Aluminum Foam | 520 | 18 | 15 HB |
| 16 | `MAT_TEXTOLITE` | Soviet STEF Textolite Composite | 1,850 | 240 | 65 HB |
| 17 | `MAT_CHA` | Cast Homogeneous Armor (`CHA`) | 7,800 | 740 | 260 HB |
| 18 | `MAT_HHS` | High-Hardness Armor (`Armox 500T`) | 7,850 | 1,450 | 500 HB |
| 19 | `MAT_CONCRETE` | Reinforced Concrete (`f'c = 40 MPa`) | 2,400 | 40 | 35 HB |
| 20 | `MAT_GOLD` | Pure Solid Gold (`99.9% Au`) | 19,300 | 120 | 25 HB |
| 21 | `MAT_SAND` | Silica Sand / Sandbag Fill (Mohr-Coulomb) | 1,650 | 2.5 | — |
| 22 | `MAT_WATER` | Liquid Water (Inviscid Cavitation Fluid) | 1,000 | 0 | — |
| 23 | `MAT_FABRIC` | Woven Burlap / Canvas Fabric | 650 | 5† | — |
| 24 | `MAT_JELLY` | 10% Ordnance Ballistic Gelatin | 1,060 | 0.8‡ | — |
| 25 | `MAT_GLASS` | Bulletproof / Laminated Glass (JH-2) | 2,500 | 900 | 550 HB |
| 26 | `MAT_LEAD` | Pure Lead (`Pb`, Ductile Heavy Metal) | 11,340 | 18 | 5 HB |
| 27 | `MAT_BONE` | Cortical Bone (Brittle Skeletal Insert) | 1,900 | 170 | 45 HB |
| 28 | `MAT_WOOD` | Oak Hardwood Timber (Fibrous Wood) | 750 | 55 | 12 HB |
| 29 | `MAT_ICE` | Crystalline Ice (`H2O`, Shock-Melting) | 917 | 12 | 4 HB |

*\*`MAT_KEVLAR` uses tension–compression asymmetric aramid physics (~180 MPa compression, ~1.2 GPa tensile membrane arrest). †`MAT_FABRIC` has 45 MPa tensile tear strength with low compressive stiffness. ‡`MAT_JELLY` models soft tearable hydrogel with -15 MPa cavitation cutoff for temporary wound cavities.*

---

## Ammunition Types & Presets

- **Kinetic Energy**: `AP`, `APC`, `APBC`, `APCBC`, `APCR`, `HVAP`, and `APFSDS` (`DU` / `WHA` / `WC` / `Steel` cores, e.g., `120mm DM53`, `M829A3`, `3BM60`, `3BM42`).
- **Chemical / Explosive**: `APHE`, `APHECBC`, & **`SAPHECBC`** (naval semi-armor-piercing, e.g., **SU-100Y `130mm PB-46A`**, `2,350 g TNT`) with customizable filler mass `[g]` & explosive type (`TNT`, `Explosive D`, `Fp.02 RDX-Wax`, `A-IX-2`, `Comp B`), `HE`, `HESH` (`105mm L35`, `183mm FV4005`), `HEAT` (`PG-7VL RPG-7`, `Panzerfaust 60`; opt-in pure JWL-driven `--heat-model v2`), and **Tandem-Charge HEAT** (`PG-7VR`, `9M133 Kornet`).
- **Tank Armor Presets (`presets/armor/`)**: `IS-3` (pike nose + CAD STL cast turret), `Tiger II (P)` & `(H)`, `Tiger I`, `Panther`, `T-34-85M Modernized`, `T-80U Kontakt-5`, `M1A2 SEP`, and `Leopard 2A6`.

---

## CLI Usage

```bash
# Run a Balanced (8mm) simulation for 60 frames on CUDA GPU and export MP4
python simulator_v8.py --preset balanced --frames 60 --mp4 scratch/out.mp4

# High-Definition (5mm) run with animated GIF export
python simulator_v8.py --preset hd --frames 50 --gif scratch/hd_test.gif

# Continue an existing simulation from the latest checkpoint
python simulator_v8.py --resume --frames 30

# True Multi-Hit Follow-Up: keep damaged armor + flying spall momentum, fire fresh shell
python simulator_v8.py --followup --preset hd --frames 40
```

| Resolution Preset | Particle Spacing | Eulerian Grid (`dx`) | Typical Use |
| :--- | --: | --: | :--- |
| `fast` | `12.0 mm` | `18.0 mm` | Quick aim & geometry sanity checks |
| `balanced` | `8.0 mm` | `12.0 mm` | Fast iteration & multi-hit tests |
| `hd` | `5.0 mm` | `7.5 mm` | Accurate penetration, shear bands & craters |
| `ultra` | `3.5 mm` | `5.25 mm` | Research-grade spall & HEAT jet resolution |
| `extreme` | `2.5 mm` | `3.75 mm` | High-density tank hydrocode (2M–4M+ pts) |
| `micro` | `2.0 mm` | `3.00 mm` | Ultra-fine ERA, burlap sandbags & ballistic gel |
| `precision` | `1.5 mm` | `2.25 mm` | Body armor & small-calibre precision (use compact arena) |

---

## Project Architecture

```text
aps_simulator/
├── APS_Ballistics_Lab.exe   # Native Windows GUI desktop launcher (zero console)
├── aps_lab.ico              # Multi-resolution application icon
├── version.py               # Single source of truth for APP_VERSION (9.13.0)
├── mesh_utils.py            # Pure-NumPy headless STL/OBJ parser & decimator
├── aps_desktop_app.py       # V9.13 PySide6 GPU Desktop App (+ native V50/Sweep/Validate)
├── gl_viewport_3d.py        # Hardware OpenGL 3.3 Core 3D particle viewport
├── cuda_worker_service.py   # Persistent warm Taichi NVIDIA CUDA worker
├── simulator_v8.py          # 3D simulation runner, geometry spawner & CLI
├── mpm_solver_gpu.py        # 3D MLS-MPM solver orchestrator & re-exports
├── mpm_cpu_kernels.py       # Numba JIT multi-core CPU fallback kernels
├── mpm_gpu_core.py          # Taichi CUDA GPU hardware-accelerated core
├── material_models_3d.py    # 30-material library, EOS/JWL/JH-2 & analytical predictors
├── data_logger_3d.py        # Async compressed .npz frame & telemetry logger
├── render_3d_batch.py       # Cinema PBR smooth-surface renderer & GIF/MP4 encoder
├── armor_builder_3d.py      # 3D Armor & Shell Builder Studio (CAD / STL / ERA)
├── frame_viewer_3d.py       # Cinema PBR, Director Mode, Probe, Ruler, A/B MP4 & HTML Report
├── simulation_config.json   # Master physics & material parameters
├── armor_config_3d.json     # Active armor & projectile matchup configuration
├── presets/                 # ammunition/ (42), plates/ (15), armor/ (10), scenarios/ (2), STL meshes
├── sandbox/heat_lab/        # Opt-in HEAT v2 emergent jet convergence study
├── tests/run_regression.py  # Automated headless checks & GPU smoke test suite
├── tests/validate_physics.py # Quantitative De Marre / Lanz-Odermatt / Gel / Setback / T-34 benchmarks
├── CHANGELOG.md             # Full release history (V8.3 -> V9.13.0)
└── requirements.txt         # Python dependencies
```

See [CHANGELOG.md](CHANGELOG.md) for the complete version history.
