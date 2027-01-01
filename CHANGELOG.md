# APS 3D Terminal Ballistics Lab V8 - Changelog & Release History

All notable releases, 3D hydrocode physics enhancements, visualizer upgrades, optimizations, and configuration changes for the APS 3D Terminal Ballistics Lab (V8 Suite) are documented in this log.

Format adheres to [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## 📑 Release Index

| Version | Release Date | Primary Highlights | Status |
| :--- | :--- | :--- | :--- |
| **[v9.15.0](#9150---2027-01-01)** | Jan 01, 2027 | 🎬 **Cinema Visual Overhaul, Zero-Flicker Z-Buffer & Native Rust GPU Viewer Parity+**: CAD flat cutaway planes with machined rim bevels, deterministic zero-flicker Z-buffering & tangent-plane grazing-slope filter, 3-point studio lighting (key + fill + grazing rim), upgraded incandescent HE fire/smoke clouds in `render_3d_batch.py`, plus full **WGSL/Rust parity+ in `APS_FrameViewer.exe`** (inline GPU pinhole closing, wide plane-fit normals, world-locked 3D micro-grain, CAS sharpening, 3D spall spark streaks, optional studio floor shadow, live lighting sliders, `1080p`/`1080×1920` Shorts/`4K` @ `60 FPS` export, 1-click **2-View Export**, and burn-in telemetry HUD) | **Current** |
| **[v9.14.2](#9142---2027-01-01)** | Jan 01, 2027 | 🩺 **Local Plain-Text Crash Reporter (`crash_reporter.py`)**: Zero-upload diagnostic `.txt` reports saved to `crash_reports/` covering Python exceptions (`sys.excepthook` / `threading.excepthook`), native C/Numba/CUDA/OpenGL segfaults (`faulthandler` sentinel promoted on next launch), plain-English cause diagnosis, hardware/CUDA/config context (with usernames scrubbed), Qt `CrashReportDialog`, worker/CLI/viewer integration, and native `rfd` error popup in `APS_FrameViewer.exe` | Verified |
| **[v9.14.1](#9141---2027-01-01)** | Jan 01, 2027 | 🛠️ **Hotfix — Non-`mat_id` Smooth Surface Render Crash**: Fixed parallel Numba out-of-bounds `vx_screen`/`vy_screen` access violation inside `render_screen_space_smooth_surface_numba` when rendering `damage`, `velocity`, `pressure`, or `temperature` colormaps (checked `n_vscr = vx_screen.shape[0]` instead of `n_spd`, plus guarded Pass 6b streak loop) | Verified |
| **[v9.14.0](#9140---2026-12-31)** | Dec 31, 2026 | 💥 **Mott Stave Shell Fragmentation & Multi-Mode Armor Failure**: Deterministic wandering longitudinal seams + staggered transverse rings (`8` staves on `SAPHE-CBC`/`HE`, `6` heavy staves on low-filler `APHE`), Field 4 crack-seam decoupling, `Field 1` early-expansion impulse coupling (`J < 4.5`) for small-cavity `APHE` (`88 mm PzGr 39` bursts cleanly into heavy curved chunks + intact nose), asymmetric `dt`-scaled HE gas→metal thermal conduction cap (`< 0.85·Tm`), plus **multi-mode armor failure** (tension-exempt ASB softening, weak-seam petal localization `ff_p < 0.78`, metallurgy-specific Weibull contrast for `RHA`/`CHA`/`HHS`/`FHA`, dead-center hydrostatic plug-core suppression `p > 2.2·s_eff`, HESH untouched) | Verified |
| **[v9.13.0](#9130---2026-12-31)** | Dec 31, 2026 | 🧩 **Solver Modularization, Oblique Drag Calibration, `SAPHECBC` (SU-100Y), Opt-In `HEAT v2` & Native Viewer Parity**: Split `mpm_solver_gpu.py` (`4,199 → 916` lines) into `mpm_cpu_kernels.py` + `mpm_gpu_core.py` (+ fixed latent CPU `block_active` crash), calibrated steel oblique bite (`De Marre -0.8%`, `60°` ricochet `471 m/s`, `Pz IV` T-34 `81.8%` HE, `Tiger II` SP `+55.4°`), added **`SAPHECBC`** naval shell type + **`130mm PB-46A` (SU-100Y, `2,350 g TNT`)** (`42` ammo presets), added opt-in pure JWL-driven **`--heat-model v2`** sandbox study, expanded `validate_physics.py` + fixed CLI `--help` / `--gif` `elevation = 0°`, and updated `APS_FrameViewer.exe` to `v9.13.0` with **Volumetric HE Fire/Smoke Plumes** & **A/B Split-Screen Compare** | Verified |
| **[v9.12.0](#9120---2026-12-27)** | Dec 27, 2026 | 🔬 **Constitutive Physics & Armor-Steel Calibration**: **Triaxial RHA/CHA/HHS/FHA Tensile Petaling (`14–22%`) & Confined Shear Plugging (`55%`, `ep_pl > 0.45`, `rubble_cap = 0.08Y`)**, **Two-Stage Bažant Crack-Band Fracture (`dx/7.5 mm` + `CHA`/`HHS` ASB)**, **Grüneisen Shock Heating + Latent Melt Arrest (`Cp_eff`) & `rho0` Debris-Heating Fix (`1,669 K → 727 K`)**, **4-Case HD Calibration** (De Marre `-1.0%` / `+1.9%` vs `410.5 m/s`, Oblique `60°` Clean Ricochet, Tiger I `80.1%` Core / `98.7%` HE & Pz IV `63.6%` HE / `100%` Fuze vs T-34 `45 mm @ 60°`), **Dynamic HUD `APP_VERSION` Sync** | Verified |
| **[v9.11.0](#9110---2026-12-27)** | Dec 27, 2026 | 💥 **Authentic Mechanical Setback APHE Base-Fuze (`fuze_sensitivity_mm` Striker Integrator — Zero False Arming on Oak Wood/Sandbags)**, ⚡ **Sparse `2×2×2` Sub-Block GPU `grid_op` (8× Fewer Threads) + Hoisted `p2g` Block Marking + Material-Aware Dynamic Adaptive CFL (`c_L_max` + Shock-Pressure Scaling, `~0.9–1.0 ms/substep` @ 153k HD)**, 📊 **Quantitative Ballistics Validation Suite (`tests/validate_physics.py`: De Marre, Lanz-Odermatt / Tate-Alekseevskii, Gel + CFL, Setback Fuze Filter)** | Verified |
| **[v9.10.0](#9100---2026-12-27)** | Dec 27, 2026 | 🛢️ **Hollow Cylinder / Pipe (`inner_radius`) + 1-Click `🛢️ + Pipe` & `🧱 + Slat Cage` Rod Array (`15` Plate Presets)**, 🚀 **Native Rust GPU Viewer `APS_FrameViewer.exe` v9.10.0 (`wgpu` Readback, `📸 Snap` PNG, Non-Blocking GPU `.mp4` / Pure-Rust `.gif` Export, Director Mode Keyframes, 2-Point `mm` Caliper Ruler, Viewport HUD `H`, Persistent Material Colors)**, 📦 **Auto GitHub Releases Publishing on `v*` Tags** | Verified |
| **[v9.9.0](#990---2026-12-26)** | Dec 26, 2026 | 🛡️ **6-Field Multi-Plate Contact Decoupling (`Field 5: t2` Alternating Parity + Removed Redundant `grid_m`/`grid_v` Atomics)**, 🎯 **APIC-Synced COM Rifling Spin (`C_init = W_spin`, `|L_end|/|L_0| = 1.0001`) + Separate `Attack Pitch`/`Attack Yaw` & `⚡ Auto Spin`**, 🔩 **New `cylinder` / `rod` Armor Shape (`thickness = radius`, Vertical Y Default + `Roll [°]` UI + 3D Shaded Preview + 1-Click `cylinder_rod.json` Preset)** | Verified |
| **[v9.8.0](#980---2026-12-25)** | Dec 25, 2026 | 🧹 **v9.8.0 Architecture Cleanup & Native Warm-CUDA Tools Suite**: Hybrid Versioning (`version.py` `APP_VERSION` + per-file `__module_version__`), Consolidated Single-Source `presets/` Library (`41` Ammo JSONs + `13` Plate JSONs, Removed Redundant `simulation_config.json` Block & Deduplicated `builtin_extra`), Pure-NumPy Headless `mesh_utils.py` (Zero-Tkinter CLI/CUDA Imports), Native PySide6 Warm-CUDA **`Validate Physics`**, **`V50 Finder`** & **`Batch Sweep`** (Retiring Legacy `aps_v8_app.py` & `smooth_frame_viewer_3d.py`), and Automated Headless Regression Suite (`tests/run_regression.py`) | Verified |
| **[v9.7.0](#970---2026-12-24)** | Dec 24, 2026 | 🔫 **True Jacketed Bullets (`SHELL_FMJ = 13` / `SHELL_JHP = 14`: Copper Gilding-Metal Jacket in Field 2 `SACRIFICIAL_JACKET` Around Lead/Steel Core + Hollow-Point Nose Cavity on `JHP`, Plus `.50 BMG JHP` & `20mm Copper-Jacketed Hollow-Point` Presets)**, 🦺 **1-Click Contoured Level IV SAPI Chest Plate (`presets/sapi_chest_plate.stl` + `🦺 + SAPI Vest` Button w/ Multi-Layer Curved Solid STL Mapping: `12mm SiC Ceramic` Front + `12mm Kevlar` Rear Hugging Ballistic Dummy)**, 🎬 **1-Click A/B Side-by-Side MP4 Video Exporter (`frame_viewer_3d.py`: 16:9 Side-by-Side & 9:16 Vertical Short Layouts, Synchronized Frames, Run Banners & End-Screen Hold)**, 🔮 **Live OpenGL 3.3 Translucent Gel / Glass / Water Mode (`gl_viewport_3d.py` + `aps_desktop_app.py`: 2-Pass Alpha-Blended X-Ray Toggle at 60–144 FPS)** | Verified |
| **[v9.6.0](#960---2026-12-24)** | Dec 24, 2026 | ⚡ **Frame Viewer V9.6 QoL & Performance Overhaul (`frame_viewer_3d.py`, `render_3d_batch.py`: Removed 7 Duplicate Sidebar Camera Buttons, New Video-Editor Bottom Transport Bar w/ `0.25×–2.0×` Speed & `⚡ Cache Playback` Background Pre-Renderer, Adaptive Half-Res Interactive LOD + `120 ms` Auto-Refine Debounce, `O(1)` `telemetry.csv` Lookup, `⛶ Zen` Fullscreen Canvas (`Tab`/`F11`), `HUD: ON/OFF` (`H`), Translucent Hotkey (`T`), and Silent `1`/`2`/`3` Saved View Shortcuts)** | Verified |
| **[v9.5.0](#950---2026-12-24)** | Dec 24, 2026 | 🔮 **2-Layer Depth-Accurate Translucent Gel / Glass / Water PBR Mode (`render_3d_batch.py`, `frame_viewer_3d.py`: Independent Opaque/Translucent Early-Z + Alpha-Blended Fresnel Pass Letting You Watch Bullets & Bone Ribcages Inside See-Through Amber Ballistic Gel Without Cutaways)**, 🚀 **Calibre-Sorted Expandable Tank & Gun Ammunition Arsenal (`armor_builder_3d.py`: Accordion Groups by Calibre & Tank Cannon from `.50 BMG` → `183mm FV4005`, Live Search, Expand/Collapse All + 19 New Heavy MG & Tank Shell Presets)**, 🧍 **1-Click Special Target Presets (`🧍 + Ballistic Dummy` Torso+Ribcage, `🪟 + Bulletproof Glass`, `🪵 + Oak Timber`, `🧊 + Ice Wall`) & Directional Oak Wood-Grain Anisotropy (`mpm_solver_gpu.py`)** | Verified |
| **[v9.4.0](#940---2026-12-24)** | Dec 24, 2026 | 🧪 **5 New Constitutive Materials (`NUM_MATERIALS = 30`: `MAT_GLASS` Bulletproof Laminated Glass w/ JH-2 Brittle Shatter Cones & Frosted PBR, `MAT_LEAD` Pure Lead w/ Soft Pancake/Mushroom Ductility & Projectile Core Support, `MAT_BONE` Cortical Bone for Ballistic Gel Skeletal Inserts, `MAT_WOOD` Oak Hardwood Timber w/ Fibrous Crushing, and `MAT_ICE` Crystalline Ice w/ `258 K → 273 K` Shock Pressure-Melting Slush)**, ⚡ **Pure-NumPy Scanline Solid & Shell STL Voxelizer (`simulator_v8.py`: 300× Faster & Immune to Taichi/OpenBLAS DLL Deadlock)** | Verified |
| **[v9.3.0](#930---2026-12-23)** | Dec 23, 2026 | 🍮 **10% Ordnance Ballistic Gelatin (`MAT_JELLY = 24`, `NUM_MATERIALS = 25`: Soft Tearable Hydrogel `1,060 kg/m³` With Water-Like Shock Hugoniot, Dramatic Expanding Temporary Cavity, Smooth `-15 MPa` Cavitation Cutoff, Glossy Amber-Honey Wet PBR Finish & 1-Click `🍮 + Ballistic Gel` Button)**, 📊 **Armor Priority & Boolean Overlap Carving (`armor_builder_3d.py` + `simulator_v8.py`: Drag-and-Drop + `▲`/`▼` Priority Reordering in Plates List + Vectorized `int64` 3D Voxel Carving So Higher-Priority Pieces Own Overlapping Space With Zero `2×`-Density Explosions)** | Verified |
| **[v9.2.6](#926---2026-12-23)** | Dec 23, 2026 | 🔥 **HEAT / RPG / Panzerfaust Numerical Overhaul (`simulator_v8.py`, `mpm_solver_gpu.py`: Decoupled Casing, Collar & Hollow Probe Tube into Field 2 `SACRIFICIAL_JACKET`/`THIN_WINDSCREEN` So Jets Never Self-Drag, Fixed RPG/Panzerfaust Rear Wall & Open Centerline, Removed Unphysical `jet_keep` Target Velocity Injection, Tightened HEAT CFL Wave Speed to `13,500 m/s` to Prevent Thin-ERA Tunneling, and Preset-Scaled Jet Tip Velocity `0.72×/0.88×/1.0×` — HESH 100% Untouched)** | Verified |
| **[v9.2.5](#925---2026-12-23)** | Dec 23, 2026 | 🛡️ **AP / APCBC / APHE / APHECBC Realism Overhaul (`mpm_solver_gpu.py`, `simulator_v8.py`: Authentic APHE Base-Fuze Setback Sensitivity Requiring `≥ 1.5%` of Hardened Steel Body Shocked `> 1.4 GPa` So Thin 5–10 mm Skirts Over-Penetrate Without Arming, Beefier `13% L` Blunt Soft-Steel Penetrative Cap on `APCBC`/`APHECBC`, Decoupled `SACRIFICIAL_JACKET` Driving Band & Guaranteed Fuze-to-Cavity Contact on `SHELL_APHE`)** | Verified |
| **[v9.2.4](#924---2026-12-23)** | Dec 23, 2026 | 🎯 **APCR & HVAP Physics & Geometry Overhaul (`simulator_v8.py`, `mpm_solver_gpu.py`, `material_models_3d.py`: Authentic Hollow Thin-Walled Ballistic Windshields Tagged `THIN_WINDSCREEN`, Extended WC-Co Penetrator Core Sectional Density, Fixed `MAT_WC` Tensile-Spall Damper & CFL-Safe Shear Modulus `185 GPa` So Cores Punch Flat RHA Cleanly While Shattering on Steep Slopes, Plus `core_material` Override Support)** | Verified |
| **[v9.2.3](#923---2026-12-22)** | Dec 22, 2026 | 🪨 **Optional `🪨 Material Microstructure (Jitter + Grain Flaws)` Pre-Simulation Mode (`--microstructure` CLI & Desktop App Tickbox: `±12%` Interior-Only Sub-Cell Position Jitter Keeping Outer Plate Faces Flat + 3D Macro-Grain Fracture Toughness Octave — Zero GPU Runtime Cost)**, ✨ **Fixed Depth-Cliff Normal Explosion & Black SSAO/Scorch Crush on Ultra Spall Shards (`render_3d_batch.py`: Depth-Gated `edge_cut` Facet Normals & Gleaming Raw-Steel Shrapnel Shading)** | Verified |
| **[v9.2.2](#922---2026-12-22)** | Dec 22, 2026 | ✨ **Jagged Faceted Metallic Spall Shards & Coherent Torn-Chunk Fusion (`render_3d_batch.py`: Replaces Round "Spall Balls" with Varied Angular/Wedge-Tapered Metallic Splinters, Flat-Faceted Glinting Normals, Sub-Cell Grid-Row Breakup Jitter & Dense Broken-Chunk Fusion)**, 🌤️ **Daylight Proving-Ground Horizon Sky Gradient** | Verified |
| **[v9.2.1](#921---2026-12-22)** | Dec 22, 2026 | 💨 **Optional Pre-Simulation `💨 HE Smoke Plume` Mode (`--he-smoke` CLI & Desktop App Tickbox: Late-Stage Atmospheric Gas Drag, Radiative Fireball-to-Smoke Cooling `3,800 K → 420 K` & Gentle Thermal Buoyancy on Expanded Gas `J > 4.5` — Zero Impact on HESH/HE Shockwave or Armor Damage)**, 🔥 **Volumetric Fire → Smoke Rendering Pass (`render_3d_batch.py` + `gl_viewport_3d.py`: Depth-Tested Soft Translucent Radial Puffs Transitioning Bright White-Orange Fireball → Fiery Ember → Dark Charcoal-Grey Smoke with Capped Opacity so Steel & Craters Stay Crisp)**, 📏 **Fixed `frame_viewer_3d.py` 2-Point Caliper Ruler Scale (`2.20×` Factor)** | Verified |
| **[v9.2.0](#920---2026-12-22)** | Dec 22, 2026 | 🗜️ **V9.2.0 Next-Gen Frame Compression (−64% Smaller / `2.77×` Over V9.0.1 `.npz`: `static_meta.npz` Deduplication, Lossless `uint16` Modular Delta + Byte-Shuffle Positions, Byte-Shuffled `float16` Velocity/Temp, Sqrt-Quantized `int8`/`uint8` Pressure & Stress) + Safe Verify-Before-Replace Retro-Compressor (`compress_runs_tool.py`)**, ⚡ **GPU & Host-I/O Speedups (On-GPU Energy & Mass Ledger, Lean Pre-Quantized Async Queue `−68%` RAM Copy, Dynamic Unused Bardenhagen Field Skip `use_era`/`use_cap`)**, 🧵 **Woven Burlap / Canvas Fabric (`MAT_FABRIC = 23`) + Automatic 1-Particle Burlap Outer Skin on Sandbags** | Verified |
| **[v9.1.2](#912---2026-12-21)** | Dec 21, 2026 | ✨ **ANSYS-Style Solid Surface PBR Upgrade (Fracture-Lip & Material-Seam Bilateral Preservation, CAD Crease/Bevel Accent, Dedicated Matte Concrete/Sand, 90% Metallic 24k Gold & Glossy Fresnel Water Finishes)**, 💥 **5th Bardenhagen Contact Field (`Field 4`: Momentum-Conserving Fractured Armor Debris / Crack-Decoupling for Snappy Metal Ripping & Clean Spall Detachment)**, 🔥 **HEAT Shaped-Charge Jetting Fix & Recalibration (Detonated Non-HESH Gas Decoupled to Field 2, Continuous Taylor-Angle Collapse & Free-Air-Only Standoff Collimation — Clean 250 mm+ RHA Penetration while Keeping HESH 100% Isolated)** | Verified |
| **[v9.1.1](#911---2026-12-21)** | Dec 21, 2026 | 🧪 **4 New Exotic Materials (`MAT_CONCRETE` 40 MPa Brittle Drucker-Prager, `MAT_GOLD` 19.3 g/cm³ Ductile 24k Au, `MAT_SAND` Granular Silica Sand, `MAT_WATER` Inviscid Cavitation Fluid `p >= 0`)**, 🧱 **Custom Pinched-Pillow Sandbag (`presets/sandbag_pillow.stl`) & Open-Top Ballistic Water Tank (`presets/water_tank_open.stl`) with 1-Click Armor Builder Buttons**, 🛠️ **Fixed Elastic Strain Energy Ledger Unit Scaling (`simulator_v8.py`)** | Verified |
| **[v9.1.0](#910---2026-12-21)** | Dec 21, 2026 | 💥 **HE / APHE / HEAT / ERA Physics Overhaul (Authentic QF HE Shell Anatomy w/ Nose Percussion Fuze, Copper Driving Band & Inert Rear Tracer, True `7,400 m/s` Front-to-Back Chapman-Jouguet Detonation Wave, APHE Fuze Shatter/Dud State, 5-State ERA `INTACT / DEAD_PRESSED / TRIGGERED / DETONATING / SPENT`, Free-Flight-Only HEAT Jet Collimation so ERA Disrupts Jets, Strict HESH Regression Lock)**, 📊 **Per-Frame Energy & Mass Conservation Ledger (`e_th_kj`, `e_el_kj`, `mass_kg`)**, ☀️ **Global Light / Daylight Sky Theme Toggle Across Entire Suite & `🔄 Reset Default` Simple Plate vs AP in Armor Builder** | Verified |
| **[v9.0.2](#902---2026-12-18)** | Dec 18, 2026 | ☀️ **Global Light / Daylight Sky Theme Toggle Across Entire Suite (`aps_desktop_app.py`, `gl_viewport_3d.py`, `render_3d_batch.py`, `frame_viewer_3d.py`, `armor_builder_3d.py`)**, ⚙️ **Desktop App `Compute:` GPU / CPU Backend Selector (`cuda_worker_service.py`)**, 🛡️ **Velocity-Gated ERA Initiation & 3D Armor Builder `.stl` Mesh Rendering Fix** | Verified |
| **[v9.0.1](#901---2026-12-16)** | Dec 16, 2026 | 🛡️ **Optional Gradual Hull-Impedance Rim (`--hull-mounted` / `Hull-Mounted Rim (HESH/HE Anchor)` Checkbox in Desktop App)**, 🎬 **Pre-Early-Z 3D Spatial-Isolation Spall Hiding Across All Colormaps + Crisp TrueType Segoe UI HUD (`render_3d_batch.py`)**, 🔫 **Full-State Multi-Hit `--followup` Spall Momentum Preservation**, 🎨 **Structural/Mild Steel A36 Color & OpenGL Velocity/Pressure Colormap Fixes** | Verified |
| **[v9.0.0](#900---2026-12-15)** | Dec 15, 2026 | 🚀 **Native Windows Desktop Application (`APS_Ballistics_Lab.exe` + `PySide6` Modern Dark UI + Custom Icon)**, ⚡ **Hardware-Accelerated OpenGL 3.3 Core 3D Viewport (60–144 FPS PBR Point-Sprites, 0-Lag GPU Shader X/Y/Z Slicing, Live Frame Streaming, `🎯 Follow Shell` & `🛡️ Follow Armor`)**, 🔥 **Persistent Warm Taichi CUDA Worker (`cuda_worker_service.py`) & 17× Faster Kernel Compile (`97.4s → 5.74s` via Loop-Unroll Optimization)**, 🏷️ **Unified V9.0.0 Versioning Across All Modules** | Verified |
| **[v8.24.0](#8240---2026-12-15)** | Dec 15, 2026 | 🛡️ **4th Bardenhagen Contact Field for ERA Reactive Flyers (`Field 3`: Independent Sliding/Oblique Contact vs. Main Armor & Penetrator)**, 🔫 **True Multi-Hit Follow-Up Shot Mode (`--followup` CLI & `🔫 FOLLOW-UP SHOT` Button Preserving Craters, Cracks, Damage & Spent ERA)**, 📏 **Engagement Range Aerodynamic Drag Slider (`0–3,000 m`) & 1-Click `💾 Save / 📂 Load Scenario` Bundles**, 🎥 **Frame Viewer `🛡️ Follow Armor (Auto-Track Target)`, `📸 Snap PNG` & `🔁 Ping-Pong Bounce Playback` + `📁 Exports` Header Shortcut** | Verified |
| **[v8.23.0](#8230---2026-12-14)** | Dec 14, 2026 | 🔬 **Core Hydrocode Physics Accuracy Overhaul (Exact Exponential Volume Jacobian `J·exp(dt·tr D)` & True Mie-Grüneisen Shock Hugoniot `μ = 1/J − 1`, Maximum Principal Tensile Stress Spallation `σ₁ = −P + ⅔σ_eff` for Planar HESH/AP Rear Scabbing, Physical Shock-Front Viscous Entropy Heating, Tension–Compression Asymmetric Kevlar Aramid Spall Blanket `MAT_KEVLAR`)**, 🧪 **1-Click Automated 3-Shot Ballistics Validation Benchmark Suite (`🧪 Validate Physics`)**, ⚙️ **In-App Live Physics & Material Parameter Tuner (`⚙️ Physics Tuner` for `simulation_config.json`)** | Verified |
| **[v8.22.0](#8220---2026-12-14)** | Dec 14, 2026 | 🚀 **Tandem-Charge HEAT Warheads (`PG-7VR RPG-7 Tandem` & `9M133 Kornet 152mm ATGM`: Forward Precursor clears ERA + Delayed Main Charge punches through), Per-Projectile `Fire Delay [µs]` (Multi-Hit & Autocannon Double-Taps), Live `Lanz-Odermatt` & `De Marre` Analytical Penetration Predictor in Builder**, 🎯 **Automated Binary-Search `V50` Ballistic Limit Finder (`🎯 Find V50...`) in Unified App**, 🎥 **Frame Viewer Interactive Timeline Marker Bar (🔴 Peak Shock Pressure & 🟡 Director Keyframes) & 1-Click Self-Contained `📄 Export HTML Ballistics Report`** | Verified |
| **[v8.21.0](#8210---2026-12-14)** | Dec 14, 2026 | 🎯 **New Armor Steel Grades (`MAT_CHA` 260 HB Cast Homogeneous Armor & `MAT_HHS` 500 HB High-Hardness Armox 500T), Rifled Projectile Spin (`spin_rpm`), Behind-Armor Spall Cone Half-Angle & Lethality Analytics in Verdict Report, Accurate-Shape `PG-7VL RPG-7` & `Panzerfaust 60` Bulbous HEAT Presets**, 🎬 **1-Click Director Mode Templates (`90° Orbit`, `Impact Cutaway`, `Thermal Reveal`) & Live `Preview KF` Viewport Playback**, ⚡ **1-Click `⚡ Quick Matchup` Loader in Builder, Click-to-Inspect `🔍 Probe` Particle Inspector, Non-Blocking Instant `telemetry.csv` Velocity/Pressure Plotter with `+ Overlay Curve` Multi-Run Comparison** | Verified |
| **[v8.20.0](#8200---2026-12-14)** | Dec 14, 2026 | 🎬 **Director Mode Multi-View Keyframes for GIF & 24-bit MP4 Export (Per-Frame Camera Orbit, Zoom, Slice, & Colormap with `Cut` / `Smooth Glide` Cosine Easing, Save/Load Storyboard JSON & Impact Slow-Mo Window)**, 🧪 **New Modern Materials: Crushable Aluminum Foam Blast Attenuator (`MAT_AL_FOAM`, `520 kg/m³`) & Soviet STEF Textolite Composite (`MAT_TEXTOLITE`, `1,850 kg/m³`) + JH-2 Ceramic Dwell Hardening + 1-Pass Eulerian Thermal Diffusion + Per-Plate Independent ERA Detonation**, 🛡️ **Armor Builder QoL: Live Weight & Areal Density (`kg` / `kg/m²`) HUD, 1-Click Compact Composite Screens (`BDD Brow`, `Chobham`, `MEXAS`, `Damped ERA`), 2-Axis Slope & Sideways (`Dup Z`) Tile Duplication, `T-34-85M Modernized` Preset**, 🎥 **Frame Viewer 2-Point `mm` Caliper Ruler & 1-Click A/B Split-Screen Run Comparison** | Verified |
| **[v8.19.0](#8190---2026-12-14)** | Dec 14, 2026 | 🚀 **CUDA GPU Engine Overhaul (~5.5–9× Faster on RTX 4070 SUPER: Active `4×4×4` Sparse Block Bitmask, Batched Async `step_n` Single-Sync Stepping, Periodic 3D Morton Z-Order Spatial Sorting, On-GPU Telemetry Reduction & Conditional Explosive Kernel Skip — `478k HD pts` at `3.9–4.0 ms/substep` / `0.26 s/frame`)**, 🎯 **2nd-Order Midpoint Jaumann Spin Rotation + Dynamic Adaptive CFL (`65→119` substeps on detonation) + Per-Frame `telemetry.csv` (KE & Momentum)**, 🎬 **24-bit H.264 `.mp4` Video Exporter (`--mp4` CLI + Frame Viewer Dialog) & 1-Click Visual Look Presets (`Studio Metal`, `Thermal`, `X-Ray Damage`, `Clean Raw`)**, 🖥️ **Unified App Live `V_pen`/`P_max` Sparkline, RTX VRAM Monitor, Auto-Open Viewer Toggle & Automated Batch Parameter Sweep (`runs/sweep_*`)** | Verified |
| **[v8.18.0](#8180---2026-12-12)** | Dec 12, 2026 | 💥 **Customizable APHE / HE / HESH Explosive Filler (Mass `[g]` + Explosive Type `TNT` / `Explosive D` / `Fp.02 RDX-Wax` / `A-IX-2` / `Comp B`, Dynamic Cavity & Wall-Thinning Physics, Coarse-Grid Yield Conservation, CPU & CUDA GPU Per-Particle JWL Yield Scaling, Live 3D Cutaway Preview)**, 📜 **Authentic Historical Fillers on All Historic Presets + New `85mm BR-365A` (164g TNT) & `75mm PzGr 39/42` (18g RDX-Wax)**, 🛠️ **QoL Suite: Fuze Travel-Distance Helper & Quick Pills, Arrow-Key Plate Nudging, 1-Click Frame Viewer `📂 Run` Switcher, Video-Editor Hotkeys (`Space`/`←→`/`Home`/`End`/`S`/`1-3`/`R`), Live Console `ETA`**, 🛡️ **IS-3 CAD STL Turret (`presets/IS-3_Turret_Update_2.stl`), Zero-Spike Radial Inward Extrusion, Mitered Pike Nose & V-Prow `is3_hull_roof`** | Verified |
| **[v8.17.1](#8171---2026-12-12)** | Dec 12, 2026 | 🛡️ **Tank Armor Preset Overhaul (`IS-3` Watertight Pike Nose + 220mm Oblate-Spheroid Cast Dome + Hull Roof, `Tiger II (P)` Exact Circular Shot-Trap Chin + Full Upper/Lower Glacis & Turret Roof, `Panther` Mantlet + 80mm Glacis)**, 🐾 **New `Tiger II (H)` Henschel 185mm Turret & `Tiger I Ausf. E` Presets**, 📐 **Exact Tangent-Cross-Product Curved Surface Normals (`material_models_3d.py`) & Auto-Arena/Aim Preset Loading (`armor_builder_3d.py`)** | Verified |
| **[v8.17.0](#8170---2026-12-12)** | Dec 12, 2026 | 🎯 **APFSDS Oblique Penetration Overhaul (Density-Weighted Hydrodynamic Contact Bite, Grid-Convergent Sub-Grid ASB, Fixed EOS Double-Counting)**, 🦺 **Kevlar Aramid Spall Liner (`MAT_KEVLAR`) + `M1A2 SEP` & `Leopard 2A6` Composite Presets**, 🚀 **Core Material Selector (`DU`/`WHA`/`WC`/`Steel`) + Attack Yaw + `M829A3` / `DM53 (WHA)` / `3BM60` / `3BM42` Presets**, 🛠️ **Armor Builder Slope-Aligned Slider, Live LOS Thickness HUD, `🎯 Aim at Plate` & 60-Step `Ctrl+Z/Y` Undo/Redo**, ✨ **Independent Armor (`80%`) / Shell (`20%`) / Broken Spall (`0–100%`) Smooth Controls, Pointed APFSDS Nose, Session Color Picker, Non-Blocking Viewer Startup, `💾 Archive Run`, Camera Bookmarks, `🎯 Follow Shell` & `📊 Penetration Verdict Report`** | Verified |
| **[v8.16.0](#8160---2026-12-07)** | Dec 07, 2026 | 🪨 **Emergent Coherent Metal Chunk & Rear-Face Spall Scab Fracture (3D Weibull Flaw Field + Crack-Band Localization)**, 🔥 **Authentic Multi-Metal Pyrophoricity (`MAT_DU` 3,100 K Behind-Armor Fireball, `MAT_TITANIUM` White-Hot Sparks, `MAT_AL` Spall-Flash, Non-Pyrophoric `WHA`)**, 💨 **True Hypervelocity Metal Vaporisation EOS (`T ≥ T_vapor`)**, 📘 **Cross-Device NVIDIA CUDA GPU Setup Guide in `README.md`** | Verified |
| **[v8.15.0](#8150---2026-12-07)** | Dec 07, 2026 | ⚡ **2-Pass Red-Black Parallel CPU P2G + Active-BBox Grid Ops (`14.3 ms/substep` / `69.8 substeps/s` on 111k HD particles)**, 💾 **Numba Disk Caching (`cache=True`) for Instant Sim & Viewer Launch**, 🚀 **Vectorized NumPy Plate Spawner (`920k pts` in `242 ms`, >100× faster)**, 🧵 **Async Fast-Zlib Frame Logger (`4.9 ms/frame` non-blocking)**, 🖥️ **Lazy Viewer Tabs + Live `V_pen` Dashboard Card + One-Click Ballistics Curve Plotter** | Verified |
| **[v8.14.0](#8140---2026-12-07)** | Dec 07, 2026 | 🎬 **V8.14 Cinema PBR 6-Pass Smooth Surface Renderer (Procedural Studio HDRI Reflections, 10-Step Screen-Space Directional Cast Shadows, Quarter-Res HDR Thermal Bloom, Velocity-Stretched Spall Spark Streaks, World-Locked Rolled-Steel Micro-Grain + Bright Raw Fractured Crater Steel, 2-Ring SSAO & ACES Filmic Tonemap)**, 🎛️ **`🎬 Cinema FX: ON/OFF` Toggle (Auto-Bypassed on Orbit Drag)**, 🛠️ **Fixed Cross-Band Seam Race & 1–2 px Micro-Crack Closing** | Verified |
| **[v8.13.0](#8130---2026-12-07)** | Dec 07, 2026 | 🐾 **Curved Tank Armor Presets (`Tiger II (P)` Porsche Shot Trap, `Panther` Mantlet Shot Trap, `IS-3` Pike Nose & Cast Dome, `T-80U` ERA)**, 📐 **Per-Plate `Plate Shape` Selector in 3D Armor Builder**, ✨ **Studio-Grade 5-Pass Smooth Solid Plate & Shell Renderer (Material-Aware Bilateral + 3×3 Normal Smoothing + PBR Metallic/Fresnel Shading + AA Silhouettes, Default On)**, 🛠️ **Fixed `2×` Temporal Interp Telemetry Tuple Crash** | Verified |
| **[v8.12.0](#8120---2026-12-07)** | Dec 07, 2026 | 🚀 **2–3M+ Particle Fused Parallel Early-Z Rasterizer (`25+ FPS` full res / `35+ FPS` drag LOD / `19 FPS` smooth surface @ 720p)**, 🎬 **Streaming Parallel GIF Export (`7.94 fps` on 2.5M pts, shared 256-color palette & selective `.npz` load)**, 📊 **Average Penetrator Velocity Telemetry (`V_pen` + `Vx`)**, 💥 **One-Click ERA (`K-5` / `K-1`), NERA & SiC Plate Presets**, 🔬 **`HD (5 mm)` Default Armor Builder Resolution** | Verified |
| **[v8.11.0](#8110---2026-12-02)** | Dec 02, 2026 | 💥 **ERA Chapman-Jouguet Detonation Wave Propagation (`7,800 m/s`, 100% Tile Detonation & `~1,136 m/s` Flyer Launch)**, 🧱 **Johnson-Holmquist-2 (`JH-2`) Ceramic Pressure Strength & Dilatational Bulking**, 🛞 **Hyperelastic Mooney-Rivlin NERA Elastomer Rebound**, 📐 **Full 5-Parameter Johnson-Cook Fracture (`D1–D5`)**, 🎯 **Inertial Setback Base Fuze Arming (`BdZ 5103`) & Stale Length Override Fix** | Verified |
| **[v8.10.0](#8100---2026-12-02)** | Dec 02, 2026 | ⚙️ **3-Field Bardenhagen Multi-Body Contact (`Target` / `Core` / `Sacrificial Jacket`)**, 💎 **Dedicated Sintered Tungsten Carbide (`MAT_WC`) vs. Ductile `WHA`**, 🛡️ **Authentic APCBC Sheet-Metal Windscreen (`THIN_WINDSCREEN`) & Soft AP Cap FHA Cushioning**, 🚫 **Deleted `core_keep` Velocity Override & Added Adaptive Sub-Calibre Grid**, ✨ **Smooth Plate Surface 3D Frame Viewer (`smooth_frame_viewer_3d.py`) & 2× Temporal Interpolation** | Verified |
| **[v8.9.0](#890---2026-11-07)** | Nov 07, 2026 | 🇺🇸 **US WWII 76mm Ammunition Family (`M93 HVAP-T`, `M79 AP-T`, `M62 APCBC`, `M62A1 APCBC-HE-T`)**, 🚀 **Dedicated `HVAP` (`SHELL_HVAP = 12`) Streamlined Aluminum Carrier Geometry**, 💥 **3D BMPT Axisymmetric Shaped Charge (HEAT) Copper Liner Collapse & Jet Collimation**, 🔄 **First-Principles Multi-Field Bardenhagen Contact** | Verified |
| **[v8.8.0](#880---2026-11-02)** | Nov 02, 2026 | 🎯 **3D Terminal Ballistics Physics Overhaul**, 🔄 **Oblique Ricochet Velocity Redirection (Forward to Horizontal/Vertical)**, 🛡️ **Bridgman High-Pressure Plasticity & Anti-Premature Shatter**, ⚙️ **APCR Tungsten Core Spall Confinement (Anti-Splitting)**, ⚡ **Depleted Uranium (DU) Adiabatic Shear Banding (ASB) Self-Sharpening vs WHA Mushrooming** | Verified |
| **[v8.7.0](#870---2026-11-01)** | Nov 01, 2026 | ⚡ **CAD Mesh Simplification & Decimation Studio**, 📐 **Standalone CAD to Armor Plate Studio (`cad_armor_studio.py`)**, 📁 **Centralized `presets/` Library (Armor, Scenarios, Ammo)**, 🧹 **Removal of Armor Presets**, ⚙️ **Centralized `simulation_config.json` Configuration**, ⚡ **FrameViewer Early-Z 400x Splatting Optimization (60+ FPS)**, 📱 **Collapsible Panels & Small-Screen 768p UI**, 🛠️ **Fixed JSON ndarray Serialization Error**, 🗑️ **Purged All `.bat` Files** | Verified |
| **[v8.6.3](#863---2026-10-29)** | Oct 29, 2026 | 🐾 **Authentic 1:1 3D CAD Mesh Support (`Jagdpanther.stl`)**, 🛡️ **3D-Printing Thickness Correction & Hollow Interior Extrusion**, 📐 **Vectorized Binary STL Parser**, ✂️ **Vehicle Positioning & Domain Cropping Tools** | Verified |
| **[v8.6.2](#862---2026-10-28)** | Oct 28, 2026 | 🌌 **Open Void Scene Boundaries (Out-of-Bounds Particle Removal)**, 🛡️ **Fixed Frame 40–50 Boundary Stencil & Thermal-Pressure Runaway Explosion**, ⏱️ **Calibre- & Speed-Scaled Default Fuze Delay (`HE`, `APHE`, `APHECBC`, `HESH`)**, ⏩ **Continue / Resume Simulation from Logs Mode (`--resume`)** | Verified |
| **[v8.6.1](#861---2026-10-28)** | Oct 28, 2026 | 🎨 **Material Types Default View Mode (`mat_id`)**, 🧱 **Interactive Multi-Material Visibility Checklist**, 🎥 **3D Camera Pan (`Ctrl+Drag`) & Zoom (`Ctrl+Scroll`)**, 📐 **0° Default Tilt & Hidden Default HE** | Verified |
| **[v8.6.0](#860---2026-10-28)** | Oct 28, 2026 | 🚀 **True NVIDIA CUDA GPU Hardware Acceleration (`TaichiMPMCore` on RTX 4070 SUPER)**, ⚡ **Ultra-HD 550k Particles at ~7.5 ms/substep (132+ substeps/sec)**, 🔄 **Automatic CUDA `.venv` Environment Switching** | Verified |
| **[v8.5.0](#850---2026-10-28)** | Oct 28, 2026 | 💾 **98% Log File Compression (.npz / .v8z)**, ⚡ **MPM Hydrocode 2x Speedup (1138+ Substeps/s)**, 🖥️ **Unified Desktop Application (`aps_v8_app.py`)**, 🧹 **7GB Log Cleaner Utility** | Verified |
| **[v8.4.1](#841---2026-10-27)** | Oct 27, 2026 | 🎯 **Terminal Ballistics Physics Recalibration**, 🛡️ **Armor Over-Strength Fixed**, 📉 **Compressive Failure Strain Capped**, ⛰️ **Failed Rubble Shear Limits** | Verified |
| **[v8.4.0](#840---2026-10-27)** | Oct 27, 2026 | 🔄 **Complete BHN Hardness Removal & Revert**, 🎯 **3D Shell Nose-Tip Coordinate Alignment**, 🌐 **Arena Domain Resizing & Persistence**, 📦 **3D Domain Constraint Wireframe Box**, 📥 **3D CAD Model Importer (.stl/.obj)** | Verified |
| **[v8.3.0](#830---2026-10-27)** | Oct 27, 2026 | 🎨 **Complete Dark Theme Overhaul** (Zero White Backgrounds), ⏱️ **HESH Fuze Delay Halved** | Verified |

---

## [9.15.0] - 2027-01-01

### Added & Improved
- **Python Cinema Visual Overhaul (`render_3d_batch.py`, zero physics changes):**
  - **CAD Flat Cutaway Plane:** Tags intact solid particles along active slice planes (`Side`, `Top`, `Axial`, `Quarter`, `Slab`), locks their normals strictly perpendicular to the cut axis, blocks bilateral blur across cut boundaries, and adds a 1-px machined rim bevel outline with satin brushing.
  - **Flat-Plate Normal Polish:** Widens weighted least-squares plane-fit normals on intact low-damage metal (`dmg < 0.12`) and runs 2-pass normal-aware `3×3` smoothing (`dot > 0.82`) to remove "orange peel" ripples on sloped armor while keeping 90° edges razor sharp.
  - **3-Point Studio Lighting:** Adds cool fill lighting and grazing rim backlighting (`rim_strength=0.55`, automatically halved on Light Theme so highlights never clip).
  - **Zero-Flicker Deterministic Z-Buffer & Tangent-Plane Grazing-Slope Filter:** Made `fused_project_and_zcull_numba` race-free, removed order-dependent Pass-1 depth-pulling and `d_reject` center-skipping (`0` differing pixels on stationary armor when unrelated objects move), switched solid particles to smooth spherical caps, and added minmod tangent-plane slope compensation to bilateral smoothing & exact-metric plane-fit normals (`resolve.wgsl`/`bilateral.wgsl` parity).
  - **Upgraded Volumetric HE Fire/Smoke Clouds:** Smooth cubic radial falloff with world-locked turbulent wispiness, incandescent gold → fiery orange-red → deep ember → soft charcoal smoke ramp (optical-depth edge contrast so staves and craters stay crisp through blasts), and tuned daylight bloom blend.
- **Native Rust GPU Viewer Parity+ (`APS_FrameViewer.exe` v9.15.0):**
  - **WGSL Pipeline Upgrades (`particles.wgsl`, `bilateral.wgsl`, `resolve.wgsl`, new `post.wgsl`):** CAD flat cutaway tagging & machined rim bevels, cut/damage-aware bilateral depth smoothing, inline GPU pinhole closing, wide weighted least-squares plane-fit normals, world-locked 3D steel micro-grain (reconstructed from depth with zero extra VRAM), 3-point studio lighting with interactive **Rim Light** & **Key Light Yaw°** sliders, optional **Studio Floor Shadow**, turbulent HE fire/smoke puffs, and fused **Contrast-Adaptive Sharpening (CAS)** + theme-aware bloom composite.
  - **GPU Spall Spark Streaks (`npz_loader.rs`, `renderer.rs`):** Decodes `vel` vectors only when needed and draws up to 8,192 velocity-stretched incandescent streaks in a separate `LineVertex` buffer (keeping `ParticleGpu` strictly at **24 bytes**).
  - **Export & Shorts Suite (`app.rs`, `exporter.rs`):** Added **`1920×1080` Full HD** (new default), **`1080×1920` Full HD 9:16 Short**, **`3840×2160` 4K UHD**, **`60 FPS`**, 1-click **2-View Export** (Pass 1 → Pass 2 with mode + azimuth offset), pure-Rust 5×7 bitmap **Burn Telemetry HUD** overlay, and a **Level 0°** quick-snap button.

---

## [9.14.2] - 2027-01-01

### Added
- **Local Plain-Text Crash Reporter (`crash_reporter.py`, `.gitignore`):** Stdlib-only diagnostic module (zero telemetry/network uploads) that writes structured `.txt` reports to `crash_reports/` with a plain-English **Likely Cause / Next Step** hint, full traceback or fault stack, OS/Python/CUDA/GPU VRAM/package info, active `armor_config_3d.json` & last `telemetry.csv` snapshot, and automatic `<USER>` path scrubbing.
- **Native Crash Capture (`faulthandler`):** Streams native C/Numba/CUDA/OpenGL fault traces into `crash_reports/.fault_<app>.log` (deleted cleanly on normal exit) and automatically promotes any leftover sentinel into a full `crash_*_native_*.txt` report on the next startup.
- **Suite Integration (`aps_desktop_app.py`, `cuda_worker_service.py`, `simulator_v8.py`, `frame_viewer_3d.py`, `armor_builder_3d.py`):** Added `CrashReportDialog` (Copy Report / Open Crash Folder) in the desktop app for live crashes, CUDA worker `ERROR` events, and previous-session native crashes; wired CLI and Tkinter viewers.
- **Rust Native Viewer Panic & Startup Dialog (`native_viewer/Cargo.toml`, `native_viewer/src/main.rs`):** Writes structured `crash_reports/crash_native_viewer_<ts>.txt` logs on panic or `wgpu` startup failure and pops up a native Windows error dialog pointing to the report file (skipped during `--self-test` / `--bench`).

---

## [9.14.1] - 2027-01-01

### Fixed
- **Non-`mat_id` Smooth Surface Render Crash (`render_3d_batch.py`):** Fixed a parallel Numba `access violation` inside `render_screen_space_smooth_surface_numba` when rendering `damage`, `velocity`, `pressure`, or `temperature` colormaps (where `vx_screen`/`vy_screen` are 0-length arrays while `speed_vals` has length `n`): bounds-checked against `n_vscr = vx_screen.shape[0]` instead of `n_spd`, and added `vx_screen.shape[0] == n` guard on the Pass 6b spark-streak loop.

---

## [9.14.0] - 2026-12-31

### Added & Improved
- **Cylindrical Mott Stave Shell Fragmentation & Filler-Ratio Scaling (`mpm_solver_gpu.py`, `mpm_gpu_core.py`, `mpm_cpu_kernels.py`):**
  - Added spatially correlated anisotropic Mott casing flaw fields (wandering longitudinal seams + staggered transverse rings, intact high-toughness nose ogive) for explosive shells (`APHE`/`APHECBC`/`SAPHECBC`/`HE`, strictly isolating `HESH` and `HEAT`).
  - Scaled seam layout automatically by actual explosive-to-casing mass ratio: high-filler **`SAPHE-CBC` / `HE`** (`f_he ≥ 5.5%`) use `8` crisp curved staves; thick-walled low-filler **`APHE`** (`f_he < 5.5%`, e.g. `88 mm PzGr 39`) use `6` heavier staves with wider crack planes and moderate interior toughness.
  - Extended **`Field 4`** contact decoupling to fractured projectile steel seams (`damage ≥ 0.92`) so hoop stress releases cleanly across open cracks.
  - **Small-Cavity `APHE` Early-Expansion Impulse Coupling:** Kept early detonated gas (`J < 4.5`, `FUZE_TIME_DELAY`, `he_yield > 1.15`) coupled directly in **`Field 1`** against thick APHE walls before venting via `Field 2` — giving `88 mm PzGr 39` (`59 g` RDX-Wax) realistic `150–200 m/s` radial fragmentation velocity instead of leaking out the rear fuze hole.
  - **Fixed Gas → Metal Thermal Boiling Bug:** Switched `grid_T` warming to `dt`-scaled `min(0.004, 15.0 * dt)` capped below `0.85·Tm` (keeping `0.012` cooling) so `4,500 K` HE gas never boils adjacent steel or copper driving bands past `T_vapor`, plus added `MAT_COPPER` elongation floor (`eps_f ≥ 1.40`).
- **Multi-Mode Armor Failure (`Plugging`, `Petalling`, `Brittle Chunking`) — CPU & GPU Parity:**
  - Split metallurgy-specific Weibull contrast on armor plates: ductile grades (`RHA`/`SOFT_STEEL`, `[0.48, 1.72]`) vs. brittle/hard grades (`CHA`/`HHS`/`FHA`, `[0.38, 1.85]`).
  - Exempted tensile bending (`p_val ≤ 0`) from armor ASB softening while preserving calibrated compressive `s_gate` (`p_val > 0.0`, `ep_pl > 0.04`).
  - Restricted tensile crack-band acceleration (`crack_loc`) to weak flaw planes (`ff_p < 0.78`) with boosted petal/chunk ductility (`1.35×` for `ff_p ≥ 0.90`), plus dead-center hydrostatic plug-core void suppression (`p_val > 2.2·s_eff` ductile / `2.4·s_eff` brittle) — keeping sheared armor chunks and rear exit petals solid and visible even with **`Hide Spall Dust` ON**.
  - **HESH kept intentionally untouched** for `v9.14.0`.
- **Ultra (`3.5 mm`) Verification Matrix (`NaN = 0`):**
  - Flat plugging (`88 mm AP vs 100 mm RHA @ 0°`), sloped `45°` breach (`49.5%` solid ejected chunks), `60°` oblique ricochet (`76 mm M79 vs 80 mm RHA @ -60°`: `+51.4°` deflection, `82.3%` intact, `0%` behind), thin-plate petalling (`75 mm AP vs 35 mm RHA @ 0°`), brittle cast chunking (`88 mm AP vs 80 mm CHA @ 0°`), `88 mm PzGr 39/43 APHE` (`59 g`: heavy curved chunks + intact nose), `130 mm PB-46A SAPHE-CBC` (`39` curved staves), `Pz IV H 75 mm vs T-34 45 mm @ -60°`, `105 mm M1 HE`, and `183 mm FV4005 HESH`.

---

## [9.13.0] - 2026-12-31

### Added & Improved
- **Modular 3-File Hydrocode Architecture (`mpm_cpu_kernels.py`, `mpm_gpu_core.py`, `mpm_solver_gpu.py`):**
  - Split the monolithic `4,199`-line `mpm_solver_gpu.py` into **`mpm_cpu_kernels.py`** (`1,615` lines, Numba CPU fallback), **`mpm_gpu_core.py`** (`1,728` lines, GPU probes + `TaichiMPMCore`), and slim **`mpm_solver_gpu.py`** (`916` lines, `MPMSolver3D` orchestrator with full backwards-compatible re-exports).
  - **Caught & fixed latent CPU fallback crash:** Removed two stray GPU-only `block_active` pastes (`ti.max`, `self.nx`, `self.block_active`) inside CPU `p2g_kernel_cpu` (`--device cpu` verified `40,887` pts, `NaN = 0`, `3.6–3.9 ms/substep`).
- **Steel Oblique Drag Calibration (`mpm_gpu_core.py` & `mpm_cpu_kernels.py`, CPU & GPU Parity):**
  - Preserved heavy-metal APFSDS (`rho_B > 12,000 kg/m³`) untouched while raising steel AP hydrodynamic bite threshold (`0.25–0.65 → 0.90–1.80 GPa`) and lowering partial crater-lip interlock (`psi_lock → 0.25·psi_lock`, `normal_gate 140..320 m/s`) so sloped `52°–60°` plates don't weld `v_tan = 0`.
- **New `SAPHECBC` Naval Shell Type & SU-100Y `130mm PB-46A` Preset (`material_models_3d.py`, `simulator_v8.py`, `armor_builder_3d.py`, `presets/ammunition/130mm_pb46a_saphecbc.json`):**
  - Added `SHELL_SAPHECBC = 15` (`SAPHECBC`/`SAPHE-CBC`/`SAPCBC` aliases), enlarged naval burster cavity (`0.07–0.64 L`, `0.78 R`), `TNT` default, `0.84×` De Marre factor, 3D cutaway preview, and setback fuze wiring (`42` ammo presets total).
  - **`130mm PB-46A` (`SU-100Y`):** `640 mm`, `870 m/s`, `2,350 g TNT` (`8,084` HE pts, `yield = 0.97×`, `wall = 24.3 mm`), `19 mm` setback sensitivity.
- **Opt-In Experimental Hydrocode `HEAT v2` (`--heat-model v2` / `"heat_model": "v2"`, CPU & GPU Parity):**
  - Disabled all scripted BMPT liner overrides (`v_collapse`, `v_jet`, `dv_in`, `0.15·v_t`, `0.65/0.35` G2P blend, and `jet_v_scale`) and kept detonated explosive gas in Field 1 so JWL pressure drives copper liner collapse directly. **Default remains `"v1"`** because `2.5 mm` is not yet grid-converged (`PG-7VL` `vTip_max`: `1,891 → 3,472 m/s` from `3.5 → 2.5 mm`).
- **Native Rust GPU Viewer `APS_FrameViewer.exe` v9.13.0 Parity (`native_viewer/`):**
  - Bumped `Cargo.toml` and UI header to **`v9.13.0`**.
  - Added **Volumetric HE Fire → Charcoal Smoke Plume** pass in `particles.wgsl` / `renderer.rs` / `app.rs` (default ON, zero extra pipelines/bind groups).
  - Added **A/B Split-Screen Run Comparison** (lazy dual `SceneRenderer`, synced camera/slice/mode, draggable split slider & A/B labels). *(Compiled via GitHub Actions CI.)*
- **CLI Fixes & Validation Lock-In (`simulator_v8.py`, `tests/validate_physics.py`):**
  - Escaped `%` in `argparse` help strings (fixing `--help` `TypeError`), enforced explicit `elevation=0.0` on `--gif`/`--mp4`, and added **Tiger I** & **Pz IV vs T-34 (`45 mm @ -60°`)** checks into `tests/validate_physics.py`.

### Verification
- `tests/run_regression.py --quick`: `16/16` `.py` modules, `42` ammo | `15` plate | `12` armor/scenario presets (`0` errors, zero Tkinter leak).
- **HD (`5.0 mm`) Stage 2 Calibration (`NaN = 0` on all 6 shots):**
  - De Marre `88 mm` vs `100 mm @ 0°`: **`407.2 m/s` (`-0.8%` vs `410.5 m/s`), `96.8%` behind**.
  - Oblique `60°` `76 mm M79` vs `80 mm @ -60°`: **`0.0%` behind, `+49.9°` clean ricochet, `471.0 m/s`** (`+60.6 m/s` less sliding drag).
  - Tiger I `88 mm` vs T-34 `45 mm @ -60°`: **`91.0%` core / `96.9%` HE / `100%` fuze, `303.6 m/s`**.
  - Pz IV `75 mm` vs T-34 `45 mm @ -60°`: **`32.7%` core / `81.8%` HE / `100%` fuze, `162.1 m/s` (`+34.9°`)**.
  - Tiger II `88 mm` vs Super Pershing (3-plate): **`558.7 m/s` (`+1.1°`) after P2, `+55.4°` deflect** off main CHA hull (improved from `+72.9°`).
  - SU-100Y `130 mm PB-46A` vs `100 mm @ -20°`: **`97.3%` core / `97.4%` HE / `100%` fuze, `804.8 m/s`, `P_max = 122.7 GPa`, `T_max = 4,500 K`**.
- **HEAT `v1` vs `v2` Sandbox Study (`sandbox/heat_lab/run_heat_v2_study.py`, `NaN = 0`, `0` cap hits):**
  - `PG-7VL`: `v1 @ 3.5 mm` `vTip_max = 7,324 m/s`, `44 mm` (`33.7%` `KE/E_HE`) vs `v2 @ 3.5 mm` `1,891 m/s`, `21 mm` (`20.9%`) vs `v2 @ 2.5 mm` `3,472 m/s`, `34 mm` (`21.9%`).
  - `Panzerfaust 60`: `v1 @ 3.5 mm` `7,492 m/s`, `117 mm` (`29.6%`) vs `v2 @ 2.5 mm` `3,010 m/s`, `0 mm` in `270 µs` (`8.6%`).
  - `120 mm DM12`: `v1 @ 3.5 mm` `8,840 m/s`, `159 mm` (`52.4%`) vs `v2 @ 2.5 mm` `5,472 m/s`, `89 mm` (`35.1%`).

---

## [9.12.0] - 2026-12-27

### Added & Improved
- **Two-Stage Bažant Crack-Band Mesh-Convergent Fracture (`mpm_solver_gpu.py` — CPU & GPU Parity):**
  - Crack nucleation (`damage <= 0.10`) stays mesh-independent while post-nucleation void propagation on target solids (`damage > 0.10`) scales by `clamp(dx / 0.0075, 0.50, 2.20)` so coarse previews and HD/Ultra runs converge much more closely.
  - Added `MAT_CHA` (cast armor) and `MAT_HHS` (high-hardness steel) to the target ASB shear-band localization list alongside `RHA`, `FHA`, `Soft Steel`, `Al`, and `Titanium`.
- **Grüneisen Adiabatic Shock Heating, Latent Melt Arrest & `rho0` Heating Fix (`mpm_solver_gpu.py` — CPU & GPU Parity):**
  - Added Richard's-Rule **latent heat of fusion arrest** (`Cp_eff` across Ice `271.15–275.15 K` and solid metal `Tm ± 25 K` mushy zones) and **Grüneisen adiabatic compression/expansion temperature coupling** (`-γ₀ T tr(D) dt` on intact/lightly-damaged solids).
  - **Fixed `25×` artificial heating bug on expanded failed debris:** switched both Taylor-Quinney plastic heating (`dT`) and shock viscous heating (`dT_q`) from Eulerian `rho_p = rho0 / J` to reference Lagrangian density **`rho0`**, dropping post-exit free-flight `T_max` on `HD` De Marre from **`1,669 K → 739 K`**.
- **Hardened `MAT_PROJECTILE_STEEL` & Armor-Steel Triaxial Calibration (`mpm_solver_gpu.py` — CPU & GPU Parity):**
  - Tuned projectile steel compressive Bridgman ductility (`1.0 + 1.8·min(8, P/Y)`), `eps_f_max` (`0.45 → 0.75`), and brittle shear-shatter gate (`1.80 → 2.35 GPa`) so WWII AP rounds penetrate flat `300 HB` RHA cleanly without premature self-shatter while preserving shatter on `650 HB` FHA/ceramic and full oblique ricochet.
  - Replaced the mild-steel `1.25` ductility fallback on quenched-and-tempered armor steels (`MAT_RHA`, `MAT_CHA`, `MAT_HHS`, `MAT_FHA`) with a **triaxial tensile petaling cap** (`max(0.14, 0.45·exp(-2.2·σ*))` for `p < 0`, matching real `MIL-A-12560` `14–22%` tensile elongation and eliminating the unbreakable rear-face hammock bulge) vs **`0.55` confined compressive shear plugging** (`p >= 0`), lowered the compressive ASB void-growth threshold (`ep_pl > 1.25 → 0.45`), and lowered the sheared-plug rubble friction cap (`0.12Y → 0.08Y`).
- **Validation Suite Expansion, Fuze/Geometry Fixes & Dynamic HUD Version Sync (`mpm_solver_gpu.py`, `simulator_v8.py`, `tests/validate_physics.py`, `render_3d_batch.py`):**
  - **Distinct Steel Fracture Grades (`mpm_solver_gpu.py`, CPU & GPU):** Split quenched-and-tempered armor steels into separate tensile/shear bounds — `MAT_RHA` (`14–22%` / `55%`), `MAT_CHA` cast armor (`9–15%` / `42%`, `ep_pl > 0.35`), `MAT_HHS`/`MAT_FHA` (`7–12%` / `36%`, `ep_pl > 0.35`), and `MAT_SOFT_STEEL` mild steel (`22–32%` / `70%`, `ep_pl > 0.60`, `rubble_cap = 0.08Y` instead of the `1.25` taffy fallback).
  - **Assembly-Level `DUD_SHATTERED` & Spaced-Plate Setback Fix (`mpm_solver_gpu.py`, CPU & GPU):** Base-fuze dud failure now triggers only when `> 50%` of active `MAT_FUZE` particles shatter (instead of per-particle checks), air-gap setback bleed-back reduced `2.0e5 → 2.5e4 * dt` so spaced plates accumulate properly, and `a_preload` scales cleanly down to `25k g` on heavy large-calibre APHE shells.
  - **Realistic Copper Driving-Band Thickness (`simulator_v8.py` `9.12.0`):** Tightened driving bands from `r > 0.86 R` to `r > max(0.92 R, R - 1.15·spacing)` across `APCBC`, `APHECBC`, `APC`, and `APHE` (`128 mm` Cu band `1.33 → 0.73 kg`, `122 mm` `1.11 → 0.56 kg`).
  - **Adiabatic JWL Energy-Conservation & Bursting-Shell Shrapnel Fix (`mpm_solver_gpu.py`, CPU & GPU):** Fixed JWL `term3` to true adiabatic `(ω E0) / V^(1+ω)` with high-expansion venting fade (`J = 8 → 14`) on projectile HE (strictly preserving `HESH_PLASTIC_HE`), and zeroed tensile `res_factor` on shattered projectile steel (`damage >= 0.90`) so internal APHE blasts burst into realistic fragments instead of ballooning.
  - Added **Test 5 — Oblique `60°` RHA Ricochet** (`76mm M79 AP` vs `80mm RHA @ -60°`) using true signed rear-normal plate distance.
  - Replaced hardcoded **`V9.0`** HUD banner strings in `render_3d_batch.py` with dynamic **`V{APP_VERSION}`**.

### Verification
- `tests/run_regression.py --quick`: `14/14` `.py` files passed, `41` ammo | `15` plate | `12` armor/scenario presets validated (`0` errors, `APP_VERSION=9.12.0`).
- **4-Case `HD` (`5.0 mm`) Calibration Scorecard (`NaN = 0` across all 4, RTX 4070 SUPER):**
  - **De Marre `88 mm AP` vs `100 mm RHA @ 0°`** (`153k pts`, `0.95 ms/substep`): **`96.8%` behind plate** (`96.7%` core), **`v_res_all = 406.5 m/s` (`-1.0%`) / `v_res_beh = 418.4 m/s` (`+1.9%`)** vs empirical **`410.5 m/s`**, `T_max = 726.6 K` (fixed from `1,669 K`).
  - **Oblique `60°` `76 mm M79 AP` vs `80 mm RHA @ -60°`** (`225k pts`, `1.40 ms/substep`): **`0.0%` behind plate**, clean upward ricochet at **`+51.0°`** (`v_res = 410.4 m/s`, `T_max = 586.7 K`).
  - **Tiger I `88 mm PzGr 39` vs T-34 `45 mm RHA @ -60°`** (`133k pts`, `0.73 ms/substep`): **`80.1%` core / `98.7%` HE / `100.0%` fuze behind plate** (`65.4%` all-proj incl. discarded cap/windscreen), **`v_res_beh = 353.1 m/s`**, normalized to **`-9.2°`**, full APHE detonation cavern behind the breached glacis.
  - **Panzer IV H/J `75 mm PzGr 39` (`285 mm`, `6.75 kg`) vs T-34 `45 mm RHA @ -60°`** (`129k pts`, `0.70 ms/substep`): full breach delivering **`63.6%` HE / `100.0%` fuze / `31.7%` core behind plate** (`27.7%` all-proj, **`v_res_beh = 191.1 m/s`**, jumped from `7.1%` core / `25.6%` HE), detonating right inside the rear breach of the `90 mm` LOS glacis.
- `tests/validate_physics.py --quick` (`fast`, `NaN = 0`): **Setback 4A (Oak Only)** `trig/det = 0/0` (**PASS**), **Setback 4B (Sherman 38 mm + Logs)** detonated at `900.0 µs` (**PASS**), **Gel + Dynamic CFL** `c_L_max = 4,761 m/s` (`-44.0%`, **PASS**), **Lanz-Odermatt DM53** perforated (`v_lead = 923 m/s`, **PASS**).

---

## [9.11.0] - 2026-12-27

### Added & Improved
- **Authentic Mechanical Setback APHE Base-Fuze (`mpm_solver_gpu.py`, `simulator_v8.py`, `armor_builder_3d.py`, `presets/ammunition/*.json`):**
  - Replaced the legacy `1.5% > 1.4 GPa` nose-tip pressure trigger on `FUZE_TIME_DELAY` with a true **rigid-body axial deceleration / setback striker integrator** (`proj_fuze_cfg` on both CUDA GPU and Numba CPU paths, persisted in `checkpoint_latest.npz`).
  - Integrates excess deceleration above spring preload `a_preload` (5 µs EMA-smoothed axial body velocity) against setback impulse `dv_arm`, parameterized by real **`fuze_sensitivity_mm`** RHA equivalent (`14.0 mm` for German `PzGr 39`, `19.0 mm` for Soviet `BR-365A` / `BR-471B` / `BR-540B`). Soft targets like Oak Hardwood logs and sandbags no longer falsely detonate heavy APHE shells prematurely.
  - Added **`Fuze Sens [mm]:`** input field in Armor Builder (`blank = auto` historical default) and explicit `"fuze_sensitivity_mm"` metadata on 6 historical APHE/APHECBC ammunition presets.
- **Sparse `2×2×2` Sub-Block GPU `grid_op` & Material-Aware Dynamic Adaptive CFL (`mpm_solver_gpu.py`, `simulator_v8.py`):**
  - Upgraded `TaichiMPMCore.grid_op` to a **sparse `2×2×2` sub-block launch** (**8× fewer threads launched** vs full grid sweep, skipping empty `4×4×4` air blocks in 1 cycle) and hoisted `block_active` marking out of the 27-iteration `p2g` stencil loop (`1–8` writes vs `27`).
  - Added `MPMSolver3D.get_max_material_wave_speed()` computing active longitudinal P-wave speed $c_L = \sqrt{C_0^2 + \frac{4}{3}G/\rho_0}$. Dynamic adaptive CFL now scales substeps from live active `c_L_max`, peak velocity, and shock pressure (`c_shock_extra`), lowering the default `--substeps` floor from `20` to `10` so soft-material runs (Ballistic Gel / Water / Wood) run noticeably faster while explosive blasts automatically tighten `dt`.
- **Quantitative Ballistics Validation Benchmark Suite (`tests/validate_physics.py`):**
  - Added headless GPU validation suite checking real empirical terminal ballistics benchmarks (**De Marre** WWII 88 mm AP vs 100 mm RHA, **Lanz-Odermatt / Tate-Alekseevskii** 120 mm DM53 vs 200 mm RHA, **10% Ballistic Gel + Dynamic CFL**, and **Setback APHE Fuze 4A Oak-Only / 4B Angled Sherman 38 mm Side + Oak Logs**) with printed scorecard, GPU throughput (`ms/substep`, `M pts·steps/s`), and `elevation = 0°` animated GIFs in `scratch/`.

### Verification
- `tests/run_regression.py --quick`: `14/14` `.py` files passed, `41` ammo | `15` plate | `12` armor/scenario presets validated (`0` errors, zero-Tkinter check passed, `APP_VERSION=9.11.0`).
- `tests/validate_physics.py --quick` on RTX 4070 SUPER (`NaN = 0` across all 5 cases):
  - **Setback 4A (88 mm APHECBC vs Oak Log Only):** `trig/det = 0/0`, `dv_acc = 0.0 m/s` (**PASS** — HE filler remains intact).
  - **Setback 4B (88 mm APHECBC vs Angled Sherman 38 mm Side + Oak Logs):** ignored oak logs, armed on RHA (`dv_acc = 27.5 m/s`), detonated at `900.0 µs` behind breached hull (**PASS**; CFL stepped `24 → 31 → 42 → 32` substeps/frame dynamically).
  - **Gel + Dynamic CFL (`.50 BMG FMJ` vs 300 mm Gel):** `c_L_max = 4,761 m/s` (`-44.0%` vs hardcoded `8,500`), `18 sub/f` (**PASS**).
  - **Lanz-Odermatt DM53 (`fast`):** perforated 200 mm RHA (`v_lead = 925 m/s`, **PASS**).
  - **De Marre 88 mm AP vs 100 mm RHA:** stopped on `fast` (`12 mm` staircase effect), verified at `HD` (`5.0 mm`, `153,086 pts`) breaking out the rear face at **`0.9–1.0 ms/substep`** (`~153–170 M pts·steps/s`, `0.05 s/frame`, `V_pen = 327.8 m/s` / `V_max = 430.6 m/s` at `900 µs`).

---

## [9.10.0] - 2026-12-27

### Added & Improved
- **Hollow Cylinder / Pipe & Slat Cage Array (`simulator_v8.py`, `armor_builder_3d.py`, `presets/plates/hollow_pipe.json`):**
  - Added optional **`inner_radius` [mm]** hollow bore support to `"cylinder"` / `"rod"` shapes (wall clamped `>= 1` particle, smooth inner bore preserved under microstructure jitter, annular mass/particle budget, and shaded inner-bore / annular-cap / cutaway 3D preview in Armor Builder).
  - Added `presets/plates/hollow_pipe.json` (`15` plate presets total) and a new **`Rods/Bars:`** Armor Builder quick-add row with **`🔩 + Rod`**, **`🛢️ + Pipe`**, and **`🧱 + Slat Cage`** (spawns 5 horizontal `roll=90°` `R=14mm` steel rods spaced `70 mm` apart, slope-aligned in front of the selected plate).
- **Native Rust GPU Viewer `APS_FrameViewer.exe` v9.10.0 (`native_viewer/`):**
  - Added `wgpu` framebuffer readback (`COPY_SRC` + 256-byte row-aligned staging buffer), **`📸 Snap`** PNG export, and non-blocking GPU **`.mp4`** (`ffmpeg` pipe, auto-detects `PATH` or `aps_cuda_venv` `imageio_ffmpeg`) & pure-Rust **`.gif`** export (`1280×720`, `960×540`, `720×1280` vertical Short @ `12/20/30 FPS`, live progress bar + cancel).
  - Added **Director Mode Keyframes** (`📌 +KF(n)`, `Prev KF` cosine-eased orbit/zoom/pan interpolation), **2-Point `mm` Caliper Ruler** (`📏 Ruler`, right-click/`Esc` clears), **Viewport Telemetry HUD** (`H`), **Persistent Material Colors** (`native_viewer_colors.json`), and synced title/banner to **`v9.10.0`**.
- **Automated GitHub Releases Publishing (`.github/workflows/build_native_viewer.yml`):**
  - Pushing a `v*` tag now automatically builds, tests, zips, and publishes `APS_FrameViewer.exe`, `APS_FrameViewer-Windows-x64.zip`, and `aps_lab.ico` to GitHub Releases with auto-generated release notes.

### Verification
- `tests/run_regression.py --quick`: `14/14` `.py` files passed, `41` ammo | `15` plate | `12` armor/scenario presets validated (`0` errors, zero-Tkinter check passed).
- Static WGSL check against `naga-22.1.0` `RESERVED` keywords: `0` errors across all 5 shaders (`particles.wgsl`, `lines.wgsl`, `bilateral.wgsl`, `resolve.wgsl`, `bloom.wgsl`).
- `Cargo.lock` synced cleanly for `image` `gif` feature (`gif 0.14.2`, `zip 9.10.1` unchanged).
- GPU verification on RTX 4070 SUPER (`scratch/` GIFs at `elevation = 0°`): `v910_hollow_pipe.gif` (`P_max = 18.8 GPa`, `V_pen 952.6 → 720.1 m/s`, `0.4–0.6 ms/substep`, `NaN = 0`) and `v910_slat_cage.gif` (2-stage shock spikes `36.4 GPa` bar + `27.8 GPa` backing plate, `V_pen 950.0 → 561.2 m/s`, `0.4–0.5 ms/substep`, `NaN = 0`).

---

## [9.9.0] - 2026-12-26

### Added & Improved
- **6-Field Multi-Plate Contact Decoupling (`mpm_solver_gpu.py`, `simulator_v8.py`):**
  - Added **Field 5 (`t2`: `grid_m_t2`, `grid_psi_t2`, `grid_v_t2`)** dynamically enabled via `has_t2_field` (bit `512`). Non-ERA plates are sorted front-to-back by `x` and tagged with alternating parity so closely spaced or stacked plates (e.g., Super Pershing boilerplate, slat/rod screens + hull, spaced skirts) physically separate, flex, and slide independently instead of welding together on a shared grid.
  - Resolved pairwise Bardenhagen contact `t ↔ t2` (`μ = 0.22`, free tensile separation) plus `t2` vs core (`c`), cap (`s`), ERA (`e`), and fractured debris (`f`). Updated `handle_explosives` `in_free_air` check to include `grid_m_t2`.
  - Removed redundant `grid_m` and `grid_v` fields in `TaichiMPMCore` (`m_node` summed directly from active fields), cutting 108 global VRAM atomics per particle in `p2g` and offsetting Field 5's VRAM footprint.
- **Physics-Accurate APIC Rifling Spin & 2-Axis Attack Angles (`simulator_v8.py`, `mpm_solver_gpu.py`, `armor_builder_3d.py`):**
  - Added optional `C_init` tensor support to `MPMSolver3D.add_particles()`. Rifled projectile spin now rotates strictly around the projectile's **body symmetry axis** through its mass-weighted **center of mass**, initializes the exact skew-symmetric APIC spin tensor `C = W_spin` (verified `|L_end|/|L_0| = 1.0001`, linear momentum leak `< 0.002 m/s` at `900 m/s`), and warns when centrifugal rim speed exceeds `250 m/s`.
  - Separated vertical **`Attack Pitch [°]`** from horizontal **`Attack Yaw [°]`** (preserving backward compatibility with legacy JSONs) and added a 1-click **`⚡ Auto Spin`** button computing twist-rate RPM from calibre, velocity, and shell type.
- **New `cylinder` / `rod` Armor Shape (`simulator_v8.py`, `armor_builder_3d.py`, `presets/plates/cylinder_rod.json`):**
  - Added vectorized `"cylinder"` (`"rod"` / `"rods"` aliases) geometry where `thickness` defines the **radius `R`** (diameter `= 2R`) with concentric radial multi-layer support, microstructure jitter, `hull_mounted` end-cap clamping, and alternating Field-5 contact.
  - Default orientation is vertical (`Y` axis, length `= Height`); added a **`Roll [°]`** input next to `Pitch`/`Yaw` (e.g., `Roll = 90°` lays the cylinder horizontally as bar/slat armor).
  - Updated Armor Builder labels dynamically (`Radius [mm]:` / `Length [mm]:`), added shaded 20-segment 3D cylinder preview (with cutaway view), exact `π R² L` particle/mass estimation, and the 1-click **`🔩 + Rod`** button (`presets/plates/cylinder_rod.json`, `14` plate presets total).

### Verification
- `tests/run_regression.py --quick`: `14/14` `.py` files passed, `41` ammo | `14` plate | `12` armor/scenario presets validated (`0` errors, zero-Tkinter headless check passed).
- GPU verification on RTX 4070 SUPER (`scratch/` GIFs at `elevation = 0°`): `v99_multiplate_decouple.gif` (`mom_x` drift `0.0003%`, `P_max = 27.3 GPa`), `v99_spin_yaw.gif` (`mom_x` drift `0.003%`, `P_max = 72.1 GPa`, `|L_end|/|L_0| = 1.0001`), and `v99_cylinder_rod.gif` (`P_max = 72.0 GPa`, `NaN = 0`).

---

## [9.8.0] - 2026-12-25

### Changed & Cleaned Up
- **Hybrid Versioning (`version.py` + Per-File `__module_version__`):**
  - Added `version.py` (`APP_VERSION = "9.8.0"`) as the single source of truth for all user-facing window titles, CLI banners, README, and website badges, eliminating drifted `V9.0` / `V9.0.1` / `V9.2.0` strings.
  - Added separate `__module_version__` metadata at the top of every Python module (bumped only when that specific file is edited).
- **Single-Source Preset Library (`presets/ammunition/` & `presets/plates/`):**
  - Exported all 17 unique hardcoded rounds from `armor_builder_3d.py`'s `builtin_extra` into `presets/ammunition/*.json` (total `41` ammo files, deduplicating 4 near-duplicates and removing the redundant 15-entry `ammunition_presets` block from `simulation_config.json`).
  - Moved 13 static plate & target preset specs into `presets/plates/*.json` while preserving **all 1-click Armor Builder buttons** and smart ERA/composite slope-matching placement (keeping the 4 procedural/STL auto-snapping targets in Python).
- **Pure-NumPy Headless Mesh Utilities (`mesh_utils.py`):**
  - Extracted `simplify_mesh_grid`, `decimate_mesh_to_target`, and `parse_3d_model_file` out of `armor_builder_3d.py` into a zero-Tkinter `mesh_utils.py` module so `simulator_v8.py` and `cuda_worker_service.py` run cleanly without pulling in GUI libraries.
- **Native Warm-CUDA Analysis Tools & Legacy Suite Retirement (`aps_desktop_app.py`):**
  - Ported **`🧪 Validate Physics`**, **`🎯 V50 Ballistic Limit Finder`**, and **`🧪 Batch Parameter Sweep`** directly into `aps_desktop_app.py` running sequentially on the persistent **warm Taichi CUDA worker** with live OpenGL streaming and cooperative `STOP` support.
  - Retired and removed legacy Tkinter files `aps_v8_app.py` and `smooth_frame_viewer_3d.py`.
- **Automated Headless Regression Suite (`tests/run_regression.py`):**
  - Added `--quick` (syntax, versioning, zero-Tkinter headless import, preset/STL schema integrity, and GUI import checks) and full GPU smoke tests (`AP vs RHA`, `.50 BMG JHP vs Contoured SAPI + Ballistic Gel`, `20mm AP vs Bulletproof Glass`) outputting elevation-0° verification GIFs.

---

## [9.7.0] - 2026-12-24

### Added
- **True Copper-Jacketed Bullets (`SHELL_FMJ = 13`, `SHELL_JHP = 14`)**:
  - `material_models_3d.py` & `simulator_v8.py`: Spawn true multi-material jacketed bullets with an outer copper gilding-metal jacket (`MAT_COPPER`, tagged `SACRIFICIAL_JACKET` in Bardenhagen Field 2 so it peels back independently) surrounding a soft `MAT_LEAD` or hardened `MAT_PROJECTILE_STEEL` core (`SUBCALIBRE_CORE`). `SHELL_JHP` adds an authentic conical hollow-point nose cavity for rapid mushroom expansion in ballistic gelatin and ceramic targets.
  - `armor_builder_3d.py`: Upgraded `.50 BMG M2 Ball`, `.50 BMG M2 AP`, and `14.5mm B-32` to `FMJ` and added `.50 BMG JHP (Hollow-Point Expanding)` and `20mm Copper-Jacketed Hollow-Point (Lead)` presets.
- **1-Click Contoured Level IV SAPI Chest Plate (`presets/sapi_chest_plate.stl` + `🦺 + SAPI Vest`)**:
  - Added a watertight shooter's-cut contoured SAPI plate (`250 × 300 × 24 mm`, 572 triangles) shaped to hug `low_poly_torso.stl`'s chest, inserted automatically at Priority `#1`.
  - Upgraded the pure-NumPy solid STL voxelizer in `simulator_v8.py` to support **multi-layer curved depth mapping** along each `(Y, Z)` ray's entry face (`12mm MAT_CERAMIC` strike face + `12mm MAT_KEVLAR` spall backing).
- **1-Click A/B Side-by-Side MP4 Video Exporter (`frame_viewer_3d.py`)**:
  - Upgraded the A/B Comparison Studio dialog with **16:9 Side-by-Side (`1600×600`)** and **9:16 Vertical Short (`720×1280`)** layouts, configurable Video FPS, optional black end-screen hold, synchronized frames across Run A & Run B, and a background **`🎬 Export A/B MP4`** worker thread alongside PNG export.
- **Live OpenGL 3.3 Translucent Gel / Glass / Water Mode (`gl_viewport_3d.py` + `aps_desktop_app.py`)**:
  - Added a 2-pass alpha-blended GLSL point-sprite pass (`Pass 0` opaque depth-write ON, `Pass 1` translucent depth-write OFF for `MAT_WATER`, `MAT_JELLY`, `MAT_GLASS`, `MAT_ICE`) controlled by a live **`Translucent Gel / Glass (X-Ray)`** toggle in the Desktop App viewport panel (enabled by default, 60–144 FPS).

---

## [9.6.0] - 2026-12-24

### Added & Improved
- **Frame Viewer QoL & Anti-Lag Overhaul (`frame_viewer_3d.py`, `render_3d_batch.py`):**
  - **De-Duplicated UI & Video-Editor Layout:** Removed 7 duplicate camera buttons from the left sidebar (keeping compact 1-click view buttons strictly in the Top Bar), moved Timeline & Playback into a dedicated **Bottom Transport Bar** right under the 3D viewport (always visible even in Zen Mode) with a **`0.25× / 0.5× / 1.0× / 2.0×` Speed selector**, and collapsed `Live Telemetry` by default so `Smooth Plate & Translucent` controls are immediately accessible.
  - **Adaptive Half-Res Interactive LOD + `120 ms` Debounce:** Dragging any camera, zoom, or timeline slider (or orbiting/panning) renders a fast half-resolution preview for smooth 20–40 FPS responsiveness, then automatically snaps to full-res Cinema PBR + Translucent `120 ms` after release.
  - **Background Frame Pre-Rendering & `⚡ Cache Playback`:** `_prefetch_frame_async` now pre-renders upcoming frames into RAM during playback, and the new `⚡ Cache Playback` button pre-renders the entire run at the current angle for instant 30–60 FPS looping.
  - **`O(1)` Telemetry Lookup:** Reads per-frame velocity/pressure/damage directly from `telemetry.csv` and skips `O(N)` scans when the Telemetry card is collapsed.
  - **Viewing Shortcuts:** `Tab` / `F11` (`⛶ Zen` hide sidebar), `H` (`HUD: ON/OFF` clean canvas), `T` (toggle Translucent Gel/Glass/Water), and silent **`1` / `2` / `3`** hotkeys that jump to saved camera bookmarks `★1–3` (quietly ignored if a slot is empty).

---

## [9.5.0] - 2026-12-24

### Added
- **2-Layer Depth-Accurate Translucent Gel / Glass / Water PBR Mode (`render_3d_batch.py`, `frame_viewer_3d.py`):**
  - New `Translucent Gel / Glass / Water (X-Ray Interior)` checkbox in Frame Viewer (`translucent_media=True`).
  - Runs Early-Z culling independently on opaque solids (`Bone`, `Steel`, `Lead`, `Shell`) vs. translucent media (`MAT_JELLY`, `MAT_GLASS`, `MAT_WATER`, `MAT_ICE`), then depth-compares and alpha-blends translucent surfaces over deeper solids while keeping closer foreground shells 100% opaque.
- **Calibre-Sorted, Expandable Tank & Cannon Ammunition Arsenal (`armor_builder_3d.py`):**
  - Replaced the flat ammo popup with an expandable accordion sorted by calibre (`12.7 mm → 183 mm`) and grouped by Tank / Gun platform, complete with live Search filter and `Expand All` / `Collapse All`.
  - Added 19 new Heavy MG, Autocannon, and historical Tank presets (`.50 BMG M2 Ball (Lead)` & `M2 AP`, `14.5mm B-32`, `20mm M53`, `50mm PzGr 39`, `75mm M61`, `88mm KwK 36`, `90mm M82/T33`, `100mm BR-412D`, `105mm M735`, `120mm M829A3`, `122mm BR-471D`, `125mm 3BM60`, `128mm PzGr 43`, `152mm BR-540B`).
- **1-Click Special & Target Presets (`armor_builder_3d.py`):**
  - Replaced `🍮 + Ballistic Gel` with **`🧍 + Ballistic Dummy`** (auto-spawns `low_poly_ribcage.stl` as `MAT_BONE` at Priority `#1` + `low_poly_torso.stl` as `MAT_JELLY` at Priority `#2` at matching coordinates).
  - Added **`🪟 + Bulletproof Glass`** (62mm 5-layer laminated Glass + Rubber), **`🪵 + Oak Timber`**, and **`🧊 + Ice Wall`** to the Targets preset bar.
- **Directional Oak Wood-Grain Anisotropy (`mpm_solver_gpu.py`):** Stretches 3D Weibull flaw correlation `3×` along the vertical `Y` grain axis for `MAT_WOOD` so timber splits into realistic elongated vertical splinters at zero GPU runtime cost.

---

## [9.4.0] - 2026-12-24

### Added
- **30-Material Constitutive Library — 5 New Materials (Full CUDA GPU + Numba CPU Parity):**
  - **Bulletproof / Laminated Glass (`MAT_GLASS = 25`):** `2,500 kg/m³`, JH-2-style pressure-dependent compressive strength (`900 MPa` intact → `2.2 GPa` confined), ultra-brittle `45 MPa` tensile spall creating Hertzian shatter cones, and glossy icy-cyan Cinema PBR shading that shifts to frosted white-blue cracked glass on fracture.
  - **Pure Lead (`MAT_LEAD = 26`):** `11,340 kg/m³`, soft `18 MPa` yield, low `600.6 K` melting point, and extreme pancake/mushroom ductility (`eps_f_max = 2.20`). Also selectable as a **Projectile Core Material** (`Core Material: MAT_LEAD` / `MAT_GOLD`) in Armor Builder.
  - **Cortical Bone (`MAT_BONE = 27`):** `1,900 kg/m³`, `170 MPa` compressive / `110 MPa` brittle tensile snap (`eps_f_max = 0.05`) designed for skeletal inserts inside Ballistic Gelatin targets using Armor Priority carving.
  - **Oak Hardwood Timber (`MAT_WOOD = 28`):** `750 kg/m³`, `55 MPa` cellular compaction and fibrous crushing/splintering with zero metallic spall.
  - **Crystalline Ice (`MAT_ICE = 29`):** `917 kg/m³`, initialized cold at `258 K (-15°C)` with `2.2 MPa` brittle tensile shatter and authentic **shock pressure-melting at `273.15 K`** into inviscid meltwater slush.
- **Pure-NumPy Scanline Solid & Shell STL Voxelizer (`simulator_v8.py`):** Replaced the slow Python quadruple loop with vectorized NumPy ray-cast solid fill (`0.07 s` for 1.02M torso particles) and vectorized shell extrusion — completely immune to Numba/SciPy/Taichi Windows DLL loader deadlocks.
- **Live Flushed Startup Progress Logs & Console Auto-Scroll (`simulator_v8.py`, `aps_desktop_app.py`):** Every spawn, mesh voxelization, Morton sort, and GPU upload stage now prints live with `flush=True` and auto-scrolls the Desktop App console drawer.

---

## [9.3.0] - 2026-12-23

### Added
- **🍮 10% Ordnance Ballistic Gelatin (`MAT_JELLY = 24`, `NUM_MATERIALS: 24 → 25`) (`material_models_3d.py`, `mpm_solver_gpu.py`, `render_3d_batch.py`, `gl_viewport_3d.py`, `armor_builder_3d.py`):**
  - Authentic FBI/NATO ballistic gelatin (`1,060 kg/m³`, `C0 = 1,520 m/s` water-like Hugoniot, soft `0.08 GPa` shear modulus, `0.8 MPa` yield so blocks hold their shape in mid-air without a tank container, `0.85` elongation & `-15 MPa` smooth cavitation cutoff) producing dramatic expanding temporary cavities, hydrodynamic projectile slowdown, and tearing gel chunks.
  - Glossy translucent amber-honey wet PBR finish (`is_water` Fresnel reflection branch) + automatic exemption from `Hide Pulverized Spall Dust` & hull-rim pinning.
  - Added 1-click **`🍮 + Ballistic Gel`** button (`400 × 250 × 250 mm` block) in Armor Builder `Special:` bar and **`🍮 Gel`** quick-material button.
- **📊 Armor Priority & Boolean Overlap Carving (`armor_builder_3d.py`, `simulator_v8.py`):**
  - Plates list now shows priority rank (`#1`, `#2`, `#3`...) with **click-and-drag reordering** plus quick **`▲` / `▼`** priority buttons (integrated with Undo/Redo; list order *is* priority, zero JSON schema change).
  - Vectorized `int64` 3D voxel carving at spawn time (`_carve_priority_voxels()`, running before microstructure jitter) ensures higher-priority armor pieces claim overlapping 3D space first while lower-priority pieces carve cleanly around them — enabling embedded steel-in-gel, flush sandbags, and watertight plate seams with `0.0 GPa` pre-impact stability.

---

## [9.2.6] - 2026-12-23

### Fixed & Improved
- **🔥 HEAT / RPG / Panzerfaust Numerical Overhaul (`simulator_v8.py`, `mpm_solver_gpu.py`):**
  - **Field 2 Decoupling & Open Probe Centerline:** Moved HEAT rear casing, tail boom, standoff collar, and nose probe into `SACRIFICIAL_JACKET` / `THIN_WINDSCREEN` (Field 2) and hollowed out the probe shaft centerline so the forming Field 1 jet never shares grid nodes with or collides into its own nose plug. Fixed `RPG` & `Panzerfaust` rear wall placement right behind the warhead cavity (`tail_end`).
  - **Momentum-Conserving Jet Penetration (CPU & CUDA GPU Parity):** Removed the unphysical `jet_keep = 0.72–0.92` velocity injection inside armor/ERA so jets decelerate physically by hydrodynamic resistance, and gated inward liner collapse on free air (`grid_m_t == 0 & grid_m_e == 0`) so ERA flyers genuinely disrupt liner collapse.
  - **HEAT CFL Protection (`13,500 m/s`) & Preset Velocity Scaling:** Automatically tightens CFL wave speed to `13,500 m/s` when `SHELL_HEAT` is active (preventing cell-crossing tunneling through thin ERA plates), and scales BMPT jet tip velocity by warhead class (`0.72×` WWII Panzerfaust, `0.88×` PG-7VL, `1.0×` modern 120mm HEAT-FS). HESH code remains 100% untouched.

---

## [9.2.5] - 2026-12-23

### Improved & Fixed
- **🛡️ AP / APCBC / APHE / APHECBC Realism Overhaul (`mpm_solver_gpu.py`, `simulator_v8.py`):**
  - **Authentic APHE Base-Fuze Sensitivity (CPU & CUDA GPU Parity):** Replaced single-particle `1.5 GPa` touch-triggering with a body-wide inertial setback threshold (`≥ 1.5%` of the hardened steel body simultaneously experiencing `> 1.4 GPa` shock or `> 0.10` plastic yield), so WWII APHE/APHECBC shells cleanly over-penetrate thin `5–10 mm` skirts without arming while reliably detonating behind real armor (`25–100+ mm` RHA).
  - **Beefier `APCBC` & `APHECBC` Penetrative Cap:** Increased the blunt soft-steel penetrative cap thickness ahead of the hardened nose tip from `5% L` to an authentic `13% L` (`x_body_tip = 0.62 L`, `x_pcap_tip = 0.75 L`) for stronger FHA nose cushioning and oblique bite.
  - **`SHELL_APHE` Driving Band & Fuze-to-Cavity Guarantee:** Tagged `SHELL_APHE`'s copper driving band as `SACRIFICIAL_JACKET` (matching `APC`/`APCBC`/`APHECBC`) and anchored its base fuze at `0.01–0.09 L` so it always directly contacts the explosive cavity even on `extreme`/`micro`/`precision` presets.

---

## [9.2.4] - 2026-12-23

### Fixed & Improved
- **🎯 APCR & HVAP Ballistic Overhaul (`simulator_v8.py`, `mpm_solver_gpu.py`, `material_models_3d.py`):**
  - **Authentic Hollow Ballistic Windshields:** Converted both `SHELL_APCR` and `SHELL_HVAP` from solid `7075-T6` aluminum nose blocks into true thin-walled hollow windshields tagged `THIN_WINDSCREEN` (`f_mode = 8`) so the nose crushes cleanly on impact instead of acting like a solid aluminum bumper.
  - **Realistic WC-Co Core Sectional Density & `core_material` Support:** Extended tungsten carbide core proportions (`0.22–0.84 L` on APCR, `0.16–0.86 L` on HVAP) and wired `proj_dict["core_material"]` so users can also test WHA/DU/Steel cores in APCR/HVAP rounds.
  - **Fixed `MAT_WC` Premature Flat-Plate Shatter (CPU & CUDA GPU Parity):** Added `MAT_WC` to the projectile tensile-spall damper (`0.12×`, vs. `0.05×` for ductile WHA/DU), tuned `MAT_WC` dynamic spall strength to `1.35 GPa`, compressive residual cohesion to `0.14`, and effective dynamic shear modulus to `185 GPa` (eliminating CFL elastic ringing) so WWII APCR/HVAP punches cleanly through thick flat RHA while still exhibiting authentic brittle shatter/deflection on steep 55°+ slopes.

---

## [9.2.3] - 2026-12-22

### Added
- **🪨 Optional `🪨 Material Microstructure (Jitter + Grain Flaws)` Mode (`simulator_v8.py`, `mpm_solver_gpu.py`, `cuda_worker_service.py`, `aps_desktop_app.py`):**
  - Added a pre-simulation tickbox right below `💨 HE Smoke Plume` in the Desktop App (plus `--microstructure` CLI flag, default **OFF** for 100% bit-for-bit backwards compatibility).
  - Applies deterministic **`±12%` interior-only sub-cell position jitter** to solid armor plates (`nx, ny, nz ≥ 3`, excluding all 6 outer skin faces, water, and explosives) so plates stay flat & machined before impact while shattering organically without regular Cartesian grid rows.
  - Layers a finer **3D grain-boundary fracture toughness octave** (`scale × 0.45`) into `flaw_factor` at compile time (`0.0 ms/substep` runtime GPU overhead).

### Fixed
- **✨ Ultra Spall Normal Explosion & Black Soot Crush (`render_3d_batch.py`):**
  - Scaled chunk-fusion & intact-neighbor thresholds dynamically by occupied voxel density (`avg_per_cell`) so `ultra`/`extreme` runs don't over-fuse spall into smooth blobs.
  - Depth-gated `spall_buf == 1` facet gradients against `edge_cut` and clamped `dz_dx/dz_dy` to `[-1.35, 1.35]`, preventing overlapping shrapnel depth cliffs from turning into pitch-black static noise; tuned detached spall SSAO & raw-metal sheen so flying steel shards gleam cleanly.

---

## [9.2.2] - 2026-12-22

### Improved
- **✨ Jagged Faceted Metallic Spall Shards (`render_3d_batch.py`):**
  - Replaced uniform round spherical spall splats with **deterministic angular/wedge-tapered metallic shards** (`1.28–2.10×` elongated aspect ratio, `0.68–1.36×` size variation, flat-faceted tilted planes that catch sharp metallic specular glints instead of smooth round domes).
  - Added subtle deterministic sub-cell visual jitter to isolated detached fragments, eliminating artificial "marching grid rows" on shattered plates without altering physics.
- **🧱 Coherent Torn-Chunk Fusion (`render_3d_batch.py`):**
  - Added a 3D `broken_grid` neighbor-density check so dense multi-particle ripped armor slabs and HESH scabs (`broken_nb ≥ 18`) fuse into solid jagged torn metal chunks while lone ejecta render as sharp metallic splinters (still 100% hidden when `Spall Size = 0%`).
- **🌤️ Daylight Proving-Ground Horizon Sky (`render_3d_batch.py`):**
  - Upgraded the Light/Daylight Sky background with a clean atmospheric horizon mist and subtle cool-stone proving-ground fade along the lower edge.

---

## [9.2.1] - 2026-12-22

### Added
- **💨 Optional `💨 HE Smoke Plume (Cooling Gas Drag)` Mode (`mpm_solver_gpu.py`, `simulator_v8.py`, `cuda_worker_service.py`, `aps_desktop_app.py`):**
  - Added a pre-simulation tickbox right below `Hull-Mounted Rim (HESH/HE Anchor)` in the Desktop App (plus `--he-smoke` CLI flag, default **OFF** for 100% bit-for-bit backwards compatibility).
  - Strictly gated to *already-expanded* detonated `MAT_EXPLOSIVE` gas (`J > 4.5`, well past the `20–45 GPa` detonation shockwave) so **HESH scabbing, HE plate cratering, and shock impulse are completely untouched**.
  - Applies late-stage atmospheric air drag (`exp(-6500·dt)`), radiative/convective fireball cooling (`3,800 K → 420 K`), and gentle upward thermal buoyancy so the blast cloud decelerates and lingers around the crater instead of flying off-screen.
- **🔥 Volumetric Fire → Smoke Rendering Pass (`render_3d_batch.py`, `gl_viewport_3d.py`):**
  - Renders detonated `MAT_EXPLOSIVE` gas (`damage > 0.85`) in Material Types mode as a depth-tested, band-parallel **volumetric translucent cloud** (zero overhead on non-HE AP/APFSDS runs) transitioning dynamically by temperature: white-orange glowing fireball feeding HDR bloom (`T ≥ 2,200 K`) → fiery orange-red flame (`1,200–2,200 K`) → soft top-lit dark charcoal-grey billowing smoke (`T < 1,200 K`) with capped max opacity so solid steel plates, cracks, and spall remain clearly readable behind the plume.
  - Updated live OpenGL 3.3 GPU viewport (`gl_viewport_3d.py`) with matching Fire → Ember → Charcoal Smoke coloring; `Hide HE` still removes all fire & smoke completely.
  - Excluded detonated gas particles from metallic spark streaks so only high-speed steel/copper fragments draw bright shrapnel trails.

### Fixed
- **📏 Frame Viewer 2-Point Caliper Ruler (`frame_viewer_3d.py`):** Fixed `px_per_m` scaling (`min(w, h) * 0.88 * zoom`) so measured armor thicknesses match `render_3d_batch.py` 1:1 (eliminating the `2.20×` overestimate).

---

## [9.2.0] - 2026-12-22

### Added
- **🗜️ Next-Gen V9.2.0 Frame Compression (`−64.0%` Smaller / `2.77×` Smaller than V9.0.1 `.npz`) (`data_logger_3d.py`, `render_3d_batch.py`):**
  - Deduplicates invariant `mat_id` and `is_proj` arrays once per run into `static_meta.npz` (cached in `fast_parse_vtk_3d()` for instant random-access scrubbing, 100% backwards-compatible with all legacy `.npz` & `.vtk` runs).
  - Applies **100% mathematically lossless** `uint16` modular delta + byte-shuffle to positions (`40.1 MB → 16.7 MB` on `7.8M` particles), dead-zone zeroing + byte-shuffle to `float16` velocity & temperature (`32.0 MB → 16.4 MB`), and signed/unsigned sqrt-mapped `int8`/`uint8` encoding to pressure & stress (`22.5 MB → 3.9 MB`).
  - Verified on `7.8M`-particle Jagdtiger frames: `218.1 MB → 78.6 MB` (`−64.0%`, saving `~7 GB` on a 150-frame Ultra run).
- **🧰 Safe Frame Retro-Compressor (`compress_runs_tool.py`, GUI + CLI):**
  - Compresses older archived `runs/` folders with a strict **Verify-Before-Replace** safety lock (every frame is written to `.tmp`, decoded back via `fast_parse_vtk_3d()`, and checked for exact particle count, bit-for-bit `mat_id`/`is_proj`, and `< 0.25 mm` position accuracy before replacing the original).
- **🧵 Woven Burlap / Canvas Fabric (`MAT_FABRIC = 23`, `NUM_MATERIALS: 23 → 24`) (`material_models_3d.py`, `mpm_solver_gpu.py`, `simulator_v8.py`, `armor_builder_3d.py`, `render_3d_batch.py`):**
  - Lightweight tension-compression asymmetric cloth (`650 kg/m³`, `5 MPa` compressive yield so it adds zero fake armor, `45 MPa` tensile tear strength with `0.35` elongation).
  - Automatically wraps the outermost 1-particle-thick skin of `presets/sandbag_pillow.stl` over the pale tan `MAT_SAND` core so burlap sacks visibly rip open and spill sand on impact.
- **🎯 Sub-Extreme Resolution Presets + VRAM Guard (`simulator_v8.py`, `aps_desktop_app.py`, `armor_builder_3d.py`):**
  - Added **`micro` (`2.0 mm` spacing)** for ultra-dense tank armor / ERA / HEAT / burlap sandbags and **`precision` (`1.5 mm` spacing)** for compact body-armor & small-calibre simulations (`≤ 1.0 m` arena), plus an automatic pre-flight VRAM estimator warning above `9.5 GB` and a 10-frame RAM LRU cache + background next-frame prefetch in `aps_desktop_app.py`.

### Performance
- **⚡ On-GPU Energy & Mass Ledger (`mpm_solver_gpu.py`, `simulator_v8.py`):** Moved `e_th_kj`, `e_el_kj`, and `mass_kg` reductions into `TaichiMPMCore.compute_telemetry()`, eliminating per-frame `7.8M`-particle CPU NumPy stalls.
- **⚡ Lean Pre-Quantized Async Frame Queue (`data_logger_3d.py`):** Quantizes frames before queuing to the background writer thread, cutting per-frame RAM copies by `~3×`.
- **⚡ Dynamic Unused Bardenhagen Field Skip (`mpm_solver_gpu.py`):** Passes `use_era` and `use_cap` into `reset_grid` and `grid_op` to skip clearing/resolving inactive contact fields on pure AP/HESH/sandbag simulations with zero physics drift.

---

## [9.1.2] - 2026-12-21

### Added
- **✨ ANSYS-Style Sharp Solid Surface PBR Rendering (`render_3d_batch.py`):**
  - Updated Pass 3 bilateral depth smoothing to stop across fracture lips (`Δdamage > 0.38`) and dampen cross-material blending so torn metal edges, crater mouths, and plate seams stay razor-sharp.
  - Added CAD-style normal-discontinuity crease AO and edge bevel specular along sharp bends and tears.
  - Added dedicated PBR finishes for the new materials: coarse matte mineral grain for Concrete & Sand, `90%` mirror-luster metallic gold (`MAT_GOLD`), and glossy Fresnel sheen (zero grain/scorch) for Liquid Water (`MAT_WATER`).
- **💥 5-Field Bardenhagen Contact — Fractured Armor / Crack Decoupling (`mpm_solver_gpu.py`, GPU):**
  - Added **Field 4 (`grid_m_f`, `grid_v_f`)** for fully fractured armor particles (`damage ≥ 0.92`, excluding ERA/explosives/water) so cracks and spall planes stop bridging tension across `2·dx` grid nodes while conserving 100% of mass and compressive momentum.

### Fixed
- **🔥 HEAT Shaped-Charge Jetting Recalibrated (`mpm_solver_gpu.py`, CPU + GPU):**
  - Decoupled detonated non-HESH explosive gas into Field 2 (`grid_m_s`) so the outward-expanding JWL fireball no longer drags the copper liner (`MAT_COPPER`, Field 1) apart into a wide shotgun spray — while leaving HESH (`HESH_PLASTIC_HE`) 100% untouched.
  - Added continuous Taylor-angle inward collapse acceleration to `r_stag = 2.2·dx` and gated free-flight collimation on `grid_m_t == 0 and grid_m_e == 0` so the hypervelocity copper jet stays razor-focused in standoff air and releases cleanly on armor/ERA contact. Verified `120 mm HEAT-FS` drilling cleanly through `250 mm RHA` (`v_exit ≈ 3,024 m/s`).
- **🧱 Sandbag Slope Alignment & UI Cleanup (`armor_builder_3d.py`):**
  - `🧱 + Sandbag` now inherits the selected plate's `pitch`/`yaw`/`roll` and sits flush along the 3D plate normal; removed Concrete/Gold from the `Special:` row so they sit cleanly under normal Quick Mat buttons.

---

## [9.1.1] - 2026-12-21

### Added
- **🧪 4 New Exotic Materials (`material_models_3d.py`, `mpm_solver_gpu.py`, `NUM_MATERIALS: 19 → 23`, Full CPU & CUDA GPU Parity):**
  - **`MAT_CONCRETE = 19` (Reinforced Concrete, `2,400 kg/m³`):** Brittle Drucker-Prager pressure-dependent concrete (`f'c = 40 MPa` unconfined → `240 MPa` confined, `5 MPa` tensile spall for realistic rear-face scabbing, `95 MPa` crushed aggregate friction).
  - **`MAT_GOLD = 20` (Pure 24k Solid Gold, `19,300 kg/m³`):** Published Marsh/LASL Hugoniot (`C0 = 3,056 m/s, S = 1.57, Γ0 = 2.97`), soft ultra-ductile FCC plasticity (`120 MPa` yield, `T_m = 1,337 K`) that stretches into heavy petals and craters without shattering.
  - **`MAT_SAND = 21` (Silica Sand / Sandbag Fill, `1,650 kg/m³`):** Low initial bag-skin cohesion (`2.5 MPa`, `0.5 MPa` tensile rupture) transitioning cleanly into cohesionless Mohr-Coulomb granular sand flow (`45 MPa` confinement cap, `35 MPa` loose friction).
  - **`MAT_WATER = 22` (Liquid Water, `1,000 kg/m³`):** Dedicated **Inviscid Cavitation Fluid** constitutive branch in both CPU (Numba) and GPU (Taichi CUDA) kernels (`C0 = 1,480 m/s, S = 1.98`, zero deviatoric shear stress `s = 0`, instant tensile cavitation `p = max(0, p)` preventing jello stretching, exempt from metal vaporisation and hull-rim pinning).
- **🧱 Custom 3D Meshes & 1-Click Armor Builder Presets (`armor_builder_3d.py`, `presets/`):**
  - Added procedural watertight pinched-pillow sandbag (`presets/sandbag_pillow.stl`, `140 × 260 × 418 mm`) and 5-sided open-top ballistic water tank (`presets/water_tank_open.stl`, `300 × 360 × 360 mm`, `10 mm` aluminum shell).
  - Added 1-click **`🧱 + Sandbag`**, **`💧 + Water Tank`** (auto-spawns open-top aluminum tank + snugly fitted `276 mm` `MAT_WATER` fill), **`🏛️ + Concrete`**, and **`🪙 + Gold`** buttons plus Exotic quick-material buttons in Armor Builder.

### Fixed
- **Elastic Strain Energy Telemetry Overflow (`simulator_v8.py`):** Removed erroneous `* 1e9` scaling on `p_data["pressure"]` and `p_data["stress_eff"]` (already in Pascals) and promoted energy reduction to `float64`.

---

## [9.1.0] - 2026-12-21

### Added
- **💥 Authentic QF HE Shell Anatomy & Percussion Fuze (`simulator_v8.py` & `mpm_solver_gpu.py`):**
  - Rebuilt `SHELL_HE` with realistic internal anatomy: tapered boat-tail base, thick solid steel base, inert rear pyrotechnic tracer plug (`f_mode = 9`, never detonates), copper driving band, steel fragmentation casing, TNT/RDX bursting cavity, and nose point-detonating percussion fuze.
  - Replaced instantaneous neighbor HE ignition with a true **`7,400 m/s` Chapman-Jouguet front-to-back detonation wave** (`detonation_timer = dist / 7400.0`).
  - Added modular **APHE base-fuze shatter/dud failure** (`DUD_SHATTERED`, `is_triggered = -1`) when the fuze is destroyed (`damage > 0.92`) before the delay expires.
- **🛡️ 5-State ERA State Machine (`mpm_solver_gpu.py`, CPU + GPU):**
  - Distinguishes `INTACT (0)`, `DEAD_PRESSED (-1)` (desensitized inert ERA after low-velocity crush unless shocked `> 16 GPa`), `TRIGGERED`, `DETONATING`, and `SPENT (2)` (vented expanded gas past `J > 8.0` for clean `--followup` multi-hit continuity).
- **🔥 Physical HEAT Jetting & ERA Disruption (`mpm_solver_gpu.py`, CPU + GPU):**
  - Removed radial position teleportation (`pos -= 0.65 * r_perp`) and restricted jet collimation strictly to **free air** (`P < 0.35 GPa, ep_pl < 0.15, damage < 0.28`), releasing both collimation and the `damage <= 0.35` clamp on armor/ERA contact so ERA flyer plates genuinely deflect, shear, and particulize HEAT jets.
- **📊 Per-Frame Energy & Mass Conservation Ledger (`simulator_v8.py`):**
  - Logs `e_th_kj` (thermal energy), `e_el_kj` (elastic strain energy), and `mass_kg` (active mass inside domain) per frame to `telemetry.csv` with zero inner-substep GPU overhead.
- **🧪 Automated HESH Baseline Regression Suite (`validate_overhaul_v91.py`):**
  - Locks `v9.0.2` HESH rear-face scab velocity and shock pressure within `±2.5%` while keeping HESH (`fmode == 1 / 5`) completely isolated from HE/HEAT/ERA changes.
- **🔄 Armor Builder Simple Default Reset (`armor_builder_3d.py`):**
  - Added 1-click `🔄 Reset Default` button resetting to a clean `1.60 × 0.80 × 0.60 m` arena with a single `100 mm` RHA plate vs `75 mm` solid AP shell.

### Known Issues
- **HEAT Shaped-Charge Jetting:** Currently experimental / known issues with jet collimation and penetration consistency across resolutions — under active recalibration for an upcoming update.

---

## [9.0.2] - 2026-12-18

### Added
- **☀️ Global Light / Daylight Sky Theme Toggle:** Added one-click Light / Daylight Sky theme toggles across the entire suite:
  - **`render_3d_batch.py`:** `fast_render_3d_viewport(..., light_theme=True)` renders a realistic zenith-to-horizon daylight sky gradient with high-contrast light frosted HUD cards, dark navy text, and daylight-tuned axis gizmo colors.
  - **`aps_desktop_app.py` & `gl_viewport_3d.py`:** Toolbar `☀️ Light` / `🌙 Dark` toggle switches the entire PySide6 Desktop Suite between dark studio and light UI stylesheets while switching the live OpenGL 3D GPU viewport background to daylight sky blue.
  - **`frame_viewer_3d.py` & `armor_builder_3d.py`:** Top-bar `☀️ Light / Sky` toggle switches the Cinema PBR viewport and 3D Armor Builder canvas to daylight sky mode.
- **⚙️ Desktop App GPU / CPU Compute Selector (`aps_desktop_app.py` & `cuda_worker_service.py`):** Added a `Compute:` dropdown (`Auto (CUDA GPU)` / `CUDA GPU` / `CPU (Numba)`) so users can run CPU-only simulations without touching GPU VRAM.

### Fixed
- **Velocity-Gated ERA Initiation (`mpm_solver_gpu.py`):** Replaced the pressure-only threshold with a velocity-gated Held criterion (`proj_v_max > 850 m/s`) so hypervelocity HEAT jets and APFSDS reliably detonate ERA while slow nose-cap bumps do not.
- **3D Armor Builder `.stl` Preview (`armor_builder_3d.py`):** Resolved `mesh_file` paths across `presets/` and forwarded `mesh_scale` & `align_vehicle` to `parse_3d_model_file()`.

---

## [9.0.1] - 2026-12-16

🎬 **8M-Particle 183mm FV4005 HESH Showcase Video:** [Watch on YouTube](https://youtu.be/GTM-tScg2f4)

### Added
- **Optional Gradual Hull-Impedance Rim (`--hull-mounted` / Desktop App Checkbox)**: Added an optional **`Hull-Mounted Rim (HESH/HE Anchor)`** toggle in `aps_desktop_app.py`, `cuda_worker_service.py`, `simulator_v8.py`, and both CPU & CUDA kernels in `mpm_solver_gpu.py`. Applies a smooth quadratic impedance absorption border (`0..100` in `is_fixed`, outer 12% Y/Z perimeter rim; skips ERA plates and `MAT_EXPLOSIVE`) with damage exemption inside the mounting strip — cutting rigid-body plate drift under HESH/HE blast without faking steel density, distorting shock speed, or causing artificial border snapping.
- **`🔴 LIVE` Auto-Follow Button (`aps_desktop_app.py`)**: Added a YouTube-style **`🔴 LIVE`** toggle in the playback bar that auto-detaches (`⚪ LIVE`) whenever you scrub earlier frames during an active CUDA run, and snaps right back to live-tracking the newest frame on click.
- **Exact 3D Rotated Bounding-Box Out-of-Bounds Checker (`armor_builder_3d.py`)**: Replaced the oversized `max(height, width)` cube check with exact 8-corner rotated plate & full projectile nose-to-tail bounds, reporting exact offending axes and millimeter overflow in the HUD banner.
- **Ultra-Compact Quantized `.npz` Frame Storage (`data_logger_3d.py`, `render_3d_batch.py`)**: Quantizes logged particle frames to `uint16` positions (`0.03 mm` precision), `float16` velocity/temperature/GPa pressure & stress, `uint8` damage, and `int8` material/projectile IDs — cutting `.npz` disk usage by **~57% (2.3× smaller)** and accelerating I/O while remaining 100% backward-compatible with legacy `float32` `.npz` logs and keeping `checkpoint_latest.npz` full `float32`.

### Fixed & Improved
- **Pre-Early-Z 3D Spatial-Isolation Spall Hiding Across All Colormaps (`render_3d_batch.py`)**: Extended detached-spall hiding and `Spall Size` scaling to work consistently across `mat_id`, `velocity`, `damage`, `pressure`, `stress_eff`, and `temperature` modes.
- **Crisp TrueType HUD (`render_3d_batch.py`)**: Replaced PIL bitmap HUD font with cached TrueType Segoe UI and auto-sized the `ACTIVE MATERIALS` legend.
- **Full-State Multi-Hit `--followup` (`simulator_v8.py`)**: Preserves full particle continuum state (`pos`, `vel`, `C`, `stress`, `pressure`, `damage`, `temp`, `ep_pl`, `J`, `is_fixed`, and per-plate ERA detonation) from `checkpoint_latest.npz` so flying spall keeps its momentum.
- **OpenGL Viewport & Viewer Fixes (`gl_viewport_3d.py`, `frame_viewer_3d.py`)**: Fixed `"velocity"` colormap key lookup, Pa→GPa `"pressure"` scaling, and archived run switching (`_scan_directory()`).
- **Structural / Mild Steel (`material_models_3d.py`, `simulation_config.json`)**: Renamed `MAT_SOFT_STEEL` to `"Structural / Mild Steel (A36)"` with brushed steel grey shading.

---

## [9.0.0] - 2026-12-15

### 🚀 Native Windows GPU Desktop Suite (`APS_Ballistics_Lab.exe`, `aps_desktop_app.py`, `gl_viewport_3d.py`, `cuda_worker_service.py`)

- **Native Windows `.exe` Desktop Application**: Compiled `APS_Ballistics_Lab.exe` (with custom multi-res `aps_lab.ico`, zero terminal window) launching the new dark-mode **PySide6** desktop suite while keeping 100% of V8.24 physics and tools.
- **Hardware-Accelerated OpenGL 3.3 Core 3D Viewport (`gl_viewport_3d.py`)**: Renders 50k–3M+ particles via GPU VBOs and spherical-normal PBR shaders at 60–144 FPS with zero-lag GPU shader X/Y/Z cross-section slicing, live simulation streaming, `🎯 Follow Shell`, `🛡️ Follow Armor`, `🔁 Ping-Pong`, `📸 Snap PNG`, and background Cinema PBR GIF/MP4 export.
- **Persistent Warm CUDA Worker & 17× Faster Kernel Compile (`cuda_worker_service.py`, `mpm_solver_gpu.py`)**: Boots NVIDIA CUDA in `~1.1s` in the background, supports cooperative `■ STOP` without killing the worker, and removes excessive `ti.static` unrolling in `reset_grid` & `p2g` (cutting first-frame compile from `97.4s` down to `5.74s` while maintaining `0.5 ms/substep` on RTX 4070 SUPER).
- **Unified V9.0.0 Versioning**: Synchronized `__version__ = "9.0.0"` across every simulator, solver, builder, viewer, renderer, config, and documentation file.

---

## [8.24.0] - 2026-12-15

### 🛡️ 4th Bardenhagen ERA Contact Field & 🔫 Multi-Hit Follow-Up Mode (`mpm_solver_gpu.py`, `simulator_v8.py`, `aps_v8_app.py`)

- **4-Field Bardenhagen Multi-Body Contact (CUDA GPU)**:
  - Added `grid_m_e` and `grid_v_e` (`Field 3`: ERA Reactive Flyer) alongside Main Armor (`Field 0`), Penetrator Core (`Field 1`), and Sacrificial Cap (`Field 2`), tagged via bit `256` (`0x100`) in `fuze_mode` while preserving `(fuze_mode & 255)` for per-plate `grid_era_det` detonation isolation.
  - Detonating ERA flyer plates now experience true sliding/oblique Bardenhagen contact against both the incoming penetrator and the main backing hull without artificial MPM grid welding.
- **True Multi-Hit Follow-Up Shot Mode (`--followup` & `🔫 FOLLOW-UP SHOT`)**:
  - Loads surviving in-bounds armor particles (`is_proj == 0`) from the latest `frame_*.npz`, preserving exact craters, cracks, damage (`D`), temperature (`T`), and already-detonated ERA plates, then spawns fresh projectiles from `armor_config_3d.json` to test multi-hit ceramic degradation or tandem follow-up strikes.
  - Verified on **NVIDIA GeForce RTX 4070 SUPER**: 2-shot `120mm DM53` vs `SiC Ceramic + RHA` follow-up loaded 66,300 damaged armor particles and ran 20 frames in `11.40 s`.

### 📏 Engagement Range Drag, Scenarios & Viewer QoL (`armor_builder_3d.py`, `frame_viewer_3d.py`, `aps_v8_app.py`)

- **Engagement Range (`0–3,000 m`) Aerodynamic Drag Slider**: Scales projectile impact velocity via projectile-type exponential drag (`v(R) = v₀·exp(-k_drag·R)`) and updates the live `Lanz-Odermatt / De Marre` analytical penetration readout.
- **1-Click `💾 Save Scenario...` & `📂 Load Scenario...`**: Saves and restores complete matchup bundles (`plates + projectiles + arena`) in `presets/scenarios/`.
- **Frame Viewer `🛡️ Follow Armor (Auto-Track Target)`**: Dynamically tracks the intact bulk armor centroid (`(is_proj == 0) & (damage < 0.70)`), mutually exclusive with `🎯 Follow Shell`.
- **Frame Viewer `📸 Snap PNG` & `🔁 Ping-Pong Bounce Playback`**: Instant PNG snapshots to `scratch/snap_fXXXX_HHMMSS.png`, smooth forward-and-reverse loop playback, and `📁 Exports` header shortcut in the Unified App.

---

## [8.23.0] - 2026-12-14

### 🔬 Core Hydrocode Physics Accuracy (`mpm_solver_gpu.py` — CPU & CUDA GPU)

- **Exact Exponential Volume Jacobian & True Mie-Grüneisen Shock Hugoniot (`μ = 1/J − 1`)**:
  - Replaced 1st-order `J·(1 + dt·tr D)` and linear `η = 1 − J` with exact `J·exp(dt·tr D)` and true Hugoniot compression `μ = ρ/ρ₀ − 1 = 1/J − 1`, improving hypervelocity shock stiffness, impedance mismatch across composite layers, and volume conservation.
- **Maximum Principal Tensile Stress Spallation (`σ₁ = −P + ⅔σ_eff`)**:
  - Evaluates dynamic spall fracture against maximum principal tensile stress instead of pure hydrostatic tension for authentic planar rear-face spall discs under HESH and oblique AP impacts.
- **Physical Shock-Front Viscous Entropy Heating**:
  - Removed the artificial `15 K/substep` clamp on von Neumann-Richtmyer shock-front heating (`ΔT_shock = q_bulk·|tr D|·dt / (ρ·C_p)` capped safely at `180 K/substep`) for accurate hypervelocity thermal maps and pyrophoric ignition.
- **Tension–Compression Asymmetric Kevlar Aramid Spall Blanket (`MAT_KEVLAR`)**:
  - Soft in compression (`~180 MPa`) so Kevlar never acts like fake steel against incoming rods, while engaging high woven-fiber membrane tensile arrest (`~1.2 GPa`) under tension to catch rear-face steel spall.

### 🧪 Automated Validation & ⚙️ In-App Physics Tuner (`aps_v8_app.py`)

- **1-Click `🧪 Validate Physics` Benchmark Suite**: Runs 3 canonical reference shots (`88mm PzGr 39/43 @ 30°`, `120mm DM53 @ 60°`, `PG-7VL vs T-34-85M ERA`) on CUDA GPU and reports a Pass/Check scorecard.
- **In-App `⚙️ Physics Tuner`**: Inspect and edit `simulation_config.json` (Explosive Power Scale, CFL Safety Factor, and per-material Yield, Spall Strength, Density, Sound Speed) directly from the desktop UI with instant reload.

---

## [8.22.0] - 2026-12-14

### 🚀 Tandem-Charge HEAT, Multi-Hit Fire Delay & Analytical Predictor (`material_models_3d.py`, `simulator_v8.py`, `armor_builder_3d.py`, `presets/ammunition/`)

- **Tandem-Charge HEAT Warheads (`PG-7VR` & `9M133 Kornet`)**:
  - Automatically spawns coaxial **Stage 1 (Precursor Shaped Charge)** to detonate and clear the front ERA tile, followed `+180–200 µs` later by **Stage 2 (Main Shaped Charge)** with an independent `is_proj` ID so it punches cleanly through the cleared ERA gap into the main hull.
  - Added presets `pg7vr_rpg7_tandem.json` (`105 mm` PG-7VR) and `9m133_kornet_tandem.json` (`152 mm` Kornet) plus 1-click Builder Quick Matchups.
- **Per-Projectile `Fire Delay [µs]`**:
  - Staggers projectile spawn along `-v_dir` by `speed × fire_delay` so multiple rounds arrive sequentially for autocannon double-taps, tandem follow-ups, and multi-hit ceramic degradation testing.
- **Live Analytical Penetration Predictor (`estimate_analytical_penetration_mm`)**:
  - Displays textbook **Lanz-Odermatt** (`APFSDS`), **De Marre** (`AP/APHE/APCBC/APCR`), and **HEAT / HESH** penetration estimates (`@ 0°` and `@ plate obliquity`) vs. selected plate LOS thickness live in Armor Builder.

### 🎯 Automated `V50` Ballistic Limit Finder & 🎥 Viewer Reporting (`aps_v8_app.py`, `frame_viewer_3d.py`)

- **1-Click `🎯 Find V50...` Binary-Search Tool (`aps_v8_app.py`)**:
  - Automatically runs binary-search velocity brackets on your CUDA GPU, checks rear-face perforation after each shot, archives results to `runs/v50_<stamp>/v50_summary.csv`, and reports the converged `V50 ± ΔV` ballistic limit (`m/s`).
- **Interactive Timeline Marker Bar & `📄 Export HTML Ballistics Report` (`frame_viewer_3d.py`)**:
  - Displays 🔴 Peak Shock Pressure frame and 🟡 Director Mode keyframe ticks directly above the timeline scrubber.
  - Exports a self-contained dark-themed `.html` report with embedded Start, Peak-Impact, and Final 3D snapshots plus the Velocity & Shock Pressure chart.

---

## [8.21.0] - 2026-12-14

### 🎯 Ballistic Accuracy Upgrades (`material_models_3d.py`, `simulator_v8.py`, `presets/ammunition/`, `frame_viewer_3d.py`)

- **Authentic Armor Steel Metallurgy (`MAT_CHA` & `MAT_HHS`)**:
  - Added **`MAT_CHA` (260 HB Cast Homogeneous Armor)** for WWII/Cold War cast turrets (`IS-3`, `T-34-85`, `M4 Sherman`) and **`MAT_HHS` (500 HB High-Hardness Armor / Armox 500T)** for modern high-yield add-on screens.
- **Rifled Projectile Spin Stabilization (`spin_rpm`)**:
  - Added `Spin [RPM]` field to Projectile Editor and 3D `ω × r` rigid-body angular velocity initialization in `simulator_v8.py` for rifled full-calibre shells (`10,000–25,000 RPM`) vs fin-stabilized darts (`0 RPM`).
- **Accurate-Shape Bulbous Shaped-Charge Presets (`PG-7VL RPG-7` & `Panzerfaust 60`)**:
  - Added dedicated bulbous-warhead + narrow tail-boom/rocket-motor 3D profiles in `simulator_v8.py` and presets `pg7vl_rpg7_heat.json` (`93 mm` RPG-7) & `panzerfaust60_heat.json` (`149 mm` Panzerfaust 60).
- **Behind-Armor Spall Cone & Lethality Analytics**:
  - Upgraded `📊 Penetration Verdict Report` with **Behind-Armor Spall Cone Half-Angle (90%)**, **Lethal Behind-Armor Fragments (`v > 250 m/s`)**, and **Energy Absorbed by Armor (%)**.

### 🎬 Director Mode & ⚡ Effortless Usability (`frame_viewer_3d.py`, `armor_builder_3d.py`)

- **1-Click Director Templates & Live `Preview KF` Playback**:
  - Added `🎥 90° Orbit`, `🔪 Impact Cutaway`, and `🔥 Thermal Reveal` auto-keyframe templates in Export Studio, plus a **`Preview KF`** checkbox in Frame Viewer's top bar to preview multi-view camera moves live while scrubbing or playing.
- **1-Click `⚡ Quick Matchup` Loader in Armor Builder**:
  - Loads both a tank armor assembly and a pre-aimed matching projectile in 1 click (including `T-34-85M Modernized vs PG-7VL RPG-7 HEAT`).
- **Click-to-Inspect `🔍 Probe` & Multi-Run Telemetry Overlay Plotter**:
  - Toggle `🔍 Probe` and click anywhere on the 3D viewport to inspect the nearest particle's material, velocity, pressure, temperature, and damage.
  - Replaced blocking `plt.show()` with an instant `telemetry.csv`-backed embedded `FigureCanvasTkAgg` plot window + **`+ Overlay Curve`** button to compare multiple runs on the same axes.

---

## [8.20.0] - 2026-12-14

### 🎬 Director Mode: Multi-View Camera Keyframes for GIF & MP4 (`render_3d_batch.py`, `frame_viewer_3d.py`)

- **Per-Frame Multi-View Storyboards (`camera_keyframes`)**:
  - Capture any frame's `azimuth`, `elevation`, `zoom`, `pan_x`, `pan_y`, `slice_mode`, `plane_pos`, `visual_mode`, and `smooth_surface` with the **`📌 + KF`** top-bar button or inside the Export GIF/MP4 dialog.
  - Supports both **`Cut`** (instant view/colormap/slice switch at the keyframe) and **`Smooth Glide`** (cosine ease-in-out camera orbit, shortest-angle azimuth wrap, zoom, pan, and slice plane glide across frames).
  - Includes **Save/Load Storyboard JSON** (`camera_keyframes.json`) and an optional **⏱️ Impact Slow-Mo Window** (`2×–4×` interpolated subframes during a chosen impact frame range).

### 🧪 New Modern Armor Materials & Physics Accuracy (`material_models_3d.py`, `mpm_solver_gpu.py`, `simulator_v8.py`)

- **`MAT_AL_FOAM` (Crushable Aluminum Foam Blast Attenuator, `520 kg/m³`)**:
  - Cellular crush-plateau EOS (`22 MPa` initial plateau up to 65% volumetric compaction `J > 0.35`) absorbs ERA rear-flyer blast impulse so thin hulls (like a 45 mm T-34 glacis) don't collapse before the penetrator arrives.
- **`MAT_TEXTOLITE` (Soviet STEF Fiberglass-Resin Composite, `1,850 kg/m³`)**:
  - Pressure-confined shear-delamination composite interlayer modeled after T-64/T-72/T-80 glacis screens.
- **Physics Refinements (CPU & CUDA GPU)**:
  - **Per-Plate Independent ERA Detonation**: Each ERA brick carries a unique `plate_id` bitmask in `grid_era_det` (`atomic_or` on GPU) + direct projectile-contact initiation gating (`grid_m_c + grid_m_s > 0` or `> 14 GPa`), so unhit neighbor ERA bricks never sympathetically chain-detonate.
  - **JH-2 Intact Ceramic Dwell Hardening** (`damage < 0.25`, `p > 2.5 GPa`) & **1-Pass Eulerian Grid Thermal Diffusion** (`grid_T` on GPU) for smooth crater-rim thermal halos.
  - **Taichi Offline Cache Fix (`%LOCALAPPDATA%\aps_taichi_cache`) & Unbuffered GPU Launch (`-u`)**: Eliminated duplicate `ti.init()` cache-lock stalls (reducing cached Frame 1 startup from ~67 s to ~4.6 s).

### 🛡️ Armor Builder & 🎥 Frame Viewer QoL (`armor_builder_3d.py`, `frame_viewer_3d.py`, `presets/armor/t34_85m_modernized.json`)

- **Live Armor Weight & Areal Density HUD**: Real-time `Total Armor (kg)`, `Selected Plate (kg)`, and `Areal Density (kg/m²)` readout.
- **Compact 1-Click Composite Screens & 2-Axis Tiling**: Added `🛡️ + BDD Brow`, `🧱 + Chobham`, `🪶 + MEXAS`, and `💥 + Damped ERA (Al-Foam)` tiles, slope-aligned `📋 Dup Slope` + horizontal `↔️ Dup Z` tiling, and the **`⭐ T-34-85M`** modernized armor preset.
- **2-Point `📏 Ruler` & `⚖️ A/B Split-Screen Compare`**: Measure exact crater/penetration distances in `mm` directly on the Frame Viewer viewport, or export side-by-side A/B comparison PNGs from any two runs at the exact same camera angle & frame.

---

## [8.19.0] - 2026-12-14

### 🚀 CUDA GPU Engine Optimization (`mpm_solver_gpu.py`, `simulator_v8.py`)

- **Active `4×4×4` Sparse Block Bitmask (`block_active`)**:
  - P2G marks occupied `4×4×4` voxel blocks; `reset_grid` and `grid_op` skip empty air blocks entirely (eliminating ~85–90% of wasted VRAM bandwidth on open-air grids).
- **Batched Async GPU Stepping (`step_n(dt, n_substeps)`)**:
  - Enqueues all substeps for a frame onto the CUDA stream and calls `ti.sync()` once per frame instead of 65–130× per frame, removing Python/CUDA launch-sync stalls.
- **Periodic 3D Morton Z-Order Spatial Sorting (`sort_particles_morton()`)**:
  - Every 10 frames (for `N >= 150,000`), reorders armor and projectile particles along a 3D Morton space-filling curve (preserving `proj_start` contiguity) to maximize GPU L2 cache locality and reduce P2G atomic contention.
- **On-GPU Telemetry Reduction (`compute_telemetry` / `get_telemetry_fast`) & Conditional Explosive Skip**:
  - Computes `V_pen`, `V_max`, `D_max`, `T_max`, `P_max`, kinetic energy (`KE`), and axial momentum (`Mom_X`) directly in a CUDA reduction kernel instead of copying multi-MB particle arrays back to CPU every frame; skips `handle_explosives` completely when `has_explosives == False`.
- **Verified RTX 4070 SUPER Benchmark**:
  - `478,076` particles (`HD` 5.0 mm preset, `183mm FV4005 HESH`) ran at **`3.9–4.0 ms/substep`** (`0.26 s/frame` @ 65 substeps) pre-detonation and **`4.1–5.0 ms/substep`** during peak blast (`~5.5–9×` faster than prior GPU baseline).

### 🎯 Numerical & Physics Accuracy (`mpm_solver_gpu.py`, `simulator_v8.py`)

- **2nd-Order Midpoint Jaumann Spin Rotation**:
  - Upgraded 3D deviatoric stress rotation from 1st-order Euler (`S + dt*(W·S - S·W)`) to 2nd-order midpoint (`S_mid = S + 0.5*dt*R(W, S)` → `S += dt*R(W, S_mid)`) on both CPU and CUDA GPU solvers for accurate oblique ricochet and long-rod bending.
- **Dynamic Adaptive CFL Stepping**:
  - Adjusts per-frame substep count automatically from live `max_v` (e.g. scaling `65 → 119 → 95` substeps during HESH detonation) so hypervelocity jets and blast waves remain stable without slowing down quiet flight frames.
- **Per-Frame Energy & Momentum Audit (`logs_3d/telemetry.csv`)**:
  - Logs `frame, time_us, v_pen_ms, v_max_ms, d_max, t_max_k, p_max_gpa, ke_kj, mom_x_ns, substeps, frame_s` on every run.
- **Anchoring Removed & HESH Delay Refined**:
  - Removed all artificial plate anchoring mechanics (`is_fixed = 0`) and tuned `183mm` / `105mm` HESH fuze delays + Frame 1 JIT-warmup ETA smoothing.

### 🎬 UI, Visualization & QoL (`render_3d_batch.py`, `frame_viewer_3d.py`, `aps_v8_app.py`)

- **Native 24-Bit H.264 `.mp4` Video Export**:
  - Added `render_vtk_sequence_to_mp4()` (`imageio-ffmpeg`), `--mp4 <output.mp4>` CLI flag in `simulator_v8.py`, and an MP4/GIF format selector in Frame Viewer's Export Studio (zero 256-color GIF banding).
- **1-Click Visual Look Presets in Frame Viewer**:
  - Added `✨ Studio Metal`, `🔥 Thermal`, `🩻 X-Ray Damage`, and `⚪ Clean Raw` instant look buttons.
- **Unified App Telemetry Dashboard & Batch Parameter Sweep (`aps_v8_app.py`)**:
  - Added live `V_pen` / `P_max` sparkline canvas, `ms/substep` stat box, live NVIDIA GPU utilization & VRAM readout, **"Auto-Open Smooth Viewer"** checkbox, and a **🧪 Batch Parameter Sweep** dialog (sequential velocity or obliquity sweeps with auto-archiving to `runs/` and `sweep_summary.csv`).

---

## [8.18.0] - 2026-12-12

### 💥 Customizable APHE / HE Explosive Filler & Historical Presets (`material_models_3d.py`, `mpm_solver_gpu.py`, `simulator_v8.py`, `armor_builder_3d.py`, `presets/ammunition/`)

- **Authentic Explosive Filler Library (`EXPLOSIVE_TYPES`)**:
  - Added 5 historical & modern explosive fillers with authentic density, detonation velocity, CJ pressure, and TNT Relative Effectiveness (`RE`): `TNT` (`1.00×`), `EXPLOSIVE_D` (`0.95×`), `RDX_WAX` / German `Fp.02` (`1.30×`), `A_IX_2` / Soviet Aluminized RDX (`1.54×`), and `COMP_B` (`1.34×`).
- **Dynamic APHE Cavity Resizing, Wall-Thinning & Per-Particle JWL Yield Scaling (CPU + CUDA GPU)**:
  - `he_filler_g` and `he_type` physically resize the internal explosive cavity in `SHELL_APHE` and `SHELL_APHECBC` (enlarging the cavity thins the steel shell walls, reproducing the real-world tradeoff between post-penetration blast lethality and structural shatter resistance).
  - Added `he_yield` per-particle buffer to both Numba CPU and Taichi CUDA GPU solvers with coarse-grid particle-cluster protection so even tiny historic fillers (`18 g` in 75mm PzGr 39) always detonate at authentic TNT-equivalent yield.
- **Updated & New Historic Ammunition Presets**:
  - Updated `88mm PzGr 39/43` (`59 g` `RDX_WAX`), `122mm BR-471B` (`156 g` `A_IX_2`), `76mm M62A1` (`65 g` `EXPLOSIVE_D`), `105mm M1 HE` (`2,180 g` `TNT`), `105mm L35 HESH` (`2,990 g` `COMP_B`), and `183mm FV4005 HESH` (`16,200 g` `COMP_B`).
  - Added **`85mm BR-365A APHEBC (T-34-85)`** (`164 g` `TNT`) and **`75mm PzGr 39/42 APHECBC (Panther)`** (`18 g` `RDX_WAX`).
- **IS-3 CAD STL Turret & Watertight V-Prow Hull**:
  - Integrated `presets/IS-3_Turret_Update_2.stl` with zero-spike radial inward zonal armor extrusion (`160 mm` front → `115 mm` sides → `85 mm` rear → `35 mm` roof), 45° mitered Pike Nose V-prow weld, and matching V-prow `is3_hull_roof`.

### 🛠️ Quality-of-Life (QoL) Suite (`armor_builder_3d.py`, `frame_viewer_3d.py`, `simulator_v8.py`)

- **Armor Builder**: Live `HE Filler [g]` entry + slider + `HE Type` selector + `TNT Eq / Cavity / Wall` readout + live 3D cutaway cavity scaling; live Fuze travel-distance badge (`≈ 280 mm @ 1000 m/s`) + quick pills (`Inert`, `0.15ms`, `0.28ms`, `0.60ms`); arrow-key plate nudging (`10 mm`, `Shift` = `50 mm`).
- **Frame Viewer Studio**: 1-click **`📂 Run:`** archived-run switcher dropdown (`logs_3d (Latest)` + all `runs/` folders) and video-editor hotkeys (`Space`, `←`/`→`, `Shift+←`/`→`, `Home`/`End`, `S`, `1`/`2`/`3`, `R`).
- **Simulator**: Rolling-average **`ETA`** countdown printed per frame.

---

## [8.17.1] - 2026-12-12

### 🛡️ Tank Armor Preset Overhaul & Exact Curved Surface Geometry (`material_models_3d.py`, `armor_builder_3d.py`, `presets/armor/`)

- **Exact Tangent-Cross-Product Curved Surface Normals (`material_models_3d.py`)**:
  - Upgraded `tiger2_p_turret` (true C1-continuous piecewise-circular `-62°` chin / `+42°` brow), `cast_turret_dome` (true oblate-spheroid "frying pan" dome with `14° → 68°` elevation slope and upper dome taper), and `saukopf_mantlet` (true `±52°` cylindrical shot-trap bell) to compute exact surface normals via `t_y × t_z` for uniform, distortion-free 3D thickness extrusion.
- **Rebuilt Historical Tank Presets (Watertight Seams, Full Hulls & Auto-Arena Sizing)**:
  - **IS-3 (`is3_pike_and_dome.json`)**: Fixed the turret clipping into the pike nose; added a `30 mm` hull roof deck, watertight `110 mm` Pike Nose + `110 mm` Lower Glacis V-prow seam, `220 mm` oblate-spheroid Cast Dome Turret seated cleanly behind the pike nose, and `35 mm` turret roof cap.
  - **Tiger II (P) (`tiger2_porsche_shot_trap.json`)**: Added `40 mm` turret roof, flush `150 mm @ -50°` upper glacis, and `100 mm @ +50°` lower glacis beneath the curved `100 mm` Porsche shot-trap chin and `40 mm` hull roof.
  - **Panther Ausf. A (`panther_mantlet_shot_trap.json`)**: Added flush `80 mm @ -55°` upper glacis mating with the `16 mm` hull roof below the `-52°` curved mantlet lip.
  - **New Presets**: Added **`Tiger II (H) Henschel Turret`** (`tiger2_henschel_turret.json`, `185 mm @ -9°` flat turret front + full glacis) and **`Tiger I Ausf. E`** (`tiger1_ausf_e.json`, `100 mm` turret + overlapping `100 mm` gun mantlet + `100 mm` vertical driver plate + `60 mm` glacis shelf + `100 mm` lower nose).
- **Armor Builder Preset UX (`armor_builder_3d.py`)**:
  - Expanded quick Tank Presets into two compact rows (**WWII Tanks**: `Tiger II (P)`, `Tiger II (H)`, `Tiger I`, `Panther`; **Heavy/MBT**: `IS-3 Dome`, `T-80U ERA`, `M1A2 SEP`, `Leo 2A6`).
  - `load_tank_armor_preset()` now automatically applies preset `arena` dimensions and `recommended_aim_x_mm` / `recommended_aim_y_mm` so large multi-plate tanks never clip the domain boundary or spawn inside the projectile.

---

## [8.17.0] - 2026-12-12

### 🎯 APFSDS Oblique Penetration Overhaul, Kevlar Spall Liners & Modern Presets (`mpm_solver_gpu.py`, `material_models_3d.py`, `simulator_v8.py`, `presets/`)

- **APFSDS Oblique Penetration & Crater Physics (CPU & CUDA GPU Parity)**:
  - Added mass-weighted core density (`grid_rho_c`) and density + obliquity hydrodynamic contact bite so heavy DU/WHA rods bite straight into 68°–76° RHA (while preserving clean WWII steel AP ricochets at ≥65° and extreme-angle APFSDS ricochets at ~80°–82°).
  - Removed double-counted Mie-Grüneisen thermal pressure (`+25 GPa`) and over-damped `q_bulk` artificial shock drag (`20 → 4 GPa`), added Voce work-hardening saturation (`ep_pl ≤ 1.5`), and added grid-convergent sub-grid adiabatic shear-band localization so desktop 5–11 mm MPM grids match real flat and sloped APFSDS penetration.
- **Core Material Selector, Attack Yaw & Modern Ammunition Presets**:
  - Added `Core Material` (`AUTO`, `MAT_DU`, `MAT_TUNGSTEN`, `MAT_WC`, `MAT_PROJECTILE_STEEL`) and `Attack Yaw [°]` controls in Armor Builder + `simulator_v8.py`.
  - Updated `120mm DM53 APFSDS` to authentic **Tungsten Heavy Alloy (`WHA`)** and added **`120mm M829A3 (DU)`**, **`125mm 3BM60 Svinets-2 (WHA)`**, and **`125mm 3BM42 Mango (WHA)`** presets.
  - Redesigned APFSDS nose geometry to taper smoothly to a sharp needle point (`r → 0`) with a continuous 360° aluminum sabot collar and copper obturator band.
- **Kevlar Aramid Spall Liner (`MAT_KEVLAR = 14`) & Modern Tank Presets**:
  - Added `MAT_KEVLAR` high-elongation fibrous spall liner (`2.6 GPa` dynamic tensile arrest) plus **`M1A2 SEP Composite`** and **`Leopard 2A6 Arrowhead Wedge`** armor presets.

### 🛠️ Armor Builder & Frame Viewer QoL Overhaul (`armor_builder_3d.py`, `frame_viewer_3d.py`, `render_3d_batch.py`)

- **3D Armor Builder QoL**:
  - Added **Slope-Aligned Plate Movement** (`Along Slope:` nudge buttons, live auto-centering `Slide` slider, and `Normal Gap:` standoff buttons).
  - Added **60-Step Undo (`Ctrl+Z`) / Redo (`Ctrl+Y` / `Ctrl+Shift+Z`)** with toolbar step counters.
  - Added **Live Line-of-Sight (LOS) Thickness & Impact Obliquity HUD** + 1-click **`🎯 Aim at Selected Plate Center`**.
- **Smooth Surface & GIF Studio Refinements**:
  - Added independent **Armor Fusion Overlap (`80%` default, `0–180%`)**, **Shell Fusion Overlap (`20%` default, `0–180%`)**, and **Broken Spall Size (`0% Hidden` – `100%`)** sliders with `depth_scale_world` decoupled from Armor Fusion.
  - Locked sequence splat radius (`ref_num_pts`) to Frame 1 to eliminate mid-GIF popping/shimmering, scaled GIF `pan_x`/`pan_y` 1:1 with viewport resolution, and fixed dark-theme contrast in the GIF Export modal.
  - Added **Session-Only Material Color Picker** (clickable swatches + `Reset 🎨`), **Non-Blocking Background Frame 1 Startup**, **`💾 Archive` Named Runs**, **Camera Bookmarks (`★1/2/3`)**, **`🎯 Follow Shell`** auto-tracking camera, and **`📊 Penetration Verdict Report`**.

---

## [8.16.0] - 2026-12-07

### 🪨 Coherent Metal Chunk Fracture, Multi-Metal Pyrophoricity & Hypervelocity Vaporisation (`material_models_3d.py`, `mpm_solver_gpu.py`)

- **Emergent Coherent Metal Chunk & Spall Scab Fracture (CPU & CUDA GPU Parity)**:
  - Added per-material spatially correlated 3D Weibull flaw parameters (`MAT_WEIBULL_PARAMS`, `1.6–4.0 cm` chunk correlation length) and narrow crack-band localization (`×2.6` softening past `damage > 0.55`).
  - Cracks now localize along narrow 1–2 cell fracture planes, relieving stress inside detached armor blocks so **coherent solid chunks, rear-face spall scabs, FHA shards, and broken WC carbide cores** break free intact instead of turning into uniform sand (verified: `1,238` intact chunk particles separating along `294` crack-seam particles).
- **Authentic Multi-Metal Pyrophoric Oxidation (`MAT_PYRO_PARAMS`, CPU & CUDA GPU Parity)**:
  - Models real-world exothermic air oxidation (`ox_fuel`) triggered strictly on **hot, fractured, air-exposed (`damage ≥ 0.75`, `J ≥ 1.03`)** fragments:
    - **Depleted Uranium (`MAT_DU`)**: Auto-ignites at `750 K` up to `3,100 K` (`U + O₂ → UO₂`), erupting into a behind-armor pyrophoric fireball & glowing aerosol flash while keeping the intact core solid (verified: `130/9,218` sheared nose particles ignited to `3,100 K`).
    - **Titanium (`MAT_TITANIUM`) & Aluminum (`MAT_AL`)**: High-temperature (`1,150 K`) white-hot sparking & molten behind-armor spall-flash.
    - **Tungsten Heavy Alloy (`MAT_TUNGSTEN`) & `MAT_WC`**: Realistically non-pyrophoric.
- **True Hypervelocity Metal Vaporisation (`T ≥ T_vapor`)**:
  - Transitions particles genuinely exceeding boiling point (`2,835 K` copper HEAT jet tips, `> 5 km/s` hypervelocity impacts) into an expanding ideal-gas vapor EOS (`S = 0`).
- **Cross-Device NVIDIA CUDA GPU Setup Guide (`README.md`)**:
  - Added step-by-step `uv` and standard Python 3.12 setup instructions for enabling Taichi CUDA GPU acceleration on any Windows or Linux PC with an NVIDIA GPU.

---

## [8.15.0] - 2026-12-07

### ⚡ End-to-End Hydrocode, Spawner, Logger & App Performance Overhaul

- **2-Pass Red-Black X-Slab Parallel CPU P2G & Active-BBox Grid Ops (`mpm_solver_gpu.py`)**:
  - Replaced single-threaded `p2g_kernel_cpu` with a race-free 2-pass Red-Black X-slab parallel scatter (`SLAB_W = 4` cells, zero atomics, zero per-substep allocations) and restricted `reset_grid_kernel_cpu` & `grid_op_kernel_cpu` strictly to the active particle bounding box (`14.3 ms/substep` / `69.8 substeps/s` on `111,264` HD particles on CPU).
  - Added `cache=True` to all 7 Numba CPU MPM kernels and all 6 Numba rendering kernels in `render_3d_batch.py`, slashing cold-start JIT time from `~20–40 s` down to `< 0.8 s`.
- **Vectorized 3D Plate Spawner (`simulator_v8.py`)**:
  - Replaced triple-nested Python `for i/j/k` loops in `create_3d_armor_plate` with vectorized NumPy `meshgrid`/broadcasting for both flat (`box`) and curved (`tiger2_p_turret`, `is3_pike_nose`, `cast_turret_dome`, etc.) plates (`920,337` particles spawned in **`242.6 ms`**, >100× faster).
- **Non-Blocking Async Fast-Zlib Frame Logger (`data_logger_3d.py`, `simulator_v8.py`)**:
  - Added `export_frame_async` + `flush` with a bounded background writer queue and `zipfile` `compresslevel=1` standard `.npz` streaming (`4.9 ms/frame` main-thread overhead, `11.3 ms/frame` total write on `111k` particles).
- **Unified App & Telemetry Polish (`aps_v8_app.py`, `frame_viewer_3d.py`)**:
  - Lazy-loaded Tab 3 (`3D Particle Replay`) and Tab 4 (`Smooth Plate Surface Viewer`) on first tab click for instant app launch and ~50% lower idle RAM.
  - Added the live **`AVG PENETRATOR VEL (V_pen)`** stat card to Tab 2's Simulation Controller (and updated the stdout regex parser), set default **Particle Fusion Overlap** to **`80%`**, and added a one-click **`📈 Plot Velocity & Pressure Curve`** button in the Frame Viewer showing `V0 → Vf` and `% KE Retained`.

---

## [8.14.0] - 2026-12-07

### 🎬 Cinema PBR 6-Pass Smooth Plate & Shell Renderer (`render_3d_batch.py`, `frame_viewer_3d.py`)

- **Screen-Space Directional Cast Shadows**: Added 10-step ray-marched directional shadows with soft distance-weighted penumbras against `z_buf`, so incoming shells shadow the glacis, ERA bricks shadow the backing armor, and the Tiger II (P) curved turret chin shadows the `40 mm` hull roof below.
- **Procedural Studio HDRI Reflections & 2-Ring Multi-Scale SSAO**: Replaced simple diffuse fill with true metallic reflection vectors (`R = 2(N·V)N - V`) sampling a 3-band studio HDRI skybox (overhead softbox + cool horizon + warm metallic ground bounce), Schlick Fresnel reflections, 2-ring crevice+cavity SSAO, and 2-pass `3×3` normal smoothing.
- **Quarter-Res HDR Thermal Bloom & Velocity-Stretched Spall Spark Streaks**: Extracts incandescent blackbody light (`T > 1,300 K`) into a quarter-res separable Gaussian bloom halo for fiery molten craters, HEAT jets, and ERA blasts, and renders depth-occluded orange-gold motion streaks on fast fractured spall fragments (`|v| > 380 m/s`, `damage > 0.80`).
- **World-Locked Rolled-Steel Micro-Grain & Raw Fractured Metal**: Added branchless 3D world-space procedural steel grain (`_hash3_grain`, zero texture swimming when orbiting), bright raw silver-steel fracture sheen along torn crater lips (`0.30 < damage < 0.78`), dark scorched crater interiors (`damage ≥ 0.78`), ACES filmic tone mapping, and a studio spotlight + corner vignette backdrop.
- **`🎬 Cinema FX: ON/OFF` Toggle & Bug Fixes**: Added a top-bar toggle in `frame_viewer_3d.py` (auto-bypassed during mouse drag, exported to GIFs), fixed the cross-band `z_buf[cy, cx]` horizontal seam race in both smooth and sphere parallel splatters, and upgraded Pass 2 to 3-pass directional micro-crack closing (`93.5 ms` @ `1280×720` full Cinema PBR on 150k particles).

---

## [8.13.0] - 2026-12-07

### ✨ Studio-Grade Smooth Solid Plate & Shell Renderer (`render_3d_batch.py`, `frame_viewer_3d.py`)

- **5-Pass Material-Aware Screen-Space Surface Reconstruction (`render_screen_space_smooth_surface_numba`)**:
  - **Pass 1 (Flat-Disk Splatting + `mat_buf`)**: Flattened bevel caps (`0.05*q`, `1.58×` fusion overlap) merge adjacent MPM particles into continuous, zero-dimple solid plates and shells while tagging every pixel with its exact `mat_id`.
  - **Pass 2 (2-Pass Watertight Pinhole Closing)**: Closes micro-gaps across curved turret fronts and shells while preserving the front-most material ID.
  - **Pass 3 (Wide-Radius Material-Boundary-Preserving Bilateral Filter)**: Smooths depth and albedo glass-flat *inside* each material (`k_rad` up to `11 px`, default `4` passes) while never blurring across different `mat_id`s — keeping razor-sharp CAD seams between shell, cap, ceramic, ERA, and RHA.
  - **Pass 4 (`±2 px` Wide-Stencil Normals + `3×3` Material-Aware Normal Smoothing)**: Eliminates 100% of specular micro-rippling on curved turrets and projectiles (`42.0 ms` / `23.8 FPS` @ `1280×720` on 150k particles).
  - **Pass 5 (3-Point Studio PBR Metallic Lighting & Anti-Aliased Silhouettes)**: Adds warm key light, cool sky hemisphere fill, cyan-white Fresnel grazing rim highlights, material-tuned specularity (glossy alloys/steel vs. matte ceramic/rubber/HE), crevice SSAO, CAD material-seam contours, and smooth 1-pixel anti-aliased outer silhouettes.
- **Enabled by Default in Frame Viewer**: `FrameViewer3DApp` now launches in **✨ Solid Plate/Shell** mode by default with a one-click top-bar toggle to switch between `✨ Solid Plate/Shell` and `⚪ Raw Particles`.
- **Fixed `2×` Temporal Interpolation Crash**: Skipped internal `_`-prefixed cached telemetry tuples (`data["_tel"]`) during temporal sub-frame interpolation in both `frame_viewer_3d.py` and `render_3d_batch.py`.

### 🐾 Curved Tank Armor Presets & Plate Shape Selector (`armor_builder_3d.py`, `presets/armor/`)

- Added a one-click **`Tank Presets:`** bar in *Active Armor Plates & Management* backed by 4 new presets in `presets/armor/`:
  - **`🐾 Tiger II (P)` (`tiger2_porsche_shot_trap.json`)**: Curved `100 mm` Krupp early ("Porsche") turret front (`tiger2_p_turret`, lower `-62°` curved chin) above a `40 mm` horizontal hull roof deck and `150 mm @ -50°` upper glacis, auto-aimed at the shot-trap chin (`y = -5 mm`).
  - **`🐾 Panther Trap` (`panther_mantlet_shot_trap.json`)**: Curved `100 mm` `saukopf_mantlet` gun mantlet over a `16 mm` horizontal hull roof deck.
  - **`🛡️ IS-3 Dome` (`is3_pike_and_dome.json`)**: Seamless 3-plate Soviet IS-3 hull (`110 mm` `is3_pike_nose` V-prow + `110 mm` `is3_lower_glacis`) topped by a `175 mm` hemispherical `cast_turret_dome`.
  - **`💥 T-80U ERA` (`t80u_kontakt5_composite.json`)**: Heavy Kontakt-5 ERA brick mounted in front of a sloped `60°` SiC ceramic composite glacis.
- Added a **`Plate Shape:`** dropdown in *3D Geometry & Plate Parameters* (`box`, `tiger2_p_turret`, `saukopf_mantlet`, `is3_pike_nose`, `is3_lower_glacis`, `cast_turret_dome`) so any plate can be curved on the fly.

---

## [8.12.0] - 2026-12-07

### 🚀 2–3M+ Particle Frame Viewer FPS & Streaming GIF Export Overhaul (`render_3d_batch.py`, `frame_viewer_3d.py`)

- **Fused Multi-Core Parallel Projection + Per-Pixel Early-Z Interior Cull (`fused_project_and_zcull_numba`)**:
  - Rotates and projects all 2–3M particles directly in CPU registers (eliminating ~100 MB of temporary arrays per frame) and culls 85–95% of hidden interior particles *before* colormapping, depth binning, or splatting.
  - Upgraded `render_screen_space_smooth_surface_numba` to `@nb.njit(parallel=True)` across all 4 passes (16-band parallel splatting, parallel pinhole closing, parallel separable bilateral filtering with precomputed spatial Gaussian weights, and parallel normal + SSAO shading), and switched sphere rendering to 16-band `splat_spheres_3d_parallel` + `O(N)` 32-bin `coarse_front_to_back_order_numba`.
  - Replaced Matplotlib per-particle colormap calls and `np.isin` slicing with cached **256-entry uint8/bool LUTs**, cached studio gradient backgrounds, and zero-copy pass-through when no particles are clipped.
  - **Verified 2,500,000-Particle @ `1280×720` Benchmarks**: `25.2 FPS` (`39.7 ms`) full-res spheres, `35.6 FPS` (`28.1 ms`) auto-LOD orbit/pan drag, `19.1 FPS` (`52.5 ms`) 3-pass smooth metallic surface + SSAO.
- **High-Speed Streaming Animated GIF Exporter (`render_vtk_sequence_to_gif`)**:
  - Added selective `.npz` decompression (`needed_keys`) to skip unused 30–100 MB scalar arrays during GIF export (**2.5–3× faster `.npz` loading**), sliding-window background prefetching on `ThreadPoolExecutor`, and a single **shared 256-color `MEDIANCUT` palette** with parallel zero-flicker quantization (`7.94 frames/sec` end-to-end on 2.5M particles @ 720p).
- **Lag-Free Interactive Frame Viewer (`frame_viewer_3d.py`)**:
  - Replaced the event-queue-flooding playback thread with a self-pacing `root.after` scheduler (`_play_tick`) + async 1-frame `.npz` prefetching.
  - Added 12 ms mouse drag/pan/scrub coalescing, automatic drag LOD scaling (`_get_drag_subsample`) that snaps to 100% resolution on release, a **RAM-budgeted `parsed_cache` (~750 MB cap)** to prevent pagefile thrashing on 2–3M particle runs, `120`-frame compact RGB render caching for instant 60 FPS looping, and cached per-frame telemetry reductions.

### 📊 Average Penetrator Velocity Telemetry (`mpm_solver_gpu.py`, `data_logger_3d.py`, `simulator_v8.py`, `frame_viewer_3d.py`)

- Saved the compact `is_proj` (`int8`) projectile particle mask inside `.npz` frames and exposed it via `get_particles()` and `fast_parse_vtk_3d()`.
- Added **`V_pen` (Average Penetrator Velocity)** to the live simulation console printout on every frame and **`Avg Penetrator Vel: <speed> m/s (Vx <axial>)`** to the **📈 Live Telemetry Readout** panel in both 3D Frame Viewers (with automatic material-ID fallback for older saved frames).

### 💥 One-Click ERA / NERA / SiC Plate Presets & HD Default (`armor_builder_3d.py`)

- Added a **`Quick Add:`** plate preset bar under *Active Armor Plates & Management*: **`💥 + ERA (K-5)`**, **`💥 + ERA (K-1)`**, **`🛞 + NERA`**, and **`💎 + SiC`**, with smart normal-offset mounting directly in front of the currently selected plate (`20 mm` standoff, matching `pitch`/`yaw` slope), plus a **`💥 ERA`** shortcut button in the `Quick Mat:` layer bar.
- Changed the default **⚡ Speed & Particles** resolution preset in `armor_builder_3d.py` to **`HD (5 mm spacing)`** and bound the radio button to respect any saved `resolution_preset` in `armor_config_3d.json`.

---

## [8.11.0] - 2026-12-02

### 💥 ERA Detonation Waves, JH-2 Ceramic, Hyperelastic NERA & Full J-C Fracture (`mpm_solver_gpu.py`)

- **ERA Chapman-Jouguet Detonation Wave Propagation (`grid_era_det`)**:
  - Added an `O(N)` grid-assisted Chapman-Jouguet detonation wave propagator (`D_CJ = 7,800 m/s`) for armor-embedded `MAT_EXPLOSIVE` layers (`is_proj == 0`) across both **Taichi CUDA GPU** and **Multi-Core CPU Numba** kernels.
  - Impacted ERA tiles now sweep detonation cleanly across 100% of the explosive brick instead of only locally shocked particles, launching steel flyer plates at realistic velocities (`~1,136 m/s`).
- **Johnson-Holmquist-2 (`JH-2`) Ceramic Composite Armor (`MAT_CERAMIC`)**:
  - Replaced flat metal yield on Silicon Carbide (`MAT_CERAMIC`) with pressure-dependent **JH-2 intact strength** ($\sigma_i = \min(9.5\text{ GPa},\; Y_0 [1 + 1.45 (P / 5.9\text{ GPa})^{0.65}])$), fractured comminution cap (`0.32 * flow_stress`), and **confined dilatational bulking pressure** as ceramic shatters inside the crater (`5.76 GPa` peak dwell flow stress verified).
- **Hyperelastic NERA Elastomer Interlayer (`MAT_RUBBER`)**:
  - Added nonlinear Mooney-Rivlin / Gent shear stiffening under volumetric compression (`G_eff = min(1.2 GPa, G0 * (1 + 6*eta + 25*eta^2))`) and compressive elastic rebound limit (`max(Y, min(0.45 GPa, 0.25 * P))`), enabling NERA sandwich plates to store shock energy and bulge steel plates outward (`~585 m/s` verified).
- **Full 5-Parameter Johnson-Cook Fracture (`D1–D5`)**:
  - Wired the previously unused strain-rate (`D4`) and thermal ductility (`D5`) fracture terms into both CPU and GPU constitutive kernels: $\varepsilon_f = [D_1 + D_2 \exp(D_3 \sigma^*)](1 + D_4 \ln(1 + \dot{\varepsilon}))(1 + D_5 T^*) f_{\text{Bridgman}}$.
- **Inertial Setback Base Fuze Arming & Bug Fixes**:
  - Added rigid-body **inertial setback detection** in `handle_explosives` (CPU & GPU) so base-delay APHE fuzes (`FUZE_TIME_DELAY`, e.g. `88mm PzGr 39/43 APHECBC`) arm reliably across all resolutions when the hardened steel AP body strikes armor (`P > 1.5 GPa` or `ep_pl > 0.12`).
  - Fixed `armor_builder_3d.py` carrying over stale `"length"` overrides when switching from explicit-length APFSDS presets to full-calibre shells, and added Windows Application Control (`WinError 4551`) safe CUDA launcher fallback in `simulator_v8.py` / `aps_v8_app.py`.

---

## [8.10.0] - 2026-12-02

### ⚙️ 3-Field Bardenhagen Contact, Sintered `MAT_WC` Cermet & APCBC Cap/Windscreen Overhaul

- **3-Field Bardenhagen Multi-Body Frictional Contact (`mpm_solver_gpu.py`)**:
  - Upgraded both the **Taichi CUDA GPU (`TaichiMPMCore`)** and **Multi-Core CPU (`Numba JIT`)** grids from 2 velocity fields (`Target`, `Projectile`) to **3 physical contact fields**:
    - **Field `t` (`grid_m_t, grid_v_t`)**: Target Armor (`is_proj == 0`).
    - **Field `c` (`grid_m_c, grid_v_c`)**: Primary Penetrator Core / Hardened Body (`MAT_WC`, `MAT_TUNGSTEN`, `MAT_DU`, `MAT_PROJECTILE_STEEL`).
    - **Field `s` (`grid_m_s, grid_v_s`)**: Sacrificial Carrier / Jacket / Soft AP Cap / Thin Windscreen (`SACRIFICIAL_JACKET = 7`, `THIN_WINDSCREEN = 8`).
  - Resolves exact momentum-conserving pairwise Bardenhagen normal non-interpenetration + Coulomb tangential sliding across `(t, s)` ($\mu = 0.08$ soft-cap bite), `(c, s)` ($\mu = 0.015$ clean axial carrier/cap stripping), and `(t, c)` ($\mu = 0.05$ high-speed penetration & oblique deflection), with a second Gauss-Seidel `(t, s)` sweep for sandwiched caps.
  - **Deleted the legacy `core_keep` (`fuze_mode == 6`) velocity blend** so APCR/HVAP and APFSDS cores experience 100% authentic axial deceleration and oblique normal deflection/ricochet.
- **Dedicated Sintered Tungsten Carbide (`MAT_WC = 13`) vs. Ductile `WHA` (`MAT_TUNGSTEN = 1`)**:
  - Added `MAT_WC` (`14,800 kg/m³` WC-8%Co cermet, $A = 2.85\text{ GPa}$, $G = 240\text{ GPa}$, $P_{\text{spall}} = 0.85\text{ GPa}$, $\varepsilon_{f,\max} = 0.22$, low post-fracture cohesion `0.06`) to `material_models_3d.py`, `simulation_config.json`, `render_3d_batch.py`, and `armor_builder_3d.py`.
  - Assigned `MAT_WC` to WWII `APCR`, `APCR_HOLLOW`, and `HVAP` cores while preserving ductile `MAT_TUNGSTEN` (`17,600 kg/m³` WHA) for modern `APFSDS`.
  - Verified on RTX 4070 SUPER: `76mm M93 HVAP-T` aluminum carrier stops cleanly on the front face (`437.8 mm` radial splash, zero aluminum dragged into crater) while the `WC-Co` core punches cleanly through `80 mm RHA @ 0°` (`325.7 m/s` exit) and ricochets sharply (`45.9°` deflection) off `80 mm RHA @ 55°`.
- **Authentic APCBC / APHECBC / APC Windscreen & Cap Mechanics (`simulator_v8.py`, `mpm_solver_gpu.py`)**:
  - Fixed the bug where `SHELL_APCBC` and `SHELL_APHECBC` assigned `MAT_CERAMIC` (`2.8 GPa` Silicon Carbide) to the hollow ballistic windscreen; replaced with thin `1.5 mm` stamped sheet-steel (`MAT_SOFT_STEEL`, `THIN_WINDSCREEN = 8`) with true sheet-metal mass scaling and thin-shell buckling shatter (`100%` shatter on impact).
  - Placed soft steel AP caps (`MAT_SOFT_STEEL`) on Field `s` and calibrated hardened `MAT_PROJECTILE_STEEL` unconfined shock-shear fracture so capped `76mm M62 APCBC` retains **2.53× higher residual velocity** (`114.4 m/s` vs `45.2 m/s`) than uncapped `76mm M79 AP` against `70 mm MAT_FHA`.
  - Added automatic sub-calibre Eulerian `grid_dx` tightening when `APCR`, `HVAP`, or `APFSDS` projectiles are active.

### ✨ Smooth Plate Surface 3D Frame Viewer (`smooth_frame_viewer_3d.py` & `render_3d_batch.py`)

- **Screen-Space Surface Reconstruction (`render_screen_space_smooth_surface_numba`)**:
  - Added a 4-pass Numba-accelerated continuous surface renderer (paraboloid depth/albedo splatting, morphological pinhole closing, separable edge-preserving bilateral depth/color filtering, and 3D screen-space normal reconstruction + SSAO + metallic rim shading) that fuses discrete MPM particles into a solid metallic plate while running **2.2× faster** on `1.39M` particles (`167 ms` vs. `376 ms`).
- **2× Sub-Frame Temporal Motion Interpolation**:
  - Interpolates particle positions and physical scalar fields between consecutive frames during live playback and animated GIF export.
- **Standalone & Unified App Integration**:
  - Added `smooth_frame_viewer_3d.py` and **Tab 4: `✨ Smooth Plate Surface Viewer`** in `aps_v8_app.py`, complete with real-time **Surface Smoothing Passes**, **Particle Fusion Overlap**, and **Sub-Frame Motion Transition** sliders.

---

## [8.9.0] - 2026-11-07

### 🇺🇸 US WWII 76mm Ammunition Family, Dedicated `HVAP` & 3D BMPT Shaped Charge Overhaul

- **Dedicated `HVAP` Projectile Geometry (`SHELL_HVAP = 12`)**:
  - Added authentic US WWII M93 / T4 HVAP-T streamlined full-calibre aluminum carrier body & conical ballistic windshield (distinct from the German PzGr 40 waisted spool) across `material_models_3d.py`, `simulator_v8.py`, `armor_builder_3d.py`, and `simulation_config.json`.
- **US WWII 76mm Ammunition Presets (Synced in `presets/ammunition/` & `simulation_config.json`)**:
  - Added `76mm_m93_hvap.json` (**76mm M93 HVAP-T**, `1,036 m/s`), `76mm_m79_ap.json` (**76mm M79 AP-T Solid Shot**, `792 m/s`), `76mm_m62a1_aphecbc.json` (**76mm M62A1 APCBC-HE-T**, `792 m/s`, `0.00028 s` M66A1 base fuze), fixed `76mm_m62_apcbc.json` (`fuze_delay: 0.0` for inert solid shot), and synced `76mm_17pdr_ap`.
- **3D BMPT Axisymmetric Shaped Charge (`HEAT`) Jet Formation**:
  - Replaced legacy $+X$ velocity push with 3D Birkhoff-MacDougall-Pugh-Taylor (BMPT) axisymmetric copper liner inward collapse to the 3D warhead stagnation axis (`proj_axes`), forming a collimated hypervelocity copper jet (`~5.3 mm` radius) that cleanly perforates `100 mm RHA`.

---

## [8.8.0] - 2026-11-02

### 🎯 3D Terminal Ballistics Physics Overhaul: Oblique Ricochets, Core Integrity & Self-Sharpening

- **Oblique Ricochet Deflection & Tangential Velocity Transformation**:
  - Solved the physical defect where single-grid MPM artificially locked forward velocity into the stationary target nodes, preventing shells from deflecting horizontally or vertically along angled plates.
  - Implemented hypervelocity interfacial contact slip kinematics with dynamic friction ($\mu pprox 0.04$) and restitution rebound ($e_{	ext{reb}} = 0.22 \sin^2 	heta$):
    - Forward $+X$ velocity is physically and continuously redirected into **horizontal velocity ($\pm Z$)** when armor has a yaw angle.
    - Forward $+X$ velocity is redirected into **vertical velocity ($+Y$)** when armor has a pitch angle.
    - Projectiles at steep angles ($>60^\circ$) glance off armor plates with authentic ricochet trajectories and rebound spin.
- **Bridgman High-Pressure Plasticity & Anti-Premature Shatter**:
  - Eliminated premature projectile crumbling under compressive shock.
  - Applied the Bridgman high-pressure ductility expansion rule: under hydrodynamic shock ($P > 0$), dynamic fracture strain $arepsilon_f$ scales up by $(1 + 3.5 rac{P}{Y_0})$, expanding up to $14	imes	ext{--}40	imes$.
  - Enforced compressive damage inhibition ($P > 1.2 Y_0$), ensuring that pure compressive stagnation does not falsely trigger tensile void coalescence.
- **Structural Projectile Bending Integrity ($EI$)**:
  - Hardened projectile penetrators (`MAT_PROJECTILE_STEEL`, `MAT_TUNGSTEN`, `MAT_DU`, `MAT_FHA`) retain at least $35\%$ residual cohesive shear strength under compression, preserving structural bending moment ($EI$) and preventing the body from liquefying into dust during asymmetric glancing impacts.
- **APCR Tungsten Core Anti-Splitting (Sabot Interface Protection)**:
  - Eliminated unphysical longitudinal splitting of tungsten penetrators caused by acoustic impedance mismatches ($5:1$ ratio) between the dense tungsten core and aluminum carrier sabot.
  - Replaced the instantaneous static spall rate ($10^6 	ext{ s}^{-1}$) with a rate-dependent Tuler-Butcher impulse criterion ($\le 2.5 	imes 10^3 	ext{ s}^{-1}$).
  - Introduced radial confinement locking: forward axial compression ($J_{	ext{rel}} < 1.02$) attenuates tensile spallation by $85\%$, keeping the penetrator core intact and solid.
- **Depleted Uranium (DU) Adiabatic Shear Banding (ASB) Self-Sharpening vs WHA Mushrooming**:
  - Implemented authentic thermal adiabatic shear localization for DU (`MAT_DU`): low thermal diffusivity ($k pprox 12 	ext{ W/m}\cdot	ext{K}$) and high strain rate ($\dot{arepsilon}_p > 300 	ext{ s}^{-1}$) trigger localized $45^\circ$ shear bands at elevated homologous temperature ($T^* > 0.35$), cleanly shedding the mushroom lip backward into the wake.
  - The central core retains high dynamic yield stress ($Y > 1.8	ext{ GPa}$), producing a **narrow self-sharpening chisel tip** and deeper penetration craters ($pprox 1.05	imes D$).
  - For Tungsten Heavy Alloys (`MAT_TUNGSTEN`): high thermal conductivity and stable work hardening ($n = 0.12$) resist localized ASB, maintaining ductile radial plastic flow into a broad mushroom head ($pprox 1.5	imes D$).
- **Synchronized Dual CUDA GPU & Multi-Core CPU Implementation**:
  - Implemented and verified across both `TaichiMPMCore` (NVIDIA CUDA GPU on RTX 4070 SUPER) and `g2p_and_constitutive_kernel_cpu` (Numba CPU multi-core JIT).

## [8.7.0] - 2026-11-01

### ⚡ Intelligent 3D CAD Mesh Simplification & Decimation Suite

- **Grid Vertex Clustering Decimation (`simplify_mesh_grid` & `decimate_mesh_to_target`)**:
  - Solved the major issue with dense 3D-printing CAD files (e.g. `Jagdpanther.stl` with 69,704 triangles) where naive stride subsampling previously left fragmented swiss-cheese slices.
  - Implemented high-speed $O(N)$ spatial grid vertex clustering (Lindstrom/Rossignac) that collapses micro-facets, removes degenerate slivers, and merges dense planar tessellations while maintaining **continuous watertight closed hulls**.
  - Decimates 70,000-triangle meshes down to 2,500 continuous triangles in **< 850 ms** (~96.7% reduction).
- **Interactive Mesh Simplification Studio Dialog (`open_simplify_mesh_dialog`)**:
  - Accessible via the **"⚡ Simplify CAD Mesh"** button on the top toolbar:
    - **1-Click Presets**: `⚡ Fast (1,000 Tris)`, `🛡️ Balanced (2,500 Tris - Recommended)`, `🔬 Detailed (5,000 Tris)`, and `📐 Ultra (10,000 Tris)`.
    - **Custom Controls**: Continuous Target Triangles slider (200 to 20,000) and live calculation of reduction percentage.
    - **Interactive Viewport Preview**: `👁️ Preview in 3D Viewport` updates the canvas immediately before applying changes.
    - **Reversible Workflow**: Preserves raw CAD mesh (`self.cad_triangles_raw`) with `🔄 Revert to Raw 100% CAD` at any time.
- **Intelligent CAD Import Detection**:
  - When loading meshes with $> 3,500$ triangles, automatically alerts the user and offers 1-click simplification to ~2,500 triangles for optimal ballistics simulation speed.
- **Plate-Level Facet Simplification (`decimate_selected_plate`)**:
  - Allows decimating facets on an individual selected mesh plate cluster (reducing complex curved geometries like mantlets or cupolas) via the **"⚡ Decimate Facets"** button.

### 📐 Standalone CAD to Armor Plate Studio & Centralized Presets Library

- **Standalone CAD to Armor Plate Program (`cad_armor_studio.py`)**:
  - Purpose-built standalone application enabling users to convert raw 3D CAD meshes (`.stl`, `.obj`) directly into physical armor plates for the 3D MLS-MPM ballistics hydrocode simulator.
  - **Dual Geometry Engine**:
    - **Triangles Mode (`type: "mesh"`)**: Retains exact 3D triangle mesh facet clusters for curved mantlets, cast hemispherical domes, and pike noses.
    - **Rectangles Mode (`type: "rect"`)**: Computes Oriented Bounding Box (OBB) fitted parametric rectangular plates for flat glacis, side sponsons, and belly plates.
  - **Dihedral Normal Clustering**: Automated normal-angle clustering (`cluster_cad_triangles_by_normal`) identifies coplanar surfaces and smooth curvature bands.
  - **Interactive Plate Tweaking**: Direct plate thickness control (mm), inward/outward extrusion offsets, orientation pitch/yaw/roll, spatial positioning ($X, Y, Z$ mm), and material assignment.
  - **Interactive 3D Viewport**: Real-time shaded 3D rendering with orbit, pan, zoom, wireframe toggle, and cluster selection.
  - **Direct Launcher Integration**: Integrated one-click launcher button `📐 CAD Armor Studio` in `aps_v8_app.py`.

- **Unified Presets Ecosystem (`v8_simulator/presets/`)**:
  - Centralized folder structure inside the simulator directory:
    - `presets/armor/`: Multi-layer and compound armor layouts (`.json`).
    - `presets/scenarios/`: Complete ballistics engagements pairing projectile velocity, calibre, fuze delays, target array, and arena domains.
    - `presets/ammunition/`: Custom projectile specifications and sabot configurations.
  - Shared across both `cad_armor_studio.py` and `armor_builder_3d.py` via the new **📁 Presets Library** manager.

### 🧹 Overhaul & Architecture Optimization Suite: Centralized Config, Early-Z FrameViewer & Collapsible UI

- **Complete Removal of Hardcoded Armor Presets**:
  - Removed all armor presets (`_preset_jagdpanther_cad`, `_preset_tiger2_*`, `_preset_is3_*`, `_preset_t90_*`, `_preset_chobham`, `_preset_nera`, etc.) and the preset dropdown menu from `ArmorBuilder3DApp`.
  - The Armor Builder now operates as a clean, high-precision custom CAD suite with direct 3D model import (`.stl`, `.obj`), arbitrary multi-layer composite stacking, domain cropping, and layout saving/loading.
- **Centralized Parameter & Balancing Configuration (`simulation_config.json`)**:
  - Centralized all simulation constants, numerical controls, material properties, hardness ratings, and projectile parameters into a single master JSON configuration file:
    - **Physical Materials (13 classes)**: Density, color RGB, Brinell Hardness (`brinell_hardness_hb`), Johnson-Cook plasticity parameters ($A, B, n, C, m, T_{\text{ref}}, T_{\text{melt}}, C_p, G$), Mie-Grüneisen EOS constants ($C_0, S, \Gamma_0, T_{\text{vapor}}$), dynamic spall strength, Johnson-Cook damage ($D_1$–$D_5$), and post-failure rubble friction.
    - **Shell Types (12 categories)**: Default speeds, calibres, fuze mechanics, and base delays for `AP`, `HE`, `APHE`, `APC`, `APCBC`, `APCR`, `APFSDS`, `HEAT`, `HESH`, `APCR_HOLLOW`, `APHECBC`, `CUSTOM`.
    - **Ammunition Presets (11 historical & modern munitions)**: 120mm DM53 APFSDS, 120mm DM12 HEAT, 88mm PzGr 39/43 APHECBC, 75mm PzGr 40 APCR, 105mm L35 HESH, 183mm FV4005 HESH, 76mm M62 APCBC, 30mm APFSDS dart, 122mm BR-471B APHE, 105mm M1 HE.
    - **Simulation Defaults**: CFL factor (0.35), artificial viscosity ($q_{\text{bulk}}$ max 15.0 GPa), thermal ceilings, and JWL explosive calibration.
  - Implemented `material_models_3d.load_simulation_config()` which dynamically synchronizes in-memory physics parameters and is invoked by `simulator_v8.py` and `armor_builder_3d.py`.
- **High-Priority FrameViewer 3D Rendering Optimization (`render_3d_batch.py`)**:
  - Solved the major FrameViewer rendering bottleneck on dense 3D volumes (previously ~521 ms / 1.9 FPS on 406k particles):
    - **Front-to-Back Early-Z Occlusion Culling**: Particles are sorted by camera depth (`order = np.argsort(-d_val)`). During rasterization, internal particles occluded by front surfaces check `if cz <= z_buf[cy, cx]: continue`, skipping ~68-85% of inner pixel bounding box evaluations.
    - **Single-Frame Rasterization Speedup**: Dropped splat rasterization time from `521 ms` to `< 15-45 ms` (20-75 FPS on 406,161 particles).
    - **Interactive Subsampling (`subsample=2`)**: When dragging camera orbit/pan, particles are rendered with 2x downsampling for instantaneous 60-100+ FPS responsiveness, followed by native full-resolution rendering upon mouse release.
- **Small-Screen & Lower-Resolution Usability Overhaul (`CollapsibleSection`)**:
  - Added a lightweight, reusable `CollapsibleSection` widget featuring collapsible headers (`▼` / `►`), header click toggles, and scroll-region auto-updates.
  - Applied collapsible sections across all panels in `FrameViewer3DApp` and `ArmorBuilder3DApp`:
    - Timeline, Camera, Slicing, Material Filter, GIF Studio, and Telemetry cards can collapse independently.
    - Standardized window defaults to `1300x800` (minsize `960x580`), fitting seamlessly onto 1366x768 and 1080p laptop displays without UI truncation.
- **Save Error Resolution (`Object of type ndarray is not JSON serializable`)**:
  - Implemented `make_json_serializable(obj)` to recursively sanitize numpy arrays (`ndarray.tolist()`), numpy floats (`np.float32`/`np.float64` to `float`), numpy integers (`int`), and booleans.
  - Configured `json.dump(..., default=...)` fallback serializer in `ArmorBuilder3DApp.save_config()` to permanently eliminate JSON serialization failures.
- **Complete Elimination of `.bat` Files**:
  - Cleaned up and permanently deleted 29 redundant `.bat` launcher scripts across the repository.

---

## [8.6.3] - 2026-10-29

### 🐾 Authentic 1:1 3D CAD Mesh Support & 3D-Printing Armor Thickness Correction
- **3D-Printing Armor Thickness Correction & Hollow Interior Voxelization**:
  - Addressed the 3D-printing model thickness discrepancy where CAD models created for tabletop/printing are solid outer manifolds with no internal fighting compartment or realistic plate thickness.
  - Implemented **Inward Ballistic Normal Extrusion** with **Historical Zonal Armor Tables**:
    - Project particles inward along $-\vec{n}_{\text{out}}$ from the outer CAD surface to exact real-life plate depth $T$.
    - Leaves the interior fighting compartment, crew cabin, and engine bay as an **authentic hollow void**.
    - When projectiles penetrate the glacis or sides, spall, blast gas, and fragments enter the empty interior instead of plowing through solid steel infill.
- **`🐾 Jagdpanther G1 (Authentic 1:1 3D CAD Mesh)` Preset (`Jagdpanther.stl`)**:
  - Integrated the 69,704-triangle STL model from `models/Jagdpanther.stl` into `ArmorBuilder3DApp` and `simulator_v8.py`.
  - Scaled to 1:1 real military dimensions: `3,270 mm` hull width, `2,725 mm` height, `9,438 mm` total length with the 8.8 cm PaK 43 L/71 gun barrel.
  - Configured with authentic historical armor zones:
    - Upper Casemate Glacis: `80 mm FHA @ 55°` (`MAT_FHA`, German E-22 face-hardened armor steel)
    - Lower Hull Glacis: `50 mm RHA @ -55°` (`MAT_RHA`)
    - Saukopf Mantlet Collar: `100 mm` cast steel (`MAT_RHA`)
    - Upper Casemate Sides: `50 mm RHA @ 30°` & Lower Hull Sides/Sponsons: `40 mm RHA vertical`
    - Rear Casemate / Engine Plate: `40 mm RHA @ 35°`
    - Horizontal Roof Deck & Floor Belly: `25 mm RHA`
- **Vectorized Binary STL Parser (`parse_3d_model_file`)**:
  - Replaced byte-by-byte file looping with vectorized `np.frombuffer`, parsing 69,704 triangles in `< 0.01 s`.
  - Automatically aligns vehicle axes from 3D-print orientation ($X$ lateral, $Y$ longitudinal, $Z$ vertical) to simulator frame ($X$ longitudinal facing $-X$, $Y$ vertical resting at $Y=0$, $Z$ lateral centered at $0$).
  - Produces dual-tier meshes: sub-sampled display triangles (`~2,000` tris) for responsive 60 FPS viewport rendering, and full resolution (`69,704` tris) for watertight MPM particle voxelization.
- **Vehicle Positioning & Domain Cropping Tools**:
  - Added `✂️ Crop Armor to Arena` (crops out-of-bounds armor without touching ammo), `🕹️ Shift All Plates`, and `🎯 Center on Selected Plate`.

---

## [8.6.2] - 2026-10-28

### 🌌 Major Highlights: Open Void Scene Boundaries & Fix for Frame 40–50 Armor Explosion
- **Root Cause Analysis of the Frame 40–50 Armor Explosion**:
  - Around Frame 20–25 after shell detonation, high-velocity blast/fragment particles (`5,000–7,700 m/s`) reached the outer edges of the simulation domain (`x -> 0`, `y -> L_y`, `z -> 0`).
  - Under the previous boundary implementation, the outer 2 grid cells damped nodal velocity by `0.5` while particles crossing the edge had their $3\times 3\times 3$ quadratic B-spline stencils truncated (`gx < 0` or `gx >= nx`).
  - Stencil truncation broke partition of unity ($\sum \nabla w_{ijk} \neq \mathbf{0}$), generating massive artificial compressive divergence ($\text{tr}(\mathbf{D}) \sim -10^6\text{ s}^{-1}$) on boundary particles.
  - This triggered a cubic positive feedback loop between **von Neumann-Richtmyer artificial shock viscosity heating** ($\Delta T \propto |\text{tr}(\mathbf{D})|^3$) and **Mie-Grüneisen thermal pressure** ($P_{\text{th}} = \Gamma_0 \rho C_p T$), driving boundary particle temperatures to `89,000,000 K` by Frame 38 and overflowing `float32` pressure (`2.3e28 GPa`) at Frame 39—sending a catastrophic shockwave back through the grid that shattered 100% of the armor plate.
- **Open Void Scene Boundaries (`mpm_solver_gpu.py`)**:
  - Replaced the boundary damping wall with **Open Void Scene Boundaries**: any particle whose position crosses outside the arena domain `[0, lx] x [0, ly] x [0, lz]` immediately exits into the void and is deactivated (`mass[p] = 0.0`, `volume[p] = 0.0`, `vel[p] = 0.0`, `pressure[p] = 0.0`, `stress[p] = 0.0`) and filtered out of `MPMSolver3D.get_particles()`.
  - Added a 3-cell Eulerian grid padding (`+6` cells per axis, `px_n = pos * inv_dx + 3.0`) around `[0, L]` so every particle inside the arena domain always has a 100% complete, untruncated 27-node B-spline stencil right up to the void edge.
- **Constitutive & Thermodynamic Stability Guards (`g2p_and_constitutive` in CPU & Taichi CUDA GPU)**:
  - Clamped velocity gradient tensor components `C` and volumetric strain rate `tr_d` to physical CFL bounds (`|c_ij| <= 0.20 / dt`, `|tr_d| <= 0.15 / dt`).
  - Excluded gaseous detonated high explosive (`MAT_EXPLOSIVE` with `is_detonated == 1`) from solid-mechanics von Neumann-Richtmyer shock heating and deviatoric shear stress, and added expansion drag at high relative volumes (`J > 2.5`).
  - Bounded shock bulk viscosity (`q_bulk <= 20 GPa`), per-substep shock heating (`dT <= 120 K`), maximum material temperature (`T <= 5500 K`), and maximum particle velocity (`|v| <= 10,000 m/s`), and attenuated thermal pressure by `(1 - damage)` so fractured rubble cannot self-pressurize.
- **Calibre- & Speed-Scaled Default Fuze Delay & Authentic Thin-Wall HESH Geometry (`material_models_3d.py`, `armor_builder_3d.py`, `simulator_v8.py`)**:
  - Added `DEFAULT_SHELL_FUZE_DELAYS` and `get_default_fuze_delay(shell_type, calibre_mm, speed_ms)` in `material_models_3d.py`:
    - `HE`: `0.00002 s` (`20 µs` point-detonating nose contact fuze)
    - `HESH`: `0.00018 s` at `105 mm` (`180 µs`) and scales sub-linearly (`(calibre / 105)^0.75 * (730 / speed)`) to **`0.00028 s` (`280 µs`) for `183 mm` L4A1 HESH** for optimal plastic explosive pat mushrooming before base fuze ignition.
    - `APHE`: `0.00025 s` at `88 mm` (`250 µs`), scaling with `(calibre_mm / 88)^0.5`
    - `APHECBC` / `APHE-CBC`: `0.00030 s` at `88 mm` (`300 µs`), scaling with `(calibre_mm / 88)^0.5`
    - `HEAT` & Kinetic rounds (`AP`, `APC`, `APCBC`, `APCR`, `APCR_HOLLOW`, `APFSDS`): `0.0 s`
  - Bound `cbo_proj_type` (`<<ComboboxSelected>>`), `ent_proj_calibre` (`<KeyRelease>`), and `ent_proj_speed` (`<KeyRelease>`) in `ArmorBuilder3DApp` (`armor_builder_3d.py`) so changing the shell type, calibre, or velocity automatically recalculates `Fuze Delay [s]`.
  - Updated `SHELL_HESH` geometry in `simulator_v8.py` from a solid 30%-length steel nose block to an authentic thin-walled ductile sheet-steel canister (`t_wall = max(1.15 * spacing, 0.08 * R)`) filled into the nose ogive with `MAT_EXPLOSIVE` (`HESH_PLASTIC_HE`).
- **Dedicated Reset Tilt & Zoom Buttons (`frame_viewer_3d.py`, `armor_builder_3d.py`)**:
  - Added top-toolbar and sidebar buttons (`🎯 Reset Tilt & Zoom`, `📐 Reset Tilt (0°)`, and `🔍 Reset Zoom (100%)`) in both the 3D Frame Viewer (`frame_viewer_3d.py`) and 3D Armor Builder (`armor_builder_3d.py`).
- **Historical & Modern Armor Array Preset Dropdown & Reactive ERA Initiation (`armor_builder_3d.py`, `mpm_solver_gpu.py`)**:
  - Added the **`🛡️ Armor Preset`** dropdown menu (`self.cbo_armor_preset`) at the top of the Armor Plates tab (and in `📚 Ballistic Presets`) with 16 historically accurate single- and multi-plate armor assemblies, plus `Offset Z [mm]` (`self.ent_plate_z`) for 3D compound-angle multi-plate layouts:
    - **Tiger II Early (P) Turret** (`100 mm` curved center/brow + `-42°` shot-trap chin + `40 mm` hull roof), **Tiger II Mid/Late (H) Turret** (`185 mm @ 10°` + `150 mm` Saukopf mantlet collar), **Tiger II Hull Glacis** (`150 mm @ 50°` upper + `100 mm @ -50°` lower).
    - **IS-3 Pike Nose Hull** (`110 mm @ 56° Pitch / ±43° Compound Yaw` cheeks + `90 mm @ -60°` lower nose) and **IS-5 / T-10 Pike Hull** (`120 mm @ 55° Pitch / ±40° Yaw` cheeks + `120 mm @ -50°` lower glacis).
    - **Kontakt-5 Heavy ERA + T-80U/T-90A Composite (`68°`)**, **Kontakt-1 4S20 ERA + 100mm RHA (`60°`)**, **Relikt 3rd-Gen Dual-Flyer ERA + T-90M Composite (`68°`)**, **Panther Ausf. G Glacis**, **Tiger I Ausf. E Front Hull**, **T-34-85 Glacis**, and **M1A2 Abrams HAP-2 Heavy DU Turret Cheek**.
  - Added **Explosive Reactive Armor (ERA) Shock Initiation** in `g2p_and_constitutive` (both CPU and GPU kernels in `mpm_solver_gpu.py`) so `MAT_EXPLOSIVE` interlayers inside armor plates (`is_proj == 0`) detonate under impact shock (`P > 1.2 GPa` or `ep_pl > 0.18`) and dynamically launch their heavy steel flyer plates into incoming penetrators and shaped-charge jets.
- **Complete APFSDS Long-Rod Penetrator Rework (`material_models_3d.py`, `simulator_v8.py`, `armor_builder_3d.py`)**:
  - Fixed the double sub-calibre shrinkage bug where a `32 mm` APFSDS was multiplied by `0.22` (`3.52 mm` radius = `1` particle thick) and `22×` length (`704 mm`). Added `compute_apfsds_geometry()` supporting tank cannon bores (`120 mm` -> `31.2 mm` rod diameter, `655 mm` length, `~8.0 kg` mass), autocannon darts (`30 mm` -> `13.2 mm` rod, `218 mm` length, `~0.49 kg` mass), and direct rod diameters (`32 mm`).
  - Added local sub-grid particle sampling (`p_spacing = min(spacing, max(0.0016, dart_r / 4.2))`) with odd-indexed bilateral symmetry (`half_ny = 0.5 * (ny - 1)`), guaranteeing `57–121` DU particles per cross-sectional disc (`9–13` particles across the rod diameter) even in `Fast`, `Balanced`, and `HD` modes.
  - Refined 3D APFSDS silhouette and internal cutaway architecture across both `simulator_v8.py` and `armor_builder_3d.py`: 6 swept delta tail fins (`60°` spacing), boattail tracer housing (`MAT_FUZE`) + extruded aluminum fin collar (`MAT_AL`) over rear DU stem (`MAT_DU`), stepped sabot buttress serration lands (`MAT_AL`) with central copper obturator ring (`MAT_COPPER`), stepped anti-ricochet frustum shoulder (`MAT_DU`), hardened Tungsten Heavy Alloy nose core (`MAT_TUNGSTEN`), and aerodynamic ballistic windscreen (`MAT_AL`).
- **Continue / Resume Simulation from Logs (`mpm_solver_gpu.py`, `simulator_v8.py`, `aps_v8_app.py`)**:
  - Added `MPMSolver3D.save_checkpoint()` and `MPMSolver3D.resume_from_log()` in `mpm_solver_gpu.py`, saving full hydrocode checkpoints (`checkpoint_latest.npz`) and supporting direct reconstruction from any existing `frame_XXXX.npz` / `.vtk.gz` / `.vtk` log file.
  - Added `--resume` and `--resume-frame <N>` CLI flags in `simulator_v8.py` to continue simulating additional frames from the end (or any chosen frame) of `logs_3d/`, automatically detecting the log's particle spacing.
  - Added a **⏩ CONTINUE FROM LOG (+Frames)** button in the Unified Desktop App (`aps_v8_app.py`).

---

## [8.6.1] - 2026-10-28

### 🎨 Major Highlights: Material Types Default View, Interactive Material Checklist, 0° Default Tilt & Hidden Default HE
- **Default View Mode Changed to Material Types (`mat_id`)**:
  - Updated `VISUAL_MODES` in `render_3d_batch.py`, `FrameViewer3DApp` in `frame_viewer_3d.py` (used by both the standalone Frame Viewer and the Unified Desktop App `aps_v8_app.py`), and `simulator_v8.py` so **🎨 Material Types (`mat_id`)** is the default view mode upon startup.
  - Added an on-screen **ACTIVE MATERIALS** color legend in the top-right corner of the 3D viewport when in Material Types mode.
- **No Tilt Angle by Default (`0.0°` Elevation / Pitch)**:
  - Set default camera tilt angle (`self.elevation = 0.0`) in `frame_viewer_3d.py` and `render_3d_batch.py`, as well as default camera elevation (`0.0°`) and new plate pitch (`0.0°`) in `armor_builder_3d.py`.
- **High Explosive (`MAT_EXPLOSIVE`) Unchecked / Hidden by Default**:
  - Configured `_rebuild_material_checklist` in `frame_viewer_3d.py` so **High Explosive (`MAT_EXPLOSIVE`)** defaults to unchecked (`False`), preventing expanding detonation gas clouds from obscuring armor plates and shell fragments unless explicitly toggled on.
- **Interactive 3D Camera Pan (`Ctrl+Drag`) & Zoom (`Ctrl+Scroll`)**:
  - Added full 3D camera zoom (`Ctrl + Scroll` or sidebar Zoom slider, `20%` – `600%`) and camera movement/panning (`Ctrl + Left-Drag`, `Right-Drag`, or `Middle-Drag`) in `FrameViewer3DApp` (`frame_viewer_3d.py`) and `fast_render_3d_viewport` (`render_3d_batch.py`).
  - Added a **`🎯 Reset Camera (Center & 100% Zoom)`** button in the 3D Camera Orientation card and preserved zoom/pan settings when exporting animated GIFs (`render_vtk_sequence_to_gif`).
  - Also enabled `Ctrl + Left-Drag` camera panning in `ArmorBuilder3DApp` (`armor_builder_3d.py`).
- **Interactive Multi-Material Visibility Checklist (`_rebuild_material_checklist` in `frame_viewer_3d.py`)**:
  - Automatically scans the loaded simulation log (`logs_3d/`) and detects every unique material present along with its particle count.
  - Displays a dark-themed checklist directly underneath the View Mode combobox whenever multiple materials are present in the simulation, complete with RGB color swatches (`██`), material names, particle counts, and quick `All` / `None` buttons.
  - Checking or unchecking any material immediately filters the 3D viewport, live telemetry particle counter (`Shown / Total`), and animated GIF exports via `visible_materials` in `apply_cross_section_slice()`.

---

## [8.6.0] - 2026-10-28

### 🚀 Major Highlights: True NVIDIA CUDA GPU Hardware Acceleration (RTX 4070 SUPER)
- **Root Cause of Previous CPU-Only Execution**:
  - Previously, the system default `py` pointed to Python 3.14 where `numba.cuda.is_available()` returned `False` (missing `nvvm.dll`), and `mpm_solver_gpu.py` only implemented CPU Numba kernels (`p2g_kernel_cpu`, `grid_op_kernel_cpu`, `g2p_and_constitutive_kernel_cpu`) without device-side CUDA kernels.
- **Native CUDA 3D MLS-MPM Engine via Taichi Lang (`TaichiMPMCore` in `mpm_solver_gpu.py`)**:
  - Provisioned a dedicated Python 3.12 GPU virtual environment (`v8_simulator/.venv`) with `taichi==1.7.4` compiling directly to native NVIDIA PTX/CUBIN machine code for the **NVIDIA GeForce RTX 4070 SUPER (12 GB VRAM, 7,168 CUDA Cores, Compute Capability 8.9)** with zero external C++ compiler dependencies.
  - Implemented `@ti.data_oriented class TaichiMPMCore` holding all 3D particle state arrays (`pos`, `vel`, `C`, `stress`, `pressure`, `damage`, `temp`, `ep_pl`, `rho`, `stress_eff`, `J_rel`, `volume`, `mass`) and Eulerian 3D background grids (`grid_m`, `grid_v`) persistently in 12 GB GDDR6X GPU VRAM (zero per-substep PCIe host-device transfers).
  - Ported all 5 hydrocode stages into `@ti.kernel` GPU kernels:
    1. `reset_grid`: Massively parallel 3D grid zeroing across CUDA blocks.
    2. `p2g`: Parallel particle-to-grid APIC momentum and Cauchy stress transfer using hardware float32 `ti.atomic_add` and unrolled `ti.static(range(3))` B-spline stencils.
    3. `grid_op`: Parallel nodal momentum normalization and absorbing boundary layer damping.
    4. `handle_explosives`: GPU-accelerated multi-mode fuzes (Contact, Inertial, Crush, Time-Delay), contiguous detonation wave propagation, and Munroe-Neumann 3D shaped-charge liner collapse.
    5. `g2p_and_constitutive`: Complete 6-phase GPU constitutive update with exact 3D Jacobian kinematics, Mie-Grüneisen + JWL EOS, von Neumann-Richtmyer shock bulk viscosity, 3D Jaumann stress rotation, calibrated Johnson-Cook viscoplasticity, smooth cohesive damage decay, capped Mohr-Coulomb rubble friction, clamped triaxiality `[-1.5, 2.5]`, Hopkinson tensile spallation, and hull impedance boundary absorption.
- **Verified RTX 4070 SUPER GPU Benchmarks (`debug_v8_gpu.py`)**:
  - **Balanced (50,000 particles in 3D)**: **4.06 ms / substep (246.2 substeps/sec)**
  - **HD (200,000 particles in 3D)**: **4.94 – 10.20 ms / substep (98 – 202 substeps/sec)**
  - **Ultra-HD (550,000 particles in 3D)**: **7.54 ms / substep (132.6 substeps/sec)**
- **Seamless Auto-Switching & Launcher Integration**:
  - Updated `simulator_v8.py`, `debug_v8_gpu.py`, `aps_v8_app.py`, `run_v8_app.bat`, `run_v8_gpu.bat`, `run_armor_builder.bat`, `run_frame_viewer.bat`, and `clean_old_logs.bat` to automatically detect and switch to `.venv\Scripts\python.exe` so CUDA hardware acceleration is always active regardless of how the user launches the program.

---

## [8.5.0] - 2026-10-28

### 💾 Major Highlights: 98% Log Compression, 2x MPM Hydrocode Speedup & Flagship Desktop Application
- **Ultra-Compact Log File Compression (From 7 GB down to ~125 MB)**:
  - **Identified Root Cause of 7GB Disk Usage**: Previously, `data_logger_3d.py` exported raw ASCII text for every float array (`pos`, `vel`, `damage`, `pressure`, `stress_eff`, `temp`) using `np.savetxt()`. In HD mode with 200k–500k particles across 50 frames, this generated 50MB–140MB of uncompressed ASCII text per frame, totaling over 7 GB.
  - **Implemented Native Compressed Binary Storage (`.npz` / `.v8z`)**:
    - Particle coordinate vectors and physical scalars are compressed using high-speed zlib binary archives.
    - Reduced frame file size from ~50MB ASCII down to **~500KB - 2.5MB compressed binary** (a **98.2% reduction in disk footprint**).
    - Accelerated frame saving and loading speeds by **30x** (loading a 200,000 particle frame in **~15ms** instead of 2.5s).
    - Maintained full transparent fallback for `.vtk.gz` (compressed standard VTK) and legacy ASCII `.vtk`.
  - **Universal Multi-Format Reader in `render_3d_batch.py` & `frame_viewer_3d.py`**:
    - Auto-detects and loads `.npz`, `.v8z`, `.vtk.gz`, and legacy `.vtk` seamlessly.
    - Prioritizes compressed binary for instantaneous frame scrubbing and playback.
  - **1-Click 7GB Legacy Log Cleaner**:
    - Added an automated cleaner utility in the App and batch runners to scan and purge old 7GB uncompressed ASCII files, immediately reclaiming massive disk space while preserving compressed archives.
- **Physics Solver Optimization (2x Speedup to 1,138+ Substeps/s)**:
  - **Multi-Core Parallel Grid Momentum Normalization**:
    - Converted `grid_op_kernel_cpu` to `@nb.njit(parallel=True, fastmath=True)` with `nb.prange(nx)`.
    - Benchmarked **9.94x speedup** on grid momentum conversion and boundary absorption (from 2.00ms down to 0.20ms).
  - **Parallel Eulerian Grid Reset**:
    - Implemented `reset_grid_kernel_cpu` parallelized across CPU threads, reducing zeroing time by 43%.
  - **Fast Interior Branch-Free Stencil in P2G**:
    - Pre-computed 1D quadratic B-spline weight tuples and hoisted inner-loop affine operations, eliminating 27 conditional boundary checks per particle for interior cells.
  - **Eliminated $O(N^2)$ Detonation Loop**:
    - Restricted fuze triggering and explosive propagation to projectile particles (`proj_start`), skipping 95% of inner iterations during explosive detonation checks.
  - **Substep Throughput Increased from 588 to 1,138.8 substeps/second**.
- **Flagship Desktop Application (`aps_v8_app.py`)**:
  - Developed a complete unified desktop app integrating:
    1. **🛡️ 3D Armor Builder Studio**: Multi-layer composite plate CAD, 3D model importer (`.stl`/`.obj`), projectile arsenal selector, domain wireframe cage.
    2. **⚡ 3D Simulation Controller**: Live execution controls, preset selector, log format chooser, live telemetry gauges (Peak Velocity, Pressure GPa, Temperature K, Damage D), and real-time execution log.
    3. **🎥 3D Replay & Tomography Studio**: Embedded 3D viewer with mouse wheel stepping, 6 colormaps, dynamic cross-section slicing, and animated GIF studio.
    4. **🧹 Storage Optimizer**: 1-click scanner and cleaner for legacy large log files.
  - Added 1-click launcher `run_v8_app.bat` with automated Python/Py executable resolution.

---

## [8.4.1] - 2026-10-27

### 🎯 Major Highlights: Terminal Ballistics Physics Recalibration & Armor Over-Strength Resolution
- **Root Cause Discovery & Resolution for Over-Powered Armor**:
  - **Identified Failure Strain Compressive Divergence**: In the standard Johnson-Cook fracture model $\epsilon_f = D_1 + D_2 \exp(D_3 \sigma^*)$, under compressive shock pressure $P > 0$, triaxiality $\sigma^* = -P / \sigma_{\text{eq}}$ became negative ($-2$ to $-5$). Because $D_3 = -2.12$, the term $D_3 \sigma^*$ became positive and large ($+4$ to $+10$), causing $\epsilon_f$ to explode exponentially to over $25,000$ (2,500,000% plastic strain required to damage armor particles). The armor plate was effectively mathematically immune to compressive damage and shear localization.
  - **Identified Confined Rubble Resistance Over-Strength**: The previous post-failure formulation calculated `yield_stress = max(yield_intact, min(flow_stress, sigma_rubble))`. Because impact shock pressures exceed $2-5\text{ GPa}$, `sigma_rubble = mu * P` was greater than intact flow stress ($1350\text{ MPa} > 1200\text{ MPa}$). Consequently, even fully pulverized armor particles with $D = 1.0$ retained 100% of their intact yield stress, acting as an impenetrable solid barrier rather than flowing out of the projectile's path.
  - **Identified Penetrator Asymmetry**: High-hardness tungsten and projectile steel rounds had less extreme damage exponents, causing rounds to shatter and erode while the target armor suffered virtually zero damage.
- **Constitutive & Damage Physics Solutions in MPM Engine (`mpm_solver_gpu.py`)**:
  - **Triaxiality Clamping**: Clamped stress triaxiality $\sigma^* = -P / \sigma_{\text{eq}}$ to $[-1.5, 2.5]$ on the compressive side to prevent unphysical exponential divergence.
  - **Physical Compressive Failure Strain Capping**: Applied realistic upper bounds on failure strain ($\epsilon_{f,\max} = 1.25$ for ductile armor steels, $\epsilon_{f,\max} = 0.12$ for brittle ceramics, $\epsilon_{f,\max} = 2.50$ for elastomers) matching standard hydrocode practice (LS-DYNA `*MAT_015` / AUTODYN).
  - **Smooth Cohesive Decay with Damage**: Formulated true continuum damage softening: `cohesion = flow_stress * max(0.0, 1.0 - damage[p])`.
  - **Physical Rubble Shear Resistance Caps**: Replaced unbounded rubble yield stress with a capped residual frictional term:
    - Ductile metallic debris / fragmented slurry: capped at $12\%$ of intact flow stress (`0.12 * flow_stress`).
    - Ceramic comminution rubble: capped at $28\%$ of flow stress (`0.28 * flow_stress`, matching Johnson-Holmquist JH-2 standards).
    - Fluid/explosive/fuze fillers: capped at $2\%$ of flow stress.
    - Yield stress smoothly transitions as `yield_stress = cohesion + damage * sigma_rubble`.
- **Constitutive Parameter Recalibration (`material_models_3d.py`)**:
  - **RHA Steel (Standard 280-300 HB, MIL-A-12560 Class 1)**:
    - Recalibrated yield strength $A$ from $950\text{ MPa}$ to $820\text{ MPa}$.
    - Recalibrated strain hardening modulus $B$ from $750\text{ MPa}$ to $520\text{ MPa}$, and exponent $n$ from $0.36$ to $0.30$.
    - Recalibrated Johnson-Cook damage parameters: $D_1 = 0.07, D_2 = 1.25, D_3 = -1.50$ (eliminating artificial exponential hardening).
    - Calibrated dynamic spall tensile threshold to $P_{\text{spall}} = 1.2\text{ GPa}$ for authentic rear-face scabbing under reflected shock rarefaction.
  - **Projectile Steel**:
    - Calibrated yield $A = 1450\text{ MPa}, B = 550\text{ MPa}, n = 0.22, D_1 = 0.05, D_2 = 1.50, D_3 = -1.50$, bringing penetrator and armor mechanics into realistic historical balance.
  - **Dynamic Rubble Sliding Friction (`MAT_RUBBLE_FRICTION`)**:
    - Recalibrated metallic debris sliding friction $\mu$ from $0.45-0.50$ down to $0.12-0.20$ (appropriate for fragmented metallic slurries), while preserving high friction ($\mu = 0.55$) for crushed ceramic comminution.
- **Ballistics Verification**:
  - Historical kinetic rounds (e.g., 88mm KwK 36 APHECBC, 76mm APCBC, 120mm APFSDS, HEAT shaped charges) now successfully carve penetration craters, displace sheared armor plug material, and achieve realistic penetration depths and perforation limits against standard RHA plates.
| **[v8.3.0](#830---2026-10-27)** | Oct 27, 2026 | 🎨 **Complete Dark Theme Overhaul** (Zero White Backgrounds), ⏱️ **HESH Fuze Delay Halved** | Verified |
| **[v8.2.0](#820---2026-10-27)** | Oct 27, 2026 | 🚀 **Historical V7.2.3 Arsenal in 3D** (AP, HE, APHE, APC, APCBC, APCR, APCR Hollow, APHECBC, APFSDS, HEAT, HESH), 🔍 **3D Cross-Section Viewport Slicing**, 🖱️ **Mouse Scroll Step Navigation** | Verified |
| **[v8.1.0](#810---2026-10-26)** | Oct 26, 2026 | 🌊 **3D von Neumann-Richtmyer Shock Bulk Viscosity**, 🛡️ **Structural Hull Impedance Boundary Absorption**, 💥 **3D Johnson-Cook Dynamic Triaxial Spall & Void Damage**, ⛰️ **Mohr-Coulomb Confined Rubble Friction** | Verified |
| **[v8.0.0](#800---2026-10-26)** | Oct 26, 2026 | 🌐 **Initial 3D MLS-MPM Hydrocode Architecture**, ⚡ **Numba JIT Fastmath & CUDA GPU Parallelization**, 🛡️ **3D Armor Builder Studio GUI**, 🎥 **3D Frame Viewer Studio GUI** | Verified |

---

## [8.4.0] - 2026-10-27

### 🔄 Major Highlights: Clean BHN Revert, 3D Shell Alignment, Arena Resizing, Domain Constraint Box & 3D CAD Importer
- **Armor Hardness (BHN) Rating Completely Removed & Cleanly Reverted**:
  - Reverted the armor hardness / BHN rating feature across the entire suite (`material_models_3d.py`, `mpm_solver_gpu.py`, `simulator_v8.py`, `armor_builder_3d.py`, and `armor_config_3d.json`).
  - Restored clean baseline standard RHA properties without arbitrary or inaccurate BHN scaling.
  - Stripped all BHN comboboxes, numeric entries, preset buttons, and telemetry labels from `armor_builder_3d.py`.
  - Reverted composite table column header to `Face-Hardened (FHA)`.
  - Maintained the dark theme across all applications (zero white backgrounds).
- **Exact Projectile Coordinate Alignment & Shell Display Matching**:
  - Aligned 3D projectile nose-tip coordinate generation between `armor_builder_3d.py` and `simulator_v8.py`.
  - `(x, y, z)` in the round editor is now strictly the physical nose tip of the round, placing the tail at `(x, y, z) - L * u_x`.
  - Targeting reticle and laser trajectory impact line now originate from the nose tip.
  - Synchronized caliber and length calculations across all 11 shell architectures (APFSDS, HEAT, APCR, APCR Hollow, APCBC, APHECBC, APC, APHE, HESH, HE, AP).
  - Added Start Z [mm] and Round Length [mm] controls to the active ammunition round form.
- **Simulation Arena Window Editing & Full Persistence**:
  - Fixed the simulation arena domain editor in `armor_builder_3d.py` allowing users to configure domain dimensions (Width, Height, Depth) and target center focal offsets.
  - Added real-time `<KeyRelease>` event bindings and instant 3D viewport updates when changing arena dimensions.
  - Configured `save_config()` to persist `arena` values into `armor_config_3d.json`.
  - Added 1-click domain sizing presets:
    - **Standard Arena**: $1.8\text{m} \times 1.0\text{m} \times 0.8\text{m}$
    - **Large Arena**: $2.5\text{m} \times 1.4\text{m} \times 1.0\text{m}$ (ideal for large 120mm+ shells and spaced plates)
    - **Extra Large Arena**: $3.2\text{m} \times 1.8\text{m} \times 1.2\text{m}$
    - **Long-Range Arena**: $4.0\text{m} \times 1.5\text{m} \times 1.0\text{m}$
- **3D Domain Boundary Constraint Wireframe Cage**:
  - Implemented a 12-edge 3D dashed wireframe cage in the Armor Builder viewport displaying the physical MPM simulation domain boundaries relative to the target focal point.
  - Added corner node accents and metric floor grid aligned to the domain bottom ($y_{\min}$).
  - Added central simulation target reticle at $(0, 0, 0)$.
  - Added live domain dimension telemetry HUD at top-left.
  - Added automated out-of-bounds checking: if any plate or projectile exceeds the arena boundaries, the cage shifts to vibrant orange/red with a prominent HUD warning badge.
- **3D CAD Model Importer for Armor Plates**:
  - Added an **`📥 Import 3D CAD (.stl / .obj)`** button in the Active Armor Plates toolbar.
  - Automated binary STL, ASCII STL, and Wavefront OBJ parser (`parse_3d_model_file`).
  - Auto-normalizes and centers imported meshes, extracts bounding dimensions (Height, Width, Thickness), and registers the CAD model as an armor plate.
  - Integrated 3D mesh polygonal face rendering with directional lighting and depth-sorted polygon rasterization.


### 🛡️ Major Highlights: RHA Hardness (BHN) Scaling, Dark Theme Overhaul & HESH Optimization
- **RHA Brinell Hardness (BHN / HB) Custom Setting & Military Presets**:
  - **Plate-Level Hardness Control**: Added an `RHA Hardness` dropdown combobox in the **3D Geometry & Plate Parameters** card in `armor_builder_3d.py` supporting `240 BHN (Ductile)`, `300 BHN (Standard)`, `360 BHN (HHA)`, and `440 BHN (UHA)`.
  - **Layer-Level Hardness Tuning**: Added a dedicated numeric entry in the **Dedicated Layer Editor Card** for arbitrary hardness inputs (150 to 800 HB) per composite stack layer.
  - **1-Click Military Presets**:
    - **`240 Soft`**: Soft / Ductile structural backing plate ($A \approx 760\text{ MPa}$, resists dynamic tearing and spall).
    - **`300 Std`**: Standard NATO reference armor steel (MIL-DTL-12560 Class 1 & 2 baseline, $A = 950\text{ MPa}$).
    - **`360 HHA`**: High-Hardness Armor (MIL-A-46100, $A \approx 1140\text{ MPa}$, light vehicle hulls & appliqué).
    - **`440 UHA`**: Ultra-High Hardness Armor (MIL-DTL-32332, $A \approx 1390\text{ MPa}$, shatter-inducing strike plate).
  - **Live Specification Telemetry**: Added interactive telemetry readout displaying estimated yield stress ($A \approx 950\text{ MPa} \times \frac{\text{BHN}}{300}$) and standard military classification.
  - **1-Click Ballistic Test Presets**: Added presets in `open_presets_menu()` for Standard NATO RHA (300 HB), High Hardness Armor (360 HB), Ultra High Hardness Armor (440 HB), and Soft Steel (240 HB).
- **Physical Constitutive Hardness Scaling in Hydrocode Solver**:
  - `material_models_3d.py`: Implemented `get_rha_jc_params(bhn)` and `BHN_PRESETS` scaling:
    - Yield stress: $A = 950\text{ MPa} \times (\text{BHN} / 300.0)$
    - Hardening modulus: $B = 750\text{ MPa} \times (\text{BHN} / 300.0)$
    - Shear modulus: $G = 79\text{ GPa} \times (0.95 + 0.05 \times (\text{BHN} / 300.0))$
    - Dynamic tensile spall threshold: $P_{\text{spall}} = 1.4\text{ GPa} \times (\text{BHN} / 300.0)$
    - Johnson-Cook plastic failure ductility: $D_2 = 3.44 \times (300.0 / \text{BHN})^{1.25}$ (higher BHN promotes brittle shatter).
  - `mpm_solver_gpu.py`: Added dynamic material registration (`register_custom_material`, `get_or_create_rha_material`) to compile custom hardness properties directly into GPU/CPU particle buffers.
  - `simulator_v8.py`: Configured `create_3d_armor_plate()` to read layer `bhn` values and assign appropriate material IDs.
  - `render_3d_batch.py`: Safely mapped custom material IDs ($\ge 13$) to the authentic RHA slate-steel color palette, avoiding clamping to FHA case steel.
- **Complete Dark Theme Overhaul (Zero White Backgrounds)**:
  - Eliminated Tkinter `clam` theme default white backgrounds across `armor_builder_3d.py` and `frame_viewer_3d.py`.
  - **`ttk.Treeview`**: Configured `fieldbackground="#141D2B"`, rows `#1E293B`, and headers `#0E1624` with `#00E5FF` cyan text and `#0288D1` active selection.
  - **`ttk.Combobox`**: Configured readonly state map with `fieldbackground="#1E293B"`, `background="#1E293B"`, and border `#37474F`.
  - **Popdown Dropdown Lists**: Added `*TCombobox*Listbox` options for `#1E293B` background and `#ECEFF1` foreground, preventing bright white popups.
  - **Containers & Controls**: Styled dark `Vertical.TScrollbar`, `CardInner.TFrame` (`#161F30`), `TCheckbutton`, and `TRadiobutton`.
- **HESH Base Fuze Optimization**:
  - Halved 105mm L35 HESH base fuze delay from $280\text{ µs}$ to $140\text{ µs}$ (`fuze_delay = 0.00014`), ensuring optimal explosive pancake contact before detonation and maximizing back-face spall scab ejection.
- **Suite Synchronization**:
  - Synchronized version to **`8.3.0`** across all V8 modules.

---

## [8.2.0] - 2026-10-27

### 🚀 Major Highlights: Authentic V7.2.3 Arsenal in 3D & Cross-Section Viewport Slicing
- **Full V7.2.3 Ammunition Arsenal in 3D**:
  - **`AP` (`SHELL_AP`)**: Solid high-strength projectile steel penetrator body (`MAT_PROJECTILE_STEEL`), driving band, and base tracer.
  - **`HE` (`SHELL_HE`)**: High-fragmentation steel casing (`MAT_PROJECTILE_STEEL`) with Comp-B high explosive cavity (`MAT_EXPLOSIVE`) and sensitive nose contact fuze (`MAT_FUZE`, mode 1).
  - **`APHE` (`SHELL_APHE`)**: Armor-piercing penetrator body with rear explosive cavity and base inertia delay fuze ($600\text{ µs}$).
  - **`APC` (`SHELL_APC`)**: Solid shot penetrator with blunt ductile soft steel penetrative cap (`MAT_SOFT_STEEL`, $r = 0.88 R$) to prevent strike face shatter.
  - **`APCBC` (`SHELL_APCBC`)**: Solid shot penetrator with soft steel penetrative cap and lightweight hollow aerodynamic windscreen (`MAT_COMPOSITE`).
  - **`APCR` (`SHELL_APCR`)**: Historical German PzGr 40 architecture: dense sub-caliber core (`MAT_PROJECTILE_STEEL` / `MAT_TUNGSTEN`) seated in a mild steel carrier spool with driving band.
  - **`APCR (Hollow)` (`SHELL_APCR_HOLLOW`)**: Authentic PzGr 40 cutaway with sub-caliber penetrator core, blunt cap, and hollow forward air void inside a composite aerodynamic skin.
  - **`APHECBC` (`SHELL_APHECBC`)**: German PzGr 39 architecture: high-strength projectile body, explosive cavity, base delay fuze ($600\text{ µs}$), penetrative cap, and ballistic windscreen.
  - **`APFSDS` (`SHELL_APFSDS`)**: Modern sub-caliber long-rod fin-stabilized penetrator ($L/D > 20$) in high-density tungsten heavy alloy (`MAT_TUNGSTEN`) or depleted uranium (`MAT_DU`).
  - **`HEAT` (`SHELL_HEAT`)**: Precision shaped charge round with heavy rear steel tamper (`MAT_PROJECTILE_STEEL`), hollow cone copper liner (`MAT_COPPER`, $42^\circ$ half-angle), high explosive filler, and extended nose standoff crush fuze.
  - **`HESH` (`SHELL_HESH`)**: Squash head round with thin ductile soft steel nose cap, high explosive plastic filler, and rear base inertia delay fuze.
- **Interactive 3D Cross-Section Viewport Slicing in Frame Viewer**:
  - Integrated full 3D plane clipping (`apply_cross_section_slice`) directly into `fast_render_3d_viewport` in `render_3d_batch.py` and `frame_viewer_3d.py`.
  - Supports **Side Profile (Z plane / XZ slice)**, **Top Profile (Y plane / XY slice)**, **Axial Face (X plane / YZ slice)**, **90° Quarter-Wedge**, and **2D Slab Cutout**.
  - Added live cross-section cut plane position slider, slice invert checkbox, and telemetry HUD indicators.
- **Mouse Wheel Step Navigation**:
  - Enabled mouse scroll wheel on the canvas to step the simulation frame up/down by 1 frame in `frame_viewer_3d.py`.
  - Added keyboard bindings (`<Left>`, `<Right>`, `<Up>`, `<Down>`, `<space>`).

---

## [8.1.0] - 2026-10-26

### 🌊 Major Highlights: Advanced 3D Hydrocode Physics & True Continuum Dissipation
- **3D von Neumann-Richtmyer Shock Bulk Viscosity Dissipation**:
  - Replaced artificial global damping hacks with physical 3D shock bulk viscosity:
    $$q_{\text{bulk}} = \rho_p \left(1.5 \, \Delta x^2 \, (\nabla \cdot v)^2 - 0.20 \, \Delta x \, C_0 \, (\nabla \cdot v)\right) \quad \text{for } \nabla \cdot v < 0$$
  - Dissipates steep discontinuous shock fronts into internal thermal energy without artificial numerical decay.
- **Structural Hull Impedance Boundary Absorption**:
  - Implemented boundary wave absorption mimicking shock energy transmission into a 50-ton armored vehicle hull at plate mounting points.
  - Fixed anchors absorb radiating shock waves naturally via exponential velocity damping ($e^{-120 \, \Delta t}$).
  - High-stress anchor weld shearing: mounting points automatically rupture if damage $> 0.95$ or plastic strain $\varepsilon^p > 1.5$.
- **Johnson-Cook Dynamic Triaxial Ductile Damage Accumulation**:
  - Full 3D stress triaxiality calculation: $\sigma^* = -P / \sigma_{\text{eff}}$
  - Dynamic failure strain scaling: $\varepsilon_f = D_1 + D_2 \exp(D_3 \sigma^*)$
  - Hydrostatic tensile spallation: dynamic tensile fracture under rarefaction waves when $P < -P_{\text{spall}}$.
- **Mohr-Coulomb Confined Granular Rubble Friction**:
  - Shattered ceramic and fragmented steel retain compressive frictional shear strength under high hydrostatic confinement ($\sigma_{\text{rubble}} = \mu_f \times P$) rather than vanishing like an inviscid gas.
- **Depleted Uranium (DU) Adiabatic Shear Localization**:
  - Modeled self-sharpening shear localization for `MAT_DU`: under high plastic strain and homologous temperature ($T^* > 0.40$), ductile failure strain drops by $65\%$, promoting micro-shear band formation.

---

## [8.0.0] - 2026-10-26

### 🌐 Major Highlights: Initial 3D MLS-MPM Hydrocode Architecture
- **3D Moving Least Squares Material Point Method (MLS-MPM)**:
  - 3D continuum particle-to-grid (P2G) and grid-to-particle (G2P) transfers using quadratic B-spline weighting kernels.
  - Affine Particle-in-Cell (APIC) momentum conservation with Jaumann objective stress rate tensor.
  - Equation of State: Mie-Grüneisen for solid metals, JWL for high explosives, and ideal gas regime for vaporized plasma.
  - Johnson-Cook viscoplasticity with strain rate hardening, thermal softening, and Taylor-Quinney adiabatic heat generation.
- **High-Performance Multi-Core CPU & CUDA GPU Acceleration**:
  - High-speed Numba JIT physics kernels with parallel `prange` and fastmath optimization.
  - Support for NVIDIA CUDA GPU execution.
- **Studio GUI Applications**:
  - **`armor_builder_3d.py`**: 3D interactive multi-layer armor plate configurator with compound pitch/yaw angles, real-time particle budgeting, solid depth shading, and ammunition editor.
  - **`frame_viewer_3d.py`**: High-performance 3D visualizer with orbit camera, multi-channel physical scalar fields (damage, pressure, stress, velocity, temperature, material ID), and batch animated GIF export.
  - **`data_logger_3d.py`**: VTK 3.0 PolyData particle exporter with binary/ASCII modes and summary telemetry metrics.
