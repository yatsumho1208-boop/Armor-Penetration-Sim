//! Exact 30-material palette, translucent IDs, and colormap LUTs matching
//! `aps_simulator/material_models_3d.py` and `gl_viewport_3d.py`.

pub const NUM_MATERIALS: usize = 30;
pub const MAT_EXPLOSIVE: u32 = 3;

pub const MAT_NAMES: [&str; NUM_MATERIALS] = [
    "RHA Armor Steel",          // 0
    "Tungsten Heavy Alloy",     // 1
    "Aluminum 7075",            // 2
    "High Explosive (HE/ERA)",  // 3
    "Soft / Mild Steel (A36)",  // 4
    "Copper (Liner / Jacket)",  // 5
    "Mechanical Fuze",          // 6
    "Depleted Uranium (DU)",    // 7
    "SiC Ceramic",              // 8
    "Projectile Steel",         // 9
    "NERA Elastomer Rubber",    // 10
    "Titanium Ti-6Al-4V",       // 11
    "Face-Hardened Steel (FHA)",// 12
    "Tungsten Carbide (WC)",    // 13
    "Kevlar 29 Aramid",         // 14
    "Aluminum Foam",            // 15
    "Textolite Composite",      // 16
    "Cast Armor (CHA)",         // 17
    "High-Hardness Steel (HHS)",// 18
    "Reinforced Concrete",      // 19
    "Pure 24k Gold (Au)",       // 20
    "Silica Sand",              // 21
    "Liquid Water (H2O)",       // 22
    "Burlap / Canvas Fabric",   // 23
    "Ballistic Gelatin (10%)",  // 24
    "Bulletproof Glass",        // 25
    "Pure Lead (Pb)",           // 26
    "Cortical Bone",            // 27
    "Oak Hardwood Timber",      // 28
    "Crystalline Ice (H2O)",    // 29
];

/// RGB values in 0..=255 matching `gl_viewport_3d.py::MAT_RGB_LUT`.
pub const MAT_RGB: [[u8; 3]; NUM_MATERIALS] = [
    [130, 148, 168], // 0: RHA
    [72, 82, 96],    // 1: WHA
    [195, 206, 218], // 2: Al
    [235, 92, 48],   // 3: Explosive
    [118, 126, 136], // 4: Soft Steel
    [224, 138, 62],  // 5: Copper
    [245, 208, 66],  // 6: Fuze
    [82, 106, 78],   // 7: DU
    [226, 218, 194], // 8: Ceramic
    [98, 112, 132],  // 9: Proj Steel
    [54, 58, 64],    // 10: Rubber
    [164, 174, 186], // 11: Titanium
    [154, 174, 198], // 12: FHA
    [60, 66, 78],    // 13: WC
    [192, 176, 118], // 14: Kevlar
    [178, 188, 198], // 15: Al Foam
    [186, 144, 82],  // 16: Textolite
    [116, 134, 152], // 17: CHA
    [168, 188, 212], // 18: HHS
    [168, 166, 158], // 19: Concrete
    [245, 199, 51],  // 20: Gold
    [209, 184, 128], // 21: Sand
    [46, 158, 235],  // 22: Water
    [148, 112, 69],  // 23: Fabric
    [235, 173, 71],  // 24: Ballistic Gel
    [125, 211, 252], // 25: Glass
    [87, 99, 117],   // 26: Lead
    [240, 232, 214], // 27: Bone
    [148, 99, 56],   // 28: Wood
    [194, 232, 252], // 29: Ice
];

/// Returns translucent alpha (0..1) when X-Ray mode is enabled.
pub fn translucent_alpha(mat_id: u32) -> f32 {
    match mat_id {
        22 => 0.34, // Water
        24 => 0.30, // Ballistic Gelatin
        25 => 0.36, // Bulletproof Glass
        29 => 0.48, // Ice
        _ => 1.0,
    }
}

pub fn is_translucent_mat(mat_id: u32) -> bool {
    matches!(mat_id, 22 | 24 | 25 | 29)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VisualMode {
    Material,
    Velocity,
    Damage,
    Pressure,
    Stress,
    Temperature,
}

impl VisualMode {
    pub const ALL: [VisualMode; 6] = [
        VisualMode::Material,
        VisualMode::Velocity,
        VisualMode::Damage,
        VisualMode::Pressure,
        VisualMode::Stress,
        VisualMode::Temperature,
    ];

    pub fn label(self) -> &'static str {
        match self {
            VisualMode::Material => "Material Types",
            VisualMode::Velocity => "Velocity (m/s)",
            VisualMode::Damage => "Fracture Damage",
            VisualMode::Pressure => "Hydro Pressure (GPa)",
            VisualMode::Stress => "Effective Stress (GPa)",
            VisualMode::Temperature => "Temperature (K)",
        }
    }

    pub fn gpu_id(self) -> u32 {
        match self {
            VisualMode::Material => 0,
            VisualMode::Velocity => 1,
            VisualMode::Damage => 2,
            VisualMode::Pressure => 3,
            VisualMode::Stress => 4,
            VisualMode::Temperature => 5,
        }
    }
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn sample_stops(stops: &[(f32, [f32; 3])], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    for w in stops.windows(2) {
        if t >= w[0].0 && t <= w[1].0 {
            let u = (t - w[0].0) / (w[1].0 - w[0].0).max(1e-6);
            return lerp3(w[0].1, w[1].1, u);
        }
    }
    stops.last().map(|s| s.1).unwrap_or([1.0, 1.0, 1.0])
}

pub fn cmap_damage(d: f32) -> [f32; 3] {
    // YlOrRd-inspired: steel-cream -> amber -> orange -> crimson
    sample_stops(
        &[
            (0.0, [0.46, 0.56, 0.66]),
            (0.15, [0.99, 0.88, 0.50]),
            (0.45, [0.99, 0.55, 0.24]),
            (0.75, [0.89, 0.16, 0.11]),
            (1.0, [0.50, 0.02, 0.12]),
        ],
        d,
    )
}

pub fn cmap_velocity(v_ms: f32) -> [f32; 3] {
    // Turbo-inspired 0..1800 m/s
    let t = (v_ms / 1800.0).clamp(0.0, 1.0);
    sample_stops(
        &[
            (0.0, [0.19, 0.12, 0.37]),
            (0.20, [0.16, 0.49, 0.94]),
            (0.40, [0.10, 0.84, 0.72]),
            (0.60, [0.65, 0.94, 0.20]),
            (0.80, [0.99, 0.55, 0.13]),
            (1.0, [0.48, 0.02, 0.01]),
        ],
        t,
    )
}

pub fn cmap_pressure(p_gpa: f32) -> [f32; 3] {
    // Coolwarm -2..+5 GPa
    let t = ((p_gpa + 2.0) / 7.0).clamp(0.0, 1.0);
    sample_stops(
        &[
            (0.0, [0.23, 0.30, 0.75]),
            (0.29, [0.86, 0.86, 0.86]),
            (0.65, [0.96, 0.60, 0.46]),
            (1.0, [0.71, 0.02, 0.15]),
        ],
        t,
    )
}

pub fn cmap_stress(s_gpa: f32) -> [f32; 3] {
    // Magma 0..2.5 GPa
    let t = (s_gpa / 2.5).clamp(0.0, 1.0);
    sample_stops(
        &[
            (0.0, [0.05, 0.05, 0.14]),
            (0.25, [0.32, 0.07, 0.48]),
            (0.55, [0.72, 0.21, 0.47]),
            (0.80, [0.99, 0.55, 0.38]),
            (1.0, [0.99, 0.99, 0.75]),
        ],
        t,
    )
}

pub fn cmap_temperature(temp_k: f32) -> [f32; 3] {
    // Inferno 298..2500 K
    let t = ((temp_k - 298.0) / 2202.0).clamp(0.0, 1.0);
    sample_stops(
        &[
            (0.0, [0.08, 0.06, 0.18]),
            (0.25, [0.34, 0.06, 0.43]),
            (0.55, [0.74, 0.21, 0.33]),
            (0.80, [0.98, 0.55, 0.04]),
            (1.0, [0.99, 0.99, 0.64]),
        ],
        t,
    )
}

pub fn mat_rgb_f32(mat_id: u32) -> [f32; 3] {
    let idx = (mat_id as usize).min(NUM_MATERIALS - 1);
    let c = MAT_RGB[idx];
    [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0]
}
