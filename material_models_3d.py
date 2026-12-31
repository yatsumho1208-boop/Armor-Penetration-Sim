"""
APS Terminal Ballistics Lab V8.7 - 3D Material Models & Constitutive Physics
=============================================================================
Contains material properties, 3D equations of state (Mie-Grüneisen & JWL),
Johnson-Cook viscoplasticity, J2 radial return mapping, and 3D failure mechanics.
Fully synced with simulation_config.json for centralized balancing.
"""

import json
import os
import numpy as np

from version import APP_VERSION

__version__ = APP_VERSION
__module_version__ = "9.13.0"

# ---------------------------------------------------------------------------
# Material ID Classifications
# ---------------------------------------------------------------------------
MAT_RHA = 0               # Rolled Homogeneous Armor Steel (MIL-A-12560)
MAT_TUNGSTEN = 1          # Tungsten Heavy Alloy (WHA 93W-5Ni-2Fe)
MAT_AL = 2                # Aluminum Alloy (Al 7075-T6)
MAT_EXPLOSIVE = 3         # High Explosive (Comp B / RDX energetic filler)
MAT_SOFT_STEEL = 4        # Soft / Mild Steel (AISI 1006 ballistic cap)
MAT_COPPER = 5            # OFHC Copper (Shaped charge liner)
MAT_FUZE = 6              # Sensitive Detonator / Booster
MAT_DU = 7                # Depleted Uranium Alloy (U-0.75Ti penetrator)
MAT_CERAMIC = 8           # Silicon Carbide (SiC) / Alumina (Primary ceramic armor)
MAT_PROJECTILE_STEEL = 9  # High-Strength Projectile Steel (Cr-Mo Tool Steel 1500 MPa)
MAT_RUBBER = 10           # Elastomer interlayer (NERA bulging effect)
MAT_TITANIUM = 11         # Ti-6Al-4V Armor Alloy (High specific strength)
MAT_FHA = 12              # Face-Hardened Armor Steel (Carburized Krupp Cemented case 650 HB)
MAT_WC = 13               # Sintered Tungsten Carbide Cermet (WC-8%Co WWII APCR/HVAP core)
MAT_KEVLAR = 14           # Aramid / Kevlar 29 Ballistic Spall Liner (High-elongation fiber arrest)
MAT_AL_FOAM = 15          # Crushable Aluminum Foam / Honeycomb Blast Attenuator (IFV/ERA shock absorber)
MAT_TEXTOLITE = 16        # Soviet STEF Fiberglass-Resin Composite (T-64/T-72/T-80 glacis interlayer)
MAT_CHA = 17              # Cast Homogeneous Armor Steel (260 HB WWII/Cold War cast turrets: IS-3, T-34-85, Sherman)
MAT_HHS = 18              # High-Hardness Armor Steel (500 HB Armox 500T / MIL-A-46100 modern appliqué)
MAT_CONCRETE = 19         # Structural / Bunker Concrete (f'c = 40 MPa brittle Drucker-Prager)
MAT_GOLD = 20             # Pure FCC Solid Gold (99.9% Au, 19,300 kg/m^3 ultra-ductile heavy metal)
MAT_SAND = 21             # Compacted Silica Sand / Sandbag Fill (granular Mohr-Coulomb friction)
MAT_WATER = 22            # Liquid Water (Inviscid cavitation fluid, C0 = 1480 m/s, p >= 0)
MAT_FABRIC = 23           # Woven Burlap / Canvas Cloth (650 kg/m^3, low compressive, 45 MPa tensile tear)
MAT_JELLY = 24            # 10% Ordnance Ballistic Gelatin (1060 kg/m^3, soft tearable hydrogel, temp cavity)
MAT_GLASS = 25            # Bulletproof / Laminated Glass (2500 kg/m^3, brittle JH-2 shatter cones)
MAT_LEAD = 26             # Pure / Antimonial Lead (11340 kg/m^3, ultra-soft ductile splatter metal)
MAT_BONE = 27             # Cortical Bone (1900 kg/m^3, brittle skeletal insert & secondary fragments)
MAT_WOOD = 28             # Oak Hardwood / Naval Timber (750 kg/m^3, fibrous grain-splitting timber)
MAT_ICE = 29              # Crystalline Ice (917 kg/m^3, brittle fracture + 273 K shock pressure-melting)

MAT_COMPOSITE = MAT_CERAMIC  # Backward-compatible alias

NUM_MATERIALS = 30

# Brinell Hardness (HB) lookup table
MAT_HARDNESS_HB = {
    MAT_RHA: 300,
    MAT_TUNGSTEN: 420,
    MAT_AL: 150,
    MAT_EXPLOSIVE: 0,
    MAT_SOFT_STEEL: 120,
    MAT_COPPER: 80,
    MAT_FUZE: 0,
    MAT_DU: 450,
    MAT_CERAMIC: 1800,
    MAT_PROJECTILE_STEEL: 500,
    MAT_RUBBER: 0,
    MAT_TITANIUM: 360,
    MAT_FHA: 650,
    MAT_WC: 1350,
    MAT_KEVLAR: 40,
    MAT_AL_FOAM: 15,
    MAT_TEXTOLITE: 65,
    MAT_CHA: 260,
    MAT_HHS: 500,
    MAT_CONCRETE: 35,
    MAT_GOLD: 25,
    MAT_SAND: 0,
    MAT_WATER: 0,
    MAT_FABRIC: 0,
    MAT_JELLY: 0,
    MAT_GLASS: 550,
    MAT_LEAD: 5,
    MAT_BONE: 45,
    MAT_WOOD: 12,
    MAT_ICE: 4,
    "MAT_RHA": 300,
    "MAT_TUNGSTEN": 420,
    "MAT_AL": 150,
    "MAT_EXPLOSIVE": 0,
    "MAT_SOFT_STEEL": 120,
    "MAT_COPPER": 80,
    "MAT_FUZE": 0,
    "MAT_DU": 450,
    "MAT_CERAMIC": 1800,
    "MAT_PROJECTILE_STEEL": 500,
    "MAT_RUBBER": 0,
    "MAT_TITANIUM": 360,
    "MAT_FHA": 650,
    "MAT_WC": 1350,
    "MAT_KEVLAR": 40,
    "MAT_AL_FOAM": 15,
    "MAT_TEXTOLITE": 65,
    "MAT_CHA": 260,
    "MAT_HHS": 500,
    "MAT_CONCRETE": 35,
    "MAT_GOLD": 25,
    "MAT_SAND": 0,
    "MAT_WATER": 0,
    "MAT_FABRIC": 0,
    "MAT_JELLY": 0,
    "MAT_GLASS": 550,
    "MAT_LEAD": 5,
    "MAT_BONE": 45,
    "MAT_WOOD": 12,
    "MAT_ICE": 4,
}

# ---------------------------------------------------------------------------
# Material Names & Color Palettes for 3D Visualizer
# ---------------------------------------------------------------------------
MATERIAL_NAMES = {
    MAT_RHA: "RHA Armor Steel",
    MAT_TUNGSTEN: "Tungsten (WHA)",
    MAT_AL: "Aluminum Alloy",
    MAT_EXPLOSIVE: "High Explosive",
    MAT_SOFT_STEEL: "Structural / Mild Steel (A36)",
    MAT_COPPER: "Copper Liner",
    MAT_FUZE: "Mechanical Fuze",
    MAT_DU: "Depleted Uranium",
    MAT_CERAMIC: "Silicon Carbide Ceramic",
    MAT_PROJECTILE_STEEL: "High-Strength Projectile Steel",
    MAT_RUBBER: "NERA Rubber Interlayer",
    MAT_TITANIUM: "Titanium Alloy",
    MAT_FHA: "Face-Hardened Steel (FHA)",
    MAT_WC: "Tungsten Carbide (WC-Co)",
    MAT_KEVLAR: "Kevlar Aramid Spall Liner",
    MAT_AL_FOAM: "Aluminum Foam Blast Damper",
    MAT_TEXTOLITE: "Textolite Fiberglass Composite",
    MAT_CHA: "Cast Homogeneous Armor (260 HB)",
    MAT_HHS: "High-Hardness Armor (500 HB)",
    MAT_CONCRETE: "Reinforced Concrete (40 MPa)",
    MAT_GOLD: "Pure Solid Gold (Au)",
    MAT_SAND: "Silica Sand / Sandbag",
    MAT_WATER: "Liquid Water (Cavitation Fluid)",
    MAT_FABRIC: "Woven Burlap / Canvas Fabric",
    MAT_JELLY: "Ballistic Gelatin (10% Ordnance Gel)",
    MAT_GLASS: "Bulletproof Glass (Laminated)",
    MAT_LEAD: "Pure Lead (Pb)",
    MAT_BONE: "Cortical Bone",
    MAT_WOOD: "Oak Hardwood Timber",
    MAT_ICE: "Crystalline Ice (H2O)",
}

MATERIAL_PALETTE = [
    [0.36, 0.42, 0.49],  # 0: MAT_RHA (Armored Slate Steel)
    [0.10, 0.12, 0.15],  # 1: MAT_TUNGSTEN (Gunmetal Black WHA)
    [0.82, 0.85, 0.88],  # 2: MAT_AL (Aerospace Silver Aluminum)
    [0.96, 0.70, 0.12],  # 3: MAT_EXPLOSIVE (High-energy Amber/Yellow)
    [0.48, 0.53, 0.58],  # 4: MAT_SOFT_STEEL (Structural / Mild Steel A36 - Brushed Steel Grey)
    [0.88, 0.48, 0.22],  # 5: MAT_COPPER (Burnished Liner Bronze)
    [0.55, 0.58, 0.62],  # 6: MAT_FUZE (Mechanic Grey)
    [0.28, 0.38, 0.28],  # 7: MAT_DU (Heavy Olive Depleted Uranium)
    [0.00, 0.85, 0.95],  # 8: MAT_CERAMIC (Cyan/Teal Silicon Carbide)
    [0.26, 0.38, 0.54],  # 9: MAT_PROJECTILE_STEEL (Tempered High-Strength Penetrator Steel)
    [0.22, 0.25, 0.28],  # 10: MAT_RUBBER (Charcoal Elastomer)
    [0.50, 0.38, 0.75],  # 11: MAT_TITANIUM (Deep Violet Titanium)
    [0.22, 0.28, 0.35],  # 12: MAT_FHA (Dark Carburized Hardened Steel)
    [0.16, 0.19, 0.24],  # 13: MAT_WC (Sintered Tungsten Carbide Cermet)
    [0.78, 0.68, 0.24],  # 14: MAT_KEVLAR (Ballistic Aramid Gold/Khaki)
    [0.70, 0.78, 0.80],  # 15: MAT_AL_FOAM (Porous Silver-Teal Honeycomb Foam)
    [0.62, 0.48, 0.28],  # 16: MAT_TEXTOLITE (Amber-Tan Soviet Fiberglass Resin)
    [0.42, 0.45, 0.47],  # 17: MAT_CHA (Matte Cast Turret Steel)
    [0.24, 0.34, 0.44],  # 18: MAT_HHS (Blue-Tempered 500 HB Armox Steel)
    [0.66, 0.65, 0.62],  # 19: MAT_CONCRETE (Matte Bunker Concrete Grey)
    [0.96, 0.78, 0.20],  # 20: MAT_GOLD (Rich Metallic 24k Gold)
    [0.82, 0.72, 0.50],  # 21: MAT_SAND (Warm Silica Sand / Burlap Tan)
    [0.18, 0.62, 0.92],  # 22: MAT_WATER (Clear Ballistic Water Cyan-Blue)
    [0.58, 0.44, 0.27],  # 23: MAT_FABRIC (Coarse Woven Brown Jute / Burlap)
    [0.92, 0.68, 0.28],  # 24: MAT_JELLY (Translucent Amber-Honey 10% Ballistic Gelatin)
    [0.49, 0.83, 0.99],  # 25: MAT_GLASS (Glossy Icy-Cyan Bulletproof Glass)
    [0.34, 0.39, 0.46],  # 26: MAT_LEAD (Dull Dark Blue-Grey Pure Lead)
    [0.94, 0.91, 0.84],  # 27: MAT_BONE (Warm Ivory Cortical Bone)
    [0.58, 0.39, 0.22],  # 28: MAT_WOOD (Warm Oak Hardwood Timber)
    [0.76, 0.91, 0.99],  # 29: MAT_ICE (Glacial Pale Blue-White Crystalline Ice)
]

# ---------------------------------------------------------------------------
# Authentic Historical & Modern High-Explosive Filler Library (V8.18)
# ---------------------------------------------------------------------------
EXPLOSIVE_TYPES = {
    "TNT": {
        "name": "TNT (Trinitrotoluene)",
        "density": 1630.0,
        "re_factor": 1.00,
        "det_vel": 6900.0,
        "cj_gpa": 21.0,
    },
    "EXPLOSIVE_D": {
        "name": "Explosive D (Ammonium Picrate)",
        "density": 1600.0,
        "re_factor": 0.95,
        "det_vel": 7100.0,
        "cj_gpa": 20.0,
    },
    "RDX_WAX": {
        "name": "Fp.02 / RDX-Wax (German)",
        "density": 1650.0,
        "re_factor": 1.30,
        "det_vel": 7800.0,
        "cj_gpa": 28.0,
    },
    "A_IX_2": {
        "name": "A-IX-2 (Soviet Aluminized RDX)",
        "density": 1730.0,
        "re_factor": 1.54,
        "det_vel": 8400.0,
        "cj_gpa": 32.5,
    },
    "COMP_B": {
        "name": "Composition B / C4",
        "density": 1720.0,
        "re_factor": 1.34,
        "det_vel": 8040.0,
        "cj_gpa": 29.5,
    },
}

DEFAULT_EXPLOSIVE_BY_SHELL = {
    "APHE": "A_IX_2",
    "APHECBC": "RDX_WAX",
    "SAPHECBC": "TNT",
    "HE": "TNT",
    "HESH": "COMP_B",
    "HEAT": "COMP_B",
}


def compute_aphe_cavity_geometry(calibre_mm: float, length_mm: float, he_filler_g, he_type: str = "RDX_WAX", shell_type_str: str = "APHECBC"):
    """
    Computes physically authentic internal explosive cavity dimensions & TNT-equivalent metrics
    for APHE / APHECBC shells from calibre, shell length, filler mass (grams), and explosive type.
    Returns dict:
        r_cav_m, x_start_m, x_end_m, tnt_eq_g, fill_pct, min_wall_mm, max_filler_g,
        he_filler_g, he_type, re_factor, density
    """
    import math
    st_u = str(shell_type_str or "APHECBC").upper()
    et_key = str(he_type or DEFAULT_EXPLOSIVE_BY_SHELL.get(st_u, "RDX_WAX")).upper()
    if et_key not in EXPLOSIVE_TYPES:
        et_key = "RDX_WAX"
    et = EXPLOSIVE_TYPES[et_key]
    rho_he = float(et["density"])
    re_fac = float(et["re_factor"])

    r_m = max(0.005, float(calibre_mm) / 2000.0)
    l_m = max(r_m * 3.0, float(length_mm) / 1000.0)

    # Axial cavity bounds (base fuze sits behind x_start; hardened nose ogive sits ahead of x_end_max)
    if st_u == "APHE":
        x_start_m = l_m * 0.06
        x_end_max = l_m * 0.56
        r_max_frac = 0.72
    elif st_u in ("SAPHECBC", "SAPHE-CBC", "SAPCBC"):
        # Naval Semi-Armor-Piercing Capped Ballistic-Capped (e.g. 130mm PB-46A): longer, wider HE burster
        x_start_m = l_m * 0.07
        x_end_max = l_m * 0.64
        r_max_frac = 0.78
    else:  # APHECBC
        x_start_m = l_m * 0.08
        x_end_max = l_m * 0.48
        r_max_frac = 0.70

    r_max_m = r_m * r_max_frac
    l_cav_max = max(0.01, x_end_max - x_start_m)
    v_max_m3 = math.pi * (r_max_m ** 2) * l_cav_max * 0.90  # 0.90 accounts for conical nose taper of cavity
    max_filler_g = max(1.0, v_max_m3 * rho_he * 1000.0)

    # Default historic filler when None is supplied
    if he_filler_g is None:
        # Calibre-scaled historical baseline (~22% of max cavity capacity; ~55% for naval SAPHE-CBC)
        def_frac = 0.55 if st_u in ("SAPHECBC", "SAPHE-CBC", "SAPCBC") else (0.28 if st_u == "APHE" else 0.22)
        he_g = round(max_filler_g * def_frac, 1)
    else:
        he_g = max(0.0, min(float(he_filler_g), max_filler_g * 1.25))

    if he_g <= 0.01:
        return {
            "r_cav_m": 0.0,
            "x_start_m": x_start_m,
            "x_end_m": x_start_m,
            "tnt_eq_g": 0.0,
            "fill_pct": 0.0,
            "min_wall_mm": round(r_m * 1000.0, 1),
            "max_filler_g": round(max_filler_g, 1),
            "he_filler_g": 0.0,
            "he_type": et_key,
            "re_factor": re_fac,
            "density": rho_he,
        }

    # Physical volume required for he_g grams of this explosive
    v_req_m3 = (he_g / 1000.0) / rho_he
    fill_ratio = min(1.0, v_req_m3 / max(1e-12, v_max_m3))

    # Scale cavity radius and length smoothly with cube-root / square-root of fill ratio
    # (small fillers sit in a compact rear base chamber; large fillers expand both radially and forward)
    r_frac = min(r_max_frac, max(0.24, r_max_frac * (fill_ratio ** 0.36)))
    l_frac = min(1.0, max(0.28, fill_ratio ** 0.32))
    r_cav_m = r_m * r_frac
    x_end_m = x_start_m + l_cav_max * l_frac
    min_wall_mm = max(2.0, (r_m - r_cav_m) * 1000.0)

    return {
        "r_cav_m": float(r_cav_m),
        "x_start_m": float(x_start_m),
        "x_end_m": float(x_end_m),
        "tnt_eq_g": round(he_g * re_fac, 1),
        "fill_pct": round(fill_ratio * 100.0, 1),
        "min_wall_mm": round(min_wall_mm, 1),
        "max_filler_g": round(max_filler_g, 1),
        "he_filler_g": round(he_g, 1),
        "he_type": et_key,
        "re_factor": re_fac,
        "density": rho_he,
    }


# ---------------------------------------------------------------------------
# Projectile Classification Types
# ---------------------------------------------------------------------------
SHELL_AP = 0
SHELL_HE = 1
SHELL_APHE = 2
SHELL_APC = 3
SHELL_APCBC = 4
SHELL_APCR = 5
SHELL_APFSDS = 6
SHELL_HEAT = 7
SHELL_HESH = 8
SHELL_CUSTOM = 9
SHELL_APCR_HOLLOW = 10
SHELL_APHECBC = 11
SHELL_HVAP = 12
SHELL_FMJ = 13
SHELL_JHP = 14
SHELL_SAPHECBC = 15

SHELL_NAME_MAP = {
    "AP": SHELL_AP,
    "FMJ": SHELL_FMJ,
    "JHP": SHELL_JHP,
    "HE": SHELL_HE,
    "APHE": SHELL_APHE,
    "APC": SHELL_APC,
    "APCBC": SHELL_APCBC,
    "APHECBC": SHELL_APHECBC,
    "APHE-CBC": SHELL_APHECBC,
    "SAPHECBC": SHELL_SAPHECBC,
    "SAPHE-CBC": SHELL_SAPHECBC,
    "SAPCBC": SHELL_SAPHECBC,
    "APCR": SHELL_APCR,
    "HVAP": SHELL_HVAP,
    "APCR_HOLLOW": SHELL_APCR_HOLLOW,
    "APCR(HOLLOW)": SHELL_APCR_HOLLOW,
    "APCR (HOLLOW)": SHELL_APCR_HOLLOW,
    "APCR-HOLLOW": SHELL_APCR_HOLLOW,
    "APFSDS": SHELL_APFSDS,
    "HEAT": SHELL_HEAT,
    "HESH": SHELL_HESH,
    "CUSTOM": SHELL_CUSTOM
}

DEFAULT_SHELL_FUZE_DELAYS = {
    SHELL_AP: 0.0,
    SHELL_HE: 0.00002,
    SHELL_APHE: 0.00025,
    SHELL_APC: 0.0,
    SHELL_APCBC: 0.0,
    SHELL_APHECBC: 0.00030,
    SHELL_SAPHECBC: 0.00030,
    SHELL_APCR: 0.0,
    SHELL_HVAP: 0.0,
    SHELL_APCR_HOLLOW: 0.0,
    SHELL_APFSDS: 0.0,
    SHELL_HEAT: 0.0,
    SHELL_HESH: 0.00015,
    SHELL_CUSTOM: 0.0,
    SHELL_FMJ: 0.0,
    SHELL_JHP: 0.0,
}


def get_default_fuze_delay(shell_type_or_name, calibre_mm=None, speed_ms=None) -> float:
    """
    Returns the authentic default fuze delay in seconds for a shell type ID or name,
    dynamically scaled by projectile calibre (mm) and impact velocity (m/s).
    For HESH rounds, larger calibres (e.g. 165mm AVRE / 183mm FV4005 L4A1) have proportionally
    longer bodies (L = 3.4 * D) and require more time for the plastic explosive pat to
    fully mushroom against the armor plate before the base fuze detonates.
    """
    if isinstance(shell_type_or_name, (int, np.integer)):
        stype_id = int(shell_type_or_name)
    else:
        key = str(shell_type_or_name).strip().upper()
        if key in SHELL_NAME_MAP:
            stype_id = SHELL_NAME_MAP[key]
        else:
            norm = key.replace("-", "").replace(" ", "").replace("_", "")
            if "SAPHECBC" in norm or "SAPCBC" in norm:
                stype_id = SHELL_SAPHECBC
            elif "APHECBC" in norm:
                stype_id = SHELL_APHECBC
            elif "APHE" in norm:
                stype_id = SHELL_APHE
            elif "HESH" in norm or "HEP" in norm:
                stype_id = SHELL_HESH
            elif "HEAT" in norm:
                stype_id = SHELL_HEAT
            elif norm == "HE":
                stype_id = SHELL_HE
            elif "HVAP" in norm:
                stype_id = SHELL_HVAP
            else:
                stype_id = SHELL_AP

    base_delay = float(DEFAULT_SHELL_FUZE_DELAYS.get(stype_id, 0.0))
    if base_delay <= 0.0:
        return 0.0

    if stype_id == SHELL_HESH:
        cal = float(calibre_mm) if (calibre_mm is not None and float(calibre_mm) > 0.0) else 105.0
        spd = float(speed_ms) if (speed_ms is not None and float(speed_ms) > 50.0) else 730.0
        # Sub-linear calibre scaling ((D / 105)^0.75) gives 180 µs @ 105mm and 280 µs @ 183mm
        cal_factor = max(0.5, min(2.5, (cal / 105.0) ** 0.75))
        spd_factor = max(0.5, min(2.0, 730.0 / max(250.0, spd)))
        return round(base_delay * cal_factor * spd_factor, 5)

    if stype_id in (SHELL_APHE, SHELL_APHECBC, SHELL_SAPHECBC) and calibre_mm is not None and float(calibre_mm) > 0.0:
        cal = float(calibre_mm)
        cal_factor = max(0.6, min(2.0, (cal / 88.0) ** 0.5))
        return round(base_delay * cal_factor, 5)

    return base_delay


def compute_apfsds_geometry(calibre_mm: float, custom_length_mm=None, name: str = ""):
    """
    Computes authentic 3D dimensions (length_m, dart_r, r_fin_tip, r_hub) for an APFSDS
    long-rod kinetic energy penetrator, handling both full tank gun bore calibres
    (e.g., 105mm, 120mm, 125mm), autocannon bores (e.g., 30mm APFSDS-T), and direct
    sub-calibre penetrator rod diameters (e.g., 26–32mm).
    """
    cal_mm = max(10.0, float(calibre_mm))
    upper_name = str(name or "").upper()
    is_autocannon = any(tag in upper_name for tag in ("25MM", "30MM", "35MM", "40MM", "AUTOCANNON", "BUSHMASTER"))

    if cal_mm >= 65.0:
        # Full tank cannon bore (e.g. 105mm L7, 120mm Rh-120 DM53 / M829, 125mm 2A46)
        bore_m = cal_mm / 1000.0
        dart_d = bore_m * 0.26  # ~31.2 mm rod diameter for 120mm bore
        default_len_m = min(0.78, max(0.38, dart_d * 21.0))  # ~655 mm (21:1 rod L/D)
        fin_span_factor = 2.35
    elif is_autocannon:
        # Medium-calibre autocannon APFSDS-T (e.g. 30mmx173 PMC287 / M929)
        bore_m = cal_mm / 1000.0
        dart_d = max(0.012, bore_m * 0.44)  # ~13.2 mm rod diameter for 30mm bore
        default_len_m = min(0.32, max(0.16, dart_d * 16.5))  # ~218 mm
        fin_span_factor = 2.15
    else:
        # Direct sub-calibre penetrator rod diameter (e.g. 32mm default APFSDS dart)
        dart_d = max(0.016, cal_mm / 1000.0)
        default_len_m = min(0.78, max(0.36, dart_d * 20.5))  # ~656 mm for 32mm rod
        fin_span_factor = 2.35

    if custom_length_mm is not None and float(custom_length_mm) > 0.0:
        length_m = float(custom_length_mm) / 1000.0
    else:
        length_m = default_len_m

    dart_r = dart_d / 2.0
    r_fin_tip = dart_r * fin_span_factor
    r_hub = dart_r * 1.15
    return length_m, dart_r, r_fin_tip, r_hub


def estimate_analytical_penetration_mm(proj_dict: dict, obliquity_deg: float = 0.0) -> dict:
    """
    V8.22 Analytical Textbook Penetration Estimator:
      - APFSDS: Lanz-Odermatt perforation equation (L/D, DU/WHA density, velocity, obliquity)
      - AP / APHE / APC / APCBC / APHECBC / APCR / HVAP: De Marre / Krupp empirical formula
      - HEAT / Tandem HEAT: Shaped-charge calibre-multiple jet penetration
      - HESH / HE: Spall-scabbing / blast threshold estimate
    Returns dict: {pen_0_mm, pen_obliq_mm, formula_name, is_tandem}
    """
    import math
    ptype = str(proj_dict.get("type", "AP")).strip().upper()
    name_u = str(proj_dict.get("name", "")).upper()
    cal_mm = max(10.0, float(proj_dict.get("calibre", 75.0)))
    spd = max(10.0, float(proj_dict.get("speed", 800.0)))
    obliq = max(0.0, min(78.0, abs(float(obliquity_deg))))
    cos_t = max(0.20, math.cos(math.radians(obliq)))
    is_tandem = bool(proj_dict.get("tandem", False)) or any(k in name_u for k in ("TANDEM", "PG-7VR", "PG7VR", "KORNET"))

    if ptype == "APFSDS":
        l_m, d_r, _, _ = compute_apfsds_geometry(cal_mm, proj_dict.get("length"), name_u)
        l_mm = l_m * 1000.0
        d_mm = max(8.0, 2.0 * d_r * 1000.0)
        cm = str(proj_dict.get("core_material", "")).upper()
        if cm == "MAT_TUNGSTEN" or (not cm and any(t in name_u for t in ("DM53", "DM63", "3BM60", "3BM42", "WHA"))):
            rho_p = 17600.0
            a_coef = 0.921
        else:
            rho_p = 18600.0
            a_coef = 0.960  # DU self-sharpening ASB advantage
        rho_t = 7850.0
        # Lanz-Odermatt core equation (RHA 300 HB baseline)
        v_kms = spd / 1000.0
        c0 = 1.15
        term_ld = 1.0 + 0.015 * max(0.0, (l_mm / d_mm) - 10.0)
        pen_0 = l_mm * a_coef * math.sqrt(rho_p / rho_t) * math.exp(-((c0 / max(0.4, v_kms)) ** 2)) * (1.0 / max(0.85, term_ld ** 0.15))
        # Long-rod APFSDS obeys ~cos(theta)^(-0.22) LOS efficiency boost at moderate obliquity
        pen_ob = pen_0 * (cos_t ** 0.78)
        return {"pen_0_mm": round(pen_0, 0), "pen_obliq_mm": round(pen_ob, 0), "formula_name": "Lanz-Odermatt", "is_tandem": False}

    if ptype == "HEAT":
        mult = 6.8 if is_tandem else (5.4 if ("RPG" in name_u or "PG-7" in name_u) else (1.35 if "PANZERFAUST" in name_u else 4.8))
        pen_0 = cal_mm * mult
        pen_ob = pen_0 * cos_t
        return {"pen_0_mm": round(pen_0, 0), "pen_obliq_mm": round(pen_ob, 0), "formula_name": ("Tandem HEAT Jet" if is_tandem else "HEAT Jet"), "is_tandem": is_tandem}

    if ptype == "HESH":
        # HESH defeats RHA via rear-face spall scabbing roughly ~1.25x-1.45x calibre independent of slope!
        pen_0 = cal_mm * 1.35
        return {"pen_0_mm": round(pen_0, 0), "pen_obliq_mm": round(pen_0 * 0.95, 0), "formula_name": "HESH Spall Limit", "is_tandem": False}

    if ptype == "HE":
        he_g = float(proj_dict.get("he_filler_g", cal_mm * 18.0) or (cal_mm * 18.0))
        pen_0 = 18.0 * ((he_g / 1000.0) ** 0.35)
        return {"pen_0_mm": round(pen_0, 0), "pen_obliq_mm": round(pen_0, 0), "formula_name": "HE Blast Breach", "is_tandem": False}

    # De Marre / Krupp formula for full-calibre AP/APHE/APCBC & sub-calibre APCR/HVAP
    is_subcal = ptype in ("APCR", "APCR_HOLLOW", "HVAP")
    d_eff = cal_mm * (0.46 if is_subcal else 1.0)
    rho_eff = 14800.0 if is_subcal else 7850.0
    len_eff = cal_mm * (1.8 if is_subcal else 3.2)
    mass_kg = (math.pi * ((d_eff / 2000.0) ** 2) * (len_eff / 1000.0) * 0.72) * rho_eff
    # Standard De Marre constant K ~ 2400 (metric)
    pen_0 = (mass_kg ** 0.55) * (spd ** 1.43) / ((d_eff ** 0.65) * 1950.0)
    if ptype in ("APCBC", "APHECBC"):
        pen_ob = pen_0 * (cos_t ** 1.15)  # Capped shell resists oblique shatter
    elif ptype in ("SAPHECBC", "SAPHE-CBC", "SAPCBC"):
        pen_0 *= 0.84  # Thinner naval SAP wall trades peak penetration for massive HE burster
        pen_ob = pen_0 * (cos_t ** 1.20)
    elif is_subcal:
        pen_ob = pen_0 * (cos_t ** 1.55)  # Rigid WC core loses efficiency sharply on steep slopes
    else:
        pen_ob = pen_0 * (cos_t ** 1.35)
    return {"pen_0_mm": round(pen_0, 0), "pen_obliq_mm": round(pen_ob, 0), "formula_name": "De Marre", "is_tandem": False}


# Fuze Modes & Multi-Field Structural / Sacrificial Component Markers
FUZE_CONTACT = 0
FUZE_INERTIAL_DECEL = 1
FUZE_CRUSH = 2
FUZE_TIME_DELAY = 3
LINER_CONE = 4
HESH_PLASTIC_HE = 5
SUBCALIBRE_CORE = 6
SACRIFICIAL_JACKET = 7    # Carrier sleeve, soft AP cap, driving band, sabot petals (Field s)
THIN_WINDSCREEN = 8       # Hollow stamped sheet-metal aerodynamic ballistic cap (Field s + thin-shell crumple)

# ---------------------------------------------------------------------------
# Density Lookup Table (kg/m^3)
# ---------------------------------------------------------------------------
DENSITY_MAP = {
    MAT_RHA: 7850.0,
    MAT_TUNGSTEN: 17600.0,
    MAT_AL: 2700.0,
    MAT_EXPLOSIVE: 1700.0,
    MAT_SOFT_STEEL: 7850.0,
    MAT_COPPER: 8960.0,
    MAT_FUZE: 1800.0,
    MAT_DU: 18600.0,
    MAT_CERAMIC: 3200.0,
    MAT_PROJECTILE_STEEL: 7850.0,
    MAT_RUBBER: 1100.0,
    MAT_TITANIUM: 4430.0,
    MAT_FHA: 7850.0,
    MAT_WC: 14800.0,
    MAT_KEVLAR: 1440.0,
    MAT_AL_FOAM: 520.0,
    MAT_TEXTOLITE: 1850.0,
    MAT_CHA: 7800.0,
    MAT_HHS: 7850.0,
    MAT_CONCRETE: 2400.0,
    MAT_GOLD: 19300.0,
    MAT_SAND: 1650.0,
    MAT_WATER: 1000.0,
    MAT_FABRIC: 650.0,
    MAT_JELLY: 1060.0,
    MAT_GLASS: 2500.0,
    MAT_LEAD: 11340.0,
    MAT_BONE: 1900.0,
    MAT_WOOD: 750.0,
    MAT_ICE: 917.0,
}

# ---------------------------------------------------------------------------
# Explosive Power Scaling & JWL Model
# ---------------------------------------------------------------------------
# In full 3D space, blast waves naturally disperse spherically (1/r^3 volume dilution),
# eliminating the need for the artificial 2D 0.40 scale-down hack.
EXPLOSIVE_POWER_SCALE = 1.00

# Base unscaled JWL constants: [A (Pa), B (Pa), R1, R2, omega, E0 (J/m^3)]
BASE_JWL_PARAMS = np.array([524.2e9, 7.68e9, 4.2, 1.1, 0.34, 8.5e9], dtype=np.float32)

JWL_PARAMS = np.array([
    BASE_JWL_PARAMS[0] * EXPLOSIVE_POWER_SCALE,
    BASE_JWL_PARAMS[1] * EXPLOSIVE_POWER_SCALE,
    BASE_JWL_PARAMS[2],
    BASE_JWL_PARAMS[3],
    BASE_JWL_PARAMS[4],
    BASE_JWL_PARAMS[5] * EXPLOSIVE_POWER_SCALE
], dtype=np.float32)

def set_explosive_power(scale: float):
    global EXPLOSIVE_POWER_SCALE, JWL_PARAMS
    EXPLOSIVE_POWER_SCALE = float(scale)
    JWL_PARAMS[0] = BASE_JWL_PARAMS[0] * EXPLOSIVE_POWER_SCALE
    JWL_PARAMS[1] = BASE_JWL_PARAMS[1] * EXPLOSIVE_POWER_SCALE
    JWL_PARAMS[5] = BASE_JWL_PARAMS[5] * EXPLOSIVE_POWER_SCALE

# Post-failure Mohr-Coulomb / Drucker-Prager granular rubble internal friction coefficients
# Under high hydrostatic pressure confinement, pulverized metal and shattered ceramic
# maintain frictional shear strength instead of vanishing like an inviscid gas.
# Post-failure Mohr-Coulomb / Drucker-Prager granular rubble internal friction coefficients
# Calibrated for realistic dynamic debris sliding resistance under shock confinement.
MAT_RUBBLE_FRICTION = np.array([
    0.18,  # 0: RHA Steel (fragmented metallic slurry)
    0.15,  # 1: Tungsten (WHA)
    0.12,  # 2: Aluminum 7075
    0.02,  # 3: High Explosive
    0.15,  # 4: Soft Steel
    0.10,  # 5: Copper
    0.05,  # 6: Fuze
    0.15,  # 7: Depleted Uranium
    0.55,  # 8: Ceramic (SiC pulverized comminution retains high granular friction)
    0.20,  # 9: Projectile Steel
    0.10,  # 10: Rubber
    0.18,  # 11: Titanium Alloy
    0.25,  # 12: FHA Case
    0.32,  # 13: Sintered Tungsten Carbide (WC-Co comminuted cermet)
    0.22,  # 14: Kevlar Aramid Spall Liner (fibrous weave friction)
    0.15,  # 15: Aluminum Foam Blast Damper (crushed cellular lock-up)
    0.26,  # 16: Textolite Fiberglass Composite (delaminated glass-epoxy friction)
    0.19,  # 17: Cast Homogeneous Armor (260 HB)
    0.23,  # 18: High-Hardness Armor (500 HB Armox)
    0.65,  # 19: Concrete (crushed aggregate granular friction under confinement)
    0.08,  # 20: Pure Solid Gold (soft ductile FCC metal)
    0.65,  # 21: Silica Sand (granular Mohr-Coulomb friction, phi ~ 33 deg)
    0.00,  # 22: Liquid Water (inviscid fluid, zero shear friction)
    0.25,  # 23: Woven Burlap / Canvas Fabric (fibrous weave tear friction)
    0.02,  # 24: Ballistic Gelatin (wet slippery hydrogel chunks)
    0.35,  # 25: Bulletproof Glass (comminuted glass powder friction)
    0.06,  # 26: Pure Lead (soft ductile heavy metal)
    0.30,  # 27: Cortical Bone (fractured bone fragment friction)
    0.42,  # 28: Oak Hardwood Timber (fibrous splinter friction)
    0.05,  # 29: Crystalline Ice (slippery slush / crushed ice)
], dtype=np.float32)

# ---------------------------------------------------------------------------
# Constitutive Parameters: Johnson-Cook Strength & Plasticity
# [A (Pa), B (Pa), n, C, m, Tr (K), Tm (K), Cp (J/kg*K), rho0 (kg/m^3), G (Pa)]
# Calibrated to standard military specifications (MIL-A-12560 Class 1 RHA)
# ---------------------------------------------------------------------------
MAT_PARAMS = np.array([
    [820e6,  520e6, 0.30, 0.014, 1.03, 298.0, 1780.0, 452.0,  7850.0,  79e9],  # 0: RHA Steel (Standard 280-300 HB)
    [1750e6, 650e6, 0.12, 0.016, 1.00, 298.0, 3695.0, 134.0, 17600.0, 160e9],  # 1: Tungsten Heavy Alloy (WHA 93W-5Ni-2Fe)
    [520e6,  477e6, 0.52, 0.001, 1.00, 298.0,  893.0, 910.0,  2700.0,  27e9],  # 2: Aluminum 7075
    [2.0e6,    0.0, 1.00,   0.0, 1.00, 298.0,  520.0, 1200.0, 1700.0, 0.2e9],  # 3: HE (Comp B)
    [250e6,  350e6, 0.36, 0.015, 1.00, 298.0, 1750.0, 450.0,  7850.0,  78e9],  # 4: Soft Steel
    [90e6,   292e6, 0.31, 0.025, 1.09, 298.0, 1356.0, 385.0,  8960.0,  48e9],  # 5: Copper
    [10e6,     0.0, 1.00,   0.0, 1.00, 298.0,  500.0, 1000.0, 1800.0, 0.5e9],  # 6: Fuze
    [1050e6, 850e6, 0.25, 0.030, 1.00, 298.0, 1405.0, 130.0, 18600.0,  84e9],  # 7: DU (U-0.75Ti)
    [2800e6, 800e6, 0.10, 0.005, 1.00, 298.0, 2300.0, 750.0,  3200.0, 160e9],  # 8: Ceramic (SiC)
    [1550e6, 550e6, 0.20, 0.014, 1.03, 298.0, 1750.0, 450.0,  7850.0,  81e9],  # 9: Projectile Steel (Hardened Cr-Mo)
    [15e6,    30e6, 0.40, 0.050, 1.00, 298.0,  550.0, 1800.0, 1100.0, 0.05e9], # 10: Rubber / NERA
    [1050e6, 750e6, 0.35, 0.015, 1.00, 298.0, 1941.0, 526.0,  4430.0,  44e9],  # 11: Titanium Alloy
    [2000e6, 500e6, 0.15, 0.010, 1.00, 298.0, 1780.0, 452.0,  7850.0,  83e9],  # 12: FHA 650 HB Case
    [2850e6, 550e6, 0.10, 0.012, 1.00, 298.0, 3140.0, 210.0, 14800.0, 185e9],  # 13: Sintered Tungsten Carbide (WC-8%Co, CFL-safe dynamic G)
    [320e6,  420e6, 0.45, 0.040, 1.00, 298.0,  773.0, 1420.0, 1440.0,  12e9],  # 14: Kevlar 29 Aramid Spall Liner (high tensile arrest)
    [ 18e6,   45e6, 0.50, 0.020, 1.00, 298.0,  933.0,  900.0,  520.0, 2.2e9],  # 15: Aluminum Foam Blast Damper (crushable cellular plateau)
    [240e6,  310e6, 0.35, 0.025, 1.00, 298.0,  680.0, 1150.0, 1850.0, 8.5e9],  # 16: Textolite STEF Fiberglass Composite
    [740e6,  470e6, 0.28, 0.013, 1.02, 298.0, 1760.0,  452.0, 7800.0, 77e9],   # 17: Cast Homogeneous Armor (260 HB, ~0.92x RHA)
    [1450e6, 620e6, 0.20, 0.012, 1.03, 298.0, 1780.0,  452.0, 7850.0, 81e9],   # 18: High-Hardness Armor (500 HB Armox 500T)
    [  40e6,  20e6, 0.20, 0.015, 1.00, 298.0, 1650.0,  880.0, 2400.0, 14e9],   # 19: Structural Concrete (f'c = 40 MPa, Drucker-Prager)
    [ 120e6, 180e6, 0.38, 0.020, 1.05, 298.0, 1337.0,  129.0, 19300.0, 27e9],  # 20: Pure Solid Gold (FCC ductile heavy metal)
    [ 2.5e6,   0.0, 1.00, 0.010, 1.00, 298.0, 1980.0,  830.0, 1650.0, 0.85e9], # 21: Silica Sand / Sandbag (low bag cohesion -> granular)
    [   0.0,   0.0, 1.00, 0.000, 1.00, 298.0,  373.2, 4184.0, 1000.0, 1.0e6],  # 22: Liquid Water (inviscid cavitation fluid branch)
    [ 5.0e6, 15.0e6, 0.40, 0.015, 1.00, 298.0,  580.0, 1340.0,  650.0, 0.60e9], # 23: Woven Burlap / Canvas Fabric (soft compression, 45 MPa tear)
    [0.12e6, 0.25e6, 0.45, 0.025, 1.00, 298.0,  355.0, 3800.0, 1060.0, 1.5e6],   # 24: 10% Ballistic Gelatin (authentic soft viscoelastic hydrogel)
    [900e6,  350e6, 0.15, 0.005, 1.00, 298.0, 1400.0,  840.0, 2500.0,  28e9],   # 25: Bulletproof Glass (brittle JH-2 soda-lime/borosilicate)
    [ 18e6,   32e6, 0.45, 0.025, 1.00, 298.0,  600.6,  129.0, 11340.0, 5.6e9],  # 26: Pure Lead (ultra-soft dense pancake metal)
    [ 75e6,   20e6, 0.20, 0.012, 1.00, 298.0,  750.0, 1300.0, 1900.0, 4.5e9],   # 27: Cortical Bone (authentic rib/sternum brittle skeletal insert)
    [ 55e6,   25e6, 0.30, 0.015, 1.00, 298.0,  620.0, 1700.0,  750.0, 4.2e9],   # 28: Oak Hardwood Timber (fibrous grain-splitting wood)
    [ 12e6,    5e6, 0.20, 0.010, 1.00, 258.0, 273.15, 2090.0,  917.0, 3.5e9],   # 29: Crystalline Ice (brittle + 273 K pressure-melting)
], dtype=np.float32)

# ---------------------------------------------------------------------------
# Mie-Grüneisen Equation of State Parameters: [C0 (m/s), S, Gamma0, T_vapor (K)]
# ---------------------------------------------------------------------------
MAT_EOS_PARAMS = np.array([
    [4570.0, 1.49, 1.93, 3130.0],  # 0: RHA Steel
    [4030.0, 1.24, 1.67, 5820.0],  # 1: Tungsten (WHA)
    [5330.0, 1.34, 2.00, 2740.0],  # 2: Aluminum
    [2700.0, 1.80, 1.10, 1000.0],  # 3: High Explosive
    [4570.0, 1.49, 1.93, 3130.0],  # 4: Soft Steel
    [3940.0, 1.49, 2.02, 2835.0],  # 5: Copper
    [3000.0, 1.50, 1.20, 1500.0],  # 6: Fuze
    [2490.0, 1.51, 2.10, 4404.0],  # 7: DU
    [8560.0, 1.05, 0.88, 3500.0],  # 8: Ceramic
    [4600.0, 1.48, 1.93, 3130.0],  # 9: Projectile Steel
    [1500.0, 2.00, 0.50,  700.0],  # 10: Rubber
    [5130.0, 1.23, 1.23, 3560.0],  # 11: Titanium
    [4570.0, 1.49, 1.93, 3130.0],  # 12: FHA Steel
    [4920.0, 1.28, 1.50, 5800.0],  # 13: Tungsten Carbide (WC-Co)
    [2650.0, 1.45, 0.75, 1100.0],  # 14: Kevlar Aramid Spall Liner
    [1250.0, 1.25, 0.65, 2740.0],  # 15: Aluminum Foam Blast Damper (low acoustic impedance!)
    [2950.0, 1.50, 0.85, 1200.0],  # 16: Textolite STEF Fiberglass Composite
    [4520.0, 1.49, 1.93, 3130.0],  # 17: Cast Homogeneous Armor (260 HB)
    [4580.0, 1.49, 1.93, 3130.0],  # 18: High-Hardness Armor (500 HB)
    [3200.0, 1.40, 0.65, 2500.0],  # 19: Structural Concrete
    [3056.0, 1.57, 2.97, 3129.0],  # 20: Pure Solid Gold (Marsh/LASL Hugoniot)
    [1550.0, 1.60, 0.50, 2500.0],  # 21: Compacted Silica Sand
    [1480.0, 1.98, 0.28,  373.2],  # 22: Liquid Water (Hugoniot)
    [1400.0, 1.40, 0.60,  750.0],  # 23: Woven Burlap / Canvas Fabric
    [1520.0, 1.92, 0.30,  373.2],  # 24: 10% Ballistic Gelatin (water-like shock Hugoniot)
    [5100.0, 1.15, 0.65, 2500.0],  # 25: Bulletproof Glass (silica Hugoniot)
    [2050.0, 1.46, 2.77, 2022.0],  # 26: Pure Lead (Marsh/LASL Hugoniot)
    [3100.0, 1.35, 0.60, 1200.0],  # 27: Cortical Bone
    [2200.0, 1.30, 0.50,  750.0],  # 28: Oak Hardwood Timber
    [3200.0, 1.40, 0.40,  373.2],  # 29: Crystalline Ice
], dtype=np.float32)

# Dynamic Spall / Tensile Failure Strength (Pa)
MAT_SPALL_STRENGTH = np.array([
    1.2e9,   # 0: RHA Steel (authentic dynamic spall threshold for rear face scabbing)
    2.2e9,   # 1: Tungsten (WHA)
    1.0e9,   # 2: Aluminum
    0.05e9,  # 3: HE
    0.7e9,   # 4: Soft Steel
    1.1e9,   # 5: Copper
    0.1e9,   # 6: Fuze
    2.4e9,   # 7: DU
    0.35e9,  # 8: Ceramic (Low dynamic tensile spall strength)
    1.8e9,   # 9: Projectile Steel
    0.08e9,  # 10: Rubber
    1.7e9,   # 11: Titanium
    1.1e9,   # 12: FHA Case
    1.35e9,  # 13: Sintered Tungsten Carbide (WC-Co: survives flat axial shock, shatters on steep oblique bending!)
    2.60e9,  # 14: Kevlar Aramid Spall Liner (ultra-high tensile fiber arrest catches rear spall!)
    0.12e9,  # 15: Aluminum Foam Blast Damper (sacrificial cellular tear)
    0.65e9,  # 16: Textolite STEF Fiberglass Composite (delaminates to disperse shock)
    1.05e9,  # 17: Cast Homogeneous Armor (260 HB: slightly more prone to rear spall than rolled RHA)
    1.35e9,  # 18: High-Hardness Armor (500 HB Armox)
    0.005e9, # 19: Structural Concrete (~5 MPa brittle tensile scabbing)
    1.20e9,  # 20: Pure Solid Gold (ductile metallic cohesion)
    0.0005e9,# 21: Silica Sand / Sandbag (~0.5 MPa bag skin rupture -> granular)
    0.0,     # 22: Liquid Water (instant tensile cavitation, p >= 0)
    0.045e9, # 23: Woven Burlap / Canvas Fabric (~45 MPa tensile rip threshold)
    0.0008e9,# 24: Ballistic Gelatin (~0.8 MPa authentic cavitation & wound-track tear threshold)
    0.045e9, # 25: Bulletproof Glass (~45 MPa brittle tensile shatter cone)
    0.350e9, # 26: Pure Lead (ductile soft-metal cohesion — mushrooms instead of dusting!)
    0.040e9, # 27: Cortical Bone (~40 MPa crisp brittle rib/sternum snap)
    0.035e9, # 28: Oak Hardwood Timber (~35 MPa fibrous tear/splinter)
    0.0022e9,# 29: Crystalline Ice (~2.2 MPa brittle tensile shatter)
], dtype=np.float32)

# Johnson-Cook Damage Parameters: [D1, D2, D3, D4, D5]
# Calibrated to Børvik / standard hydrocode ballistic shear and plugging benchmarks
MAT_DAMAGE_PARAMS = np.array([
    [0.07,  1.25, -1.50, 0.002, 0.61],  # 0: RHA Steel (ductile shear plugging)
    [0.00,  0.45, -0.60, 0.001, 0.50],  # 1: Tungsten (WHA)
    [0.07,  0.75, -1.45, 0.001, 0.00],  # 2: Aluminum
    [0.00,  0.01,  0.00, 0.000, 0.00],  # 3: HE
    [0.15,  1.20, -1.00, 0.005, 0.80],  # 4: Soft Steel
    [0.35,  2.50, -2.00, 0.014, 1.12],  # 5: Copper
    [0.01,  0.01,  0.00, 0.000, 0.00],  # 6: Fuze
    [0.00,  0.50, -0.80, 0.002, 0.40],  # 7: DU
    [0.00,  0.02, -0.20, 0.000, 0.00],  # 8: Ceramic
    [0.02,  0.45, -1.65, 0.002, 0.55],  # 9: Projectile Steel (Hardened Cr-Mo: tough if confined, shatters if bare on FHA)
    [0.50,  2.00, -0.50, 0.020, 1.00],  # 10: Rubber
    [0.05,  1.10, -0.90, 0.003, 0.50],  # 11: Titanium
    [0.01,  0.60, -1.20, 0.001, 0.40],  # 12: FHA Case (Brittle case fracture)
    [0.02,  0.28, -1.50, 0.001, 0.20],  # 13: Tungsten Carbide (WC-Co cermet: intact under compression, brittle under bending/tension)
    [0.35,  1.80, -0.60, 0.015, 0.80],  # 14: Kevlar Aramid Spall Liner (high-elongation fibrous catch)
    [0.65,  1.50, -0.40, 0.010, 0.50],  # 15: Aluminum Foam Blast Damper (high compaction before tear)
    [0.12,  0.85, -0.90, 0.010, 0.60],  # 16: Textolite STEF Fiberglass Composite
    [0.05,  1.05, -1.55, 0.002, 0.55],  # 17: Cast Homogeneous Armor (260 HB)
    [0.02,  0.80, -1.35, 0.001, 0.45],  # 18: High-Hardness Armor (500 HB: brittle under overmatch)
    [0.00,  0.025,-0.35, 0.000, 0.00],  # 19: Structural Concrete (brittle crushing & rear spall)
    [0.45,  2.20, -1.80, 0.012, 1.00],  # 20: Pure Solid Gold (ultra-ductile FCC splash/crater)
    [0.00,  0.04, -0.25, 0.000, 0.00],  # 21: Silica Sand / Sandbag (instant bag rupture -> granular flow)
    [0.00,  1.00,  0.00, 0.000, 0.00],  # 22: Liquid Water (fluid cavitation branch, no solid damage)
    [0.05,  0.30, -0.50, 0.010, 0.50],  # 23: Woven Burlap / Canvas Fabric (stretches briefly then rips)
    [0.08,  0.45, -0.40, 0.010, 0.30],  # 24: Ballistic Gelatin (dramatic temporary cavity stretch then clean permanent channel)
    [0.00,  0.015,-0.30, 0.000, 0.00],  # 25: Bulletproof Glass (brittle conoidal shatter + frosted powder)
    [0.65,  2.40, -1.50, 0.015, 1.00],  # 26: Pure Lead (extreme ductile mushrooming / pancake splatter)
    [0.005, 0.020,-0.40, 0.001, 0.00],  # 27: Cortical Bone (clean brittle snap into secondary splinters)
    [0.04,  0.18, -0.50, 0.005, 0.20],  # 28: Oak Hardwood Timber (fibrous crushing & directional splintering)
    [0.00,  0.012,-0.35, 0.000, 0.00],  # 29: Crystalline Ice (brittle shatter + shock melt slush)
], dtype=np.float32)

# ---------------------------------------------------------------------------
# Multi-Metal Pyrophoric Oxidation Parameters (V8.16)
# [T_ign_k, T_burn_cap_k, heat_rate_k_per_s, aerosol_overpressure_pa]
# Only hot, fractured, air-exposed (unconfined) fragments ignite in oxygen:
#   - DU (U + O2 -> UO2): intense behind-armor pyrophoric fireball (~3100 K)
#   - Titanium (Ti + O2 -> TiO2): blinding white-hot sparks (~2750 K)
#   - Aluminum (Al + O2 -> Al2O3): molten behind-armor spall-flash (~2500 K)
#   - WHA / WC / RHA / Copper: non-pyrophoric (0.0)
# ---------------------------------------------------------------------------
MAT_PYRO_PARAMS = np.array([
    [   0.0,    0.0,    0.0,   0.0],  # 0: RHA Steel (sparks only, no sustained fireball)
    [   0.0,    0.0,    0.0,   0.0],  # 1: Tungsten Heavy Alloy (WHA: non-pyrophoric!)
    [1250.0, 2050.0, 1.2e7,  1.2e7],  # 2: Aluminum 7075-T6 (subtle molten Al spall-flash)
    [   0.0,    0.0,    0.0,   0.0],  # 3: High Explosive (uses JWL detonation)
    [   0.0,    0.0,    0.0,   0.0],  # 4: Soft Steel
    [   0.0,    0.0,    0.0,   0.0],  # 5: Copper (non-pyrophoric; vaporises only at HEAT jet tip > 2835 K)
    [   0.0,    0.0,    0.0,   0.0],  # 6: Fuze
    [ 950.0, 2350.0, 1.6e7,  1.8e7],  # 7: Depleted Uranium (realistic pyrophoric ember/flash, ~18 MPa gentle gas)
    [   0.0,    0.0,    0.0,   0.0],  # 8: Silicon Carbide Ceramic
    [   0.0,    0.0,    0.0,   0.0],  # 9: Projectile Steel
    [   0.0,    0.0,    0.0,   0.0],  # 10: Rubber / NERA
    [1250.0, 2250.0, 1.4e7,  1.0e7],  # 11: Titanium Alloy (bright white-hot sparking)
    [   0.0,    0.0,    0.0,   0.0],  # 12: FHA Case
    [   0.0,    0.0,    0.0,   0.0],  # 13: Sintered Tungsten Carbide (WC-Co: non-pyrophoric)
    [   0.0,    0.0,    0.0,   0.0],  # 14: Kevlar Aramid Spall Liner
    [   0.0,    0.0,    0.0,   0.0],  # 15: Aluminum Foam Blast Damper
    [   0.0,    0.0,    0.0,   0.0],  # 16: Textolite STEF Fiberglass Composite
    [   0.0,    0.0,    0.0,   0.0],  # 17: Cast Homogeneous Armor (260 HB)
    [   0.0,    0.0,    0.0,   0.0],  # 18: High-Hardness Armor (500 HB)
    [   0.0,    0.0,    0.0,   0.0],  # 19: Structural Concrete
    [   0.0,    0.0,    0.0,   0.0],  # 20: Pure Solid Gold
    [   0.0,    0.0,    0.0,   0.0],  # 21: Silica Sand
    [   0.0,    0.0,    0.0,   0.0],  # 22: Liquid Water
    [   0.0,    0.0,    0.0,   0.0],  # 23: Woven Burlap / Canvas Fabric
    [   0.0,    0.0,    0.0,   0.0],  # 24: Ballistic Gelatin
    [   0.0,    0.0,    0.0,   0.0],  # 25: Bulletproof Glass
    [   0.0,    0.0,    0.0,   0.0],  # 26: Pure Lead
    [   0.0,    0.0,    0.0,   0.0],  # 27: Cortical Bone
    [   0.0,    0.0,    0.0,   0.0],  # 28: Oak Hardwood Timber
    [   0.0,    0.0,    0.0,   0.0],  # 29: Crystalline Ice
], dtype=np.float32)

# ---------------------------------------------------------------------------
# Spatially Correlated Weibull Flaw & Coherent Chunk Scale Parameters (V8.16)
# [flaw_spread, chunk_correlation_length_m]
# Enables emergent solid chunks, spall scabs, shear plugs & brittle shards
# instead of uniform particle-by-particle sand pulverization.
# ---------------------------------------------------------------------------
MAT_WEIBULL_PARAMS = np.array([
    [0.24, 0.032],  # 0: RHA Steel (coherent ~3 cm spall scabs & shear plugs)
    [0.18, 0.040],  # 1: Tungsten (WHA: large coherent rod segments)
    [0.22, 0.030],  # 2: Aluminum (torn ductile petals & chunks)
    [0.00, 0.020],  # 3: HE
    [0.20, 0.032],  # 4: Soft Steel
    [0.15, 0.028],  # 5: Copper
    [0.00, 0.020],  # 6: Fuze
    [0.20, 0.028],  # 7: DU (ASB nose slivers + coherent rod segments)
    [0.30, 0.018],  # 8: Ceramic (conoidal tile fracture chunks)
    [0.22, 0.030],  # 9: Projectile Steel
    [0.00, 0.025],  # 10: Rubber
    [0.26, 0.025],  # 11: Titanium (clean sheared angular chunks)
    [0.32, 0.022],  # 12: FHA Case (brittle sharp angular plate shards)
    [0.34, 0.016],  # 13: Tungsten Carbide (brittle core cleavage into 3-8 chunks)
    [0.10, 0.045],  # 14: Kevlar Aramid Spall Liner (delaminating fibrous blanket)
    [0.12, 0.035],  # 15: Aluminum Foam Blast Damper (cellular crush blocks)
    [0.20, 0.032],  # 16: Textolite STEF Fiberglass Composite (delaminating resin sheets)
    [0.27, 0.028],  # 17: Cast Homogeneous Armor (cast grain spall chunks)
    [0.30, 0.024],  # 18: High-Hardness Armor (500 HB sharp shear shards)
    [0.35, 0.035],  # 19: Structural Concrete (large brittle spall slabs & chunks)
    [0.12, 0.030],  # 20: Pure Solid Gold (ductile coherent petals)
    [0.08, 0.012],  # 21: Silica Sand (fine granular plume)
    [0.00, 0.015],  # 22: Liquid Water (smooth hydrodynamic splash)
    [0.16, 0.024],  # 23: Woven Burlap / Canvas Fabric (torn cloth strips)
    [0.10, 0.020],  # 24: Ballistic Gelatin (coherent wobbly gel chunks)
    [0.34, 0.018],  # 25: Bulletproof Glass (sharp radial/conoidal glass shards)
    [0.10, 0.025],  # 26: Pure Lead (ductile coherent pancake petals)
    [0.30, 0.016],  # 27: Cortical Bone (discrete secondary bone splinters)
    [0.28, 0.028],  # 28: Oak Hardwood Timber (elongated fibrous wood splinters)
    [0.32, 0.022],  # 29: Crystalline Ice (sharp glacial chunks + slush)
], dtype=np.float32)


# ---------------------------------------------------------------------------
# Centralized Configuration Loader (v8.7)
# ---------------------------------------------------------------------------
def load_simulation_config(config_path: str = None) -> dict:
    """
    Loads and applies balancing parameters, material properties, hardness values,
    and shell fuze configurations from the centralized simulation_config.json file.
    If the file is modified by the user, calling this function immediately updates
    all in-memory arrays and physics constants without code edits.
    """
    global MAT_PARAMS, MAT_EOS_PARAMS, MAT_SPALL_STRENGTH, MAT_DAMAGE_PARAMS
    global MAT_RUBBLE_FRICTION, DENSITY_MAP, MATERIAL_NAMES, MATERIAL_PALETTE
    global DEFAULT_SHELL_FUZE_DELAYS, MAT_HARDNESS_HB, EXPLOSIVE_POWER_SCALE

    if config_path is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(base_dir, "simulation_config.json")

    if not os.path.exists(config_path):
        return {}

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        mats = cfg.get("materials", {})
        for mkey, mdata in mats.items():
            mid = int(mdata.get("id", -1))
            if 0 <= mid < NUM_MATERIALS:
                if "name" in mdata:
                    MATERIAL_NAMES[mid] = mdata["name"]
                if "density_kg_m3" in mdata:
                    DENSITY_MAP[mid] = float(mdata["density_kg_m3"])
                if "brinell_hardness_hb" in mdata:
                    hb_val = int(mdata["brinell_hardness_hb"])
                    MAT_HARDNESS_HB[mid] = hb_val
                    MAT_HARDNESS_HB[mkey] = hb_val
                if "color_rgb" in mdata:
                    MATERIAL_PALETTE[mid] = list(mdata["color_rgb"])
                if "dynamic_spall_strength_pa" in mdata:
                    MAT_SPALL_STRENGTH[mid] = float(mdata["dynamic_spall_strength_pa"])
                if "rubble_friction_coefficient" in mdata:
                    MAT_RUBBLE_FRICTION[mid] = float(mdata["rubble_friction_coefficient"])

                jc = mdata.get("johnson_cook_plasticity", {})
                if jc:
                    MAT_PARAMS[mid, 0] = float(jc.get("A_yield_pa", MAT_PARAMS[mid, 0]))
                    MAT_PARAMS[mid, 1] = float(jc.get("B_hardening_pa", MAT_PARAMS[mid, 1]))
                    MAT_PARAMS[mid, 2] = float(jc.get("n_hardening_exp", MAT_PARAMS[mid, 2]))
                    MAT_PARAMS[mid, 3] = float(jc.get("C_strain_rate", MAT_PARAMS[mid, 3]))
                    MAT_PARAMS[mid, 4] = float(jc.get("m_thermal_softening", MAT_PARAMS[mid, 4]))
                    MAT_PARAMS[mid, 5] = float(jc.get("T_ref_k", MAT_PARAMS[mid, 5]))
                    MAT_PARAMS[mid, 6] = float(jc.get("T_melt_k", MAT_PARAMS[mid, 6]))
                    MAT_PARAMS[mid, 7] = float(jc.get("Cp_specific_heat_j_kg_k", MAT_PARAMS[mid, 7]))
                    MAT_PARAMS[mid, 8] = float(mdata.get("density_kg_m3", MAT_PARAMS[mid, 8]))
                    MAT_PARAMS[mid, 9] = float(jc.get("shear_modulus_g_pa", MAT_PARAMS[mid, 9]))

                eos = mdata.get("equation_of_state_mie_gruneisen", {})
                if eos:
                    MAT_EOS_PARAMS[mid, 0] = float(eos.get("C0_bulk_sound_speed_ms", MAT_EOS_PARAMS[mid, 0]))
                    MAT_EOS_PARAMS[mid, 1] = float(eos.get("S_hugoniot_slope", MAT_EOS_PARAMS[mid, 1]))
                    MAT_EOS_PARAMS[mid, 2] = float(eos.get("gamma0_gruneisen", MAT_EOS_PARAMS[mid, 2]))
                    MAT_EOS_PARAMS[mid, 3] = float(eos.get("T_vapor_k", MAT_EOS_PARAMS[mid, 3]))

                dmg = mdata.get("johnson_cook_damage", {})
                if dmg:
                    MAT_DAMAGE_PARAMS[mid, 0] = float(dmg.get("D1", MAT_DAMAGE_PARAMS[mid, 0]))
                    MAT_DAMAGE_PARAMS[mid, 1] = float(dmg.get("D2", MAT_DAMAGE_PARAMS[mid, 1]))
                    MAT_DAMAGE_PARAMS[mid, 2] = float(dmg.get("D3", MAT_DAMAGE_PARAMS[mid, 2]))
                    MAT_DAMAGE_PARAMS[mid, 3] = float(dmg.get("D4", MAT_DAMAGE_PARAMS[mid, 3]))
                    MAT_DAMAGE_PARAMS[mid, 4] = float(dmg.get("D5", MAT_DAMAGE_PARAMS[mid, 4]))

        projs = cfg.get("projectiles", {})
        for pkey, pdata in projs.items():
            sid = int(pdata.get("id", -1))
            if sid >= 0:
                delay = float(pdata.get("default_fuze_delay_s", DEFAULT_SHELL_FUZE_DELAYS.get(sid, 0.0)))
                DEFAULT_SHELL_FUZE_DELAYS[sid] = delay

        sim_def = cfg.get("simulation_defaults", {})
        if "explosive_power_scale" in sim_def:
            set_explosive_power(float(sim_def["explosive_power_scale"]))

        return cfg
    except Exception as e:
        print(f"[WARN] Failed to load simulation_config.json: {e}")
        return {}

# Automatically load on module import
_CURRENT_SIM_CONFIG = load_simulation_config()


def eval_curved_plate_surface(shape_type: str, u_y: float, u_z: float, height_m: float, width_m: float):
    """
    Evaluates the 3D mid-surface coordinate p_mid = (x, y, z) and unit inward thickness
    normal n_vec = (nx, ny, nz) for authentic curved or compound-mitered tank armor shapes.
    Parameters:
        shape_type: 'tiger2_p_turret', 'saukopf_mantlet', 'is3_pike_nose', 'is5_pike_nose', 'cast_turret_dome', 'is3_full_turret_dome'
        u_y: normalized vertical coordinate in [-0.5, +0.5] (bottom to top)
        u_z: normalized lateral coordinate in [-0.5, +0.5] (port to starboard)
        height_m: plate arc/vertical height span in meters
        width_m: plate lateral width span in meters
    Returns:
        (p_mid: np.ndarray(3,), n_vec: np.ndarray(3,))
    """
    import math
    st = str(shape_type or "box").lower()

    def _eval_pos(st_name: str, uy: float, uz: float):
        if st_name == "tiger2_p_turret":
            # Authentic Krupp Early ("Porsche") Tiger II curved turret front & lower shot-trap chin:
            # Exact piecewise-circular vertical arc (smoothly curving under to -62 deg at bottom chin
            # and back to +42 deg at upper brow, C1-continuous at nose uy=0) + gentle barrel curvature.
            if uy < 0.0:
                t_chin = -uy / 0.5  # 0 at nose -> 1 at bottom chin
                phi = -math.radians(62.0) * t_chin
                r_vert = height_m * 0.48
                y_c = r_vert * math.sin(phi)
                x_c = r_vert * (1.0 - math.cos(phi))
            else:
                t_brow = uy / 0.5   # 0 at nose -> 1 at top brow
                phi = math.radians(42.0) * t_brow
                r_vert = height_m * 0.66
                y_c = r_vert * math.sin(phi)
                x_c = r_vert * (1.0 - math.cos(phi))
            z_c = uz * width_m
            horiz_curve = 0.040 * ((2.0 * uz) ** 2)
            x_mid = x_c + horiz_curve - 0.035
            return x_mid, y_c, z_c

        elif st_name == "saukopf_mantlet":
            # Authentic Panther / Tiger II cylindrical-bell gun mantlet:
            # Circular vertical cylinder (-52 deg lower shot-trap lip to +52 deg upper lip)
            # with gentle horizontal taper so hits below center deflect sharply into the hull roof.
            phi = math.radians(52.0) * (2.0 * uy)
            r_cyl = height_m * 0.60
            y_c = r_cyl * math.sin(phi)
            x_vert = r_cyl * (1.0 - math.cos(phi))
            z_c = uz * width_m
            x_horiz = 0.045 * ((2.0 * uz) ** 2)
            x_mid = x_vert + x_horiz - 0.040
            return x_mid, y_c, z_c

        elif st_name == "cast_turret_dome":
            # Authentic Soviet IS-3 / T-10M flattened oblate-spheroid ("frying pan") cast turret front:
            # Steeply sloped upper dome (14 deg lower ring -> 68 deg upper brow) with compound
            # horizontal wrap (-52 deg to +52 deg) and dome taper toward the top roof.
            phi = math.radians(14.0 + 54.0 * (uy + 0.5))
            phi_mid = math.radians(41.0)
            theta = math.radians(52.0 * (2.0 * uz))
            r_y = height_m * 0.88
            r_x = height_m * 0.82
            r_z = width_m * 0.64
            y_c = r_y * (math.sin(phi) - math.sin(phi_mid))
            x_c = r_x * (1.0 - math.cos(phi) * math.cos(theta))
            z_c = r_z * math.sin(theta) * (0.58 + 0.42 * math.cos(phi))
            x_mid = x_c - 0.065
            return x_mid, y_c, z_c
        elif st_name == "is3_full_turret_dome":
            # Authentic non-circular Soviet IS-3 sculpted cast turret (matching reference):
            # - Recessed cylindrical gun mantlet pocket at front center (|theta| < 20 deg)
            # - Broad, sharply-angled protruding front cheeks (20 deg -> 68 deg) with distinct cheekbone shoulder
            # - Long, flatter swept side flanks (68 deg -> 135 deg) tapering into a narrower rounded rear bustle
            # - Straight-to-convex ~54 deg sloped walls transitioning over a crisp shoulder into a flat roof
            theta = uz * 2.0 * math.pi
            abs_th = abs(theta)
            c_th = math.cos(theta)
            s_th = math.sin(theta)
            t = max(0.0, min(1.0, uy + 0.5))

            # 1) Sculpted non-circular planform radius r(theta) (superellipse + angular cheeks + rear bustle)
            # Base elongated hull-axis length vs width
            rx_fwd = width_m * 0.58
            rx_aft = width_m * 0.70
            rz_max = width_m * 0.52

            # Superellipse-like flattening on the front cheeks (25-65 deg) and long sides (75-130 deg)
            # Front cheek bevel: pulls the front corners slightly forward/outward like real IS-3 cheeks
            cheek_lobe = math.exp(-(((abs_th - math.radians(46.0)) / math.radians(24.0)) ** 2))
            side_flat = math.exp(-(((abs_th - math.radians(98.0)) / math.radians(28.0)) ** 2))
            rear_taper = 1.0 - 0.24 * (max(0.0, -c_th) ** 1.6)

            # Characteristic mantlet recess & stepped collar between the thick front cheeks (|theta| < 20 deg)
            mantlet_groove = math.exp(-(((abs_th - math.radians(20.0)) / math.radians(6.5)) ** 2))
            mantlet_center = math.exp(-((abs_th / math.radians(15.0)) ** 2))

            rx_local = (rx_fwd if c_th >= 0.0 else rx_aft)
            # Blend smoothly across c_th = 0
            w_fwd = 0.5 * (1.0 + math.tanh(c_th * 3.5))
            rx_local = w_fwd * rx_fwd + (1.0 - w_fwd) * rx_aft

            # Sculpt the x and z planform coordinates
            x_base = -rx_local * c_th * (1.0 + 0.08 * cheek_lobe - 0.05 * mantlet_groove)
            z_base = rz_max * s_th * rear_taper * (1.0 + 0.11 * cheek_lobe - 0.04 * side_flat)

            # 2) Vertical cross-section: subtle lower skirt -> ~54 deg straight-convex cast cheeks -> crisp shoulder -> flat roof
            if t <= 0.74:
                sw = t / 0.74
                # Steeper near front cheeks, slightly more tapered at rear bustle
                slope_in = 0.44 + 0.06 * w_fwd
                # Crisp lower lip (sw < 0.12) then straight-to-gently-convex slope up to roof shoulder
                r_scale = 1.0 - slope_in * (0.15 * sw + 0.85 * (sw ** 1.28))
                y_c = height_m * (-0.50 + 0.94 * (1.0 - (1.0 - sw) ** 1.12))
            else:
                sr = (t - 0.74) / 0.26
                slope_in = 0.44 + 0.06 * w_fwd
                r_shoulder = 1.0 - slope_in
                # Crisp shoulder roll into a nearly flat IS-3 turret roof deck
                r_scale = r_shoulder * (1.0 - sr * 0.94)
                y_c = height_m * (0.44 + 0.06 * math.sin(sr * math.pi * 0.50))

            # 3) Sculpted cylindrical gun mantlet housing protruding cleanly inside the front cheek cutout
            w_y_mant = math.exp(-(((t - 0.34) / 0.21) ** 2))
            mantlet_fwd = 0.075 * width_m * mantlet_center * w_y_mant

            x_c = x_base * r_scale - mantlet_fwd
            z_c = z_base * r_scale
            return x_c, y_c, z_c

        return 0.0, uy * height_m, uz * width_m

    if st in ("tiger2_p_turret", "saukopf_mantlet", "cast_turret_dome", "is3_full_turret_dome"):
        # Compute exact surface point and exact analytic-quality inward normal via tangent cross product
        p0 = _eval_pos(st, u_y, u_z)
        eps = 1e-4
        py1 = _eval_pos(st, u_y + eps, u_z)
        py0 = _eval_pos(st, u_y - eps, u_z)
        pz1 = _eval_pos(st, u_y, u_z + eps)
        pz0 = _eval_pos(st, u_y, u_z - eps)
        ty = (py1[0] - py0[0], py1[1] - py0[1], py1[2] - py0[2])
        tz = (pz1[0] - pz0[0], pz1[1] - pz0[1], pz1[2] - pz0[2])
        # t_y x t_z points inward (+X)
        nx = ty[1] * tz[2] - ty[2] * tz[1]
        ny = ty[2] * tz[0] - ty[0] * tz[2]
        nz = ty[0] * tz[1] - ty[1] * tz[0]
        n_len = math.sqrt(max(1e-18, nx * nx + ny * ny + nz * nz))
        return (
            np.array(p0, dtype=np.float32),
            np.array([nx / n_len, ny / n_len, nz / n_len], dtype=np.float32)
        )

    elif st in ("is3_pike_nose", "is5_pike_nose"):
        # Authentic Soviet IS-3 (56° pitch / 36° sweep) & IS-5 / T-10 (55° pitch / 34° sweep)
        # Continuous 3D V-prow Pike Nose Upper Glacis with watertight central ridge at u_z = 0
        pitch_deg = 56.0 if st == "is3_pike_nose" else 55.0
        sweep_deg = 36.0 if st == "is3_pike_nose" else 34.0
        tan_p = math.tan(math.radians(pitch_deg))
        tan_s = math.tan(math.radians(sweep_deg))

        y_c = u_y * height_m
        z_c = u_z * width_m
        # Central spine at z=0 slopes back by y_c * tan_p; port/starboard cheeks sweep back by |z_c| * tan_s
        x_mid = y_c * tan_p + abs(z_c) * tan_s - 0.09 * width_m * tan_s

        sgn_z = 1.0 if u_z >= 0.0 else -1.0
        nx = 1.0
        ny = -tan_p
        nz = -sgn_z * tan_s
        n_len = math.sqrt(nx * nx + ny * ny + nz * nz)
        return (
            np.array([x_mid, y_c, z_c], dtype=np.float32),
            np.array([nx / n_len, ny / n_len, nz / n_len], dtype=np.float32)
        )

    elif st in ("is3_lower_glacis", "is5_lower_glacis"):
        # Continuous Lower Glacis mating seamlessly with 3D V-prow Pike Nose Upper Glacis
        pitch_deg = 56.0 if st == "is3_lower_glacis" else 55.0
        sweep_deg = 36.0 if st == "is3_lower_glacis" else 34.0
        lg_pitch = 55.0 if st == "is3_lower_glacis" else 50.0
        tan_p = math.tan(math.radians(pitch_deg))
        tan_s = math.tan(math.radians(sweep_deg))
        tan_lg = math.tan(math.radians(lg_pitch))

        y_c = u_y * height_m
        z_c = u_z * width_m
        # At top (u_y = +0.5): matches bottom of pike nose (-H_p/2 * tan_p + |z_c| * tan_s)
        # As u_y decreases to -0.5: slopes down and back to straight horizontal belly edge
        t_y = u_y + 0.5  # 1.0 at top seam, 0.0 at belly bottom
        v_sweep = abs(z_c) * tan_s * t_y
        x_mid = (0.5 - u_y) * height_m * tan_lg + v_sweep - 0.09 * width_m * tan_s

        nx = 1.0
        ny = tan_lg
        nz = -(1.0 if u_z >= 0.0 else -1.0) * tan_s * t_y
        n_len = math.sqrt(nx * nx + ny * ny + nz * nz)
        return (
            np.array([x_mid, y_c, z_c], dtype=np.float32),
            np.array([nx / n_len, ny / n_len, nz / n_len], dtype=np.float32)
        )

    elif st == "is3_hull_roof":
        # Horizontal IS-3 hull roof deck with a 36-deg V-prow front edge that mates
        # 100% flush with the top edge of is3_pike_nose (zero triangular gap, zero side tabs).
        tan_s = math.tan(math.radians(36.0))
        z_c = u_z * width_m
        t_x = u_y + 0.5  # 0 at front V-seam -> 1 at straight rear edge
        x_front = -0.5 * height_m + abs(z_c) * tan_s
        x_rear = 0.5 * height_m
        x_c = x_front + t_x * (x_rear - x_front)
        return (
            np.array([x_c, 0.0, z_c], dtype=np.float32),
            np.array([0.0, -1.0, 0.0], dtype=np.float32)
        )

    # Default flat plate
    return (
        np.array([0.0, u_y * height_m, u_z * width_m], dtype=np.float32),
        np.array([1.0, 0.0, 0.0], dtype=np.float32)
    )

