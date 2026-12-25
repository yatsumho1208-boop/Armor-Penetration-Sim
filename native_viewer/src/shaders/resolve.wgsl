struct ResolveUniforms {
    // x = width, y = height, z = tan_half_fov, w = aspect
    size_info: vec4<f32>,
    // x = point_radius_m, y = exposure, z = smooth_on (0/1), w = cinema_on (0/1)
    fx_params: vec4<f32>,
    // x = fx_shadows (0/1), y = fx_vignette (0/1), z = light_theme (0/1), w = is_material_mode (0/1)
    fx_flags: vec4<u32>,
}

@group(0) @binding(0) var<uniform> ru: ResolveUniforms;
@group(0) @binding(1) var g_albedo: texture_2d<f32>;
@group(0) @binding(2) var g_depth: texture_2d<f32>;
@group(0) @binding(3) var g_attr: texture_2d<f32>;

struct QuadOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_quad(@builtin(vertex_index) vid: u32) -> QuadOut {
    var xs = array<f32, 3>(-1.0, 3.0, -1.0);
    var ys = array<f32, 3>(-1.0, -1.0, 3.0);
    let x = xs[vid];
    let y = ys[vid];
    var q: QuadOut;
    q.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    q.uv = vec2<f32>((x + 1.0) * 0.5, (1.0 - y) * 0.5);
    return q;
}

fn load_z(c: vec2<i32>, dims: vec2<i32>) -> f32 {
    let cc = clamp(c, vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(g_depth, cc, 0).r;
}

fn hash_grain(p: vec2<f32>, z: f32) -> f32 {
    let h = sin(dot(p, vec2<f32>(12.9898, 78.233)) + z * 37.719) * 43758.5453;
    return fract(h) * 2.0 - 1.0;
}

fn studio_bg(uv: vec2<f32>, light_mode: u32, cinema_on: bool, vignette_on: bool) -> vec3<f32> {
    var col = vec3<f32>(0.0);
    if (light_mode == 1u) {
        let top = vec3<f32>(0.76, 0.85, 0.94);
        let bot = vec3<f32>(0.88, 0.93, 0.98);
        col = mix(top, bot, uv.y);
    } else {
        let top = vec3<f32>(0.04, 0.06, 0.11);
        let bot = vec3<f32>(0.08, 0.12, 0.20);
        col = mix(top, bot, uv.y);
    }
    if (cinema_on && vignette_on) {
        let d = uv - vec2<f32>(0.5, 0.45);
        let r2 = dot(d, d);
        let spot = exp(-r2 * 3.2);
        let vig = clamp(1.0 - r2 * 0.72, 0.62, 1.0);
        if (light_mode == 1u) {
            col = col * vig + vec3<f32>(0.05) * spot;
        } else {
            col = col * vig + vec3<f32>(0.03, 0.05, 0.08) * spot;
        }
    }
    return col;
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn compute_smooth_normal(coord: vec2<i32>, dims: vec2<i32>, z_c: f32, attr_c: vec4<f32>) -> vec3<f32> {
    let z_l = load_z(coord + vec2<i32>(-1, 0), dims);
    let z_r = load_z(coord + vec2<i32>( 1, 0), dims);
    let z_u = load_z(coord + vec2<i32>(0, -1), dims);
    let z_d = load_z(coord + vec2<i32>(0,  1), dims);

    let max_jump = max(0.015, ru.fx_params.x * 6.0);
    let ok_l = z_l > 0.0 && abs(z_l - z_c) < max_jump;
    let ok_r = z_r > 0.0 && abs(z_r - z_c) < max_jump;
    let ok_u = z_u > 0.0 && abs(z_u - z_c) < max_jump;
    let ok_d = z_d > 0.0 && abs(z_d - z_c) < max_jump;

    let nz_sph = sqrt(max(0.0, 1.0 - min(1.0, attr_c.x * attr_c.x + attr_c.y * attr_c.y)));
    let n_sph = normalize(vec3<f32>(attr_c.x, attr_c.y, nz_sph));

    if (!(ok_l || ok_r) || !(ok_u || ok_d)) {
        return n_sph;
    }

    var dz_dx = 0.0;
    if (ok_l && ok_r) {
        let dl = z_c - z_l;
        let dr = z_r - z_c;
        dz_dx = select(dr, dl, abs(dl) < abs(dr));
    } else if (ok_r) {
        dz_dx = z_r - z_c;
    } else {
        dz_dx = z_c - z_l;
    }

    var dz_dy = 0.0;
    if (ok_u && ok_d) {
        let du = z_c - z_u;
        let dd = z_d - z_c;
        dz_dy = select(dd, du, abs(du) < abs(dd));
    } else if (ok_d) {
        dz_dy = z_d - z_c;
    } else {
        dz_dy = z_c - z_u;
    }

    let dx_m = (2.0 * z_c * ru.size_info.z * ru.size_info.w) / max(1.0, ru.size_info.x);
    let dy_m = (2.0 * z_c * ru.size_info.z) / max(1.0, ru.size_info.y);
    let tx = vec3<f32>(dx_m, 0.0, -dz_dx);
    let ty = vec3<f32>(0.0, dy_m, dz_dy);
    let n_raw = cross(tx, ty);
    let len = length(n_raw);
    if (len < 1e-8) {
        return n_sph;
    }
    var n = n_raw / len;
    if (n.z < 0.0) {
        n = -n;
    }
    return n;
}

@fragment
fn fs_resolve(v_in: QuadOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(g_depth));
    let coord = clamp(vec2<i32>(v_in.clip_pos.xy), vec2<i32>(0), dims - vec2<i32>(1));
    let cinema_on = ru.fx_params.w > 0.5;
    let smooth_on = ru.fx_params.z > 0.5;
    let shadows_on = ru.fx_flags.x == 1u;
    let vig_on = ru.fx_flags.y == 1u;
    let light_mode = ru.fx_flags.z;
    let is_mat_mode = ru.fx_flags.w == 1u;

    let z_c = textureLoad(g_depth, coord, 0).r;
    let alb_c = textureLoad(g_albedo, coord, 0);
    let flags_c = u32(clamp(round(alb_c.a * 255.0), 0.0, 255.0));

    if (z_c <= 0.0 || (flags_c & 128u) == 0u) {
        return vec4<f32>(studio_bg(v_in.uv, light_mode, cinema_on, vig_on), 1.0);
    }

    let mat_id = flags_c & 31u;
    let is_spall = (flags_c >> 5u) & 1u;
    let attr_c = textureLoad(g_attr, coord, 0);
    let dmg = clamp(attr_c.z, 0.0, 1.0);
    let temp_k = attr_c.w * 4000.0;

    let nz_sph = sqrt(max(0.0, 1.0 - min(1.0, attr_c.x * attr_c.x + attr_c.y * attr_c.y)));
    var n = normalize(vec3<f32>(attr_c.x, attr_c.y, nz_sph));
    if (smooth_on && is_spall == 0u) {
        n = compute_smooth_normal(coord, dims, z_c, attr_c);
    }

    let light_dir = normalize(vec3<f32>(0.45, 0.72, 0.53));
    let fill_dir = normalize(vec3<f32>(-0.55, -0.25, 0.35));
    let view_dir = vec3<f32>(0.0, 0.0, 1.0);
    let half_vec = normalize(light_dir + view_dir);

    // Non-cinema fast studio lighting path
    if (!cinema_on) {
        let ndl = max(0.0, dot(n, light_dir));
        let fill = max(0.0, dot(n, fill_dir)) * 0.28;
        let spec = pow(max(0.0, dot(n, half_vec)), 28.0) * 0.36;
        var lit = alb_c.rgb * (0.28 + 0.78 * ndl + fill) + vec3<f32>(spec);
        if (temp_k > 850.0) {
            let glow = clamp((temp_k - 850.0) / 2400.0, 0.0, 1.0);
            let ember = mix(vec3<f32>(1.0, 0.30, 0.05), vec3<f32>(1.0, 0.92, 0.65), glow);
            lit = mix(lit, ember, glow * 0.75);
        }
        return vec4<f32>(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    // --- Cinema FX PBR Path ---
    var ao = 1.0;
    var shadow = 1.0;
    let rad_m = max(0.002, ru.fx_params.x);
    if (shadows_on) {
        let ao_min = rad_m * 0.45;
        let ao_max = rad_m * 14.0;
        let inv_ao_s = 1.0 / max(0.001, rad_m * 4.2);
        var ao_occ = 0.0;

        var ring1 = array<vec2<i32>, 8>(
            vec2<i32>(-2, 0), vec2<i32>(2, 0), vec2<i32>(0, -2), vec2<i32>(0, 2),
            vec2<i32>(-2, -2), vec2<i32>(-2, 2), vec2<i32>(2, -2), vec2<i32>(2, 2)
        );
        for (var i: i32 = 0; i < 8; i = i + 1) {
            let zn = load_z(coord + ring1[i], dims);
            if (zn > 0.0) {
                let dz = z_c - zn;
                if (dz > ao_min && dz < ao_max) {
                    ao_occ = ao_occ + min(1.0, dz * inv_ao_s);
                }
            }
        }
        var ring2 = array<vec2<i32>, 8>(
            vec2<i32>(-5, 0), vec2<i32>(5, 0), vec2<i32>(0, -5), vec2<i32>(0, 5),
            vec2<i32>(-4, -4), vec2<i32>(-4, 4), vec2<i32>(4, -4), vec2<i32>(4, 4)
        );
        for (var j: i32 = 0; j < 8; j = j + 1) {
            let zn2 = load_z(coord + ring2[j], dims);
            if (zn2 > 0.0) {
                let dz2 = z_c - zn2;
                if (dz2 > ao_min * 1.5 && dz2 < ao_max * 1.5) {
                    ao_occ = ao_occ + 0.55 * min(1.0, dz2 * inv_ao_s);
                }
            }
        }
        ao = max(0.38, 1.0 - ao_occ * 0.052);
        if (is_spall == 1u) {
            ao = max(0.72, 0.45 + 0.55 * ao);
        }

        // 8-step screen-space directional cast shadow along key light
        var occ_sh = 0.0;
        let sh_step_z = rad_m * 1.15;
        let sh_bias = rad_m * 1.2;
        for (var s: i32 = 1; s <= 8; s = s + 1) {
            let sf = f32(s);
            let dist_px = sf * 4.0;
            let sc = coord + vec2<i32>(i32(round(light_dir.x * dist_px)), i32(round(-light_dir.y * dist_px)));
            if (sc.x < 1 || sc.x >= dims.x - 1 || sc.y < 1 || sc.y >= dims.y - 1) {
                break;
            }
            let z_hit = textureLoad(g_depth, sc, 0).r;
            if (z_hit > 0.0) {
                let z_ray = z_c - sh_bias - sf * sh_step_z;
                if (z_hit < z_ray && z_hit > z_ray - rad_m * 16.0) {
                    occ_sh = max(occ_sh, 1.0 - 0.08 * sf);
                }
            }
        }
        shadow = 1.0 - 0.56 * occ_sh;
    }

    // Per-material metallic/roughness finish (matching render_3d_batch.py)
    let is_water = (mat_id == 22u || mat_id == 24u);
    let is_crystal = (mat_id == 25u || mat_id == 29u);
    let is_gold = (mat_id == 20u);
    let is_lead = (mat_id == 26u);
    let is_mineral = (mat_id == 19u || mat_id == 21u || mat_id == 23u || mat_id == 27u || mat_id == 28u);
    let is_matte = (mat_id == 8u || mat_id == 10u || mat_id == 3u || mat_id == 6u || is_mineral);
    let is_shiny_metal = (mat_id == 2u || mat_id == 5u || mat_id == 9u || mat_id == 11u || mat_id == 12u || mat_id == 18u);

    var metallic = 0.52;
    var spec_gain = 0.28;
    if (is_water) {
        metallic = 0.14;
        spec_gain = 0.68;
    } else if (is_crystal) {
        metallic = 0.18 * (1.0 - 0.65 * dmg);
        spec_gain = 0.72 * (1.0 - 0.55 * dmg);
    } else if (is_gold) {
        metallic = 0.90 * (1.0 - 0.35 * dmg);
        spec_gain = 0.58 * (1.0 - 0.30 * dmg);
    } else if (is_lead) {
        metallic = 0.38 * (1.0 - 0.40 * dmg);
        spec_gain = 0.18 * (1.0 - 0.40 * dmg);
    } else if (is_mineral) {
        metallic = 0.03;
        spec_gain = 0.05;
    } else if (is_matte) {
        metallic = 0.12 * (1.0 - 0.4 * dmg);
        spec_gain = 0.08 * (1.0 - 0.4 * dmg);
    } else if (is_shiny_metal) {
        metallic = 0.72 * (1.0 - 0.45 * dmg);
        spec_gain = 0.40 * (1.0 - 0.40 * dmg);
    } else {
        metallic = 0.54 * (1.0 - 0.45 * dmg);
        spec_gain = 0.28 * (1.0 - 0.40 * dmg);
    }

    // Linearize sRGB albedo
    var ar = alb_c.r;
    var ag = alb_c.g;
    var ab = alb_c.b;
    if (is_mat_mode && is_crystal && dmg > 0.25) {
        let frost = min(0.70, (dmg - 0.25) * 0.95);
        ar = mix(ar, 0.93, frost);
        ag = mix(ag, 0.97, frost);
        ab = mix(ab, 1.00, frost);
    }
    var base = vec3<f32>(ar * ar, ag * ag, ab * ab);

    // Subtle micro-grain + exposed raw fractured steel/gold lip + scorched crater
    if (is_mat_mode && !is_water && !is_crystal) {
        let g_val = hash_grain(v_in.clip_pos.xy * 0.12, z_c * 3.0);
        let grain_amp = select(select(0.045, 0.032, is_matte), 0.065, is_mineral);
        base = base * (1.0 + grain_amp * g_val);

        if (!is_matte) {
            if (dmg > 0.30 && dmg < 0.78) {
                let tear = max(0.0, 1.0 - abs((dmg - 0.54) / 0.24)) * 0.42;
                let lip_col = select(vec3<f32>(0.55, 0.58, 0.62), vec3<f32>(0.92, 0.70, 0.16), is_gold);
                base = mix(base, lip_col, tear);
                spec_gain = spec_gain + 0.16 * tear;
            } else if (dmg >= 0.78) {
                if (is_spall == 1u) {
                    base = mix(base, vec3<f32>(0.42, 0.45, 0.49), 0.22);
                    spec_gain = spec_gain + 0.14;
                } else {
                    let scorch = 1.0 - 0.36 * ((dmg - 0.78) / 0.22);
                    base = base * scorch;
                }
            }
        }
    }

    // Crease bevel accent from local depth jump
    if (smooth_on && is_spall == 0u && !is_water) {
        let z_r = load_z(coord + vec2<i32>(1, 0), dims);
        let z_d = load_z(coord + vec2<i32>(0, 1), dims);
        let j = max(
            select(0.0, abs(z_r - z_c), z_r > 0.0),
            select(0.0, abs(z_d - z_c), z_d > 0.0)
        );
        if (j > rad_m * 0.85 && j < rad_m * 5.0) {
            let crease = clamp((j - rad_m * 0.85) / (rad_m * 3.5), 0.0, 1.0);
            ao = ao * (1.0 - 0.20 * crease);
            if (!is_matte) {
                spec_gain = spec_gain + 0.10 * crease;
            }
        }
    }

    // Procedural Studio HDRI Environment Reflection
    let ry = 2.0 * n.z * n.y;
    let rx = 2.0 * n.z * n.x;
    var env = vec3<f32>(0.16, 0.17, 0.20);
    if (ry > 0.0) {
        let softbox = max(0.0, 1.0 - abs(ry - 0.62) * 3.8) * max(0.0, 1.0 - abs(rx - 0.18) * 1.4);
        env = vec3<f32>(0.18 + 0.26 * ry, 0.22 + 0.30 * ry, 0.28 + 0.36 * ry) + vec3<f32>(0.85, 0.88, 0.92) * softbox;
    } else {
        let gf = min(1.0, -ry);
        env = vec3<f32>(0.16, 0.17, 0.20) * (1.0 - 0.55 * gf);
    }

    // Key light + sky hemisphere diffuse
    let diff = max(0.0, dot(n, light_dir)) * shadow;
    let hemi = 0.5 + 0.5 * n.y;
    let diff_col = vec3<f32>(
        0.14 + 0.14 * hemi + 0.94 * diff,
        0.16 + 0.16 * hemi + 0.92 * diff,
        0.20 + 0.19 * hemi + 0.90 * diff
    ) * ao;

    // Specular + Fresnel
    let spec_dot = max(0.0, dot(n, half_vec));
    let spec = pow(spec_dot, 22.0) * spec_gain * shadow;
    let one_m_nz = 1.0 - max(0.0, n.z);
    let fresnel = 0.04 + 0.42 * (one_m_nz * one_m_nz * one_m_nz);
    let env_w = (metallic * 0.42 + fresnel * 0.38) * ao * (0.55 + 0.45 * shadow);

    var hdr = base * diff_col * (1.0 - 0.34 * metallic)
        + mix(vec3<f32>(1.0), base, 0.65) * env * env_w
        + vec3<f32>(1.05, 1.02, 0.98) * spec;

    // Physical blackbody thermal incandescence (950 K .. 3500 K)
    if (temp_k > 950.0) {
        let th = clamp((temp_k - 950.0) / 2200.0, 0.0, 1.0);
        let glow = th * th * 2.4;
        hdr = hdr + vec3<f32>(glow * 1.60, glow * (0.22 + 0.96 * th), glow * max(0.0, (th - 0.40) * 1.45));
    }

    // Subtle vignette tint on dark edges of scene
    if (vig_on) {
        let dv = v_in.uv - vec2<f32>(0.5, 0.5);
        hdr = hdr * clamp(1.0 - dot(dv, dv) * 0.28, 0.82, 1.0);
    }

    let mapped = aces_tonemap(hdr * max(0.3, ru.fx_params.y));
    let srgb = pow(mapped, vec3<f32>(1.0 / 2.2));
    return vec4<f32>(srgb, 1.0);
}
