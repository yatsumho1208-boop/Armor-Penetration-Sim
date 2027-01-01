struct ResolveUniforms {
    // x = width, y = height, z = tan_half_fov, w = aspect
    size_info: vec4<f32>,
    // x = point_radius_m, y = exposure, z = smooth_on (0/1), w = cinema_on (0/1)
    fx_params: vec4<f32>,
    // x = fx_shadows (0/1), y = fx_vignette (0/1), z = light_theme (0/1), w = is_material_mode (0/1)
    fx_flags: vec4<u32>,
    // x = cad_cutaway (0/1), y = studio_floor (0/1), z = normal_radius (1..3), w = unused
    extra_flags: vec4<u32>,
    // x = rim_strength, y = key_yaw_rad, z = floor_y, w = unused
    light_params: vec4<f32>,
    // Camera basis for exact world-position reconstruction (0 extra VRAM) & CAD cutaway normal projection
    cam_pos: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    cam_fwd: vec4<f32>,
    // xyz = domain center, w = domain horizontal radius
    domain_center: vec4<f32>,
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

fn unpack_cut_dmg(raw_z: f32) -> vec2<f32> {
    let r = max(0.0, raw_z);
    let cut_f = floor(r * 0.5);
    let dmg = clamp(r - cut_f * 2.0, 0.0, 1.0);
    return vec2<f32>(cut_f, dmg);
}

fn hash3_grain(wp: vec3<f32>) -> f32 {
    let q = wp * 190.0;
    let h = sin(dot(q, vec3<f32>(12.9898, 78.233, 37.719))) * 43758.5453;
    return fract(h) * 2.0 - 1.0;
}

fn studio_bg(uv: vec2<f32>, view_ray: vec3<f32>, light_mode: u32, cinema_on: bool, vignette_on: bool, floor_on: bool) -> vec3<f32> {
    var col = vec3<f32>(0.0);
    if (light_mode == 1u) {
        let top = vec3<f32>(0.74, 0.84, 0.94);
        let bot = vec3<f32>(0.88, 0.93, 0.98);
        col = mix(top, bot, uv.y);
    } else {
        let top = vec3<f32>(0.035, 0.055, 0.105);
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
    // Optional soft studio floor plane + radial contact shadow under domain center
    if (floor_on && view_ray.y < -0.002) {
        let t = (ru.light_params.z - ru.cam_pos.y) / view_ray.y;
        if (t > 0.0 && t < 30.0) {
            let hit = ru.cam_pos.xyz + view_ray * t;
            let rel = hit.xz - ru.domain_center.xz;
            let dist = length(rel);
            let dom_r = max(0.8, ru.domain_center.w);
            let d_n = dist / (dom_r * 2.8);
            let fade = exp(-(d_n * d_n));
            if (fade > 0.005) {
                let grid_x = abs(fract(hit.x * 5.0 + 0.5) - 0.5);
                let grid_z = abs(fract(hit.z * 5.0 + 0.5) - 0.5);
                let line = select(0.0, 1.0, min(grid_x, grid_z) < 0.015);
                let shadow = exp(-dot(rel, rel) / (dom_r * dom_r * 0.62));
                if (light_mode == 1u) {
                    var fcol = vec3<f32>(0.80, 0.85, 0.90) * (1.0 - 0.06 * line);
                    fcol = fcol * (1.0 - 0.24 * shadow);
                    col = mix(col, fcol, fade * 0.65);
                } else {
                    var fcol = vec3<f32>(0.085, 0.115, 0.175) + vec3<f32>(0.03, 0.05, 0.08) * line;
                    fcol = fcol * (1.0 - 0.52 * shadow);
                    col = mix(col, fcol, fade * 0.72);
                }
            }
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

fn cut_world_normal(cut_code: u32) -> vec3<f32> {
    if (cut_code == 1u) { return vec3<f32>( 1.0, 0.0, 0.0); }
    if (cut_code == 2u) { return vec3<f32>(-1.0, 0.0, 0.0); }
    if (cut_code == 3u) { return vec3<f32>( 0.0, 1.0, 0.0); }
    if (cut_code == 4u) { return vec3<f32>( 0.0,-1.0, 0.0); }
    if (cut_code == 5u) { return vec3<f32>( 0.0, 0.0, 1.0); }
    return vec3<f32>(0.0, 0.0, -1.0);
}

// Zoom-adaptive weighted least-squares plane-fit 3D surface normals (matches Python V9.15 Pass 4a)
fn compute_smooth_normal(
    coord: vec2<i32>,
    dims: vec2<i32>,
    z_c: f32,
    mat_c: u32,
    cut_c: u32,
    attr_c: vec4<f32>,
) -> vec3<f32> {
    let nz_sph = sqrt(max(0.0, 1.0 - min(1.0, attr_c.x * attr_c.x + attr_c.y * attr_c.y)));
    let n_sph = normalize(vec3<f32>(attr_c.x, attr_c.y, nz_sph));

    let p_rad = clamp(i32(ru.extra_flags.z), 1, 3);
    let max_jump = max(0.014, ru.fx_params.x * 6.5);
    let slope_lim = max_jump * 2.5;

    // Local 1-px minmod slopes in (fx=kx, fy=-ky) coordinates so steep grazing slopes stay smooth
    let cl = clamp(coord + vec2<i32>(-1, 0), vec2<i32>(0), dims - vec2<i32>(1));
    let cr = clamp(coord + vec2<i32>( 1, 0), vec2<i32>(0), dims - vec2<i32>(1));
    let cu = clamp(coord + vec2<i32>(0, -1), vec2<i32>(0), dims - vec2<i32>(1));
    let cd = clamp(coord + vec2<i32>(0,  1), vec2<i32>(0), dims - vec2<i32>(1));
    let zl = textureLoad(g_depth, cl, 0).r;
    let zr = textureLoad(g_depth, cr, 0).r;
    let zu = textureLoad(g_depth, cu, 0).r;
    let zd = textureLoad(g_depth, cd, 0).r;
    let fl = u32(clamp(round(textureLoad(g_albedo, cl, 0).a * 255.0), 0.0, 255.0));
    let fr = u32(clamp(round(textureLoad(g_albedo, cr, 0).a * 255.0), 0.0, 255.0));
    let fu = u32(clamp(round(textureLoad(g_albedo, cu, 0).a * 255.0), 0.0, 255.0));
    let fd = u32(clamp(round(textureLoad(g_albedo, cd, 0).a * 255.0), 0.0, 255.0));
    let dl = z_c - zl;
    let dr = zr - z_c;
    let du = zu - z_c;
    let dd = z_c - zd;
    let ok_l = zl > 0.0 && (fl & 128u) != 0u && ((fl >> 5u) & 1u) == 0u && (fl & 31u) == mat_c && u32(unpack_cut_dmg(textureLoad(g_attr, cl, 0).z).x) == cut_c && abs(dl) < slope_lim;
    let ok_r = zr > 0.0 && (fr & 128u) != 0u && ((fr >> 5u) & 1u) == 0u && (fr & 31u) == mat_c && u32(unpack_cut_dmg(textureLoad(g_attr, cr, 0).z).x) == cut_c && abs(dr) < slope_lim;
    let ok_u = zu > 0.0 && (fu & 128u) != 0u && ((fu >> 5u) & 1u) == 0u && (fu & 31u) == mat_c && u32(unpack_cut_dmg(textureLoad(g_attr, cu, 0).z).x) == cut_c && abs(du) < slope_lim;
    let ok_d = zd > 0.0 && (fd & 128u) != 0u && ((fd >> 5u) & 1u) == 0u && (fd & 31u) == mat_c && u32(unpack_cut_dmg(textureLoad(g_attr, cd, 0).z).x) == cut_c && abs(dd) < slope_lim;
    var sz_x = 0.0;
    if (ok_l && ok_r) { sz_x = select(dr, dl, abs(dl) < abs(dr)); }
    else if (ok_l) { sz_x = dl; }
    else if (ok_r) { sz_x = dr; }
    var sz_y = 0.0;
    if (ok_u && ok_d) { sz_y = select(dd, du, abs(du) < abs(dd)); }
    else if (ok_u) { sz_y = du; }
    else if (ok_d) { sz_y = dd; }

    var s_xx = 0.0;
    var s_yy = 0.0;
    var s_xz = 0.0;
    var s_yz = 0.0;

    for (var ky: i32 = -3; ky <= 3; ky = ky + 1) {
        if (abs(ky) > p_rad) { continue; }
        let fy = f32(-ky);
        for (var kx: i32 = -3; kx <= 3; kx = kx + 1) {
            if (abs(kx) > p_rad || (kx == 0 && ky == 0)) { continue; }
            let nc = clamp(coord + vec2<i32>(kx, ky), vec2<i32>(0), dims - vec2<i32>(1));
            let zn = textureLoad(g_depth, nc, 0).r;
            if (zn <= 0.0) { continue; }
            let fx = f32(kx);
            let dz = zn - z_c;
            let dev = dz - (sz_x * fx + sz_y * fy);
            if (abs(dev) >= max_jump) { continue; }
            let alb_n = textureLoad(g_albedo, nc, 0);
            let fn_u = u32(clamp(round(alb_n.a * 255.0), 0.0, 255.0));
            if ((fn_u & 128u) == 0u || ((fn_u >> 5u) & 1u) == 1u) { continue; }
            if ((fn_u & 31u) != mat_c) { continue; }
            let attr_n = textureLoad(g_attr, nc, 0);
            let cut_n = u32(unpack_cut_dmg(attr_n.z).x);
            if (cut_n != cut_c) { continue; }

            let w = 1.0 / (1.0 + 0.22 * (fx * fx + fy * fy));
            s_xx = s_xx + w * fx * fx;
            s_yy = s_yy + w * fy * fy;
            s_xz = s_xz + w * fx * dz;
            s_yz = s_yz + w * fy * dz;
        }
    }

    if (s_xx < 1e-4 && s_yy < 1e-4) {
        return n_sph;
    }
    let dx_m = (2.0 * z_c * ru.size_info.z * ru.size_info.w) / max(1.0, ru.size_info.x);
    let dy_m = (2.0 * z_c * ru.size_info.z) / max(1.0, ru.size_info.y);
    let dz_dx = select(0.0, s_xz / s_xx, s_xx > 1e-4);
    let dz_dy = select(0.0, s_yz / s_yy, s_yy > 1e-4);
    // Note: depth_lin increases AWAY from camera, so negate slopes to match right-handed camera normal
    let tx = vec3<f32>(dx_m, 0.0, -dz_dx);
    let ty = vec3<f32>(0.0, dy_m, -dz_dy);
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
    let cad_on = ru.extra_flags.x == 1u;
    let floor_on = ru.extra_flags.y == 1u;
    let rad_m = max(0.002, ru.fx_params.x);

    let ndc_x = v_in.uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - v_in.uv.y * 2.0;
    let view_ray = ru.cam_fwd.xyz
        + ru.cam_right.xyz * (ndc_x * ru.size_info.z * ru.size_info.w)
        + ru.cam_up.xyz * (ndc_y * ru.size_info.z);

    var z_c = textureLoad(g_depth, coord, 0).r;
    var alb_c = textureLoad(g_albedo, coord, 0);
    var attr_c = textureLoad(g_attr, coord, 0);
    var flags_c = u32(clamp(round(alb_c.a * 255.0), 0.0, 255.0));

    // Inline GPU pinhole closing: bridges 1-2 px gaps between intact non-spall solid pixels
    if (smooth_on && (z_c <= 0.0 || (flags_c & 128u) == 0u)) {
        let gap_max = max(0.012, rad_m * 4.5);
        var pairs = array<vec2<i32>, 4>(
            vec2<i32>(1, 0), vec2<i32>(0, 1), vec2<i32>(2, 0), vec2<i32>(0, 2)
        );
        for (var pi: i32 = 0; pi < 4; pi = pi + 1) {
            let d = pairs[pi];
            let c1 = clamp(coord - d, vec2<i32>(0), dims - vec2<i32>(1));
            let c2 = clamp(coord + d, vec2<i32>(0), dims - vec2<i32>(1));
            let z1 = textureLoad(g_depth, c1, 0).r;
            let z2 = textureLoad(g_depth, c2, 0).r;
            if (z1 > 0.0 && z2 > 0.0 && abs(z1 - z2) < gap_max) {
                let a1 = textureLoad(g_albedo, c1, 0);
                let a2 = textureLoad(g_albedo, c2, 0);
                let f1 = u32(clamp(round(a1.a * 255.0), 0.0, 255.0));
                let f2 = u32(clamp(round(a2.a * 255.0), 0.0, 255.0));
                if ((f1 & 128u) != 0u && (f2 & 128u) != 0u && ((f1 >> 5u) & 1u) == 0u && ((f2 >> 5u) & 1u) == 0u) {
                    let t1 = textureLoad(g_attr, c1, 0);
                    let t2 = textureLoad(g_attr, c2, 0);
                    let d1 = unpack_cut_dmg(t1.z).y;
                    let d2 = unpack_cut_dmg(t2.z).y;
                    if (d1 < 0.85 && d2 < 0.85) {
                        z_c = (z1 + z2) * 0.5;
                        alb_c = vec4<f32>((a1.rgb + a2.rgb) * 0.5, a1.a);
                        attr_c = (t1 + t2) * 0.5;
                        flags_c = f1;
                        break;
                    }
                }
            }
        }
    }

    if (z_c <= 0.0 || (flags_c & 128u) == 0u) {
        return vec4<f32>(studio_bg(v_in.uv, normalize(view_ray), light_mode, cinema_on, vig_on, floor_on), 1.0);
    }

    let mat_id = flags_c & 31u;
    let is_spall = (flags_c >> 5u) & 1u;
    let cd = unpack_cut_dmg(attr_c.z);
    let cut_code = u32(cd.x);
    let dmg = cd.y;
    let temp_k = attr_c.w * 4000.0;
    let world_pos = ru.cam_pos.xyz + view_ray * z_c;

    let nz_sph = sqrt(max(0.0, 1.0 - min(1.0, attr_c.x * attr_c.x + attr_c.y * attr_c.y)));
    var n = normalize(vec3<f32>(attr_c.x, attr_c.y, nz_sph));
    let on_cut = cad_on && cut_code > 0u;
    if (on_cut) {
        let wn = cut_world_normal(cut_code);
        var cn = vec3<f32>(dot(wn, ru.cam_right.xyz), dot(wn, ru.cam_up.xyz), -dot(wn, ru.cam_fwd.xyz));
        let clen = length(cn);
        if (clen > 1e-5) {
            cn = cn / clen;
            if (cn.z < 0.0) { cn = -cn; }
            n = cn;
        }
    } else if (smooth_on && is_spall == 0u) {
        n = compute_smooth_normal(coord, dims, z_c, mat_id, cut_code, attr_c);
    }

    // Rotate key light azimuth around Y by interactive key_yaw_rad (default 32°)
    let cy = cos(ru.light_params.y);
    let sy = sin(ru.light_params.y);
    let lx0 = 0.40;
    let lz0 = 0.67;
    let light_dir = normalize(vec3<f32>(lx0 * cy + lz0 * sy, 0.62, -lx0 * sy + lz0 * cy));
    let fill_dir = normalize(vec3<f32>(-0.62, -0.22, 0.42));
    let rim_dir = normalize(vec3<f32>(-0.52, 0.56, -0.64));
    let view_dir = vec3<f32>(0.0, 0.0, 1.0);
    let half_vec = normalize(light_dir + view_dir);

    // Non-cinema fast studio lighting path
    if (!cinema_on) {
        let ndl = max(0.0, dot(n, light_dir));
        let fill = max(0.0, dot(n, fill_dir)) * 0.25;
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

        // 10-step screen-space directional cast shadow along key light
        var occ_sh = 0.0;
        let sh_step_z = rad_m * 1.1;
        let sh_bias = rad_m * 1.2;
        for (var s: i32 = 1; s <= 10; s = s + 1) {
            let sf = f32(s);
            let dist_px = sf * 3.5;
            let sc = coord + vec2<i32>(i32(round(light_dir.x * dist_px)), i32(round(-light_dir.y * dist_px)));
            if (sc.x < 1 || sc.x >= dims.x - 1 || sc.y < 1 || sc.y >= dims.y - 1) {
                break;
            }
            let z_hit = textureLoad(g_depth, sc, 0).r;
            if (z_hit > 0.0) {
                let z_ray = z_c - sh_bias - sf * sh_step_z;
                if (z_hit < z_ray && z_hit > z_ray - rad_m * 16.0) {
                    occ_sh = max(occ_sh, 1.0 - 0.06 * sf);
                }
            }
        }
        shadow = 1.0 - 0.58 * occ_sh;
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

    // World-locked 3D steel micro-grain (ZERO screen-space static shimmer when orbiting!)
    if (is_mat_mode && !is_water && !is_crystal) {
        let g_val = hash3_grain(world_pos);
        let grain_amp = select(select(0.055, 0.038, is_matte), 0.080, is_mineral);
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

    // Machined CAD cutaway rim bevel outline & brushed satin sheen
    if (on_cut) {
        var cut_edge = false;
        var offs = array<vec2<i32>, 4>(
            vec2<i32>(-1, 0), vec2<i32>(1, 0), vec2<i32>(0, -1), vec2<i32>(0, 1)
        );
        for (var ei: i32 = 0; ei < 4; ei = ei + 1) {
            let ec = clamp(coord + offs[ei], vec2<i32>(0), dims - vec2<i32>(1));
            let ez = textureLoad(g_depth, ec, 0).r;
            if (ez > 0.0) {
                let ecut = u32(unpack_cut_dmg(textureLoad(g_attr, ec, 0).z).x);
                if (ecut != cut_code) {
                    cut_edge = true;
                }
            }
        }
        if (cut_edge) {
            ao = ao * 0.72;
        }
        let brush = 1.0 + 0.025 * sin((world_pos.x + world_pos.y) * 420.0);
        let lift = select(1.06, 1.0, is_matte);
        base = base * (brush * lift);
    }

    // Crease bevel accent from local depth jump
    if (smooth_on && is_spall == 0u && !is_water && !on_cut) {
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

    // 3-Point Studio Diffuse: Key (shadowed) + Cool Fill + Hemisphere
    let diff = max(0.0, dot(n, light_dir)) * shadow;
    let fill_l = max(0.0, dot(n, fill_dir)) * 0.22;
    let hemi = 0.5 + 0.5 * n.y;
    let diff_col = vec3<f32>(
        0.13 + 0.13 * hemi + 0.92 * diff + fill_l * 0.85,
        0.15 + 0.15 * hemi + 0.90 * diff + fill_l * 0.95,
        0.19 + 0.18 * hemi + 0.88 * diff + fill_l * 1.12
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

    // 3-Point Grazing Rim Backlight (halved on Light Theme to prevent highlight blowout)
    let rim_w = ru.light_params.x * select(1.0, 0.50, light_mode == 1u);
    if (rim_w > 0.001 && !on_cut) {
        let rim_nd = max(0.0, dot(n, rim_dir));
        let rim_f = one_m_nz * one_m_nz * sqrt(max(0.0, one_m_nz));
        let rim_val = rim_f * (0.35 + 0.65 * rim_nd) * rim_w * ao;
        let rim_tint = select(vec3<f32>(0.76, 0.88, 1.0), vec3<f32>(0.94, 0.96, 1.0), light_mode == 1u);
        hdr = hdr + rim_tint * rim_val;
    }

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
