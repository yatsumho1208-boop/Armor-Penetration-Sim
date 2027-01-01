struct BilateralUniforms {
    // xy = step direction (e.g. (1,0) or (0,1)), z = kernel radius, w = unused
    dir_step: vec4<i32>,
    // x = z_thresh (m), y = sigma_spatial (px), z = unused, w = unused
    params: vec4<f32>,
}

@group(0) @binding(0) var<uniform> bu: BilateralUniforms;
@group(0) @binding(1) var depth_tex: texture_2d<f32>;
@group(0) @binding(2) var albedo_tex: texture_2d<f32>;
@group(0) @binding(3) var attr_tex: texture_2d<f32>;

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

@fragment
fn fs_bilateral(@builtin(position) frag_pos: vec4<f32>) -> @location(0) f32 {
    let dims = vec2<i32>(textureDimensions(depth_tex));
    let coord = clamp(vec2<i32>(frag_pos.xy), vec2<i32>(0), dims - vec2<i32>(1));
    let z_c = textureLoad(depth_tex, coord, 0).r;
    if (z_c <= 0.0) {
        return 0.0;
    }

    let alb_c = textureLoad(albedo_tex, coord, 0);
    let flags_c = u32(clamp(round(alb_c.a * 255.0), 0.0, 255.0));
    if ((flags_c & 128u) == 0u) {
        return 0.0;
    }
    let mat_c = flags_c & 31u;
    let is_spall_c = (flags_c >> 5u) & 1u;
    // Keep flying detached spall shards sharp (do not smear into background armor)
    if (is_spall_c == 1u) {
        return z_c;
    }

    let raw_c = max(0.0, textureLoad(attr_tex, coord, 0).z);
    let cut_c = u32(floor(raw_c * 0.5));
    let dmg_c = clamp(raw_c - f32(cut_c) * 2.0, 0.0, 1.0);

    let step_xy = bu.dir_step.xy;
    let radius = clamp(bu.dir_step.z, 1, 5);
    let z_thresh = max(0.001, bu.params.x);
    let sigma_s = max(0.5, bu.params.y);
    let inv_2s2 = 0.5 / (sigma_s * sigma_s);
    let inv_2z2 = 0.5 / (z_thresh * z_thresh);
    let inv_2z2_seam = 0.5 / (max(0.0005, z_thresh * 0.35) * max(0.0005, z_thresh * 0.35));

    // Minmod 1-px depth slope along step_xy for tangent-plane-compensated smoothing
    let cl = clamp(coord - step_xy, vec2<i32>(0), dims - vec2<i32>(1));
    let cr = clamp(coord + step_xy, vec2<i32>(0), dims - vec2<i32>(1));
    let zl = textureLoad(depth_tex, cl, 0).r;
    let zr = textureLoad(depth_tex, cr, 0).r;
    let fl = u32(clamp(round(textureLoad(albedo_tex, cl, 0).a * 255.0), 0.0, 255.0));
    let fr = u32(clamp(round(textureLoad(albedo_tex, cr, 0).a * 255.0), 0.0, 255.0));
    let cut_l = u32(floor(max(0.0, textureLoad(attr_tex, cl, 0).z) * 0.5));
    let cut_r = u32(floor(max(0.0, textureLoad(attr_tex, cr, 0).z) * 0.5));
    let dl = z_c - zl;
    let dr = zr - z_c;
    let ok_l = zl > 0.0 && (fl & 128u) != 0u && ((fl >> 5u) & 1u) == 0u && (fl & 31u) == mat_c && cut_l == cut_c && abs(dl) < z_thresh * 3.0;
    let ok_r = zr > 0.0 && (fr & 128u) != 0u && ((fr >> 5u) & 1u) == 0u && (fr & 31u) == mat_c && cut_r == cut_c && abs(dr) < z_thresh * 3.0;
    var sz = 0.0;
    if (ok_l && ok_r) {
        sz = select(dr, dl, abs(dl) < abs(dr));
    } else if (ok_l) {
        sz = dl;
    } else if (ok_r) {
        sz = dr;
    }
    sz = clamp(sz, -z_thresh * 2.0, z_thresh * 2.0);

    var sum_wz = z_c;
    var sum_w = 1.0;

    for (var k: i32 = -radius; k <= radius; k = k + 1) {
        if (k == 0) {
            continue;
        }
        let nc = clamp(coord + step_xy * k, vec2<i32>(0), dims - vec2<i32>(1));
        let z_n = textureLoad(depth_tex, nc, 0).r;
        if (z_n <= 0.0) {
            continue;
        }
        let alb_n = textureLoad(albedo_tex, nc, 0);
        let flags_n = u32(clamp(round(alb_n.a * 255.0), 0.0, 255.0));
        if ((flags_n & 128u) == 0u) {
            continue;
        }
        if (((flags_n >> 5u) & 1u) == 1u) {
            continue;
        }
        let raw_n = max(0.0, textureLoad(attr_tex, nc, 0).z);
        let cut_n = u32(floor(raw_n * 0.5));
        let dmg_n = clamp(raw_n - f32(cut_n) * 2.0, 0.0, 1.0);
        // Preserve razor-sharp 90-degree CAD cutaway edges and fracture lips
        if (cut_n != cut_c || abs(dmg_n - dmg_c) > 0.35) {
            continue;
        }
        let mat_n = flags_n & 31u;
        let kf = f32(k);
        let dev = (z_n - z_c) - sz * kf;
        let limit = select(z_thresh, z_thresh * 0.35, mat_n != mat_c);
        if (abs(dev) > limit * 2.2) {
            continue;
        }
        let range_inv = select(inv_2z2, inv_2z2_seam, mat_n != mat_c);
        let w = exp(-(kf * kf) * inv_2s2 - (dev * dev) * range_inv);
        sum_wz = sum_wz + w * z_n;
        sum_w = sum_w + w;
    }

    return sum_wz / max(0.0001, sum_w);
}
