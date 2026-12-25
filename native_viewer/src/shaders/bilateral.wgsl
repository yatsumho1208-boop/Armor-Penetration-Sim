struct BilateralUniforms {
    // xy = step direction (e.g. (1,0) or (0,1)), z = kernel radius, w = unused
    dir_step: vec4<i32>,
    // x = z_thresh (m), y = sigma_spatial (px), z = unused, w = unused
    params: vec4<f32>,
}

@group(0) @binding(0) var<uniform> bu: BilateralUniforms;
@group(0) @binding(1) var depth_tex: texture_2d<f32>;
@group(0) @binding(2) var albedo_tex: texture_2d<f32>;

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

    let step_xy = bu.dir_step.xy;
    let radius = clamp(bu.dir_step.z, 1, 5);
    let z_thresh = max(0.001, bu.params.x);
    let sigma_s = max(0.5, bu.params.y);
    let inv_2s2 = 0.5 / (sigma_s * sigma_s);
    let inv_2z2 = 0.5 / (z_thresh * z_thresh);
    let inv_2z2_seam = 0.5 / (max(0.0005, z_thresh * 0.35) * max(0.0005, z_thresh * 0.35));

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
        let mat_n = flags_n & 31u;
        let dz = z_n - z_c;
        let limit = select(z_thresh, z_thresh * 0.35, mat_n != mat_c);
        if (abs(dz) > limit * 2.2) {
            continue;
        }
        let kf = f32(k);
        let range_inv = select(inv_2z2, inv_2z2_seam, mat_n != mat_c);
        let w = exp(-(kf * kf) * inv_2s2 - (dz * dz) * range_inv);
        sum_wz = sum_wz + w * z_n;
        sum_w = sum_w + w;
    }

    return sum_wz / max(0.0001, sum_w);
}
