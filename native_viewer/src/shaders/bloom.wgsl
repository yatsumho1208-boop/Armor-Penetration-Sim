struct BloomUniforms {
    // xy = blur direction texel step, z = composite gain, w = unused
    dir_and_gain: vec4<f32>,
}

@group(0) @binding(0) var<uniform> blm: BloomUniforms;

// Extract layout (used by fs_extract)
@group(1) @binding(0) var g_attr: texture_2d<f32>;
@group(1) @binding(1) var g_albedo: texture_2d<f32>;

// Sample layout (used by fs_blur and fs_composite)
@group(2) @binding(0) var src_tex: texture_2d<f32>;
@group(2) @binding(1) var src_smp: sampler;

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
fn fs_extract(v_in: QuadOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(g_attr));
    let base = vec2<i32>(v_in.clip_pos.xy) * 4;
    var best = vec3<f32>(0.0);

    for (var oy: i32 = 0; oy < 4; oy = oy + 2) {
        for (var ox: i32 = 0; ox < 4; ox = ox + 2) {
            let c = clamp(base + vec2<i32>(ox, oy), vec2<i32>(0), dims - vec2<i32>(1));
            let alb = textureLoad(g_albedo, c, 0);
            let flags = u32(clamp(round(alb.a * 255.0), 0.0, 255.0));
            if ((flags & 128u) == 0u) {
                continue;
            }
            let attr = textureLoad(g_attr, c, 0);
            let temp_k = attr.w * 4000.0;
            if (temp_k > 1250.0) {
                let th = clamp((temp_k - 1250.0) / 1950.0, 0.0, 1.0);
                let g = th * th * 1.45;
                let em = vec3<f32>(g * 1.55, g * (0.28 + 0.88 * th), g * max(0.0, (th - 0.35) * 1.35));
                best = max(best, em);
            }
        }
    }
    return vec4<f32>(best, 1.0);
}

@fragment
fn fs_blur(v_in: QuadOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(src_tex));
    let texel = blm.dir_and_gain.xy / max(vec2<f32>(1.0), dims);
    let c0 = textureSample(src_tex, src_smp, v_in.uv).rgb * 0.40;
    let c1 = (textureSample(src_tex, src_smp, v_in.uv + texel * 1.0).rgb
            + textureSample(src_tex, src_smp, v_in.uv - texel * 1.0).rgb) * 0.24;
    let c2 = (textureSample(src_tex, src_smp, v_in.uv + texel * 2.0).rgb
            + textureSample(src_tex, src_smp, v_in.uv - texel * 2.0).rgb) * 0.06;
    return vec4<f32>(c0 + c1 + c2, 1.0);
}

@fragment
fn fs_composite(v_in: QuadOut) -> @location(0) vec4<f32> {
    let b = textureSample(src_tex, src_smp, v_in.uv).rgb;
    return vec4<f32>(b * blm.dir_and_gain.z, 1.0);
}
