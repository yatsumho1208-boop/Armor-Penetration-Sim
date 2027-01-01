struct PostUniforms {
    // x = bloom_gain, y = cas_strength, z = light_theme (0/1), w = unused
    params: vec4<f32>,
}

@group(0) @binding(0) var<uniform> pu: PostUniforms;
@group(0) @binding(1) var resolve_tex: texture_2d<f32>;
@group(0) @binding(2) var bloom_tex: texture_2d<f32>;
@group(0) @binding(3) var bloom_smp: sampler;
@group(0) @binding(4) var g_depth: texture_2d<f32>;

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
fn fs_post(v_in: QuadOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(resolve_tex));
    let coord = clamp(vec2<i32>(v_in.clip_pos.xy), vec2<i32>(0), dims - vec2<i32>(1));
    var col = textureLoad(resolve_tex, coord, 0).rgb;

    let bloom_gain = pu.params.x;
    let cas_strength = pu.params.y;
    let light_theme = pu.params.z > 0.5;

    // Interior-only Contrast-Adaptive Sharpening (CAS): sharpens machined metal, fins & craters
    // without introducing dark/bright halos around outer silhouettes against the studio sky.
    if (cas_strength > 0.001 && coord.x > 0 && coord.x < dims.x - 1 && coord.y > 0 && coord.y < dims.y - 1) {
        let zc = textureLoad(g_depth, coord, 0).r;
        let zl = textureLoad(g_depth, coord + vec2<i32>(-1, 0), 0).r;
        let zr = textureLoad(g_depth, coord + vec2<i32>( 1, 0), 0).r;
        let zu = textureLoad(g_depth, coord + vec2<i32>(0, -1), 0).r;
        let zd = textureLoad(g_depth, coord + vec2<i32>(0,  1), 0).r;
        if (zc > 0.0 && zl > 0.0 && zr > 0.0 && zu > 0.0 && zd > 0.0) {
            let cl = textureLoad(resolve_tex, coord + vec2<i32>(-1, 0), 0).rgb;
            let cr = textureLoad(resolve_tex, coord + vec2<i32>( 1, 0), 0).rgb;
            let cu = textureLoad(resolve_tex, coord + vec2<i32>(0, -1), 0).rgb;
            let cd = textureLoad(resolve_tex, coord + vec2<i32>(0,  1), 0).rgb;
            let avg4 = (cl + cr + cu + cd) * 0.25;
            col = clamp(col + (col - avg4) * cas_strength, vec3<f32>(0.0), vec3<f32>(1.0));
        }
    }

    // Quarter-res HDR thermal bloom composite (warm amber blend on Light Theme prevents white blowout)
    if (bloom_gain > 0.001) {
        let b = textureSampleLevel(bloom_tex, bloom_smp, v_in.uv, 0.0).rgb;
        if (light_theme) {
            let alpha_b = clamp(b.r * bloom_gain * 0.45, 0.0, 0.55);
            col = mix(col, vec3<f32>(1.0, 0.56, 0.13), alpha_b);
        } else {
            col = clamp(col + b * bloom_gain, vec3<f32>(0.0), vec3<f32>(1.0));
        }
    }

    return vec4<f32>(col, 1.0);
}
