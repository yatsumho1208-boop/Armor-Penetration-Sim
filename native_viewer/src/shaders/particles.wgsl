struct Uniforms {
    view_proj: mat4x4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    cam_fwd: vec4<f32>,
    slice_min: vec4<f32>,
    slice_max: vec4<f32>,
    domain_center: vec4<f32>,
    // params.x = point_radius_m, params.y = spall_scale, params.z = hide_he (0/1), params.w = pass_mode (0=opaque, 1=translucent)
    params: vec4<f32>,
    // extra.x = lod_stride (u32 bits), extra.y = slice_mode (0=box,1=quarter,2=slab), extra.z = slab_half_m, extra.w = light_theme
    extra: vec4<u32>,
    mat_vis_mask: u32,
    particle_count: u32,
    _pad0: u32,
    _pad1: u32,
}

struct ParticleGpu {
    pos: vec3<f32>,
    mat_id: u32,
    color_alpha: vec4<f32>,
    // p_meta.x = temp_k, p_meta.y = damage, p_meta.z = is_proj, p_meta.w = radius_mul
    p_meta: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> particles: array<ParticleGpu>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) v_meta: vec4<f32>,
}

const QUAD: array<vec2<f32>, 6> = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0,  1.0),
);

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VsOut {
    var out: VsOut;
    let stride = max(1u, u.extra.x);
    let pid = iid * stride;
    if (pid >= u.particle_count) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.uv = vec2<f32>(0.0);
        out.color = vec4<f32>(0.0);
        out.v_meta = vec4<f32>(0.0);
        return out;
    }

    let p = particles[pid];
    let pass_mode = u32(u.params.w + 0.5);
    let is_trans = p.color_alpha.a < 0.99;

    // 2-pass opaque/translucent separation
    if ((pass_mode == 0u && is_trans) || (pass_mode == 1u && !is_trans)) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.uv = vec2<f32>(0.0);
        out.color = vec4<f32>(0.0);
        out.v_meta = vec4<f32>(0.0);
        return out;
    }

    // Per-material visibility bitmask & optional HE hiding
    if (p.mat_id < 32u && ((u.mat_vis_mask & (1u << p.mat_id)) == 0u)) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.uv = vec2<f32>(0.0);
        out.color = vec4<f32>(0.0);
        out.v_meta = vec4<f32>(0.0);
        return out;
    }
    if (u.params.z > 0.5 && p.mat_id == 3u) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.uv = vec2<f32>(0.0);
        out.color = vec4<f32>(0.0);
        out.v_meta = vec4<f32>(0.0);
        return out;
    }

    // Cross-section slicing
    let pos = p.pos;
    if (pos.x < u.slice_min.x || pos.x > u.slice_max.x ||
        pos.y < u.slice_min.y || pos.y > u.slice_max.y ||
        pos.z < u.slice_min.z || pos.z > u.slice_max.z) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.uv = vec2<f32>(0.0);
        out.color = vec4<f32>(0.0);
        out.v_meta = vec4<f32>(0.0);
        return out;
    }
    // Optional quarter cutaway (mode 1)
    if (u.extra.y == 1u && pos.y > u.domain_center.y && pos.z > u.domain_center.z) {
        out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.uv = vec2<f32>(0.0);
        out.color = vec4<f32>(0.0);
        out.v_meta = vec4<f32>(0.0);
        return out;
    }

    let dmg = p.p_meta.y;
    var r_mul = p.p_meta.w;
    if (dmg >= 0.85 && p.p_meta.z < 0.5) {
        r_mul = r_mul * u.params.y;
    }
    let rad = u.params.x * r_mul * select(1.0, min(1.35, sqrt(f32(stride))), stride > 1u);
    var quad = QUAD;
    let corner = quad[vid];
    let world = pos + (u.cam_right.xyz * corner.x + u.cam_up.xyz * corner.y) * rad;

    out.clip_pos = u.view_proj * vec4<f32>(world, 1.0);
    out.uv = corner;
    out.color = p.color_alpha;
    out.v_meta = p.p_meta;
    return out;
}

@fragment
fn fs_main(v_in: VsOut) -> @location(0) vec4<f32> {
    let r2 = dot(v_in.uv, v_in.uv);
    if (r2 > 1.0) {
        discard;
    }
    let nz = sqrt(max(0.0, 1.0 - r2));
    // View-space spherical normal
    let n = normalize(vec3<f32>(v_in.uv.x, v_in.uv.y, nz));
    let light_dir = normalize(vec3<f32>(0.45, 0.72, 0.53));
    let view_dir = vec3<f32>(0.0, 0.0, 1.0);
    let half_vec = normalize(light_dir + view_dir);

    let ndl = max(0.0, dot(n, light_dir));
    let fill = max(0.0, dot(n, normalize(vec3<f32>(-0.55, -0.25, 0.35)))) * 0.28;
    let spec = pow(max(0.0, dot(n, half_vec)), 28.0) * 0.38;
    let fresnel = pow(1.0 - nz, 3.0);

    let base = v_in.color.rgb;
    var lit = base * (0.28 + 0.78 * ndl + fill) + vec3<f32>(spec);

    // Subtle emissive thermal glow for hot particles
    let temp_k = v_in.v_meta.x;
    if (temp_k > 850.0) {
        let glow = clamp((temp_k - 850.0) / 2400.0, 0.0, 1.0);
        let ember = mix(vec3<f32>(1.0, 0.30, 0.05), vec3<f32>(1.0, 0.92, 0.65), glow);
        lit = mix(lit, ember, glow * 0.75);
    }

    var alpha = v_in.color.a;
    if (alpha < 0.99) {
        // Glass/gel/water edge Fresnel highlight
        lit = lit + vec3<f32>(0.65, 0.85, 1.0) * fresnel * 0.35;
        alpha = clamp(alpha + fresnel * 0.28, 0.12, 0.88);
    }

    return vec4<f32>(lit, alpha);
}
