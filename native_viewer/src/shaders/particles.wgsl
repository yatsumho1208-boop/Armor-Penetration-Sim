struct Uniforms {
    view_proj: mat4x4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    cam_fwd: vec4<f32>,
    // xyz = eye position, w = z_near (0.02)
    cam_pos: vec4<f32>,
    // x = z_far (50.0), y = tan_half_fov, z = armor_r_scale, w = proj_r_scale
    proj_info: vec4<f32>,
    slice_min: vec4<f32>,
    slice_max: vec4<f32>,
    domain_center: vec4<f32>,
    // params.x = point_radius_m, params.y = spall_scale, params.z = hide_he (0/1), params.w = pass_mode (0=opaque, 1=translucent)
    params: vec4<f32>,
    // extra.x = lod_stride, extra.y = slice_mode (0=box,1=quarter), extra.z = hide_spall_dust (0/1), extra.w = is_material_mode (0/1)
    extra: vec4<u32>,
    mat_vis_mask: u32,
    particle_count: u32,
    _pad0: u32,
    _pad1: u32,
    // Live RGB overrides per material ID (0..31) applied zero-upload in Material mode
    mat_colors: array<vec4<f32>, 32>,
}

struct ParticleGpu {
    px: f32,
    py: f32,
    pz: f32,
    // Packed little-endian RGBA8 normalized [0..1]
    rgba8: u32,
    // Bits 0..8 = mat_id, bit 8 = is_proj, bits 16..24 = damage u8
    flags: u32,
    temp_k: f32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> particles: array<ParticleGpu>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    // v_meta = (temp_k, dmg, z_center, rad_m)
    @location(2) v_meta: vec4<f32>,
    // v_flags packed u8: bits 0..5 = mat_id, bit 5 = is_spall, bit 6 = is_proj, bit 7 = valid (128)
    @location(3) @interpolate(flat) v_flags: u32,
}

struct GbufOut {
    @location(0) albedo: vec4<f32>,
    @location(1) depth_lin: f32,
    @location(2) attr: vec4<f32>,
    @builtin(frag_depth) depth_hw: f32,
}

const QUAD: array<vec2<f32>, 6> = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0,  1.0),
);

fn cull_vert() -> VsOut {
    var o: VsOut;
    o.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    o.uv = vec2<f32>(0.0);
    o.color = vec4<f32>(0.0);
    o.v_meta = vec4<f32>(0.0);
    o.v_flags = 0u;
    return o;
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VsOut {
    let stride = max(1u, u.extra.x);
    let pid = iid * stride;
    if (pid >= u.particle_count) {
        return cull_vert();
    }

    let p = particles[pid];
    let pass_mode = u32(u.params.w + 0.5);
    let color_alpha = unpack4x8unorm(p.rgba8);
    let mat_id = p.flags & 0xFFu;
    let is_proj_u = (p.flags >> 8u) & 1u;
    let is_proj = f32(is_proj_u);
    let dmg = f32((p.flags >> 16u) & 0xFFu) * (1.0 / 255.0);
    let is_trans = color_alpha.a < 0.99;

    // 2-pass opaque/translucent separation
    if ((pass_mode == 0u && is_trans) || (pass_mode == 1u && !is_trans)) {
        return cull_vert();
    }

    // Per-material visibility bitmask & optional HE hiding
    if (mat_id < 32u && ((u.mat_vis_mask & (1u << mat_id)) == 0u)) {
        return cull_vert();
    }
    if (u.params.z > 0.5 && mat_id == 3u) {
        return cull_vert();
    }

    // Optional pulverized spall dust filter (keep solid chunks & projectiles)
    if (u.extra.z == 1u && dmg >= 0.92 && is_proj < 0.5) {
        return cull_vert();
    }

    // Cross-section slicing
    let pos = vec3<f32>(p.px, p.py, p.pz);
    if (pos.x < u.slice_min.x || pos.x > u.slice_max.x ||
        pos.y < u.slice_min.y || pos.y > u.slice_max.y ||
        pos.z < u.slice_min.z || pos.z > u.slice_max.z) {
        return cull_vert();
    }
    // Optional quarter cutaway (mode 1)
    if (u.extra.y == 1u && pos.y > u.domain_center.y && pos.z > u.domain_center.z) {
        return cull_vert();
    }

    let is_spall = select(0u, 1u, dmg >= 0.85 && is_proj < 0.5);
    var r_mul = select(u.proj_info.z, u.proj_info.w * 1.15, is_proj > 0.5);
    if (is_spall == 1u) {
        r_mul = r_mul * u.params.y;
    }
    let rad_base = u.params.x * r_mul * select(1.0, min(1.35, sqrt(f32(stride))), stride > 1u);
    let rad = select(rad_base, rad_base * 1.85, pass_mode == 1u && mat_id == 3u);
    let z_center = max(u.cam_pos.w + 0.001, dot(pos - u.cam_pos.xyz, u.cam_fwd.xyz));

    // V9.15 CAD Flat Cutaway Plane Tagging (packed into g_attr.z as dmg + cut_code * 2.0)
    var cut_code: u32 = 0u;
    if (pass_mode == 0u && dmg < 0.85 && mat_id != 3u) {
        let dom_sz = u.domain_center.xyz * 2.0;
        let slab_tol = max(0.0045, rad_base * 1.45);
        if (u.extra.y == 1u) {
            if (abs(pos.z - u.domain_center.z) <= slab_tol && pos.y >= u.domain_center.y - slab_tol) {
                cut_code = 5u; // +Z face
            } else if (abs(pos.y - u.domain_center.y) <= slab_tol && pos.z >= u.domain_center.z - slab_tol) {
                cut_code = 3u; // +Y face
            }
        } else {
            if (u.slice_max.x < dom_sz.x - 0.002 && abs(pos.x - u.slice_max.x) <= slab_tol) {
                cut_code = 1u; // +X
            } else if (u.slice_min.x > 0.002 && abs(pos.x - u.slice_min.x) <= slab_tol) {
                cut_code = 2u; // -X
            } else if (u.slice_max.y < dom_sz.y - 0.002 && abs(pos.y - u.slice_max.y) <= slab_tol) {
                cut_code = 3u; // +Y
            } else if (u.slice_min.y > 0.002 && abs(pos.y - u.slice_min.y) <= slab_tol) {
                cut_code = 4u; // -Y
            } else if (u.slice_max.z < dom_sz.z - 0.002 && abs(pos.z - u.slice_max.z) <= slab_tol) {
                cut_code = 5u; // +Z
            } else if (u.slice_min.z > 0.002 && abs(pos.z - u.slice_min.z) <= slab_tol) {
                cut_code = 6u; // -Z
            }
        }
    }
    let dmg_packed = dmg + f32(cut_code) * 2.0;

    var quad = QUAD;
    let corner = quad[vid];
    let world = pos + (u.cam_right.xyz * corner.x + u.cam_up.xyz * corner.y) * rad;

    var o: VsOut;
    let base_rgb = select(color_alpha.rgb, u.mat_colors[min(31u, mat_id)].rgb, u.extra.w == 1u);
    o.clip_pos = u.view_proj * vec4<f32>(world, 1.0);
    o.uv = corner;
    o.color = vec4<f32>(base_rgb, color_alpha.a);
    o.v_meta = vec4<f32>(p.temp_k, dmg_packed, z_center, rad);
    o.v_flags = (mat_id & 31u) | (is_spall << 5u) | (is_proj_u << 6u) | 128u;
    return o;
}

@fragment
fn fs_gbuffer(v_in: VsOut) -> GbufOut {
    let r2 = dot(v_in.uv, v_in.uv);
    if (r2 > 1.0) {
        discard;
    }
    let nz = sqrt(max(0.0, 1.0 - r2));
    let z_near = u.cam_pos.w;
    let z_far = u.proj_info.x;
    let z_surf = max(z_near + 0.0005, v_in.v_meta.z - nz * v_in.v_meta.w);
    let frag_d = clamp((z_far / (z_far - z_near)) * (1.0 - z_near / z_surf), 0.00001, 0.99999);

    var g: GbufOut;
    g.albedo = vec4<f32>(v_in.color.rgb, f32(v_in.v_flags) * (1.0 / 255.0));
    g.depth_lin = z_surf;
    g.attr = vec4<f32>(v_in.uv.x, v_in.uv.y, v_in.v_meta.y, clamp(v_in.v_meta.x * (1.0 / 4000.0), 0.0, 2.0));
    g.depth_hw = frag_d;
    return g;
}

@fragment
fn fs_translucent(v_in: VsOut) -> @location(0) vec4<f32> {
    let r2 = dot(v_in.uv, v_in.uv);
    if (r2 > 1.0) {
        discard;
    }
    let nz = sqrt(max(0.0, 1.0 - r2));
    let n = normalize(vec3<f32>(v_in.uv.x, v_in.uv.y, nz));
    let light_dir = normalize(vec3<f32>(0.45, 0.72, 0.53));
    let view_dir = vec3<f32>(0.0, 0.0, 1.0);
    let half_vec = normalize(light_dir + view_dir);

    let ndl = max(0.0, dot(n, light_dir));
    let fill = max(0.0, dot(n, normalize(vec3<f32>(-0.55, -0.25, 0.35)))) * 0.28;
    let spec = pow(max(0.0, dot(n, half_vec)), 32.0) * 0.45;
    let fresnel = pow(1.0 - nz, 3.0);

    let mat_id = v_in.v_flags & 31u;
    let temp_k = v_in.v_meta.x;

    // Volumetric HE Fireball -> Charcoal Smoke Puff (mat_id == 3, V9.15 cubic + turbulent wispiness)
    if (mat_id == 3u) {
        let q = clamp(1.0 - r2, 0.0, 1.0);
        let turb = 0.72 + 0.28 * fract(sin(dot(v_in.uv * 7.3 + vec2<f32>(v_in.v_meta.z * 3.1, temp_k * 0.0013), vec2<f32>(12.9898, 78.233))) * 43758.5453);
        let falloff = q * q * (3.0 - 2.0 * q) * turb;
        var puff = vec3<f32>(0.18, 0.19, 0.22);
        var alpha_p = 0.24;
        if (temp_k > 2700.0) {
            let f = clamp((temp_k - 2700.0) / 1000.0, 0.0, 1.0);
            puff = mix(vec3<f32>(1.0, 0.76, 0.23), vec3<f32>(1.0, 0.93, 0.54), f);
            alpha_p = 0.44;
        } else if (temp_k > 1500.0) {
            let f = clamp((temp_k - 1500.0) / 1200.0, 0.0, 1.0);
            puff = mix(vec3<f32>(0.89, 0.28, 0.05), vec3<f32>(1.0, 0.76, 0.23), f);
            alpha_p = 0.36;
        } else if (temp_k > 700.0) {
            let f = clamp((temp_k - 700.0) / 800.0, 0.0, 1.0);
            puff = mix(vec3<f32>(0.20, 0.21, 0.24), vec3<f32>(0.89, 0.28, 0.05), f * f);
            alpha_p = 0.30;
        } else {
            puff = vec3<f32>(0.20, 0.21, 0.24);
            alpha_p = 0.24;
        }
        return vec4<f32>(puff, clamp(falloff * alpha_p, 0.0, 0.42));
    }

    var base = v_in.color.rgb;
    let raw_dmg = max(0.0, v_in.v_meta.y);
    let cut_t = floor(raw_dmg * 0.5);
    let dmg = clamp(raw_dmg - cut_t * 2.0, 0.0, 1.0);
    // Frosted white-blue shatter craze on damaged glass/ice
    if ((mat_id == 25u || mat_id == 29u) && dmg > 0.25) {
        let frost = min(0.72, (dmg - 0.25) * 0.96);
        base = mix(base, vec3<f32>(0.93, 0.97, 1.0), frost);
    }

    var lit = base * (0.30 + 0.74 * ndl + fill) + vec3<f32>(spec);

    // Subtle emissive thermal glow for hot particles
    if (temp_k > 850.0) {
        let glow = clamp((temp_k - 850.0) / 2400.0, 0.0, 1.0);
        let ember = mix(vec3<f32>(1.0, 0.30, 0.05), vec3<f32>(1.0, 0.92, 0.65), glow);
        lit = mix(lit, ember, glow * 0.75);
    }

    // Glass/gel/water edge Fresnel highlight
    lit = lit + vec3<f32>(0.65, 0.85, 1.0) * fresnel * 0.38;
    let alpha = clamp(v_in.color.a + fresnel * 0.30, 0.12, 0.88);
    return vec4<f32>(lit, alpha);
}
