struct LineUniforms {
    view_proj: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> u: LineUniforms;

struct LineIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
}

struct LineOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
}

@vertex
fn vs_main(v_in: LineIn) -> LineOut {
    var out: LineOut;
    out.clip_pos = u.view_proj * vec4<f32>(v_in.pos, 1.0);
    out.color = v_in.color;
    return out;
}

@fragment
fn fs_main(v_in: LineOut) -> @location(0) vec4<f32> {
    return v_in.color;
}
