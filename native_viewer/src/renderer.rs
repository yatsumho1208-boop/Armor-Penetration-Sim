//! Offscreen wgpu (DirectX 12 / Vulkan) 3D particle renderer with:
//! - Scaled render target (`render_scale` 0.5x..1.0x for high-DPI / iGPU screens)
//! - 4-stage deferred GPU pipeline (all WGSL 1.0, zero optional GPU features):
//!     1. Opaque G-buffer pass (`g_albedo`, `g_depth_a` R32Float, `g_attr` Rgba16Float)
//!     2. Optional separable crease-preserving bilateral depth smoothing (`smooth_surface`)
//!     3. Deferred PBR + Cinema FX resolve pass (SSAO, cast shadows, HDRI, blackbody glow, ACES)
//!     4. Optional quarter-res HDR thermal bloom + additive composite
//!     5. Wireframe domain box / grid + translucent X-Ray overlay pass
//! - Zero-upload drag-LOD via `lod_stride` uniform + 24-byte packed `ParticleGpu`

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use eframe::egui_wgpu;
use eframe::wgpu;
use glam::{Mat4, Vec3};
use rayon::prelude::*;

use crate::materials::{
    cmap_damage, cmap_pressure, cmap_stress, cmap_temperature, cmap_velocity, is_translucent_mat,
    mat_rgb_f32, translucent_alpha, VisualMode,
};
use crate::npz_loader::DecodedFrame;

pub const Z_NEAR: f32 = 0.02;
pub const Z_FAR: f32 = 50.0;
pub const FOV_Y_DEG: f32 = 42.0;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ParticleGpu {
    pub px: f32,
    pub py: f32,
    pub pz: f32,
    pub rgba8: u32,  // packed little-endian RGBA8 normalized [0..1]
    pub flags: u32,  // bits 0..8 = mat_id, bit 8 = is_proj, bits 16..24 = damage u8
    pub temp_k: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct UniformsGpu {
    pub view_proj: [[f32; 4]; 4],
    pub cam_right: [f32; 4],
    pub cam_up: [f32; 4],
    pub cam_fwd: [f32; 4],
    pub cam_pos: [f32; 4],   // xyz = eye pos, w = z_near
    pub proj_info: [f32; 4], // z_far, tan_half_fov, armor_r_scale, proj_r_scale
    pub slice_min: [f32; 4],
    pub slice_max: [f32; 4],
    pub domain_center: [f32; 4],
    pub params: [f32; 4],    // point_radius_m, spall_scale, hide_he, pass_mode
    pub extra: [u32; 4],     // lod_stride, slice_mode, hide_spall_dust, is_material_mode
    pub mat_vis_mask: u32,
    pub particle_count: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub mat_colors: [[f32; 4]; 32],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BilateralUniformsGpu {
    dir_step: [i32; 4], // xy = dir, z = radius, w = 0
    params: [f32; 4],   // x = z_thresh, y = sigma_spatial, zw = 0
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ResolveUniformsGpu {
    size_info: [f32; 4],     // width, height, tan_half_fov, aspect
    fx_params: [f32; 4],     // point_radius_m, exposure, smooth_on, cinema_on
    fx_flags: [u32; 4],      // fx_shadows, fx_vignette, light_theme, is_material_mode
    extra_flags: [u32; 4],   // cad_cutaway, studio_floor, normal_radius (1..3), _pad
    light_params: [f32; 4],  // rim_strength, key_yaw_rad, floor_y, _pad
    cam_pos: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    cam_fwd: [f32; 4],
    domain_center: [f32; 4], // xyz = domain center, w = horizontal radius
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PostUniformsGpu {
    params: [f32; 4], // bloom_gain, cas_strength, light_theme, _pad
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BloomUniformsGpu {
    dir_and_gain: [f32; 4], // xy = blur dir, z = composite gain, w = 0
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineVertex {
    pos: [f32; 3],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineUniforms {
    view_proj: [[f32; 4]; 4],
}

pub struct RenderParams {
    pub view_proj: Mat4,
    pub cam_pos: Vec3,
    pub cam_right: Vec3,
    pub cam_up: Vec3,
    pub cam_fwd: Vec3,
    pub domain_size: [f32; 3],
    pub slice_min: [f32; 3],
    pub slice_max: [f32; 3],
    pub slice_quarter: bool,
    pub point_radius_m: f32,
    pub spall_scale: f32,
    pub hide_he: bool,
    pub mat_vis_mask: u32,
    pub lod_stride: u32,
    pub light_theme: bool,
    pub has_translucent: bool,
    // Smooth surface & Cinema FX
    pub smooth_surface: bool,
    pub smooth_iters: u32,
    pub armor_radius_scale: f32,
    pub proj_radius_scale: f32,
    pub hide_spall_dust: bool,
    pub cinema_fx: bool,
    pub fx_shadows: bool,
    pub fx_bloom: bool,
    pub fx_vignette: bool,
    pub fx_exposure: f32,
    pub fx_cad_cutaway: bool,
    pub fx_sparks: bool,
    pub fx_cas: bool,
    pub fx_studio_floor: bool,
    pub fx_rim_strength: f32,
    pub fx_key_yaw_deg: f32,
    pub is_material_mode: bool,
    pub is_dragging: bool,
    pub mat_palette: [[u8; 3]; crate::materials::NUM_MATERIALS],
}

struct OffscreenTargets {
    _color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    _resolve_tex: wgpu::Texture,
    resolve_view: wgpu::TextureView,
    _depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    _g_albedo_tex: wgpu::Texture,
    g_albedo_view: wgpu::TextureView,
    _g_depth_a_tex: wgpu::Texture,
    g_depth_a_view: wgpu::TextureView,
    _g_depth_b_tex: wgpu::Texture,
    g_depth_b_view: wgpu::TextureView,
    _g_attr_tex: wgpu::Texture,
    g_attr_view: wgpu::TextureView,
    _bloom_a_tex: wgpu::Texture,
    bloom_a_view: wgpu::TextureView,
    _bloom_b_tex: wgpu::Texture,
    bloom_b_view: wgpu::TextureView,
    bilateral_h_bg: wgpu::BindGroup,
    bilateral_v_bg: wgpu::BindGroup,
    resolve_bg: wgpu::BindGroup,
    post_bg: wgpu::BindGroup,
    bloom_extract_bg: wgpu::BindGroup,
    bloom_a_sample_bg: wgpu::BindGroup,
    bloom_b_sample_bg: wgpu::BindGroup,
}

pub struct SceneRenderer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    // Pipelines
    gbuffer_pipeline: wgpu::RenderPipeline,
    trans_pipeline: wgpu::RenderPipeline,
    bilateral_pipeline: wgpu::RenderPipeline,
    resolve_pipeline: wgpu::RenderPipeline,
    post_pipeline: wgpu::RenderPipeline,
    bloom_extract_pipeline: wgpu::RenderPipeline,
    bloom_blur_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    // Layouts & samplers
    particle_bgl: wgpu::BindGroupLayout,
    bilateral_bgl: wgpu::BindGroupLayout,
    resolve_bgl: wgpu::BindGroupLayout,
    post_bgl: wgpu::BindGroupLayout,
    bloom_extract_bgl: wgpu::BindGroupLayout,
    bloom_sample_bgl: wgpu::BindGroupLayout,
    linear_sampler: wgpu::Sampler,
    empty_bg: wgpu::BindGroup,
    // Uniform buffers & static bind groups
    uniform_opaque: wgpu::Buffer,
    uniform_trans: wgpu::Buffer,
    bilateral_h_u: wgpu::Buffer,
    bilateral_v_u: wgpu::Buffer,
    resolve_u: wgpu::Buffer,
    post_u: wgpu::Buffer,
    bloom_h_u_bg: wgpu::BindGroup,
    bloom_v_u_bg: wgpu::BindGroup,
    line_uniform: wgpu::Buffer,
    line_bg: wgpu::BindGroup,
    // Geometry / particle buffers
    line_vb: wgpu::Buffer,
    line_vert_count: u32,
    spark_vb: wgpu::Buffer,
    spark_capacity: usize,
    spark_vert_count: u32,
    particle_vb: wgpu::Buffer,
    particle_capacity: usize,
    particle_count: u32,
    upload_stride: u32,
    particle_bg_opaque: wgpu::BindGroup,
    particle_bg_trans: wgpu::BindGroup,
    // Targets
    targets: Option<OffscreenTargets>,
    target_size: [u32; 2],
    pub egui_tex_id: Option<egui::TextureId>,
    pub upload_ms: f32,
    pub present_mat_mask: u32,
    pub smoke_plume: bool,
    pub fx_sparks: bool,
    last_domain: [f32; 3],
    last_light: bool,
}

fn tex_binding(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn uniform_binding(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn make_target_tex(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

impl SceneRenderer {
    pub fn new(render_state: &egui_wgpu::RenderState) -> Self {
        Self::new_raw(Arc::clone(&render_state.device), Arc::clone(&render_state.queue))
    }

    pub fn new_raw(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        let target_format = wgpu::TextureFormat::Rgba8Unorm;

        let p_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("particles_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/particles.wgsl").into()),
        });
        let l_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lines_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/lines.wgsl").into()),
        });
        let bi_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bilateral_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/bilateral.wgsl").into()),
        });
        let res_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("resolve_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/resolve.wgsl").into()),
        });
        let blm_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bloom_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/bloom.wgsl").into()),
        });
        let post_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("post_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/post.wgsl").into()),
        });

        let empty_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("empty_bgl"),
            entries: &[],
        });
        let empty_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("empty_bg"),
            layout: &empty_bgl,
            entries: &[],
        });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear_clamp_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // --- Particle G-Buffer & Translucent pipelines ---
        let particle_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particle_bgl"),
            entries: &[
                uniform_binding(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let p_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("particle_layout"),
            bind_group_layouts: &[&particle_bgl],
            push_constant_ranges: &[],
        });

        let gbuffer_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("particles_gbuffer"),
            layout: Some(&p_layout),
            vertex: wgpu::VertexState {
                module: &p_shader,
                entry_point: "vs_main",
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &p_shader,
                entry_point: "fs_gbuffer",
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R32Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let trans_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("particles_translucent"),
            layout: Some(&p_layout),
            vertex: wgpu::VertexState {
                module: &p_shader,
                entry_point: "vs_main",
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &p_shader,
                entry_point: "fs_translucent",
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // --- Bilateral depth smoothing pipeline ---
        let bilateral_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bilateral_bgl"),
            entries: &[
                uniform_binding(0, wgpu::ShaderStages::FRAGMENT),
                tex_binding(1, false), // g_depth R32Float
                tex_binding(2, false), // g_albedo Rgba8Unorm
                tex_binding(3, false), // g_attr Rgba16Float (cut_code + dmg)
            ],
        });
        let bilateral_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bilateral_layout"),
            bind_group_layouts: &[&bilateral_bgl],
            push_constant_ranges: &[],
        });
        let bilateral_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bilateral_pipeline"),
            layout: Some(&bilateral_layout),
            vertex: wgpu::VertexState {
                module: &bi_shader,
                entry_point: "vs_quad",
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &bi_shader,
                entry_point: "fs_bilateral",
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::R32Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // --- Deferred PBR + Cinema FX resolve pipeline ---
        let resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("resolve_bgl"),
            entries: &[
                uniform_binding(0, wgpu::ShaderStages::FRAGMENT),
                tex_binding(1, false), // g_albedo
                tex_binding(2, false), // g_depth R32Float
                tex_binding(3, false), // g_attr Rgba16Float
            ],
        });
        let resolve_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("resolve_layout"),
            bind_group_layouts: &[&resolve_bgl],
            push_constant_ranges: &[],
        });
        let resolve_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("resolve_pipeline"),
            layout: Some(&resolve_layout),
            vertex: wgpu::VertexState {
                module: &res_shader,
                entry_point: "vs_quad",
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &res_shader,
                entry_point: "fs_resolve",
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // --- Quarter-res HDR thermal bloom pipelines ---
        let bloom_u_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom_u_bgl"),
            entries: &[uniform_binding(0, wgpu::ShaderStages::FRAGMENT)],
        });
        let bloom_extract_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom_extract_bgl"),
            entries: &[
                tex_binding(0, false), // g_attr
                tex_binding(1, false), // g_albedo
            ],
        });
        let bloom_sample_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom_sample_bgl"),
            entries: &[
                tex_binding(0, true), // Rgba16Float filterable
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let bloom_extract_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bloom_extract_layout"),
            bind_group_layouts: &[&bloom_u_bgl, &bloom_extract_bgl],
            push_constant_ranges: &[],
        });
        let bloom_sample_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bloom_sample_layout"),
            bind_group_layouts: &[&bloom_u_bgl, &empty_bgl, &bloom_sample_bgl],
            push_constant_ranges: &[],
        });

        let bloom_extract_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bloom_extract"),
            layout: Some(&bloom_extract_layout),
            vertex: wgpu::VertexState {
                module: &blm_shader,
                entry_point: "vs_quad",
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &blm_shader,
                entry_point: "fs_extract",
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let bloom_blur_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bloom_blur"),
            layout: Some(&bloom_sample_layout),
            vertex: wgpu::VertexState {
                module: &blm_shader,
                entry_point: "vs_quad",
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &blm_shader,
                entry_point: "fs_blur",
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let post_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post_bgl"),
            entries: &[
                uniform_binding(0, wgpu::ShaderStages::FRAGMENT),
                tex_binding(1, false), // resolve_tex Rgba8Unorm
                tex_binding(2, true),  // bloom_tex Rgba16Float filterable
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                tex_binding(4, false), // g_depth R32Float
            ],
        });
        let post_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post_layout"),
            bind_group_layouts: &[&post_bgl],
            push_constant_ranges: &[],
        });
        let post_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("post_pipeline"),
            layout: Some(&post_layout),
            vertex: wgpu::VertexState {
                module: &post_shader,
                entry_point: "vs_quad",
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &post_shader,
                entry_point: "fs_post",
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // --- Domain wireframe line pipeline ---
        let line_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("line_bgl"),
            entries: &[uniform_binding(0, wgpu::ShaderStages::VERTEX)],
        });
        let line_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("line_layout"),
            bind_group_layouts: &[&line_bgl],
            push_constant_ranges: &[],
        });
        let line_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("lines_pipeline"),
            layout: Some(&line_layout),
            vertex: wgpu::VertexState {
                module: &l_shader,
                entry_point: "vs_main",
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<LineVertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x4,
                            offset: 12,
                            shader_location: 1,
                        },
                    ],
                }],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &l_shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let make_ubuf = |label: &str, size: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let uniform_opaque = make_ubuf("uniform_opaque", std::mem::size_of::<UniformsGpu>());
        let uniform_trans = make_ubuf("uniform_trans", std::mem::size_of::<UniformsGpu>());
        let bilateral_h_u = make_ubuf("bilateral_h_u", std::mem::size_of::<BilateralUniformsGpu>());
        let bilateral_v_u = make_ubuf("bilateral_v_u", std::mem::size_of::<BilateralUniformsGpu>());
        let resolve_u = make_ubuf("resolve_u", std::mem::size_of::<ResolveUniformsGpu>());
        let post_u = make_ubuf("post_u", std::mem::size_of::<PostUniformsGpu>());
        let bloom_h_u = make_ubuf("bloom_h_u", std::mem::size_of::<BloomUniformsGpu>());
        let bloom_v_u = make_ubuf("bloom_v_u", std::mem::size_of::<BloomUniformsGpu>());
        queue.write_buffer(
            &bloom_h_u,
            0,
            bytemuck::bytes_of(&BloomUniformsGpu { dir_and_gain: [1.0, 0.0, 0.55, 0.0] }),
        );
        queue.write_buffer(
            &bloom_v_u,
            0,
            bytemuck::bytes_of(&BloomUniformsGpu { dir_and_gain: [0.0, 1.0, 0.55, 0.0] }),
        );
        let bloom_h_u_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bloom_h_u_bg"),
            layout: &bloom_u_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: bloom_h_u.as_entire_binding(),
            }],
        });
        let bloom_v_u_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bloom_v_u_bg"),
            layout: &bloom_u_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: bloom_v_u.as_entire_binding(),
            }],
        });

        let line_uniform = make_ubuf("line_uniform", std::mem::size_of::<LineUniforms>());
        let line_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("line_bg"),
            layout: &line_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: line_uniform.as_entire_binding(),
            }],
        });

        let init_cap = 16_384usize;
        let particle_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particles_ssbo"),
            size: (init_cap * std::mem::size_of::<ParticleGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let make_p_bg = |label: &str, u_buf: &wgpu::Buffer, p_buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &particle_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: p_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let particle_bg_opaque = make_p_bg("particle_bg_opaque", &uniform_opaque, &particle_vb);
        let particle_bg_trans = make_p_bg("particle_bg_trans", &uniform_trans, &particle_vb);

        let default_dom = [1.8, 1.0, 0.8];
        let (line_vb, line_vert_count) = Self::build_domain_lines(&device, default_dom, false);
        let spark_capacity = 16_384usize; // up to 8192 spark line segments (2 verts each)
        let spark_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spark_vb"),
            size: (spark_capacity * std::mem::size_of::<LineVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            device,
            queue,
            gbuffer_pipeline,
            trans_pipeline,
            bilateral_pipeline,
            resolve_pipeline,
            post_pipeline,
            bloom_extract_pipeline,
            bloom_blur_pipeline,
            line_pipeline,
            particle_bgl,
            bilateral_bgl,
            resolve_bgl,
            post_bgl,
            bloom_extract_bgl,
            bloom_sample_bgl,
            linear_sampler,
            empty_bg,
            uniform_opaque,
            uniform_trans,
            bilateral_h_u,
            bilateral_v_u,
            resolve_u,
            post_u,
            bloom_h_u_bg,
            bloom_v_u_bg,
            line_uniform,
            line_bg,
            line_vb,
            line_vert_count,
            spark_vb,
            spark_capacity,
            spark_vert_count: 0,
            particle_vb,
            particle_capacity: init_cap,
            particle_count: 0,
            upload_stride: 1,
            particle_bg_opaque,
            particle_bg_trans,
            targets: None,
            target_size: [0, 0],
            egui_tex_id: None,
            upload_ms: 0.0,
            present_mat_mask: 0,
            smoke_plume: true,
            fx_sparks: true,
            last_domain: default_dom,
            last_light: false,
        }
    }

    fn build_domain_lines(device: &wgpu::Device, dom: [f32; 3], light: bool) -> (wgpu::Buffer, u32) {
        let [lx, ly, lz] = dom;
        let box_c = if light {
            [0.25, 0.35, 0.48, 0.55]
        } else {
            [0.26, 0.42, 0.62, 0.45]
        };
        let grid_c = if light {
            [0.35, 0.44, 0.55, 0.25]
        } else {
            [0.18, 0.26, 0.38, 0.32]
        };
        let mut verts = Vec::new();
        let mut push_l = |a: [f32; 3], b: [f32; 3], c: [f32; 4]| {
            verts.push(LineVertex { pos: a, color: c });
            verts.push(LineVertex { pos: b, color: c });
        };

        let corners = [
            [0.0, 0.0, 0.0],
            [lx, 0.0, 0.0],
            [lx, 0.0, lz],
            [0.0, 0.0, lz],
            [0.0, ly, 0.0],
            [lx, ly, 0.0],
            [lx, ly, lz],
            [0.0, ly, lz],
        ];
        for (i, j) in [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ] {
            push_l(corners[i], corners[j], box_c);
        }

        let step = 0.2f32;
        let mut x = step;
        while x < lx - 0.01 {
            push_l([x, 0.0, 0.0], [x, 0.0, lz], grid_c);
            x += step;
        }
        let mut z = step;
        while z < lz - 0.01 {
            push_l([0.0, 0.0, z], [lx, 0.0, z], grid_c);
            z += step;
        }

        let axis_len = (lx.min(ly).min(lz) * 0.22).max(0.12);
        push_l([0.0, 0.0, 0.0], [axis_len, 0.0, 0.0], [0.95, 0.28, 0.28, 0.95]);
        push_l([0.0, 0.0, 0.0], [0.0, axis_len, 0.0], [0.22, 0.90, 0.42, 0.95]);
        push_l([0.0, 0.0, 0.0], [0.0, 0.0, axis_len], [0.25, 0.62, 0.98, 0.95]);

        let vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("line_vb"),
            size: (verts.len() * std::mem::size_of::<LineVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        vb.slice(..)
            .get_mapped_range_mut()
            .copy_from_slice(bytemuck::cast_slice(&verts));
        vb.unmap();
        (vb, verts.len() as u32)
    }

    pub fn update_domain_lines(&mut self, dom: [f32; 3], light: bool) {
        if (dom[0] - self.last_domain[0]).abs() > 1e-4
            || (dom[1] - self.last_domain[1]).abs() > 1e-4
            || (dom[2] - self.last_domain[2]).abs() > 1e-4
            || light != self.last_light
        {
            let (vb, cnt) = Self::build_domain_lines(&self.device, dom, light);
            self.line_vb = vb;
            self.line_vert_count = cnt;
            self.last_domain = dom;
            self.last_light = light;
        }
    }

    /// Packs a decoded frame into GPU storage buffer in parallel using Rayon.
    /// Returns whether the frame contains any translucent material particles.
    pub fn upload_frame(
        &mut self,
        frame: &DecodedFrame,
        mode: VisualMode,
        translucent_xray: bool,
    ) -> bool {
        let t0 = std::time::Instant::now();
        let n = frame.num_particles;
        if n == 0 {
            self.particle_count = 0;
            self.upload_stride = 1;
            self.present_mat_mask = 0;
            return false;
        }

        // Respect the active GPU's buffer/SSBO binding limits (never panic on huge runs or iGPUs)
        let lim = self.device.limits();
        let max_bytes =
            (lim.max_buffer_size as usize).min(lim.max_storage_buffer_binding_size as usize);
        let max_fit = (max_bytes / std::mem::size_of::<ParticleGpu>()).max(1);
        let upload_stride = (n + max_fit - 1) / max_fit;
        let upload_n = (n + upload_stride - 1) / upload_stride;

        let pos = &frame.pos;
        let mats = &frame.mat_id;
        let projs = &frame.is_proj;
        let speed = frame.speed.as_deref();
        let dmg = frame.damage.as_deref();
        let pres = frame.pressure_gpa.as_deref();
        let stress = frame.stress_gpa.as_deref();
        let temp = frame.temp_k.as_deref();

        let gpu_pts: Vec<ParticleGpu> = (0..upload_n)
            .into_par_iter()
            .map(|k| {
                let i = k * upload_stride;
                let m = mats[i] as u32;
                let ip = projs[i];
                let d_val = dmg.map(|a| a[i]).unwrap_or(0.0);
                let t_val = temp.map(|a| a[i]).unwrap_or(298.0);
                let rgb = match mode {
                    VisualMode::Material => mat_rgb_f32(m),
                    VisualMode::Velocity => cmap_velocity(speed.map(|a| a[i]).unwrap_or(0.0)),
                    VisualMode::Damage => cmap_damage(d_val),
                    VisualMode::Pressure => cmap_pressure(pres.map(|a| a[i]).unwrap_or(0.0)),
                    VisualMode::Stress => cmap_stress(stress.map(|a| a[i]).unwrap_or(0.0)),
                    VisualMode::Temperature => cmap_temperature(t_val),
                };
                let alpha = if mode == VisualMode::Material && self.smoke_plume && m == 3 {
                    if t_val > 1500.0 { 0.48 } else { 0.34 }
                } else if translucent_xray && mode == VisualMode::Material {
                    translucent_alpha(m)
                } else {
                    1.0
                };
                let r = ((rgb[0].clamp(0.0, 1.0) * 255.0).round() as u32).min(255);
                let g = ((rgb[1].clamp(0.0, 1.0) * 255.0).round() as u32).min(255);
                let b = ((rgb[2].clamp(0.0, 1.0) * 255.0).round() as u32).min(255);
                let a = ((alpha.clamp(0.0, 1.0) * 255.0).round() as u32).min(255);
                let rgba8 = r | (g << 8) | (b << 16) | (a << 24);
                let dmg_u8 = ((d_val.clamp(0.0, 1.0) * 255.0).round() as u32).min(255);
                let flags = (m & 0xFF) | (if ip != 0 { 1u32 << 8 } else { 0u32 }) | (dmg_u8 << 16);
                ParticleGpu {
                    px: pos[i * 3],
                    py: pos[i * 3 + 1],
                    pz: pos[i * 3 + 2],
                    rgba8,
                    flags,
                    temp_k: t_val,
                }
            })
            .collect();

        let has_trans = mode == VisualMode::Material
            && (translucent_xray || self.smoke_plume)
            && (0..upload_n).into_par_iter().any(|k| {
                let m = mats[k * upload_stride] as u32;
                (translucent_xray && is_translucent_mat(m)) || (self.smoke_plume && m == 3)
            });

        if upload_n > self.particle_capacity {
            let new_cap = ((upload_n as f64 * 1.25) as usize).min(max_fit).max(upload_n);
            self.particle_vb = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("particles_ssbo"),
                size: (new_cap * std::mem::size_of::<ParticleGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.particle_capacity = new_cap;
            self.particle_bg_opaque = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("particle_bg_opaque"),
                layout: &self.particle_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_opaque.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.particle_vb.as_entire_binding(),
                    },
                ],
            });
            self.particle_bg_trans = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("particle_bg_trans"),
                layout: &self.particle_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_trans.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.particle_vb.as_entire_binding(),
                    },
                ],
            });
        }

        let present_mat_mask: u32 = (0..upload_n)
            .into_par_iter()
            .fold(
                || 0u32,
                |acc, k| {
                    let m = mats[k * upload_stride] as u32;
                    if m < 32 { acc | (1u32 << m) } else { acc }
                },
            )
            .reduce(|| 0u32, |a, b| a | b);

        self.queue
            .write_buffer(&self.particle_vb, 0, bytemuck::cast_slice(&gpu_pts));
        self.particle_count = upload_n as u32;
        self.upload_stride = upload_stride as u32;
        self.present_mat_mask = present_mat_mask;

        // Build tiny velocity-stretched incandescent spall spark streak buffer (zero ParticleGpu bloat!)
        let mut spark_verts: Vec<LineVertex> = Vec::new();
        if self.fx_sparks && mode == VisualMode::Material {
            if let (Some(vel_xyz), Some(dmg_a), Some(tmp_a)) =
                (frame.vel.as_deref(), dmg, temp)
            {
                let max_sparks = self.spark_capacity / 2;
                if vel_xyz.len() >= n * 3 {
                    for k in 0..upload_n {
                        if spark_verts.len() / 2 >= max_sparks {
                            break;
                        }
                        let i = k * upload_stride;
                        if mats[i] == 3 {
                            continue;
                        }
                        let d_v = dmg_a[i];
                        let t_v = tmp_a[i];
                        if d_v > 0.80 && t_v > 750.0 {
                            let vx = vel_xyz[i * 3];
                            let vy = vel_xyz[i * 3 + 1];
                            let vz = vel_xyz[i * 3 + 2];
                            let spd = (vx * vx + vy * vy + vz * vz).sqrt();
                            if spd > 380.0 {
                                let inv_s = 1.0 / spd;
                                let len = (spd * 0.000045).clamp(0.015, 0.09);
                                let px = pos[i * 3];
                                let py = pos[i * 3 + 1];
                                let pz = pos[i * 3 + 2];
                                let hot = ((t_v - 750.0) / 1600.0).clamp(0.0, 1.0);
                                spark_verts.push(LineVertex {
                                    pos: [px, py, pz],
                                    color: [1.0, 0.68 + 0.28 * hot, 0.20 + 0.55 * hot * hot, 0.92],
                                });
                                spark_verts.push(LineVertex {
                                    pos: [px - vx * inv_s * len, py - vy * inv_s * len, pz - vz * inv_s * len],
                                    color: [1.0, 0.28, 0.04, 0.0],
                                });
                            }
                        }
                    }
                }
            }
        }
        if !spark_verts.is_empty() {
            self.queue
                .write_buffer(&self.spark_vb, 0, bytemuck::cast_slice(&spark_verts));
        }
        self.spark_vert_count = spark_verts.len() as u32;

        self.upload_ms = t0.elapsed().as_secs_f32() * 1000.0;
        has_trans
    }

    pub fn ensure_targets(&mut self, width: u32, height: u32, _egui_renderer: Option<&egui_wgpu::Renderer>) -> bool {
        let w = width.max(64).min(4096);
        let h = height.max(64).min(4096);
        if self.target_size == [w, h] && self.targets.is_some() {
            return false;
        }
        let bw = (w / 4).max(16);
        let bh = (h / 4).max(16);
        let rt_bind = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let color_usage = rt_bind | wgpu::TextureUsages::COPY_SRC;

        let (color_tex, color_view) = make_target_tex(&self.device, "vp_color", w, h, wgpu::TextureFormat::Rgba8Unorm, color_usage);
        let (resolve_tex, resolve_view) = make_target_tex(&self.device, "vp_resolve", w, h, wgpu::TextureFormat::Rgba8Unorm, rt_bind);
        let (depth_tex, depth_view) = make_target_tex(&self.device, "vp_depth", w, h, wgpu::TextureFormat::Depth32Float, wgpu::TextureUsages::RENDER_ATTACHMENT);
        let (g_albedo_tex, g_albedo_view) = make_target_tex(&self.device, "g_albedo", w, h, wgpu::TextureFormat::Rgba8Unorm, rt_bind);
        let (g_depth_a_tex, g_depth_a_view) = make_target_tex(&self.device, "g_depth_a", w, h, wgpu::TextureFormat::R32Float, rt_bind);
        let (g_depth_b_tex, g_depth_b_view) = make_target_tex(&self.device, "g_depth_b", w, h, wgpu::TextureFormat::R32Float, rt_bind);
        let (g_attr_tex, g_attr_view) = make_target_tex(&self.device, "g_attr", w, h, wgpu::TextureFormat::Rgba16Float, rt_bind);
        let (bloom_a_tex, bloom_a_view) = make_target_tex(&self.device, "bloom_a", bw, bh, wgpu::TextureFormat::Rgba16Float, rt_bind);
        let (bloom_b_tex, bloom_b_view) = make_target_tex(&self.device, "bloom_b", bw, bh, wgpu::TextureFormat::Rgba16Float, rt_bind);

        let bilateral_h_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bilateral_h_bg"),
            layout: &self.bilateral_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.bilateral_h_u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&g_depth_a_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&g_albedo_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&g_attr_view) },
            ],
        });
        let bilateral_v_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bilateral_v_bg"),
            layout: &self.bilateral_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.bilateral_v_u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&g_depth_b_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&g_albedo_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&g_attr_view) },
            ],
        });
        let resolve_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resolve_bg"),
            layout: &self.resolve_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.resolve_u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&g_albedo_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&g_depth_a_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&g_attr_view) },
            ],
        });
        let post_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post_bg"),
            layout: &self.post_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.post_u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&resolve_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&bloom_a_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.linear_sampler) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&g_depth_a_view) },
            ],
        });
        let bloom_extract_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bloom_extract_bg"),
            layout: &self.bloom_extract_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&g_attr_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&g_albedo_view) },
            ],
        });
        let bloom_a_sample_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bloom_a_sample_bg"),
            layout: &self.bloom_sample_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&bloom_a_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.linear_sampler) },
            ],
        });
        let bloom_b_sample_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bloom_b_sample_bg"),
            layout: &self.bloom_sample_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&bloom_b_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.linear_sampler) },
            ],
        });

        self.targets = Some(OffscreenTargets {
            _color_tex: color_tex,
            color_view,
            _resolve_tex: resolve_tex,
            resolve_view,
            _depth_tex: depth_tex,
            depth_view,
            _g_albedo_tex: g_albedo_tex,
            g_albedo_view,
            _g_depth_a_tex: g_depth_a_tex,
            g_depth_a_view,
            _g_depth_b_tex: g_depth_b_tex,
            g_depth_b_view,
            _g_attr_tex: g_attr_tex,
            g_attr_view,
            _bloom_a_tex: bloom_a_tex,
            bloom_a_view,
            _bloom_b_tex: bloom_b_tex,
            bloom_b_view,
            bilateral_h_bg,
            bilateral_v_bg,
            resolve_bg,
            post_bg,
            bloom_extract_bg,
            bloom_a_sample_bg,
            bloom_b_sample_bg,
        });
        self.target_size = [w, h];
        true
    }

    pub fn target_size(&self) -> [u32; 2] {
        self.target_size
    }

    /// Reads back the current offscreen `vp_color` texture (`Rgba8Unorm`) into tightly packed RGBA bytes.
    pub fn readback_rgba(&self) -> Result<(u32, u32, Vec<u8>), String> {
        let t = self
            .targets
            .as_ref()
            .ok_or_else(|| "Render target not initialized".to_string())?;
        let [w, h] = self.target_size;
        let unpadded_bpr = w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = ((unpadded_bpr + align - 1) / align) * align;
        let buf_size = (padded_bpr as u64) * (h as u64);

        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vp_readback_staging"),
            size: buf_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("vp_readback_encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: &t._color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &staging,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|_| "GPU readback channel closed".to_string())?
            .map_err(|e| format!("GPU readback map failed: {e}"))?;

        let data = slice.get_mapped_range();
        let mut out = vec![0u8; (unpadded_bpr as usize) * (h as usize)];
        for row in 0..h as usize {
            let src_start = row * (padded_bpr as usize);
            let dst_start = row * (unpadded_bpr as usize);
            out[dst_start..dst_start + unpadded_bpr as usize]
                .copy_from_slice(&data[src_start..src_start + unpadded_bpr as usize]);
        }
        drop(data);
        staging.unmap();
        Ok((w, h, out))
    }

    pub fn sync_egui_texture(&mut self, render_state: &egui_wgpu::RenderState) {
        let Some(ref t) = self.targets else { return };
        let mut r = render_state.renderer.write();
        if let Some(id) = self.egui_tex_id {
            r.update_egui_texture_from_wgpu_texture(&self.device, &t.color_view, wgpu::FilterMode::Linear, id);
        } else {
            let id = r.register_native_texture(&self.device, &t.color_view, wgpu::FilterMode::Linear);
            self.egui_tex_id = Some(id);
        }
    }

    pub fn render(&self, params: &RenderParams) {
        let Some(ref t) = self.targets else { return };
        let [tw, th] = self.target_size;
        let aspect = tw as f32 / th.max(1) as f32;
        let tan_half_fov = (FOV_Y_DEG.to_radians() * 0.5).tan();

        let [lx, ly, lz] = params.domain_size;
        let stride = params.lod_stride.max(1);
        let instances = (self.particle_count + stride - 1) / stride;
        let eff_radius = params.point_radius_m
            * if self.upload_stride > 1 {
                (self.upload_stride as f32).sqrt().min(2.0)
            } else {
                1.0
            };

        let mut mat_colors = [[0.6f32, 0.6, 0.6, 1.0]; 32];
        for (i, c) in params.mat_palette.iter().enumerate() {
            mat_colors[i] = [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, 1.0];
        }

        let make_u = |pass_mode: f32| UniformsGpu {
            view_proj: params.view_proj.to_cols_array_2d(),
            cam_right: [params.cam_right.x, params.cam_right.y, params.cam_right.z, 0.0],
            cam_up: [params.cam_up.x, params.cam_up.y, params.cam_up.z, 0.0],
            cam_fwd: [params.cam_fwd.x, params.cam_fwd.y, params.cam_fwd.z, 0.0],
            cam_pos: [params.cam_pos.x, params.cam_pos.y, params.cam_pos.z, Z_NEAR],
            proj_info: [
                Z_FAR,
                tan_half_fov,
                params.armor_radius_scale,
                params.proj_radius_scale,
            ],
            slice_min: [params.slice_min[0], params.slice_min[1], params.slice_min[2], 0.0],
            slice_max: [params.slice_max[0], params.slice_max[1], params.slice_max[2], 0.0],
            domain_center: [lx * 0.5, ly * 0.5, lz * 0.5, 0.0],
            params: [
                eff_radius,
                params.spall_scale,
                if params.hide_he { 1.0 } else { 0.0 },
                pass_mode,
            ],
            extra: [
                stride,
                if params.slice_quarter { 1 } else { 0 },
                if params.hide_spall_dust { 1 } else { 0 },
                if params.is_material_mode { 1 } else { 0 },
            ],
            mat_vis_mask: params.mat_vis_mask,
            particle_count: self.particle_count,
            _pad0: 0,
            _pad1: 0,
            mat_colors,
        };

        self.queue.write_buffer(&self.uniform_opaque, 0, bytemuck::bytes_of(&make_u(0.0)));
        if params.has_translucent {
            self.queue.write_buffer(&self.uniform_trans, 0, bytemuck::bytes_of(&make_u(1.0)));
        }

        let z_thresh = (eff_radius * 3.2).max(0.008);
        self.queue.write_buffer(
            &self.bilateral_h_u,
            0,
            bytemuck::bytes_of(&BilateralUniformsGpu {
                dir_step: [1, 0, 3, 0],
                params: [z_thresh, 2.0, 0.0, 0.0],
            }),
        );
        self.queue.write_buffer(
            &self.bilateral_v_u,
            0,
            bytemuck::bytes_of(&BilateralUniformsGpu {
                dir_step: [0, 1, 3, 0],
                params: [z_thresh, 2.0, 0.0, 0.0],
            }),
        );

        let dom_r = (lx * lx + lz * lz).sqrt() * 0.5;
        let ru = ResolveUniformsGpu {
            size_info: [tw as f32, th as f32, tan_half_fov, aspect],
            fx_params: [
                eff_radius,
                params.fx_exposure,
                if params.smooth_surface { 1.0 } else { 0.0 },
                if params.cinema_fx { 1.0 } else { 0.0 },
            ],
            fx_flags: [
                if params.fx_shadows && !params.is_dragging { 1 } else { 0 },
                if params.fx_vignette { 1 } else { 0 },
                if params.light_theme { 1 } else { 0 },
                if params.is_material_mode { 1 } else { 0 },
            ],
            extra_flags: [
                if params.fx_cad_cutaway { 1 } else { 0 },
                if params.fx_studio_floor { 1 } else { 0 },
                if params.is_dragging { 1 } else { 3 },
                0,
            ],
            light_params: [
                params.fx_rim_strength.clamp(0.0, 1.5),
                params.fx_key_yaw_deg.to_radians(),
                0.0,
                0.0,
            ],
            cam_pos: [params.cam_pos.x, params.cam_pos.y, params.cam_pos.z, 0.0],
            cam_right: [params.cam_right.x, params.cam_right.y, params.cam_right.z, 0.0],
            cam_up: [params.cam_up.x, params.cam_up.y, params.cam_up.z, 0.0],
            cam_fwd: [params.cam_fwd.x, params.cam_fwd.y, params.cam_fwd.z, 0.0],
            domain_center: [lx * 0.5, ly * 0.5, lz * 0.5, dom_r],
        };
        self.queue.write_buffer(&self.resolve_u, 0, bytemuck::bytes_of(&ru));

        let bloom_active = params.cinema_fx && params.fx_bloom && !params.is_dragging && instances > 0;
        let pu = PostUniformsGpu {
            params: [
                if bloom_active { 0.55 } else { 0.0 },
                if params.cinema_fx && params.fx_cas && !params.is_dragging { 0.32 } else { 0.0 },
                if params.light_theme { 1.0 } else { 0.0 },
                0.0,
            ],
        };
        self.queue.write_buffer(&self.post_u, 0, bytemuck::bytes_of(&pu));

        let lu = LineUniforms {
            view_proj: params.view_proj.to_cols_array_2d(),
        };
        self.queue.write_buffer(&self.line_uniform, 0, bytemuck::bytes_of(&lu));

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("vp_encoder"),
        });

        // 1. Opaque G-Buffer Pass
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gbuffer_pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &t.g_albedo_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &t.g_depth_a_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &t.g_attr_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if instances > 0 {
                rpass.set_pipeline(&self.gbuffer_pipeline);
                rpass.set_bind_group(0, &self.particle_bg_opaque, &[]);
                rpass.draw(0..6, 0..instances);
            }
        }

        // 2. Separable Crease-Preserving Bilateral Depth Smoothing
        if params.smooth_surface && instances > 0 {
            let eff_iters = if params.is_dragging {
                1
            } else {
                params.smooth_iters.clamp(1, 6)
            };
            for _ in 0..eff_iters {
                {
                    let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("bilateral_h"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &t.g_depth_b_view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    rp.set_pipeline(&self.bilateral_pipeline);
                    rp.set_bind_group(0, &t.bilateral_h_bg, &[]);
                    rp.draw(0..3, 0..1);
                }
                {
                    let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("bilateral_v"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &t.g_depth_a_view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    rp.set_pipeline(&self.bilateral_pipeline);
                    rp.set_bind_group(0, &t.bilateral_v_bg, &[]);
                    rp.draw(0..3, 0..1);
                }
            }
        }

        // 3. Deferred PBR + Cinema FX Resolve Pass -> vp_resolve
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("resolve_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.resolve_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.resolve_pipeline);
            rp.set_bind_group(0, &t.resolve_bg, &[]);
            rp.draw(0..3, 0..1);
        }

        // 4. Optional Quarter-Res HDR Thermal Bloom Extract + Blur
        if bloom_active {
            {
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("bloom_extract"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &t.bloom_a_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rp.set_pipeline(&self.bloom_extract_pipeline);
                rp.set_bind_group(0, &self.bloom_h_u_bg, &[]);
                rp.set_bind_group(1, &t.bloom_extract_bg, &[]);
                rp.draw(0..3, 0..1);
            }
            {
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("bloom_blur_h"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &t.bloom_b_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rp.set_pipeline(&self.bloom_blur_pipeline);
                rp.set_bind_group(0, &self.bloom_h_u_bg, &[]);
                rp.set_bind_group(1, &self.empty_bg, &[]);
                rp.set_bind_group(2, &t.bloom_a_sample_bg, &[]);
                rp.draw(0..3, 0..1);
            }
            {
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("bloom_blur_v"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &t.bloom_a_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rp.set_pipeline(&self.bloom_blur_pipeline);
                rp.set_bind_group(0, &self.bloom_v_u_bg, &[]);
                rp.set_bind_group(1, &self.empty_bg, &[]);
                rp.set_bind_group(2, &t.bloom_b_sample_bg, &[]);
                rp.draw(0..3, 0..1);
            }
        }

        // 4b. Fused CAS Sharpening + Theme-Aware Bloom Composite -> vp_color
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("post_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(&self.post_pipeline);
            rp.set_bind_group(0, &t.post_bg, &[]);
            rp.draw(0..3, 0..1);
        }

        // 5. Overlay Pass: Domain wireframe lines + Spark streaks + Translucent X-Ray / HE particles
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("overlay_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &t.color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            rpass.set_pipeline(&self.line_pipeline);
            rpass.set_bind_group(0, &self.line_bg, &[]);
            rpass.set_vertex_buffer(0, self.line_vb.slice(..));
            rpass.draw(0..self.line_vert_count, 0..1);

            if params.cinema_fx && params.fx_sparks && !params.is_dragging && self.spark_vert_count > 0 {
                rpass.set_vertex_buffer(0, self.spark_vb.slice(..));
                rpass.draw(0..self.spark_vert_count, 0..1);
            }

            if instances > 0 && params.has_translucent {
                rpass.set_pipeline(&self.trans_pipeline);
                rpass.set_bind_group(0, &self.particle_bg_trans, &[]);
                rpass.draw(0..6, 0..instances);
            }
        }

        self.queue.submit(Some(encoder.finish()));
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn particle_gpu_layout_is_24_bytes() {
        assert_eq!(std::mem::size_of::<super::ParticleGpu>(), 24);
    }

    #[test]
    fn uniform_layouts_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<super::UniformsGpu>() % 16, 0);
        assert_eq!(std::mem::size_of::<super::BilateralUniformsGpu>() % 16, 0);
        assert_eq!(std::mem::size_of::<super::ResolveUniformsGpu>() % 16, 0);
        assert_eq!(std::mem::size_of::<super::PostUniformsGpu>() % 16, 0);
        assert_eq!(std::mem::size_of::<super::BloomUniformsGpu>() % 16, 0);
    }

    #[test]
    fn validate_wgsl_shaders() {
        for (name, src) in [
            ("particles.wgsl", include_str!("shaders/particles.wgsl")),
            ("lines.wgsl", include_str!("shaders/lines.wgsl")),
            ("bilateral.wgsl", include_str!("shaders/bilateral.wgsl")),
            ("resolve.wgsl", include_str!("shaders/resolve.wgsl")),
            ("bloom.wgsl", include_str!("shaders/bloom.wgsl")),
            ("post.wgsl", include_str!("shaders/post.wgsl")),
        ] {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("WGSL parse error in {name}:\n{}", e.emit_to_string(src)));
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("WGSL validation error in {name}: {e:?}"));
        }
    }
}
