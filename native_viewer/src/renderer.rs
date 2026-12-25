//! Offscreen wgpu (DirectX 12 / Vulkan) 3D particle renderer with:
//! - Scaled render target (`render_scale` 0.5x..1.0x for Surface Pro 5 3K screens)
//! - 2-pass opaque + alpha-blended translucent PBR point-sprites
//! - Zero-upload drag-LOD via `lod_stride` uniform
//! - Domain bounding box, floor grid, and RGB origin axis triad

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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ParticleGpu {
    pub pos: [f32; 3],
    pub mat_id: u32,
    pub color_alpha: [f32; 4],
    pub meta: [f32; 4], // temp_k, damage, is_proj, radius_mul
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct UniformsGpu {
    pub view_proj: [[f32; 4]; 4],
    pub cam_right: [f32; 4],
    pub cam_up: [f32; 4],
    pub cam_fwd: [f32; 4],
    pub slice_min: [f32; 4],
    pub slice_max: [f32; 4],
    pub domain_center: [f32; 4],
    pub params: [f32; 4], // point_radius_m, spall_scale, hide_he, pass_mode
    pub extra: [u32; 4],  // lod_stride, slice_mode, _pad, light_theme
    pub mat_vis_mask: u32,
    pub particle_count: u32,
    pub _pad0: u32,
    pub _pad1: u32,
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
}

pub struct SceneRenderer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    opaque_pipeline: wgpu::RenderPipeline,
    trans_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    particle_bgl: wgpu::BindGroupLayout,
    uniform_opaque: wgpu::Buffer,
    uniform_trans: wgpu::Buffer,
    line_uniform: wgpu::Buffer,
    line_bg: wgpu::BindGroup,
    line_vb: wgpu::Buffer,
    line_vert_count: u32,
    particle_vb: wgpu::Buffer,
    particle_capacity: usize,
    particle_count: u32,
    particle_bg_opaque: wgpu::BindGroup,
    particle_bg_trans: wgpu::BindGroup,
    color_tex: Option<wgpu::Texture>,
    color_view: Option<wgpu::TextureView>,
    depth_view: Option<wgpu::TextureView>,
    target_size: [u32; 2],
    pub egui_tex_id: Option<egui::TextureId>,
    pub upload_ms: f32,
    last_domain: [f32; 3],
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

        let particle_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particle_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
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

        let make_p_pipe = |label: &str, depth_write: bool, blend: Option<wgpu::BlendState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&p_layout),
                vertex: wgpu::VertexState {
                    module: &p_shader,
                    entry_point: "vs_main",
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &p_shader,
                    entry_point: "fs_main",
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_format,
                        blend,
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
                    depth_write_enabled: depth_write,
                    depth_compare: wgpu::CompareFunction::LessEqual,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };

        let opaque_pipeline = make_p_pipe("particles_opaque", true, Some(wgpu::BlendState::REPLACE));
        let trans_pipeline = make_p_pipe(
            "particles_translucent",
            false,
            Some(wgpu::BlendState::ALPHA_BLENDING),
        );

        let line_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("line_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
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

        let uniform_opaque = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniform_opaque"),
            size: std::mem::size_of::<UniformsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_trans = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniform_trans"),
            size: std::mem::size_of::<UniformsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let line_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("line_uniform"),
            size: std::mem::size_of::<LineUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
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

        Self {
            device,
            queue,
            opaque_pipeline,
            trans_pipeline,
            line_pipeline,
            particle_bgl,
            uniform_opaque,
            uniform_trans,
            line_uniform,
            line_bg,
            line_vb,
            line_vert_count,
            particle_vb,
            particle_capacity: init_cap,
            particle_count: 0,
            particle_bg_opaque,
            particle_bg_trans,
            color_tex: None,
            color_view: None,
            depth_view: None,
            target_size: [0, 0],
            egui_tex_id: None,
            upload_ms: 0.0,
            last_domain: default_dom,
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

        // Wireframe domain box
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

        // Subtle floor grid on y = 0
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

        // RGB axis triad at origin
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
        {
            let (vb, cnt) = Self::build_domain_lines(&self.device, dom, light);
            self.line_vb = vb;
            self.line_vert_count = cnt;
            self.last_domain = dom;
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
            return false;
        }

        let pos = &frame.pos;
        let mats = &frame.mat_id;
        let projs = &frame.is_proj;
        let speed = frame.speed.as_deref();
        let dmg = frame.damage.as_deref();
        let pres = frame.pressure_gpa.as_deref();
        let stress = frame.stress_gpa.as_deref();
        let temp = frame.temp_k.as_deref();

        let gpu_pts: Vec<ParticleGpu> = (0..n)
            .into_par_iter()
            .map(|i| {
                let m = mats[i] as u32;
                let ip = projs[i] as f32;
                let d_val = dmg.map(|a| a[i]).unwrap_or(0.0);
                let t_val = temp.map(|a| a[i]).unwrap_or(298.0);
                let rgb = match mode {
                    VisualMode::Material => {
                        let mut c = mat_rgb_f32(m);
                        // Subtle raw-metal brighten on fractured steel/armor
                        if d_val > 0.65 && matches!(m, 0 | 4 | 9 | 12 | 17 | 18) {
                            let mix = (d_val - 0.65).min(0.35) * 0.6;
                            c[0] = (c[0] + mix * 0.28).min(1.0);
                            c[1] = (c[1] + mix * 0.30).min(1.0);
                            c[2] = (c[2] + mix * 0.34).min(1.0);
                        }
                        c
                    }
                    VisualMode::Velocity => cmap_velocity(speed.map(|a| a[i]).unwrap_or(0.0)),
                    VisualMode::Damage => cmap_damage(d_val),
                    VisualMode::Pressure => cmap_pressure(pres.map(|a| a[i]).unwrap_or(0.0)),
                    VisualMode::Stress => cmap_stress(stress.map(|a| a[i]).unwrap_or(0.0)),
                    VisualMode::Temperature => cmap_temperature(t_val),
                };
                let alpha = if translucent_xray && mode == VisualMode::Material {
                    translucent_alpha(m)
                } else {
                    1.0
                };
                let r_mul = if ip > 0.5 { 1.15 } else { 1.0 };
                ParticleGpu {
                    pos: [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]],
                    mat_id: m,
                    color_alpha: [rgb[0], rgb[1], rgb[2], alpha],
                    meta: [t_val, d_val, ip, r_mul],
                }
            })
            .collect();

        let has_trans = translucent_xray
            && mode == VisualMode::Material
            && mats.iter().any(|&m| is_translucent_mat(m as u32));

        if n > self.particle_capacity {
            let new_cap = (n as f64 * 1.25) as usize;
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

        self.queue
            .write_buffer(&self.particle_vb, 0, bytemuck::cast_slice(&gpu_pts));
        self.particle_count = n as u32;
        self.upload_ms = t0.elapsed().as_secs_f32() * 1000.0;
        has_trans
    }

    pub fn ensure_targets(&mut self, width: u32, height: u32, egui_renderer: Option<&egui_wgpu::Renderer>) -> bool {
        let w = width.max(64).min(4096);
        let h = height.max(64).min(4096);
        if self.target_size == [w, h] && self.color_view.is_some() {
            return false;
        }
        let color_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vp_color"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vp_depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        self.color_tex = Some(color_tex);
        self.color_view = Some(color_view);
        self.depth_view = Some(depth_view);
        self.target_size = [w, h];

        let _ = egui_renderer; // handled by caller via render_state.renderer.write()
        true
    }

    pub fn sync_egui_texture(&mut self, render_state: &egui_wgpu::RenderState) {
        let Some(ref view) = self.color_view else { return };
        let mut r = render_state.renderer.write();
        if let Some(id) = self.egui_tex_id {
            r.update_egui_texture_from_wgpu_texture(&self.device, view, wgpu::FilterMode::Linear, id);
        } else {
            let id = r.register_native_texture(&self.device, view, wgpu::FilterMode::Linear);
            self.egui_tex_id = Some(id);
        }
    }

    pub fn render(&self, params: &RenderParams) {
        let (Some(ref cview), Some(ref dview)) = (&self.color_view, &self.depth_view) else {
            return;
        };

        let bg = if params.light_theme {
            wgpu::Color { r: 0.80, g: 0.88, b: 0.96, a: 1.0 }
        } else {
            wgpu::Color { r: 0.04, g: 0.06, b: 0.11, a: 1.0 }
        };

        let [lx, ly, lz] = params.domain_size;
        let stride = params.lod_stride.max(1);
        let instances = (self.particle_count + stride - 1) / stride;

        let make_u = |pass_mode: f32| UniformsGpu {
            view_proj: params.view_proj.to_cols_array_2d(),
            cam_right: [params.cam_right.x, params.cam_right.y, params.cam_right.z, 0.0],
            cam_up: [params.cam_up.x, params.cam_up.y, params.cam_up.z, 0.0],
            cam_fwd: [params.cam_fwd.x, params.cam_fwd.y, params.cam_fwd.z, 0.0],
            slice_min: [params.slice_min[0], params.slice_min[1], params.slice_min[2], 0.0],
            slice_max: [params.slice_max[0], params.slice_max[1], params.slice_max[2], 0.0],
            domain_center: [lx * 0.5, ly * 0.5, lz * 0.5, 0.0],
            params: [
                params.point_radius_m,
                params.spall_scale,
                if params.hide_he { 1.0 } else { 0.0 },
                pass_mode,
            ],
            extra: [
                stride,
                if params.slice_quarter { 1 } else { 0 },
                0,
                if params.light_theme { 1 } else { 0 },
            ],
            mat_vis_mask: params.mat_vis_mask,
            particle_count: self.particle_count,
            _pad0: 0,
            _pad1: 0,
        };

        self.queue.write_buffer(&self.uniform_opaque, 0, bytemuck::bytes_of(&make_u(0.0)));
        if params.has_translucent {
            self.queue.write_buffer(&self.uniform_trans, 0, bytemuck::bytes_of(&make_u(1.0)));
        }
        let lu = LineUniforms {
            view_proj: params.view_proj.to_cols_array_2d(),
        };
        self.queue.write_buffer(&self.line_uniform, 0, bytemuck::bytes_of(&lu));

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("vp_encoder"),
        });
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("vp_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: cview,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(bg),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: dview,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            // Domain wireframe box & grid
            rpass.set_pipeline(&self.line_pipeline);
            rpass.set_bind_group(0, &self.line_bg, &[]);
            rpass.set_vertex_buffer(0, self.line_vb.slice(..));
            rpass.draw(0..self.line_vert_count, 0..1);

            if instances > 0 {
                // Pass 0: opaque particles (depth write ON)
                rpass.set_pipeline(&self.opaque_pipeline);
                rpass.set_bind_group(0, &self.particle_bg_opaque, &[]);
                rpass.draw(0..6, 0..instances);

                // Pass 1: translucent Gel / Glass / Water / Ice (depth test ON, depth write OFF)
                if params.has_translucent {
                    rpass.set_pipeline(&self.trans_pipeline);
                    rpass.set_bind_group(0, &self.particle_bg_trans, &[]);
                    rpass.draw(0..6, 0..instances);
                }
            }
        }
        self.queue.submit(Some(encoder.finish()));
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn validate_wgsl_shaders() {
        for (name, src) in [
            ("particles.wgsl", include_str!("shaders/particles.wgsl")),
            ("lines.wgsl", include_str!("shaders/lines.wgsl")),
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
