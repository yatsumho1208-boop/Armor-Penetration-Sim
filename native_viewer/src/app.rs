//! Native egui UI, camera controls, transport bar, performance scaling & bookmarks.

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, RichText, Sense, Vec2};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

use crate::exporter::{self, VideoSink};
use crate::frame_cache::AsyncFrameCache;
use crate::materials::{VisualMode, MAT_NAMES, MAT_RGB, NUM_MATERIALS};
use crate::npz_loader::{
    load_domain_size, load_frame_npz, load_static_meta, load_telemetry_csv, scan_frame_files,
    NeededFields, StaticMeta, TelemetryRow,
};
use crate::renderer::{RenderParams, SceneRenderer};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Bookmark {
    azimuth: f32,
    elevation: f32,
    distance: f32,
    pan: [f32; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DirectorKeyframe {
    frame_pos: usize,
    azimuth: f32,
    elevation: f32,
    distance: f32,
    pan: [f32; 3],
    smooth_surface: bool,
    cinema_fx: bool,
    smooth_glide: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExportFormat {
    Mp4,
    Gif,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExportRes {
    Mid540,
    Hd720,
    Fhd1080,
    Short720,
    Short1080,
    Uhd4k,
}

impl ExportRes {
    fn dims(self) -> (u32, u32) {
        match self {
            ExportRes::Mid540 => (960, 540),
            ExportRes::Hd720 => (1280, 720),
            ExportRes::Fhd1080 => (1920, 1080),
            ExportRes::Short720 => (720, 1280),
            ExportRes::Short1080 => (1080, 1920),
            ExportRes::Uhd4k => (3840, 2160),
        }
    }

    fn label(self) -> &'static str {
        match self {
            ExportRes::Mid540 => "960×540 (16:9)",
            ExportRes::Hd720 => "1280×720 (16:9 HD)",
            ExportRes::Fhd1080 => "1920×1080 (16:9 Full HD)",
            ExportRes::Short720 => "720×1280 (9:16 Short)",
            ExportRes::Short1080 => "1080×1920 (9:16 Full HD)",
            ExportRes::Uhd4k => "3840×2160 (4K UHD)",
        }
    }
}

struct ExportJob {
    sink: Option<VideoSink>,
    out_path: PathBuf,
    width: u32,
    height: u32,
    fps: u32,
    next_pos: usize,
    total_frames: usize,
    pass_idx: u8,
    pass2_mode: Option<VisualMode>,
    pass2_az_offset: f32,
    burn_hud: bool,
    saved_mode: VisualMode,
    saved_az: f32,
    use_director: bool,
    static_meta: Option<Arc<StaticMeta>>,
    saved_target_size: [u32; 2],
}

fn lerp_angle_deg(a: f32, b: f32, t: f32) -> f32 {
    let mut d = (b - a) % 360.0;
    if d > 180.0 {
        d -= 360.0;
    }
    if d < -180.0 {
        d += 360.0;
    }
    a + d * t
}

fn screen_to_target_plane(
    pos: egui::Pos2,
    rect: egui::Rect,
    vp_inv: Mat4,
    plane_pt: Vec3,
    plane_n: Vec3,
) -> Option<Vec3> {
    let u = ((pos.x - rect.left()) / rect.width().max(1.0)) * 2.0 - 1.0;
    let v = 1.0 - ((pos.y - rect.top()) / rect.height().max(1.0)) * 2.0;
    let p_near4 = vp_inv * glam::Vec4::new(u, v, 0.0, 1.0);
    let p_far4 = vp_inv * glam::Vec4::new(u, v, 1.0, 1.0);
    if p_near4.w.abs() < 1e-6 || p_far4.w.abs() < 1e-6 {
        return None;
    }
    let p_near = p_near4.truncate() / p_near4.w;
    let p_far = p_far4.truncate() / p_far4.w;
    let dir = (p_far - p_near).normalize_or_zero();
    let denom = dir.dot(plane_n);
    if denom.abs() < 1e-5 {
        return None;
    }
    let t = (plane_pt - p_near).dot(plane_n) / denom;
    if t < 0.0 {
        return None;
    }
    Some(p_near + dir * t)
}

fn world_to_screen(pt: Vec3, vp: Mat4, rect: egui::Rect) -> Option<egui::Pos2> {
    let clip = vp * glam::Vec4::new(pt.x, pt.y, pt.z, 1.0);
    if clip.w <= 1e-5 {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    if ndc.x < -1.5 || ndc.x > 1.5 || ndc.y < -1.5 || ndc.y > 1.5 {
        return None;
    }
    let sx = rect.left() + (ndc.x * 0.5 + 0.5) * rect.width();
    let sy = rect.top() + (0.5 - ndc.y * 0.5) * rect.height();
    Some(egui::pos2(sx, sy))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlicePreset {
    None,
    SideZ,
    TopY,
    AxialX,
    Quarter,
    SlabZ,
}

impl SlicePreset {
    fn label(self) -> &'static str {
        match self {
            SlicePreset::None => "Full",
            SlicePreset::SideZ => "Side (Z)",
            SlicePreset::TopY => "Top (Y)",
            SlicePreset::AxialX => "Axial (X)",
            SlicePreset::Quarter => "Quarter",
            SlicePreset::SlabZ => "Slab (Z)",
        }
    }
}

pub struct FrameViewerApp {
    renderer: SceneRenderer,
    adapter_label: String,
    cache: AsyncFrameCache,

    // Discovered run folders
    base_dir: PathBuf,
    run_dirs: Vec<(String, PathBuf)>,
    current_run_dir: Option<PathBuf>,
    frame_files: Vec<(usize, PathBuf)>,
    telemetry: HashMap<usize, TelemetryRow>,
    domain_size: [f32; 3],

    // Playback state
    cur_pos: usize,
    playing: bool,
    ping_pong: bool,
    play_dir: i32,
    play_speed: f32,
    play_accum: f32,
    last_tick: Instant,
    fps_smooth: f32,

    // Active GPU state
    uploaded_key: Option<(u64, usize, VisualMode, bool, u32)>,
    has_translucent: bool,
    last_particle_count: usize,
    last_load_ms: f32,
    status_err: Option<String>,
    status_msg: Option<String>,

    // Camera (default elevation = 0° per workspace rules!)
    azimuth_deg: f32,
    elevation_deg: f32,
    distance: f32,
    pan_offset: Vec3,
    follow_shell: bool,
    follow_armor: bool,
    dragging_cam: bool,
    bookmarks: [Option<Bookmark>; 3],

    // Visual & slicing controls
    visual_mode: VisualMode,
    translucent_xray: bool,
    hide_he: bool,
    point_radius_mm: f32,
    spall_scale: f32,
    armor_radius_scale: f32,
    proj_radius_scale: f32,
    hide_spall_dust: bool,
    smooth_surface: bool,
    smooth_iters: u32,
    cinema_fx: bool,
    fx_shadows: bool,
    fx_bloom: bool,
    fx_vignette: bool,
    fx_exposure: f32,
    fx_cad_cutaway: bool,
    fx_sparks: bool,
    fx_cas: bool,
    fx_studio_floor: bool,
    fx_rim_strength: f32,
    fx_key_yaw_deg: f32,
    mat_vis_mask: u32,
    mat_palette: [[u8; 3]; NUM_MATERIALS],
    show_only_present_mats: bool,
    slice_preset: SlicePreset,
    slice_min_n: [f32; 3],
    slice_max_n: [f32; 3],
    slice_slab_pos: f32,
    slice_slab_half: f32,

    // Performance settings
    render_scale: f32,
    drag_lod_mode: u32, // 0=Auto, 1=1x, 2=2x, 4=4x
    cache_budget_mb: usize,

    // Volumetric HE fire/smoke plume & A/B split-screen comparison
    smoke_plume: bool,
    compare_run_dir: Option<PathBuf>,
    compare_frames: Vec<(usize, PathBuf)>,
    compare_meta: Option<Arc<StaticMeta>>,
    compare_renderer: Option<SceneRenderer>,
    compare_split: f32,
    compare_uploaded_key: Option<(usize, VisualMode, bool, bool)>,
    compare_has_trans: bool,

    // UI layout
    sidebar_visible: bool,
    light_theme: bool,
    show_hud: bool,

    // 2-point mm Caliper Ruler
    ruler_mode: bool,
    ruler_pts: Vec<Vec3>,

    // Director Mode & Video Export
    director_kfs: Vec<DirectorKeyframe>,
    preview_director: bool,
    export_format: ExportFormat,
    export_res: ExportRes,
    export_fps: u32,
    export_use_director: bool,
    export_dual_view: bool,
    export_pass2_mode: VisualMode,
    export_pass2_az_offset: f32,
    export_burn_hud: bool,
    export_job: Option<ExportJob>,
}

impl FrameViewerApp {
    pub fn new(cc: &eframe::CreationContext<'_>, initial_log_dir: Option<PathBuf>) -> Self {
        let render_state = cc.wgpu_render_state.as_ref().expect("wgpu renderer required");
        let info = render_state.adapter.get_info();
        let adapter_label = format!("{} ({:?})", info.name, info.backend);
        let mut renderer = SceneRenderer::new(render_state);

        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()))
            .unwrap_or_else(|| PathBuf::from("."));
        let base_dir = if exe_dir.join("logs_3d").exists() || exe_dir.join("presets").exists() {
            exe_dir
        } else {
            PathBuf::from(".")
        };

        let workers = std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(1, 6))
            .unwrap_or(2);
        let cache_budget_mb = 512usize;
        let cache = AsyncFrameCache::new(cache_budget_mb, workers);

        let mut app = Self {
            renderer,
            adapter_label,
            cache,
            base_dir: base_dir.clone(),
            run_dirs: Vec::new(),
            current_run_dir: None,
            frame_files: Vec::new(),
            telemetry: HashMap::new(),
            domain_size: [1.8, 1.0, 0.8],
            cur_pos: 0,
            playing: false,
            ping_pong: false,
            play_dir: 1,
            play_speed: 1.0,
            play_accum: 0.0,
            last_tick: Instant::now(),
            fps_smooth: 60.0,
            uploaded_key: None,
            has_translucent: false,
            last_particle_count: 0,
            last_load_ms: 0.0,
            status_err: None,
            status_msg: None,
            azimuth_deg: 0.0,
            elevation_deg: 0.0,
            distance: 2.1,
            pan_offset: Vec3::ZERO,
            follow_shell: false,
            follow_armor: false,
            dragging_cam: false,
            bookmarks: [None, None, None],
            visual_mode: VisualMode::Material,
            translucent_xray: true,
            hide_he: false,
            point_radius_mm: 5.0,
            spall_scale: 0.10,
            armor_radius_scale: 0.40,
            proj_radius_scale: 0.40,
            hide_spall_dust: true,
            smooth_surface: true,
            smooth_iters: 1,
            cinema_fx: true,
            fx_shadows: true,
            fx_bloom: true,
            fx_vignette: true,
            fx_exposure: 1.0,
            fx_cad_cutaway: true,
            fx_sparks: true,
            fx_cas: true,
            fx_studio_floor: false,
            fx_rim_strength: 0.55,
            fx_key_yaw_deg: 32.0,
            mat_vis_mask: u32::MAX,
            mat_palette: MAT_RGB,
            show_only_present_mats: true,
            slice_preset: SlicePreset::None,
            slice_min_n: [0.0, 0.0, 0.0],
            slice_max_n: [1.0, 1.0, 1.0],
            slice_slab_pos: 0.5,
            slice_slab_half: 0.06,
            render_scale: 0.75,
            drag_lod_mode: 0,
            cache_budget_mb,
            smoke_plume: true,
            compare_run_dir: None,
            compare_frames: Vec::new(),
            compare_meta: None,
            compare_renderer: None,
            compare_split: 0.50,
            compare_uploaded_key: None,
            compare_has_trans: false,
            sidebar_visible: true,
            light_theme: false,
            show_hud: true,
            ruler_mode: false,
            ruler_pts: Vec::new(),
            director_kfs: Vec::new(),
            preview_director: false,
            export_format: ExportFormat::Mp4,
            export_res: ExportRes::Fhd1080,
            export_fps: 30,
            export_use_director: true,
            export_dual_view: false,
            export_pass2_mode: VisualMode::Damage,
            export_pass2_az_offset: 0.0,
            export_burn_hud: false,
            export_job: None,
        };

        app.load_bookmarks();
        app.load_colors();
        app.refresh_run_dirs();
        if let Some(dir) = initial_log_dir {
            if dir.is_dir() {
                app.open_run_dir(dir);
            }
        } else if let Some((_, first)) = app.run_dirs.first().cloned() {
            app.open_run_dir(first);
        }
        app.renderer.ensure_targets(960, 540, None);
        app.renderer.sync_egui_texture(render_state);
        app
    }

    fn needed_fields(&self) -> NeededFields {
        match self.visual_mode {
            VisualMode::Material => {
                let mut f = NeededFields::NONE.0;
                if self.cinema_fx || self.hide_spall_dust || self.spall_scale < 0.99 {
                    f |= NeededFields::DAMAGE.0 | NeededFields::TEMP.0;
                }
                if self.cinema_fx && self.fx_sparks {
                    f |= NeededFields::VEL.0;
                }
                NeededFields(f)
            }
            VisualMode::Velocity => NeededFields::VEL,
            VisualMode::Damage => NeededFields::DAMAGE,
            VisualMode::Pressure => NeededFields::PRESSURE,
            VisualMode::Stress => NeededFields::STRESS,
            VisualMode::Temperature => NeededFields::TEMP,
        }
    }

    fn apply_visual_preset(&mut self, preset: &str) {
        match preset {
            "studio_metal" => {
                self.visual_mode = VisualMode::Material;
                self.smooth_surface = true;
                self.smooth_iters = 1;
                self.cinema_fx = true;
                self.fx_shadows = true;
                self.fx_bloom = true;
                self.fx_vignette = true;
                self.fx_exposure = 1.0;
                self.translucent_xray = true;
                self.hide_spall_dust = true;
                self.armor_radius_scale = 0.40;
                self.proj_radius_scale = 0.40;
                self.spall_scale = 0.10;
            }
            "thermal_stress" => {
                self.visual_mode = VisualMode::Temperature;
                self.smooth_surface = true;
                self.smooth_iters = 3;
                self.cinema_fx = true;
                self.fx_shadows = true;
                self.fx_bloom = true;
                self.fx_vignette = true;
                self.fx_exposure = 1.08;
                self.translucent_xray = false;
            }
            "xray_damage" => {
                self.visual_mode = VisualMode::Damage;
                self.smooth_surface = false;
                self.cinema_fx = false;
                self.translucent_xray = false;
                self.hide_spall_dust = false;
                self.spall_scale = 0.75;
            }
            "clean_raw" => {
                self.visual_mode = VisualMode::Material;
                self.smooth_surface = false;
                self.cinema_fx = false;
                self.translucent_xray = false;
                self.hide_spall_dust = false;
                self.armor_radius_scale = 1.0;
                self.proj_radius_scale = 1.0;
                self.spall_scale = 1.0;
            }
            _ => {}
        }
        self.uploaded_key = None;
        self.request_around_current();
    }

    fn refresh_run_dirs(&mut self) {
        let mut found = Vec::new();
        let candidates = [
            ("logs_3d".to_string(), self.base_dir.join("logs_3d")),
        ];
        for (lbl, p) in candidates {
            if p.is_dir() && !scan_frame_files(&p).is_empty() {
                found.push((lbl, p));
            }
        }
        for parent_name in ["runs", "scratch"] {
            let parent = self.base_dir.join(parent_name);
            if let Ok(rd) = fs::read_dir(&parent) {
                let mut subs: Vec<_> = rd
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.is_dir() && !scan_frame_files(p).is_empty())
                    .collect();
                subs.sort();
                subs.reverse();
                for p in subs {
                    let nm = p.file_name().and_then(|s| s.to_str()).unwrap_or("run");
                    found.push((format!("{parent_name}/{nm}"), p));
                }
            }
        }
        self.run_dirs = found;
    }

    fn open_run_dir(&mut self, dir: PathBuf) {
        let frames = scan_frame_files(&dir);
        if frames.is_empty() {
            self.status_err = Some(format!("No frame_*.npz found in {}", dir.display()));
            return;
        }
        self.status_err = None;
        self.frame_files = frames;
        self.telemetry = load_telemetry_csv(&dir);
        self.domain_size = load_domain_size(&dir).unwrap_or([1.8, 1.0, 0.8]);
        self.renderer.update_domain_lines(self.domain_size, self.light_theme);
        self.cache.set_run_dir(&dir);
        self.current_run_dir = Some(dir.clone());
        self.cur_pos = 0;
        self.uploaded_key = None;
        self.playing = false;
        self.reset_camera();
        self.request_around_current();
    }

    fn reset_camera(&mut self) {
        // Default elevation = 0° (level horizontal side view per AGENTS.md)
        self.azimuth_deg = 0.0;
        self.elevation_deg = 0.0;
        let max_dim = self.domain_size[0].max(self.domain_size[1]).max(self.domain_size[2]);
        self.distance = (max_dim * 1.38).max(0.8);
        self.pan_offset = Vec3::ZERO;
    }

    fn request_around_current(&mut self) {
        let n = self.frame_files.len();
        if n == 0 {
            return;
        }
        let needed = self.needed_fields();
        let max_fit = self
            .cache
            .avg_frame_bytes()
            .map(|b| (self.cache.max_bytes / b).max(1))
            .unwrap_or(8);
        let ahead = max_fit.saturating_sub(1).min(6);
        let step = if self.play_dir >= 0 { 1isize } else { -1isize };
        let mut window = Vec::with_capacity(ahead + 1);
        window.push(self.cur_pos);
        for k in 1..=ahead {
            let p = (self.cur_pos as isize + step * k as isize).rem_euclid(n as isize) as usize;
            if !window.contains(&p) {
                window.push(p);
            }
        }
        self.cache.prune_queue_except(&window);
        for (i, &p) in window.iter().enumerate() {
            let (fi, fp) = &self.frame_files[p];
            self.cache.request(p, *fi, fp.clone(), needed, i == 0);
        }
    }

    fn prefetch_all(&self) {
        let n = self.frame_files.len();
        if n == 0 {
            return;
        }
        let needed = self.needed_fields();
        self.cache.clear_queue();
        let max_cacheable = self
            .cache
            .avg_frame_bytes()
            .map(|b| (self.cache.max_bytes / b).max(1))
            .unwrap_or(16)
            .min(n);
        for k in 0..max_cacheable {
            let p = (self.cur_pos + k) % n;
            let (fi, fp) = &self.frame_files[p];
            self.cache.request(p, *fi, fp.clone(), needed, k == 0);
        }
    }

    fn apply_slice_preset(&mut self, preset: SlicePreset) {
        self.slice_preset = preset;
        match preset {
            SlicePreset::None => {
                self.slice_min_n = [0.0, 0.0, 0.0];
                self.slice_max_n = [1.0, 1.0, 1.0];
            }
            SlicePreset::SideZ => {
                self.slice_min_n = [0.0, 0.0, 0.0];
                self.slice_max_n = [1.0, 1.0, 0.5];
                self.azimuth_deg = 0.0;
                self.elevation_deg = 0.0;
            }
            SlicePreset::TopY => {
                self.slice_min_n = [0.0, 0.0, 0.0];
                self.slice_max_n = [1.0, 0.5, 1.0];
                self.azimuth_deg = 0.0;
                self.elevation_deg = 80.0;
            }
            SlicePreset::AxialX => {
                self.slice_min_n = [0.0, 0.0, 0.0];
                self.slice_max_n = [0.5, 1.0, 1.0];
                self.azimuth_deg = 90.0;
                self.elevation_deg = 0.0;
            }
            SlicePreset::Quarter => {
                self.slice_min_n = [0.0, 0.0, 0.0];
                self.slice_max_n = [1.0, 1.0, 1.0];
                self.azimuth_deg = 40.0;
                self.elevation_deg = 22.0;
            }
            SlicePreset::SlabZ => {
                let lo = (self.slice_slab_pos - self.slice_slab_half).clamp(0.0, 1.0);
                let hi = (self.slice_slab_pos + self.slice_slab_half).clamp(0.0, 1.0);
                self.slice_min_n = [0.0, 0.0, lo];
                self.slice_max_n = [1.0, 1.0, hi];
                self.azimuth_deg = 0.0;
                self.elevation_deg = 0.0;
            }
        }
    }

    fn bookmarks_path(&self) -> PathBuf {
        self.base_dir.join("native_viewer_bookmarks.json")
    }

    fn load_bookmarks(&mut self) {
        if let Ok(txt) = fs::read_to_string(self.bookmarks_path()) {
            if let Ok(v) = serde_json::from_str::<[Option<Bookmark>; 3]>(&txt) {
                self.bookmarks = v;
            }
        }
    }

    fn save_bookmarks(&self) {
        if let Ok(txt) = serde_json::to_string_pretty(&self.bookmarks) {
            let _ = fs::write(self.bookmarks_path(), txt);
        }
    }

    fn colors_path(&self) -> PathBuf {
        self.base_dir.join("native_viewer_colors.json")
    }

    fn load_colors(&mut self) {
        if let Ok(txt) = fs::read_to_string(self.colors_path()) {
            if let Ok(v) = serde_json::from_str::<Vec<[u8; 3]>>(&txt) {
                for (i, c) in v.into_iter().take(NUM_MATERIALS).enumerate() {
                    self.mat_palette[i] = c;
                }
            }
        }
    }

    fn save_colors(&self) {
        if let Ok(txt) = serde_json::to_string_pretty(&self.mat_palette.to_vec()) {
            let _ = fs::write(self.colors_path(), txt);
        }
    }

    fn add_or_update_kf(&mut self) {
        let kf = DirectorKeyframe {
            frame_pos: self.cur_pos,
            azimuth: self.azimuth_deg,
            elevation: self.elevation_deg,
            distance: self.distance,
            pan: self.pan_offset.to_array(),
            smooth_surface: self.smooth_surface,
            cinema_fx: self.cinema_fx,
            smooth_glide: true,
        };
        if let Some(existing) = self.director_kfs.iter_mut().find(|k| k.frame_pos == self.cur_pos) {
            *existing = kf;
        } else {
            self.director_kfs.push(kf);
            self.director_kfs.sort_by_key(|k| k.frame_pos);
        }
        self.status_msg = Some(format!("Saved keyframe #{} at frame {}", self.director_kfs.len(), self.cur_pos + 1));
    }

    fn evaluate_director_at(&self, pos: usize) -> Option<(f32, f32, f32, Vec3, bool, bool)> {
        let kfs = &self.director_kfs;
        if kfs.is_empty() {
            return None;
        }
        if kfs.len() == 1 || pos <= kfs[0].frame_pos {
            let k = &kfs[0];
            return Some((k.azimuth, k.elevation, k.distance, Vec3::from_array(k.pan), k.smooth_surface, k.cinema_fx));
        }
        if pos >= kfs[kfs.len() - 1].frame_pos {
            let k = &kfs[kfs.len() - 1];
            return Some((k.azimuth, k.elevation, k.distance, Vec3::from_array(k.pan), k.smooth_surface, k.cinema_fx));
        }
        for w in kfs.windows(2) {
            let (a, b) = (&w[0], &w[1]);
            if pos >= a.frame_pos && pos <= b.frame_pos {
                let span = (b.frame_pos - a.frame_pos).max(1) as f32;
                let t_lin = ((pos - a.frame_pos) as f32 / span).clamp(0.0, 1.0);
                let t = if a.smooth_glide {
                    0.5 - 0.5 * (t_lin * std::f32::consts::PI).cos()
                } else {
                    0.0
                };
                let az = lerp_angle_deg(a.azimuth, b.azimuth, t);
                let el = a.elevation + (b.elevation - a.elevation) * t;
                let dist = a.distance + (b.distance - a.distance) * t;
                let pan = Vec3::from_array(a.pan).lerp(Vec3::from_array(b.pan), t);
                return Some((az, el, dist, pan, a.smooth_surface, a.cinema_fx));
            }
        }
        None
    }

    fn snap_png(&mut self) {
        if self.renderer.target_size() == [0, 0] {
            self.status_err = Some("No rendered frame available to snapshot.".to_string());
            return;
        }
        let default_name = format!("aps_frame_{:04}.png", self.cur_pos + 1);
        let Some(path) = rfd::FileDialog::new()
            .add_filter("PNG Image", &["png"])
            .set_file_name(&default_name)
            .save_file()
        else {
            return;
        };
        match self.renderer.readback_rgba().and_then(|(w, h, rgba)| exporter::save_png(&path, w, h, rgba)) {
            Ok(()) => {
                self.status_err = None;
                self.status_msg = Some(format!("Saved snapshot: {}", path.display()));
            }
            Err(e) => {
                self.status_err = Some(e);
            }
        }
    }

    fn start_export_video(&mut self) {
        if self.frame_files.is_empty() {
            self.status_err = Some("Load a run folder before exporting video.".to_string());
            return;
        }
        let (ext, filter_name) = match self.export_format {
            ExportFormat::Mp4 => ("mp4", "MP4 Video"),
            ExportFormat::Gif => ("gif", "Animated GIF"),
        };
        let default_name = format!("aps_export.{ext}");
        let Some(out_path) = rfd::FileDialog::new()
            .add_filter(filter_name, &[ext])
            .set_file_name(&default_name)
            .save_file()
        else {
            return;
        };
        let (w, h) = self.export_res.dims();
        let sink_res = match self.export_format {
            ExportFormat::Mp4 => VideoSink::open_mp4(&out_path, w, h, self.export_fps),
            ExportFormat::Gif => VideoSink::open_gif(&out_path),
        };
        let sink = match sink_res {
            Ok(s) => s,
            Err(e) => {
                self.status_err = Some(e);
                return;
            }
        };
        let static_meta = self.current_run_dir.as_deref().and_then(load_static_meta).map(Arc::new);
        self.playing = false;
        self.status_err = None;
        self.status_msg = Some(format!("Exporting {} ({w}×{h} @ {} FPS)...", out_path.display(), self.export_fps));
        self.export_job = Some(ExportJob {
            sink: Some(sink),
            out_path,
            width: w,
            height: h,
            fps: self.export_fps,
            next_pos: 0,
            total_frames: self.frame_files.len(),
            pass_idx: 0,
            pass2_mode: if self.export_dual_view { Some(self.export_pass2_mode) } else { None },
            pass2_az_offset: self.export_pass2_az_offset,
            burn_hud: self.export_burn_hud,
            saved_mode: self.visual_mode,
            saved_az: self.azimuth_deg,
            use_director: self.export_use_director && !self.director_kfs.is_empty(),
            static_meta,
            saved_target_size: self.renderer.target_size(),
        });
    }

    fn step_export_job(&mut self, ctx: &egui::Context) {
        let Some(mut job) = self.export_job.take() else { return };
        if job.next_pos >= job.total_frames {
            if job.pass_idx == 0 {
                if let Some(p2_mode) = job.pass2_mode {
                    job.pass_idx = 1;
                    job.next_pos = 0;
                    self.visual_mode = p2_mode;
                    self.azimuth_deg = (job.saved_az + job.pass2_az_offset) % 360.0;
                    self.uploaded_key = None;
                    self.status_msg = Some(format!(
                        "Exporting pass 2/2 ({})...",
                        p2_mode.label()
                    ));
                    self.export_job = Some(job);
                    ctx.request_repaint();
                    return;
                }
            }
            if let Some(sink) = job.sink.take() {
                match sink.finish() {
                    Ok(()) => {
                        self.status_msg = Some(format!("Export complete: {}", job.out_path.display()));
                    }
                    Err(e) => {
                        self.status_err = Some(e);
                    }
                }
            }
            self.visual_mode = job.saved_mode;
            self.azimuth_deg = job.saved_az;
            self.uploaded_key = None;
            let [sw, sh] = job.saved_target_size;
            if sw >= 64 && sh >= 64 {
                self.renderer.ensure_targets(sw, sh, None);
                self.renderer.egui_tex_id = None;
            }
            return;
        }

        let pos = job.next_pos;
        let saved_cam = (
            self.azimuth_deg,
            self.elevation_deg,
            self.distance,
            self.pan_offset,
            self.smooth_surface,
            self.cinema_fx,
        );
        if job.use_director {
            if let Some((az, el, dist, pan, sm, cin)) = self.evaluate_director_at(pos) {
                self.azimuth_deg = if job.pass_idx == 1 { (az + job.pass2_az_offset) % 360.0 } else { az };
                self.elevation_deg = el;
                self.distance = dist;
                self.pan_offset = pan;
                self.smooth_surface = sm;
                self.cinema_fx = cin;
            }
        }

        let needed = self.needed_fields();
        let (fi, fp) = self.frame_files[pos].clone();
        self.renderer.fx_sparks = self.fx_sparks;
        let upload_res: Result<Vec3, String> = (|| {
            let mut cam_target = Vec3::new(
                self.domain_size[0] * 0.5,
                self.domain_size[1] * 0.5,
                self.domain_size[2] * 0.5,
            ) + self.pan_offset;
            if let Some(df) = self.cache.get(pos, needed) {
                if self.follow_shell {
                    if let Some(c) = df.projectile_centroid() {
                        cam_target = Vec3::from_array(c) + self.pan_offset;
                    }
                } else if self.follow_armor {
                    if let Some(c) = df.armor_centroid() {
                        cam_target = Vec3::from_array(c) + self.pan_offset;
                    }
                }
                self.has_translucent = self.renderer.upload_frame(df, self.visual_mode, self.translucent_xray);
            } else {
                let df = load_frame_npz(&fp, fi, needed, job.static_meta.as_ref())?;
                if self.follow_shell {
                    if let Some(c) = df.projectile_centroid() {
                        cam_target = Vec3::from_array(c) + self.pan_offset;
                    }
                } else if self.follow_armor {
                    if let Some(c) = df.armor_centroid() {
                        cam_target = Vec3::from_array(c) + self.pan_offset;
                    }
                }
                self.has_translucent = self.renderer.upload_frame(&df, self.visual_mode, self.translucent_xray);
            }
            self.uploaded_key = None; // Force UI refresh after export finishes
            Ok(cam_target)
        })();

        let frame_res: Result<(), String> = upload_res.and_then(|cam_target| {
            self.renderer.ensure_targets(job.width, job.height, None);
            let (vp, eye, right, up, fwd) = self.compute_camera(job.width as f32 / job.height as f32, cam_target);
            let [lx, ly, lz] = self.domain_size;
            self.renderer.render(&RenderParams {
                view_proj: vp,
                cam_pos: eye,
                cam_right: right,
                cam_up: up,
                cam_fwd: fwd,
                domain_size: self.domain_size,
                slice_min: [self.slice_min_n[0] * lx, self.slice_min_n[1] * ly, self.slice_min_n[2] * lz],
                slice_max: [self.slice_max_n[0] * lx, self.slice_max_n[1] * ly, self.slice_max_n[2] * lz],
                slice_quarter: self.slice_preset == SlicePreset::Quarter,
                point_radius_m: self.point_radius_mm * 0.001,
                spall_scale: self.spall_scale,
                hide_he: self.hide_he,
                mat_vis_mask: self.mat_vis_mask,
                lod_stride: 1,
                light_theme: self.light_theme,
                has_translucent: self.has_translucent,
                smooth_surface: self.smooth_surface,
                smooth_iters: self.smooth_iters,
                armor_radius_scale: self.armor_radius_scale,
                proj_radius_scale: self.proj_radius_scale,
                hide_spall_dust: self.hide_spall_dust,
                cinema_fx: self.cinema_fx,
                fx_shadows: self.fx_shadows,
                fx_bloom: self.fx_bloom,
                fx_vignette: self.fx_vignette,
                fx_exposure: self.fx_exposure,
                fx_cad_cutaway: self.fx_cad_cutaway,
                fx_sparks: self.fx_sparks,
                fx_cas: self.fx_cas,
                fx_studio_floor: self.fx_studio_floor,
                fx_rim_strength: self.fx_rim_strength,
                fx_key_yaw_deg: self.fx_key_yaw_deg,
                is_material_mode: self.visual_mode == VisualMode::Material,
                is_dragging: false,
                mat_palette: self.mat_palette,
            });
            let (rw, rh, mut rgba) = self.renderer.readback_rgba()?;
            if job.burn_hud {
                let l1 = format!("APS 3D LAB V9.15.1  |  {}", self.visual_mode.label());
                let l2 = if let Some(tel) = self.telemetry.get(&fi) {
                    format!(
                        "FRAME {:04}/{:04}  T={:.1}µs  V={:.0}m/s  P={:.1}GPa  D={:.2}",
                        pos + 1, job.total_frames, tel.time_us, tel.v_pen_ms, tel.p_max_gpa, tel.d_max
                    )
                } else {
                    format!("FRAME {:04}/{:04}  AZ={:.0}°  EL={:.0}°", pos + 1, job.total_frames, self.azimuth_deg, self.elevation_deg)
                };
                exporter::burn_telemetry_hud(&mut rgba, rw, rh, &l1, &l2, self.light_theme);
            }
            let sink = job.sink.as_mut().ok_or_else(|| "Video sink closed".to_string())?;
            sink.write_frame(rw, rh, rgba, job.fps)
        });

        self.azimuth_deg = saved_cam.0;
        self.elevation_deg = saved_cam.1;
        self.distance = saved_cam.2;
        self.pan_offset = saved_cam.3;
        self.smooth_surface = saved_cam.4;
        self.cinema_fx = saved_cam.5;

        match frame_res {
            Ok(()) => {
                job.next_pos += 1;
                self.export_job = Some(job);
                ctx.request_repaint();
            }
            Err(e) => {
                self.visual_mode = job.saved_mode;
                self.azimuth_deg = job.saved_az;
                self.uploaded_key = None;
                self.status_err = Some(format!("Export failed at frame {}: {e}", pos + 1));
                let [sw, sh] = job.saved_target_size;
                if sw >= 64 && sh >= 64 {
                    self.renderer.ensure_targets(sw, sh, None);
                    self.renderer.egui_tex_id = None;
                }
            }
        }
    }

    fn handle_hotkeys(&mut self, ctx: &egui::Context) {
        if ctx.wants_keyboard_input() {
            return;
        }
        ctx.input(|inp| {
            if inp.key_pressed(egui::Key::Space) {
                self.playing = !self.playing;
            }
            if inp.key_pressed(egui::Key::ArrowRight) && !self.frame_files.is_empty() {
                self.playing = false;
                self.cur_pos = (self.cur_pos + 1).min(self.frame_files.len() - 1);
                self.request_around_current();
            }
            if inp.key_pressed(egui::Key::ArrowLeft) && !self.frame_files.is_empty() {
                self.playing = false;
                self.cur_pos = self.cur_pos.saturating_sub(1);
                self.request_around_current();
            }
            if inp.key_pressed(egui::Key::Home) {
                self.playing = false;
                self.cur_pos = 0;
                self.request_around_current();
            }
            if inp.key_pressed(egui::Key::End) && !self.frame_files.is_empty() {
                self.playing = false;
                self.cur_pos = self.frame_files.len() - 1;
                self.request_around_current();
            }
            if inp.key_pressed(egui::Key::R) {
                self.reset_camera();
            }
            if inp.key_pressed(egui::Key::T) {
                self.translucent_xray = !self.translucent_xray;
                self.uploaded_key = None;
            }
            if inp.key_pressed(egui::Key::S) {
                self.smooth_surface = !self.smooth_surface;
            }
            if inp.key_pressed(egui::Key::C) {
                self.cinema_fx = !self.cinema_fx;
                self.uploaded_key = None;
                self.request_around_current();
            }
            if inp.key_pressed(egui::Key::Tab) || inp.key_pressed(egui::Key::F11) {
                self.sidebar_visible = !self.sidebar_visible;
            }
            if inp.key_pressed(egui::Key::H) {
                self.show_hud = !self.show_hud;
            }
            if inp.key_pressed(egui::Key::Escape) && !self.ruler_pts.is_empty() {
                self.ruler_pts.clear();
            }
            for (slot, key) in [(0, egui::Key::Num1), (1, egui::Key::Num2), (2, egui::Key::Num3)] {
                if inp.key_pressed(key) {
                    if let Some(bm) = &self.bookmarks[slot] {
                        self.azimuth_deg = bm.azimuth;
                        self.elevation_deg = bm.elevation;
                        self.distance = bm.distance;
                        self.pan_offset = Vec3::from_array(bm.pan);
                    }
                }
            }
        });
    }

    fn compute_camera(&self, aspect: f32, target: Vec3) -> (Mat4, Vec3, Vec3, Vec3, Vec3) {
        let az = self.azimuth_deg.to_radians();
        let el = self.elevation_deg.clamp(-88.0, 88.0).to_radians();
        // Azimuth 0°, Elevation 0° -> camera on +Z looking toward -Z (level side view!)
        let offset = Vec3::new(
            self.distance * el.cos() * az.sin(),
            self.distance * el.sin(),
            self.distance * el.cos() * az.cos(),
        );
        let eye = target + offset;
        let fwd = (target - eye).normalize_or_zero();
        let world_up = if el.cos().abs() < 0.02 { Vec3::NEG_Z } else { Vec3::Y };
        let right = fwd.cross(world_up).normalize_or_zero();
        let up = right.cross(fwd).normalize_or_zero();
        let view = Mat4::look_at_rh(eye, target, up);
        let proj = Mat4::perspective_rh(
            crate::renderer::FOV_Y_DEG.to_radians(),
            aspect.max(0.1),
            crate::renderer::Z_NEAR,
            crate::renderer::Z_FAR,
        );
        (proj * view, eye, right, up, fwd)
    }

    fn current_lod_stride(&self) -> u32 {
        if self.drag_lod_mode > 0 {
            return self.drag_lod_mode;
        }
        if self.dragging_cam {
            if self.last_particle_count >= 1_500_000 {
                4
            } else if self.last_particle_count >= 400_000 {
                2
            } else {
                1
            }
        } else {
            1
        }
    }
}

impl eframe::App for FrameViewerApp {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_tick).as_secs_f32().clamp(0.0005, 0.25);
        self.last_tick = now;
        let inst_fps = 1.0 / dt;
        self.fps_smooth = self.fps_smooth * 0.90 + inst_fps * 0.10;

        self.handle_hotkeys(ctx);

        // Apply theme
        ctx.set_visuals(if self.light_theme {
            egui::Visuals::light()
        } else {
            egui::Visuals::dark()
        });

        // Poll async decoder completions
        for (pos, res) in self.cache.poll_completed(self.cur_pos) {
            if let Err(e) = res {
                self.status_err = Some(format!("Frame {pos}: {e}"));
                if pos == self.cur_pos {
                    self.playing = false;
                }
            }
        }

        // Upload active frame if changed (check readiness before advancing playback)
        let needed = self.needed_fields();
        let wanted_key = (
            self.cache.generation,
            self.cur_pos,
            self.visual_mode,
            self.translucent_xray,
            needed.0,
        );
        let mut cam_target = Vec3::new(
            self.domain_size[0] * 0.5,
            self.domain_size[1] * 0.5,
            self.domain_size[2] * 0.5,
        ) + self.pan_offset;

        if !self.frame_files.is_empty() {
            let need_upload = self.uploaded_key != Some(wanted_key);
            if let Some(df) = self.cache.get(self.cur_pos, needed) {
                if self.follow_shell {
                    if let Some(c) = df.projectile_centroid() {
                        cam_target = Vec3::from_array(c) + self.pan_offset;
                    }
                } else if self.follow_armor {
                    if let Some(c) = df.armor_centroid() {
                        cam_target = Vec3::from_array(c) + self.pan_offset;
                    }
                }
                if need_upload {
                    self.has_translucent = self.renderer.upload_frame(df, self.visual_mode, self.translucent_xray);
                    self.last_particle_count = df.num_particles;
                    self.last_load_ms = df.load_ms;
                    self.uploaded_key = Some(wanted_key);
                }
            } else {
                let (fi, fp) = &self.frame_files[self.cur_pos];
                self.cache.request(self.cur_pos, *fi, fp.clone(), needed, true);
            }
        }
        let current_ready = self.uploaded_key == Some(wanted_key);

        // Playback advance: hold playhead until current frame finishes decoding & uploading
        if self.playing && !self.frame_files.is_empty() {
            if current_ready {
                self.play_accum += dt * (20.0 * self.play_speed);
                if self.play_accum >= 1.0 {
                    self.play_accum = (self.play_accum - 1.0).min(0.5);
                    let n = self.frame_files.len() as isize;
                    let mut next = self.cur_pos as isize + self.play_dir as isize;
                    if self.ping_pong {
                        if next >= n {
                            next = (n - 1).max(0);
                            self.play_dir = -1;
                        } else if next < 0 {
                            next = 0;
                            self.play_dir = 1;
                        }
                    } else {
                        next = next.rem_euclid(n);
                    }
                    self.cur_pos = next as usize;
                    self.request_around_current();
                }
            } else {
                self.play_accum = 0.0;
            }
            ctx.request_repaint_after(Duration::from_millis(16));
        } else if (!current_ready && !self.frame_files.is_empty()) || self.cache.pending_count() > 0 {
            ctx.request_repaint_after(Duration::from_millis(16));
        }

        // --- Bottom Video-Editor Transport Bar (always visible even in Zen mode) ---
        egui::TopBottomPanel::bottom("transport")
            .resizable(false)
            .exact_height(58.0)
            .show(ctx, |ui| {
                ui.add_space(4.0);
                // Green cache progress indicator strip above slider
                let n = self.frame_files.len();
                if n > 0 {
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 5.0), Sense::hover());
                    let cell_w = rect.width() / n as f32;
                    let painter = ui.painter();
                    painter.rect_filled(rect, 2.0, Color32::from_gray(40));
                    for i in 0..n {
                        if self.cache.is_cached(i) {
                            let r = egui::Rect::from_min_size(
                                egui::pos2(rect.left() + i as f32 * cell_w, rect.top()),
                                egui::vec2(cell_w.max(1.5), rect.height()),
                            );
                            painter.rect_filled(r, 0.0, Color32::from_rgb(34, 197, 94));
                        }
                    }
                }

                ui.horizontal(|ui| {
                    if ui.button("|<").on_hover_text("First (Home)").clicked() {
                        self.playing = false;
                        self.cur_pos = 0;
                        self.request_around_current();
                    }
                    if ui.button("<").on_hover_text("Prev (←)").clicked() {
                        self.playing = false;
                        self.cur_pos = self.cur_pos.saturating_sub(1);
                        self.request_around_current();
                    }
                    let play_lbl = if self.playing { "⏸ Pause" } else { "▶ Play" };
                    if ui.button(play_lbl).on_hover_text("Play/Pause (Space)").clicked() {
                        self.playing = !self.playing;
                    }
                    if ui.button(">").on_hover_text("Next (→)").clicked() && n > 0 {
                        self.playing = false;
                        self.cur_pos = (self.cur_pos + 1).min(n - 1);
                        self.request_around_current();
                    }
                    if ui.button(">|").on_hover_text("Last (End)").clicked() && n > 0 {
                        self.playing = false;
                        self.cur_pos = n - 1;
                        self.request_around_current();
                    }

                    let max_idx = n.saturating_sub(1);
                    let mut slider_val = self.cur_pos;
                    let w = (ui.available_width() - 320.0).max(120.0);
                    let resp = ui.add_sized(
                        [w, 20.0],
                        egui::Slider::new(&mut slider_val, 0..=max_idx).show_value(false),
                    );
                    if resp.changed() {
                        self.playing = false;
                        self.cur_pos = slider_val;
                        self.request_around_current();
                    }

                    ui.label(format!("{:04}/{:04}", self.cur_pos + usize::from(n > 0), n));
                    if !current_ready && n > 0 {
                        ui.label(
                            RichText::new("⏳ Loading...")
                                .color(Color32::from_rgb(251, 191, 36))
                                .size(11.0),
                        );
                    }
                    egui::ComboBox::from_id_salt("speed_cb")
                        .width(56.0)
                        .selected_text(format!("{}x", self.play_speed))
                        .show_ui(ui, |ui| {
                            for sp in [0.25, 0.5, 1.0, 2.0] {
                                ui.selectable_value(&mut self.play_speed, sp, format!("{sp}x"));
                            }
                        });
                    ui.checkbox(&mut self.ping_pong, "Bounce");
                    if ui.button("⚡ Cache All").on_hover_text("Prefetch frames into RAM cache (up to Cache MB budget)").clicked() {
                        self.prefetch_all();
                    }
                });
            });

        // Step non-blocking GPU video export (1 frame per tick) if active
        if self.export_job.is_some() {
            self.step_export_job(ctx);
        }

        // Apply Director keyframe interpolation during interactive preview
        if self.export_job.is_none() && self.preview_director && !self.director_kfs.is_empty() {
            if let Some((az, el, dist, pan, sm, cin)) = self.evaluate_director_at(self.cur_pos) {
                self.azimuth_deg = az;
                self.elevation_deg = el;
                self.distance = dist;
                self.pan_offset = pan;
                self.smooth_surface = sm;
                self.cinema_fx = cin;
            }
        }

        // --- Top Compact Camera Bar ---
        egui::TopBottomPanel::top("topbar").exact_height(34.0).show(ctx, |ui| {
            ui.horizontal_centered(|ui| {
                ui.label(RichText::new("⚡ APS NATIVE VIEWER v9.15.1").strong().color(Color32::from_rgb(56, 189, 248)));
                ui.separator();
                if ui.button(if self.sidebar_visible { "⛶ Zen (Tab)" } else { "☰ Panel (Tab)" }).clicked() {
                    self.sidebar_visible = !self.sidebar_visible;
                }
                if ui.button("Level 0°").on_hover_text("Snap elevation to level horizontal 0°").clicked() {
                    self.elevation_deg = 0.0;
                }
                for (lbl, az, el) in [
                    ("Side 0°", 0.0f32, 0.0f32),
                    ("Iso", 35.0, 18.0),
                    ("Top", 0.0, 82.0),
                    ("Front", 90.0, 0.0),
                    ("Rear", -90.0, 0.0),
                ] {
                    if ui.button(lbl).clicked() {
                        self.azimuth_deg = az;
                        self.elevation_deg = el;
                    }
                }
                ui.checkbox(&mut self.follow_shell, "Follow Shell");
                ui.checkbox(&mut self.follow_armor, "Follow Armor");
                ui.separator();
                if ui.button(format!("📌 +KF({})", self.director_kfs.len())).on_hover_text("Add/Update Director Keyframe at current frame").clicked() {
                    self.add_or_update_kf();
                }
                ui.checkbox(&mut self.preview_director, "Prev KF");
                let r_lbl = if self.ruler_mode { "📏 Ruler: ON" } else { "📏 Ruler" };
                if ui.selectable_label(self.ruler_mode, r_lbl).on_hover_text("2-point caliper ruler (Right-click or Esc to clear)").clicked() {
                    self.ruler_mode = !self.ruler_mode;
                }
                if ui.button("📸 Snap").on_hover_text("Save current GPU frame as PNG").clicked() {
                    self.snap_png();
                }
                ui.separator();
                for slot in 0..3 {
                    let lbl = if self.bookmarks[slot].is_some() { format!("★{}", slot + 1) } else { format!("☆{}", slot + 1) };
                    let b = ui.button(lbl).on_hover_text("Click to jump, Shift+Click to save");
                    if b.clicked() {
                        if ui.input(|i| i.modifiers.shift) || self.bookmarks[slot].is_none() {
                            self.bookmarks[slot] = Some(Bookmark {
                                azimuth: self.azimuth_deg,
                                elevation: self.elevation_deg,
                                distance: self.distance,
                                pan: self.pan_offset.to_array(),
                            });
                            self.save_bookmarks();
                        } else if let Some(bm) = &self.bookmarks[slot] {
                            self.azimuth_deg = bm.azimuth;
                            self.elevation_deg = bm.elevation;
                            self.distance = bm.distance;
                            self.pan_offset = Vec3::from_array(bm.pan);
                        }
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button(if self.light_theme { "🌙" } else { "☀" }).clicked() {
                        self.light_theme = !self.light_theme;
                        self.renderer.update_domain_lines(self.domain_size, self.light_theme);
                    }
                    if ui.selectable_label(self.show_hud, "HUD").on_hover_text("Toggle Viewport Telemetry HUD (H)").clicked() {
                        self.show_hud = !self.show_hud;
                    }
                    let cin_lbl = if self.cinema_fx { "🎬 Cinema: ON" } else { "🎬 Cinema: OFF" };
                    if ui.selectable_label(self.cinema_fx, cin_lbl).on_hover_text("Toggle Cinema FX PBR/SSAO/Bloom/ACES (C)").clicked() {
                        self.cinema_fx = !self.cinema_fx;
                        self.uploaded_key = None;
                        self.request_around_current();
                    }
                    let sm_lbl = if self.smooth_surface { "✨ Smooth: ON" } else { "⚪ Smooth: OFF" };
                    if ui.selectable_label(self.smooth_surface, sm_lbl).on_hover_text("Toggle Smooth Plate Fusion (S)").clicked() {
                        self.smooth_surface = !self.smooth_surface;
                    }
                    ui.label(
                        RichText::new(format!("{:.0} FPS | {:.1} ms | {:.0}k pts", self.fps_smooth, self.last_load_ms, self.last_particle_count as f32 / 1000.0))
                            .monospace()
                            .size(11.0),
                    );
                });
            });
        });

        // --- Left Collapsible Sidebar ---
        if self.sidebar_visible {
            egui::SidePanel::left("sidebar")
                .resizable(true)
                .default_width(275.0)
                .min_width(225.0)
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        ui.heading("Run Folder");
                        ui.horizontal(|ui| {
                            let cur_label = self
                                .current_run_dir
                                .as_ref()
                                .and_then(|p| p.file_name().and_then(|s| s.to_str()))
                                .unwrap_or("Select run...");
                            egui::ComboBox::from_id_salt("run_cb")
                                .width(155.0)
                                .selected_text(cur_label)
                                .show_ui(ui, |ui| {
                                    let list = self.run_dirs.clone();
                                    for (lbl, path) in list {
                                        let sel = self.current_run_dir.as_ref() == Some(&path);
                                        if ui.selectable_label(sel, lbl).clicked() {
                                            self.open_run_dir(path);
                                        }
                                    }
                                });
                            if ui.button("Open...").clicked() {
                                if let Some(folder) = rfd::FileDialog::new().pick_folder() {
                                    self.open_run_dir(folder);
                                }
                            }
                        });
                        if ui.button("↻ Rescan Runs").clicked() {
                            self.refresh_run_dirs();
                        }

                        if let Some(ref err) = self.status_err {
                            ui.colored_label(Color32::from_rgb(248, 113, 113), err);
                        }
                        if let Some(ref msg) = self.status_msg {
                            ui.colored_label(Color32::from_rgb(52, 211, 153), msg);
                        }

                        ui.separator();
                        ui.heading("Rendering & Color");
                        egui::ComboBox::from_id_salt("mode_cb")
                            .width(200.0)
                            .selected_text(self.visual_mode.label())
                            .show_ui(ui, |ui| {
                                for m in VisualMode::ALL {
                                    if ui.selectable_value(&mut self.visual_mode, m, m.label()).clicked() {
                                        self.uploaded_key = None;
                                        self.request_around_current();
                                    }
                                }
                            });
                        if ui.checkbox(&mut self.translucent_xray, "Translucent Gel/Glass/Water (T)").changed() {
                            self.uploaded_key = None;
                        }
                        ui.checkbox(&mut self.hide_he, "Hide Explosive (HE/ERA)");
                        ui.add(egui::Slider::new(&mut self.point_radius_mm, 1.5..=14.0).text("Point mm"));

                        ui.add_space(3.0);
                        ui.label(RichText::new("Visual Look Presets").size(11.0).color(Color32::from_gray(175)));
                        ui.horizontal_wrapped(|ui| {
                            if ui.button("✨ Studio Metal").clicked() {
                                self.apply_visual_preset("studio_metal");
                            }
                            if ui.button("🔥 Thermal").clicked() {
                                self.apply_visual_preset("thermal_stress");
                            }
                            if ui.button("🩻 X-Ray Damage").clicked() {
                                self.apply_visual_preset("xray_damage");
                            }
                            if ui.button("⚪ Clean Raw").clicked() {
                                self.apply_visual_preset("clean_raw");
                            }
                        });

                        ui.separator();
                        ui.heading("Smooth Surface & Cinema FX");
                        ui.checkbox(&mut self.smooth_surface, "Solid Plate Fusion (Smooth) (S)");
                        ui.add_enabled(
                            self.smooth_surface,
                            egui::Slider::new(&mut self.smooth_iters, 1..=6).text("Smooth Passes"),
                        );
                        ui.add(egui::Slider::new(&mut self.armor_radius_scale, 0.2..=2.2).text("Armor Overlap"));
                        ui.add(egui::Slider::new(&mut self.proj_radius_scale, 0.2..=2.2).text("Shell Overlap"));
                        if ui.add(egui::Slider::new(&mut self.spall_scale, 0.05..=1.2).text("Broken Spall Size")).changed() {
                            self.request_around_current();
                        }
                        if ui.checkbox(&mut self.hide_spall_dust, "Hide Pulverized Spall Dust").changed() {
                            self.request_around_current();
                        }
                        if ui.checkbox(&mut self.smoke_plume, "HE Fire / Smoke Plume").changed() {
                            self.renderer.smoke_plume = self.smoke_plume;
                            if let Some(ref mut cr) = self.compare_renderer {
                                cr.smoke_plume = self.smoke_plume;
                            }
                            self.uploaded_key = None;
                            self.compare_uploaded_key = None;
                            self.request_around_current();
                        }
                        if ui.checkbox(&mut self.cinema_fx, "Cinema FX (PBR/SSAO/Bloom/ACES) (C)").changed() {
                            self.uploaded_key = None;
                            self.request_around_current();
                        }
                        if self.cinema_fx {
                            ui.indent("cinema_sub", |ui| {
                                ui.checkbox(&mut self.fx_cad_cutaway, "CAD Flat Cutaway Plane");
                                ui.checkbox(&mut self.fx_shadows, "SSAO & Cast Shadows");
                                ui.checkbox(&mut self.fx_bloom, "Thermal Bloom");
                                ui.checkbox(&mut self.fx_cas, "CAS Edge Sharpening");
                                if ui.checkbox(&mut self.fx_sparks, "Spall Spark Streaks").changed() {
                                    self.renderer.fx_sparks = self.fx_sparks;
                                    self.uploaded_key = None;
                                    self.request_around_current();
                                }
                                ui.checkbox(&mut self.fx_studio_floor, "Studio Floor Shadow");
                                ui.checkbox(&mut self.fx_vignette, "Studio Vignette");
                                ui.add(egui::Slider::new(&mut self.fx_rim_strength, 0.0..=1.2).text("Rim Light"));
                                ui.add(egui::Slider::new(&mut self.fx_key_yaw_deg, -180.0..=180.0).text("Key Light Yaw°"));
                                ui.add(egui::Slider::new(&mut self.fx_exposure, 0.6..=1.8).text("Exposure"));
                            });
                        }

                        ui.separator();
                        ui.heading("Cross-Section Slice");
                        ui.horizontal_wrapped(|ui| {
                            for sp in [
                                SlicePreset::None,
                                SlicePreset::SideZ,
                                SlicePreset::TopY,
                                SlicePreset::AxialX,
                                SlicePreset::Quarter,
                                SlicePreset::SlabZ,
                            ] {
                                if ui.selectable_label(self.slice_preset == sp, sp.label()).clicked() {
                                    self.apply_slice_preset(sp);
                                }
                            }
                        });
                        if self.slice_preset == SlicePreset::SlabZ {
                            if ui.add(egui::Slider::new(&mut self.slice_slab_pos, 0.0..=1.0).text("Slab Z")).changed() {
                                self.apply_slice_preset(SlicePreset::SlabZ);
                            }
                            if ui.add(egui::Slider::new(&mut self.slice_slab_half, 0.01..=0.25).text("Half w")).changed() {
                                self.apply_slice_preset(SlicePreset::SlabZ);
                            }
                        } else {
                            for (ax, lbl) in [(0, "X"), (1, "Y"), (2, "Z")] {
                                ui.horizontal(|ui| {
                                    ui.label(lbl);
                                    ui.add(egui::Slider::new(&mut self.slice_min_n[ax], 0.0..=1.0).fixed_decimals(2).show_value(false));
                                    ui.add(egui::Slider::new(&mut self.slice_max_n[ax], 0.0..=1.0).fixed_decimals(2).show_value(false));
                                });
                            }
                        }

                        ui.separator();
                        ui.heading("Performance");
                        ui.label(RichText::new(&self.adapter_label).size(10.5).color(Color32::from_gray(170)));
                        ui.horizontal(|ui| {
                            ui.label("Scale:");
                            for sc in [0.5f32, 0.75, 1.0] {
                                ui.selectable_value(&mut self.render_scale, sc, format!("{sc:.2}x"));
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.label("Drag LOD:");
                            for (m, l) in [(0u32, "Auto"), (1, "1x"), (2, "2x"), (4, "4x")] {
                                ui.selectable_value(&mut self.drag_lod_mode, m, l);
                            }
                        });
                        if ui.add(egui::Slider::new(&mut self.cache_budget_mb, 128..=8192).text("Cache MB")).changed() {
                            self.cache.set_max_mb(self.cache_budget_mb);
                        }
                        ui.label(
                            RichText::new(format!(
                                "RAM cache: {} / {} frames ({:.0} / {} MB)",
                                self.cache.cached_count(),
                                self.frame_files.len(),
                                self.cache.total_bytes as f32 / (1024.0 * 1024.0),
                                self.cache_budget_mb
                            ))
                            .size(11.0),
                        );

                        ui.separator();
                        if let Some((fi, _)) = self.frame_files.get(self.cur_pos) {
                            if let Some(tel) = self.telemetry.get(fi) {
                                ui.heading("Telemetry");
                                ui.label(
                                    RichText::new(format!(
                                        "t = {:.1} µs | V_pen = {:.1} m/s\nV_max = {:.1} m/s | P_max = {:.1} GPa\nT_max = {:.0} K | D_max = {:.2}\nKE = {:.1} kJ | Mass = {:.2} kg",
                                        tel.time_us, tel.v_pen_ms, tel.v_max_ms, tel.p_max_gpa,
                                        tel.t_max_k, tel.d_max, tel.ke_kj, tel.mass_kg
                                    ))
                                    .monospace()
                                    .size(11.0),
                                );
                            }
                        }

                        ui.separator();
                        ui.collapsing("Export & Director", |ui| {
                            ui.horizontal(|ui| {
                                if ui.button("📌 Add KF").clicked() {
                                    self.add_or_update_kf();
                                }
                                if ui.button("Clear KFs").clicked() {
                                    self.director_kfs.clear();
                                    self.preview_director = false;
                                }
                                ui.label(format!("{} KFs", self.director_kfs.len()));
                            });
                            ui.checkbox(&mut self.export_use_director, "Use Director KFs");
                            ui.horizontal(|ui| {
                                ui.label("Format:");
                                ui.selectable_value(&mut self.export_format, ExportFormat::Mp4, "MP4");
                                ui.selectable_value(&mut self.export_format, ExportFormat::Gif, "GIF");
                            });
                            egui::ComboBox::from_id_salt("exp_res_cb")
                                .width(175.0)
                                .selected_text(self.export_res.label())
                                .show_ui(ui, |ui| {
                                    for r in [
                                        ExportRes::Mid540,
                                        ExportRes::Hd720,
                                        ExportRes::Fhd1080,
                                        ExportRes::Short720,
                                        ExportRes::Short1080,
                                        ExportRes::Uhd4k,
                                    ] {
                                        ui.selectable_value(&mut self.export_res, r, r.label());
                                    }
                                });
                            ui.horizontal(|ui| {
                                ui.label("FPS:");
                                for f in [12u32, 20, 30, 60] {
                                    ui.selectable_value(&mut self.export_fps, f, format!("{f}"));
                                }
                            });
                            ui.checkbox(&mut self.export_burn_hud, "Burn Telemetry HUD");
                            ui.checkbox(&mut self.export_dual_view, "2-View Export (Pass 1 → 2)");
                            if self.export_dual_view {
                                ui.indent("dual_exp", |ui| {
                                    egui::ComboBox::from_id_salt("exp_p2_mode")
                                        .width(155.0)
                                        .selected_text(self.export_pass2_mode.label())
                                        .show_ui(ui, |ui| {
                                            for m in VisualMode::ALL {
                                                ui.selectable_value(&mut self.export_pass2_mode, m, m.label());
                                            }
                                        });
                                    ui.add(egui::Slider::new(&mut self.export_pass2_az_offset, -180.0..=180.0).text("Pass 2 Az°"));
                                });
                            }
                            if let Some(ref job) = self.export_job {
                                let frac = (job.next_pos as f32 / job.total_frames.max(1) as f32).clamp(0.0, 1.0);
                                let total_p = if job.pass2_mode.is_some() { 2 } else { 1 };
                                ui.add(
                                    egui::ProgressBar::new(frac)
                                        .text(format!("P{}/{total_p}: {}/{}", job.pass_idx + 1, job.next_pos, job.total_frames)),
                                );
                                if ui.button("Cancel Export").clicked() {
                                    let saved = job.saved_target_size;
                                    self.visual_mode = job.saved_mode;
                                    self.azimuth_deg = job.saved_az;
                                    self.uploaded_key = None;
                                    self.export_job = None;
                                    if saved[0] >= 64 && saved[1] >= 64 {
                                        self.renderer.ensure_targets(saved[0], saved[1], None);
                                        self.renderer.egui_tex_id = None;
                                    }
                                    self.status_msg = Some("Export cancelled.".to_string());
                                }
                            } else if ui.button("🎬 Export Video...").clicked() {
                                self.start_export_video();
                            }
                        });

                        ui.separator();
                        ui.collapsing("A/B Split Compare", |ui| {
                            let cur_cmp_lbl = self
                                .compare_run_dir
                                .as_ref()
                                .and_then(|p| p.file_name())
                                .map(|n| n.to_string_lossy().to_string())
                                .unwrap_or_else(|| "Off".to_string());
                            let mut picked: Option<Option<PathBuf>> = None;
                            egui::ComboBox::from_id_salt("ab_compare_cb")
                                .width(190.0)
                                .selected_text(cur_cmp_lbl)
                                .show_ui(ui, |ui| {
                                    if ui.selectable_label(self.compare_run_dir.is_none(), "Off").clicked() {
                                        picked = Some(None);
                                    }
                                    for (label, path) in &self.run_dirs {
                                        let is_sel = self.compare_run_dir.as_ref() == Some(path);
                                        if ui.selectable_label(is_sel, label).clicked() {
                                            picked = Some(Some(path.clone()));
                                        }
                                    }
                                });
                            if let Some(sel) = picked {
                                match sel {
                                    None => {
                                        self.compare_run_dir = None;
                                        self.compare_frames.clear();
                                        self.compare_meta = None;
                                        self.compare_renderer = None;
                                        self.compare_uploaded_key = None;
                                        self.compare_has_trans = false;
                                    }
                                    Some(p) => {
                                        self.compare_frames = scan_frame_files(&p);
                                        self.compare_meta = load_static_meta(&p).map(Arc::new);
                                        self.compare_run_dir = Some(p);
                                        self.compare_uploaded_key = None;
                                        self.compare_has_trans = false;
                                    }
                                }
                            }
                            if self.compare_run_dir.is_some() {
                                ui.add(egui::Slider::new(&mut self.compare_split, 0.10..=0.90).text("Split"));
                            }
                        });

                        ui.separator();
                        ui.collapsing("Materials & Colors", |ui| {
                            ui.horizontal(|ui| {
                                if ui.button("All").clicked() {
                                    self.mat_vis_mask = u32::MAX;
                                }
                                if ui.button("None").clicked() {
                                    self.mat_vis_mask = 0;
                                }
                                if ui.button("↺ Reset Colors").clicked() {
                                    self.mat_palette = MAT_RGB;
                                    self.save_colors();
                                }
                            });
                            ui.checkbox(&mut self.show_only_present_mats, "In Run Only");
                            if self.visual_mode != VisualMode::Material {
                                ui.label(
                                    RichText::new("Custom colors apply in Material Types mode.")
                                        .size(10.5)
                                        .color(Color32::from_rgb(251, 191, 36)),
                                );
                            }
                            let mask = self.renderer.present_mat_mask;
                            for mid in 0..NUM_MATERIALS {
                                let bit = 1u32 << mid;
                                if self.show_only_present_mats && mask != 0 && (mask & bit) == 0 {
                                    continue;
                                }
                                let mut vis = (self.mat_vis_mask & bit) != 0;
                                ui.horizontal(|ui| {
                                    if ui
                                        .color_edit_button_srgb(&mut self.mat_palette[mid])
                                        .on_hover_text("Click to change material color (auto-saved)")
                                        .changed()
                                    {
                                        self.save_colors();
                                    }
                                    if ui.checkbox(&mut vis, MAT_NAMES[mid]).changed() {
                                        if vis {
                                            self.mat_vis_mask |= bit;
                                        } else {
                                            self.mat_vis_mask &= !bit;
                                        }
                                    }
                                });
                            }
                        });
                    });
                });
        }

        // --- Center 3D GPU Viewport ---
        egui::CentralPanel::default().frame(egui::Frame::none()).show(ctx, |ui| {
            let avail = ui.available_size();
            let (rect, resp) = ui.allocate_exact_size(avail, Sense::click_and_drag());

            // Mouse orbit / pan / zoom
            self.dragging_cam = resp.dragged();
            if resp.dragged_by(egui::PointerButton::Primary) && !ui.input(|i| i.modifiers.ctrl) {
                let d = resp.drag_delta();
                self.azimuth_deg = (self.azimuth_deg - d.x * 0.35) % 360.0;
                self.elevation_deg = (self.elevation_deg + d.y * 0.35).clamp(-88.0, 88.0);
            } else if resp.dragged_by(egui::PointerButton::Secondary)
                || resp.dragged_by(egui::PointerButton::Middle)
                || (resp.dragged_by(egui::PointerButton::Primary) && ui.input(|i| i.modifiers.ctrl))
            {
                let d = resp.drag_delta();
                let scale = self.distance * 0.0012;
                let (_, _, right, up, _) = self.compute_camera(avail.x / avail.y.max(1.0), cam_target);
                self.pan_offset += (-right * d.x + up * d.y) * scale;
            }
            if resp.hovered() {
                let scroll = ui.input(|i| i.raw_scroll_delta.y);
                if scroll.abs() > 0.01 {
                    let zoom_mul = (1.0 - scroll * 0.0015).clamp(0.75, 1.30);
                    self.distance = (self.distance * zoom_mul).clamp(0.15, 25.0);
                }
            }

            // Render to scaled offscreen texture (huge Surface Pro 5 win on 3K screen!)
            let ppp = ctx.pixels_per_point();
            let target_w = (avail.x * ppp * self.render_scale).round().max(128.0) as u32;
            let target_h = (avail.y * ppp * self.render_scale).round().max(128.0) as u32;

            let (vp, _, _, _, fwd) = self.compute_camera(target_w as f32 / target_h as f32, cam_target);

            // 2-point mm Caliper Ruler picking
            if self.ruler_mode {
                if resp.clicked_by(egui::PointerButton::Secondary) {
                    self.ruler_pts.clear();
                } else if resp.clicked_by(egui::PointerButton::Primary) {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        if let Some(wp) = screen_to_target_plane(pos, rect, vp.inverse(), cam_target, fwd) {
                            if self.ruler_pts.len() >= 2 {
                                self.ruler_pts.clear();
                            }
                            self.ruler_pts.push(wp);
                        }
                    }
                }
            }

            if self.export_job.is_none() {
                if let Some(rs) = frame.wgpu_render_state() {
                    let resized = self.renderer.ensure_targets(target_w, target_h, None);
                    if resized || self.renderer.egui_tex_id.is_none() {
                        self.renderer.sync_egui_texture(rs);
                    }

                    let (vp, eye, right, up, fwd) = self.compute_camera(target_w as f32 / target_h as f32, cam_target);
                    let [lx, ly, lz] = self.domain_size;
                    let params = RenderParams {
                        view_proj: vp,
                        cam_pos: eye,
                        cam_right: right,
                        cam_up: up,
                        cam_fwd: fwd,
                        domain_size: self.domain_size,
                        slice_min: [self.slice_min_n[0] * lx, self.slice_min_n[1] * ly, self.slice_min_n[2] * lz],
                        slice_max: [self.slice_max_n[0] * lx, self.slice_max_n[1] * ly, self.slice_max_n[2] * lz],
                        slice_quarter: self.slice_preset == SlicePreset::Quarter,
                        point_radius_m: self.point_radius_mm * 0.001,
                        spall_scale: self.spall_scale,
                        hide_he: self.hide_he,
                        mat_vis_mask: self.mat_vis_mask,
                        lod_stride: self.current_lod_stride(),
                        light_theme: self.light_theme,
                        has_translucent: self.has_translucent,
                        smooth_surface: self.smooth_surface,
                        smooth_iters: self.smooth_iters,
                        armor_radius_scale: self.armor_radius_scale,
                        proj_radius_scale: self.proj_radius_scale,
                        hide_spall_dust: self.hide_spall_dust,
                        cinema_fx: self.cinema_fx,
                        fx_shadows: self.fx_shadows,
                        fx_bloom: self.fx_bloom,
                        fx_vignette: self.fx_vignette,
                        fx_exposure: self.fx_exposure,
                        fx_cad_cutaway: self.fx_cad_cutaway,
                        fx_sparks: self.fx_sparks,
                        fx_cas: self.fx_cas,
                        fx_studio_floor: self.fx_studio_floor,
                        fx_rim_strength: self.fx_rim_strength,
                        fx_key_yaw_deg: self.fx_key_yaw_deg,
                        is_material_mode: self.visual_mode == VisualMode::Material,
                        is_dragging: self.dragging_cam,
                        mat_palette: self.mat_palette,
                    };
                    self.renderer.fx_sparks = self.fx_sparks;
                    self.renderer.render(&params);

                    // Optional A/B Split-Screen Run B GPU Render (same camera, slice & visual mode)
                    let mut cmp_tex_id: Option<egui::TextureId> = None;
                    if self.compare_run_dir.is_some() && !self.compare_frames.is_empty() {
                        if self.compare_renderer.is_none() {
                            let mut cr = SceneRenderer::new(rs);
                            cr.smoke_plume = self.smoke_plume;
                            self.compare_renderer = Some(cr);
                        }
                        let c_pos = self.cur_pos.min(self.compare_frames.len() - 1);
                        let c_key = (c_pos, self.visual_mode, self.translucent_xray, self.smoke_plume);
                        let c_mode = self.visual_mode;
                        let c_xray = self.translucent_xray;
                        let c_smoke = self.smoke_plume;
                        let (c_fi, c_fp) = self.compare_frames[c_pos].clone();
                        let c_need = self.compare_uploaded_key != Some(c_key);
                        let mut c_has_trans = self.compare_has_trans;
                        let mut c_ok = true;
                        let loaded_df = if c_need {
                            match load_frame_npz(&c_fp, c_fi, needed, self.compare_meta.as_ref()) {
                                Ok(df) => Some(df),
                                Err(_) => {
                                    c_ok = false;
                                    None
                                }
                            }
                        } else {
                            None
                        };
                        if let Some(ref mut cr) = self.compare_renderer {
                            cr.smoke_plume = c_smoke;
                            if let Some(ref df) = loaded_df {
                                c_has_trans = cr.upload_frame(df, c_mode, c_xray);
                            }
                            let c_resized = cr.ensure_targets(target_w, target_h, None);
                            if c_resized || cr.egui_tex_id.is_none() {
                                cr.sync_egui_texture(rs);
                            }
                            let c_params = RenderParams {
                                view_proj: params.view_proj,
                                cam_pos: params.cam_pos,
                                cam_right: params.cam_right,
                                cam_up: params.cam_up,
                                cam_fwd: params.cam_fwd,
                                domain_size: params.domain_size,
                                slice_min: params.slice_min,
                                slice_max: params.slice_max,
                                slice_quarter: params.slice_quarter,
                                point_radius_m: params.point_radius_m,
                                spall_scale: params.spall_scale,
                                hide_he: params.hide_he,
                                mat_vis_mask: params.mat_vis_mask,
                                lod_stride: params.lod_stride,
                                light_theme: params.light_theme,
                                has_translucent: c_has_trans,
                                smooth_surface: params.smooth_surface,
                                smooth_iters: params.smooth_iters,
                                armor_radius_scale: params.armor_radius_scale,
                                proj_radius_scale: params.proj_radius_scale,
                                hide_spall_dust: params.hide_spall_dust,
                                cinema_fx: params.cinema_fx,
                                fx_shadows: params.fx_shadows,
                                fx_bloom: params.fx_bloom,
                                fx_vignette: params.fx_vignette,
                                fx_exposure: params.fx_exposure,
                                fx_cad_cutaway: params.fx_cad_cutaway,
                                fx_sparks: params.fx_sparks,
                                fx_cas: params.fx_cas,
                                fx_studio_floor: params.fx_studio_floor,
                                fx_rim_strength: params.fx_rim_strength,
                                fx_key_yaw_deg: params.fx_key_yaw_deg,
                                is_material_mode: params.is_material_mode,
                                is_dragging: params.is_dragging,
                                mat_palette: params.mat_palette,
                            };
                            cr.fx_sparks = params.fx_sparks;
                            cr.render(&c_params);
                            cmp_tex_id = cr.egui_tex_id;
                        }
                        if c_need && c_ok {
                            self.compare_uploaded_key = Some(c_key);
                            self.compare_has_trans = c_has_trans;
                        }
                    }

                    if let Some(tex_id) = self.renderer.egui_tex_id {
                        if let Some(b_id) = cmp_tex_id {
                            let s = self.compare_split.clamp(0.10, 0.90);
                            let sx = rect.left() + rect.width() * s;
                            let r_a = egui::Rect::from_min_max(rect.min, egui::pos2(sx, rect.max.y));
                            let r_b = egui::Rect::from_min_max(egui::pos2(sx, rect.min.y), rect.max);
                            ui.painter().image(
                                tex_id,
                                r_a,
                                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(s, 1.0)),
                                Color32::WHITE,
                            );
                            ui.painter().image(
                                b_id,
                                r_b,
                                egui::Rect::from_min_max(egui::pos2(s, 0.0), egui::pos2(1.0, 1.0)),
                                Color32::WHITE,
                            );
                            ui.painter().line_segment(
                                [egui::pos2(sx, rect.min.y), egui::pos2(sx, rect.max.y)],
                                egui::Stroke::new(2.0, Color32::WHITE),
                            );
                            let name_a = self.current_run_dir.as_ref().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| "Run A".to_string());
                            let name_b = self.compare_run_dir.as_ref().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| "Run B".to_string());
                            ui.painter().text(
                                rect.left_top() + egui::vec2(12.0, 72.0),
                                egui::Align2::LEFT_TOP,
                                format!("A: {name_a}"),
                                egui::FontId::monospace(11.0),
                                Color32::from_rgb(125, 211, 252),
                            );
                            ui.painter().text(
                                rect.right_top() + egui::vec2(-12.0, 12.0),
                                egui::Align2::RIGHT_TOP,
                                format!("B: {name_b}"),
                                egui::FontId::monospace(11.0),
                                Color32::from_rgb(251, 191, 36),
                            );
                        } else {
                            ui.painter().image(
                                tex_id,
                                rect,
                                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                                Color32::WHITE,
                            );
                        }
                    }
                }
            } else {
                let job = self.export_job.as_ref().unwrap();
                ui.painter().rect_filled(rect, 0.0, Color32::from_rgb(10, 16, 28));
                ui.painter().text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    format!(
                        "🎬 Exporting GPU Video: Frame {} / {} ({}×{} @ {} FPS)",
                        job.next_pos, job.total_frames, job.width, job.height, job.fps
                    ),
                    egui::FontId::proportional(18.0),
                    Color32::from_rgb(56, 189, 248),
                );
            }

            // Draw 2-point mm Caliper Ruler overlay
            if !self.ruler_pts.is_empty() && self.export_job.is_none() {
                let painter = ui.painter();
                let s_pts: Vec<egui::Pos2> = self
                    .ruler_pts
                    .iter()
                    .filter_map(|&p| world_to_screen(p, vp, rect))
                    .collect();
                for sp in &s_pts {
                    painter.circle_filled(*sp, 4.5, Color32::from_rgb(56, 189, 248));
                    painter.circle_stroke(*sp, 5.5, egui::Stroke::new(1.5, Color32::WHITE));
                }
                if self.ruler_pts.len() == 2 && s_pts.len() == 2 {
                    let dist_mm = self.ruler_pts[0].distance(self.ruler_pts[1]) * 1000.0;
                    painter.line_segment([s_pts[0], s_pts[1]], egui::Stroke::new(2.0, Color32::from_rgb(56, 189, 248)));
                    let mid = egui::pos2((s_pts[0].x + s_pts[1].x) * 0.5, (s_pts[0].y + s_pts[1].y) * 0.5 - 14.0);
                    let txt = format!("Δ = {dist_mm:.1} mm");
                    let bg_r = egui::Rect::from_center_size(mid, egui::vec2(104.0, 20.0));
                    painter.rect_filled(bg_r, 4.0, Color32::from_black_alpha(200));
                    painter.text(mid, egui::Align2::CENTER_CENTER, txt, egui::FontId::monospace(11.5), Color32::from_rgb(125, 211, 252));
                }
            }

            // Draw viewport telemetry HUD card (toggle with H)
            if self.show_hud && !self.frame_files.is_empty() && self.export_job.is_none() {
                let n = self.frame_files.len();
                let hud_text = if let Some((fi, _)) = self.frame_files.get(self.cur_pos) {
                    if let Some(tel) = self.telemetry.get(fi) {
                        format!(
                            "FRAME {:04}/{:04}  |  t = {:.1} µs\nV_pen: {:.1} m/s  |  P_max: {:.1} GPa\nT_max: {:.0} K  |  D_max: {:.2}  |  KE: {:.1} kJ",
                            self.cur_pos + 1, n, tel.time_us, tel.v_pen_ms, tel.p_max_gpa, tel.t_max_k, tel.d_max, tel.ke_kj
                        )
                    } else {
                        format!("FRAME {:04}/{:04}  |  {:.0}k pts", self.cur_pos + 1, n, self.last_particle_count as f32 / 1000.0)
                    }
                } else {
                    format!("FRAME {:04}/{:04}", self.cur_pos + 1, n)
                };
                let hud_pos = rect.left_top() + egui::vec2(12.0, 12.0);
                let hud_rect = egui::Rect::from_min_size(hud_pos, egui::vec2(290.0, 54.0));
                ui.painter().rect_filled(hud_rect, 6.0, Color32::from_black_alpha(155));
                ui.painter().rect_stroke(hud_rect, 6.0, egui::Stroke::new(1.0, Color32::from_rgb(56, 189, 248).linear_multiply(0.45)));
                ui.painter().text(
                    hud_pos + egui::vec2(10.0, 8.0),
                    egui::Align2::LEFT_TOP,
                    hud_text,
                    egui::FontId::monospace(11.0),
                    Color32::from_rgb(224, 242, 254),
                );
            }

            // Subtle corner hint
            ui.painter().text(
                rect.left_bottom() + egui::vec2(10.0, -8.0),
                egui::Align2::LEFT_BOTTOM,
                format!(
                    "Az {:.0}° El {:.0}° | Scale {:.2}x ({}×{}) | Drag: Orbit • Right-Drag: Pan • Scroll: Zoom",
                    self.azimuth_deg, self.elevation_deg, self.render_scale, target_w, target_h
                ),
                egui::FontId::proportional(11.0),
                if self.light_theme { Color32::from_black_alpha(160) } else { Color32::from_white_alpha(150) },
            );
        });
    }
}
