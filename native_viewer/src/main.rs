#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod exporter;
mod frame_cache;
mod materials;
mod npz_loader;
mod renderer;

use std::path::PathBuf;
use std::sync::Arc;

use app::FrameViewerApp;
use eframe::egui;

fn parse_args() -> (Option<PathBuf>, bool, bool) {
    let args: Vec<String> = std::env::args().collect();
    let mut log_dir = None;
    let mut self_test = false;
    let mut bench = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--log-dir" if i + 1 < args.len() => {
                log_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--self-test" => {
                self_test = true;
                i += 1;
            }
            "--bench" => {
                bench = true;
                i += 1;
            }
            _ => i += 1,
        }
    }
    (log_dir, self_test, bench)
}

fn load_app_icon() -> Option<egui::IconData> {
    let exe_dir = std::env::current_exe().ok()?.parent()?.to_path_buf();
    let cands = [exe_dir.join("aps_lab.ico"), PathBuf::from("aps_lab.ico")];
    for p in cands {
        if let Ok(img) = image::open(&p) {
            let rgba = img.to_rgba8();
            let (width, height) = rgba.dimensions();
            return Some(egui::IconData {
                rgba: rgba.into_raw(),
                width,
                height,
            });
        }
    }
    None
}

/// Headless CLI benchmark comparing Rust selective vs full `.npz` decoding speed.
fn run_bench(dir: &PathBuf) {
    let frames = npz_loader::scan_frame_files(dir);
    let meta = npz_loader::load_static_meta(dir).map(Arc::new);
    if frames.is_empty() {
        eprintln!("[BENCH] No frames found in {}", dir.display());
        std::process::exit(1);
    }
    let t0 = std::time::Instant::now();
    let mut total_pts = 0usize;
    for (idx, fp) in &frames {
        let f = npz_loader::load_frame_npz(fp, *idx, npz_loader::NeededFields::NONE, meta.as_ref())
            .expect("decode failed");
        total_pts += f.num_particles;
    }
    let mat_ms = t0.elapsed().as_secs_f32() * 1000.0;

    let t1 = std::time::Instant::now();
    for (idx, fp) in &frames {
        let _ = npz_loader::load_frame_npz(fp, *idx, npz_loader::NeededFields::ALL, meta.as_ref())
            .expect("decode failed");
    }
    let all_ms = t1.elapsed().as_secs_f32() * 1000.0;
    println!(
        "[BENCH] {} frames (avg {:.0} pts): selective Material = {:.2} ms/frame | ALL fields = {:.2} ms/frame",
        frames.len(),
        total_pts as f32 / frames.len() as f32,
        mat_ms / frames.len() as f32,
        all_ms / frames.len() as f32
    );
}

fn build_device_descriptor(adapter: &eframe::wgpu::Adapter) -> eframe::wgpu::DeviceDescriptor<'static> {
    let al = adapter.limits();
    let mut limits = eframe::wgpu::Limits::default().using_resolution(al.clone());
    let cap_1gb = 1024u64 * 1024 * 1024;
    limits.max_buffer_size = al.max_buffer_size.min(cap_1gb);
    limits.max_storage_buffer_binding_size =
        al.max_storage_buffer_binding_size.min(cap_1gb as u32);
    eframe::wgpu::DeviceDescriptor {
        label: Some("aps_native_viewer"),
        required_limits: limits,
        ..Default::default()
    }
}

/// Headless GPU self-test verifying DX12/Vulkan adapter, WGSL shader compilation,
/// `.npz` decoding, GPU upload, and 2-pass offscreen rendering.
fn run_self_test(dir: &PathBuf) {
    use eframe::wgpu;
    use glam::Vec3;
    use std::future::Future;
    use std::pin::Pin;
    use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

    fn block_on<F: Future>(mut fut: F) -> F::Output {
        fn noop(_: *const ()) {}
        fn clone(p: *const ()) -> RawWaker { RawWaker::new(p, &VTABLE) }
        static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
        let waker = unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) };
        let mut cx = Context::from_waker(&waker);
        let mut fut = unsafe { Pin::new_unchecked(&mut fut) };
        loop {
            match fut.as_mut().poll(&mut cx) {
                Poll::Ready(v) => return v,
                Poll::Pending => std::thread::yield_now(),
            }
        }
    }

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::DX12 | wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("No DX12/Vulkan adapter found");
    let info = adapter.get_info();
    let (device, queue) = block_on(adapter.request_device(&build_device_descriptor(&adapter), None))
        .expect("Failed to create wgpu device");

    let mut r = renderer::SceneRenderer::new_raw(Arc::new(device), Arc::new(queue));
    r.ensure_targets(960, 540, None);

    let frames = npz_loader::scan_frame_files(dir);
    let meta = npz_loader::load_static_meta(dir).map(Arc::new);
    let df = npz_loader::load_frame_npz(&frames[0].1, frames[0].0, npz_loader::NeededFields::ALL, meta.as_ref())
        .expect("Failed to decode frame");
    let has_trans = r.upload_frame(&df, materials::VisualMode::Material, true);
    let dom = npz_loader::load_domain_size(dir).unwrap_or([1.8, 1.0, 0.8]);
    let eye = Vec3::new(dom[0] * 0.5, dom[1] * 0.5, 2.2);
    let vp = glam::Mat4::perspective_rh(
        renderer::FOV_Y_DEG.to_radians(),
        960.0 / 540.0,
        renderer::Z_NEAR,
        renderer::Z_FAR,
    ) * glam::Mat4::look_at_rh(
        eye,
        Vec3::new(dom[0] * 0.5, dom[1] * 0.5, dom[2] * 0.5),
        Vec3::Y,
    );
    r.render(&renderer::RenderParams {
        view_proj: vp,
        cam_pos: eye,
        cam_right: Vec3::X,
        cam_up: Vec3::Y,
        cam_fwd: Vec3::NEG_Z,
        domain_size: dom,
        slice_min: [0.0; 3],
        slice_max: dom,
        slice_quarter: false,
        point_radius_m: 0.005,
        spall_scale: 0.55,
        hide_he: false,
        mat_vis_mask: u32::MAX,
        lod_stride: 1,
        light_theme: false,
        has_translucent: has_trans,
        smooth_surface: true,
        smooth_iters: 1,
        armor_radius_scale: 0.40,
        proj_radius_scale: 0.40,
        hide_spall_dust: true,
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
        is_material_mode: true,
        is_dragging: false,
        mat_palette: materials::MAT_RGB,
    });
    println!(
        "[SELF-TEST PASS] Adapter='{}' ({:?}) | {} pts | decode={:.2}ms | upload={:.2}ms | translucent={}",
        info.name, info.backend, df.num_particles, df.load_ms, r.upload_ms, has_trans
    );
}

fn error_log_path() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("APS_FrameViewer_error.log")))
        .unwrap_or_else(|| PathBuf::from("APS_FrameViewer_error.log"))
}

fn write_crash_log(kind: &str, details: &str) -> PathBuf {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let report = format!(
        "============================================================================\n\
         APS 3D TERMINAL BALLISTICS LAB V9.14.2 — NATIVE VIEWER CRASH REPORT\n\
         ============================================================================\n\
         Timestamp (Unix) : {secs}\n\
         Component        : APS_FrameViewer.exe ({kind})\n\
         OS / Arch        : {} / {}\n\
         \n\
         --- ERROR DETAILS ---\n\
         {details}\n\
         \n\
         ============================================================================\n\
         Saved locally only (no data was uploaded anywhere).\n\
         ============================================================================\n",
        std::env::consts::OS,
        std::env::consts::ARCH
    );

    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."));
    let crash_dir = exe_dir.join("crash_reports");
    let target = if std::fs::create_dir_all(&crash_dir).is_ok() {
        crash_dir.join(format!("crash_native_viewer_{secs}.txt"))
    } else {
        error_log_path()
    };
    if std::fs::write(&target, &report).is_err() {
        let fallback = error_log_path();
        let _ = std::fs::write(&fallback, &report);
        return fallback;
    }
    target
}

fn show_crash_popup(path: &PathBuf, details: &str) {
    let short: String = details.chars().take(420).collect();
    let msg = format!(
        "APS Frame Viewer hit an unexpected error:\n\n{short}\n\nA local crash report was saved to:\n{}",
        path.display()
    );
    let _ = rfd::MessageDialog::new()
        .set_level(rfd::MessageLevel::Error)
        .set_title("APS Frame Viewer V9.14.2 — Crash Report")
        .set_description(&msg)
        .show();
}

fn main() {
    let (log_dir, self_test, bench) = parse_args();
    let headless = self_test || bench;

    std::panic::set_hook(Box::new(move |info| {
        let details = format!("{info}\n");
        let path = write_crash_log("panic", &details);
        eprintln!("[CRASH REPORT] Saved to: {}\n{details}", path.display());
        if !headless {
            show_crash_popup(&path, &details);
        }
    }));

    if bench {
        run_bench(&log_dir.unwrap_or_else(|| PathBuf::from("scratch/reg_logs_jhp_sapi_gel")));
        return;
    }
    if self_test {
        run_self_test(&log_dir.unwrap_or_else(|| PathBuf::from("scratch/reg_logs_jhp_sapi_gel")));
        return;
    }

    let mut vp = egui::ViewportBuilder::default()
        .with_title("APS 3D Terminal Ballistics Lab V9.15.0 — Native GPU Viewer")
        .with_inner_size([1400.0, 840.0])
        .with_min_inner_size([840.0, 520.0]);
    if let Some(icon) = load_app_icon() {
        vp = vp.with_icon(icon);
    }

    let options = eframe::NativeOptions {
        viewport: vp,
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: eframe::egui_wgpu::WgpuConfiguration {
            supported_backends: eframe::wgpu::Backends::DX12 | eframe::wgpu::Backends::VULKAN,
            device_descriptor: Arc::new(build_device_descriptor),
            ..Default::default()
        },
        ..Default::default()
    };

    if let Err(err) = eframe::run_native(
        "APS Native GPU Viewer",
        options,
        Box::new(move |cc| Ok(Box::new(FrameViewerApp::new(cc, log_dir)))),
    ) {
        let details = format!("eframe::run_native error: {err}\n");
        let path = write_crash_log("wgpu_startup", &details);
        eprintln!("[CRASH REPORT] Saved to: {}\n{details}", path.display());
        show_crash_popup(&path, &details);
    }
}
