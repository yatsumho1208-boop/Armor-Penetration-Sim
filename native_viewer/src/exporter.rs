//! GPU framebuffer export helpers:
//! - PNG snapshot (`image` crate)
//! - Pure-Rust animated GIF export (`image::codecs::gif::GifEncoder`)
//! - H.264 MP4 export piped to `ffmpeg` (auto-discovered on PATH or CUDA venv `imageio_ffmpeg`)

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};

use image::codecs::gif::{GifEncoder, Repeat};
use image::{Delay, Frame, RgbaImage};

pub fn save_png(path: &Path, width: u32, height: u32, rgba: Vec<u8>) -> Result<(), String> {
    let img = RgbaImage::from_raw(width, height, rgba)
        .ok_or_else(|| format!("Invalid RGBA buffer size for {width}x{height} PNG"))?;
    img.save(path)
        .map_err(|e| format!("Failed to save PNG {}: {e}", path.display()))
}

pub fn find_ffmpeg() -> Option<PathBuf> {
    if let Ok(out) = Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
    {
        if out.success() {
            return Some(PathBuf::from("ffmpeg"));
        }
    }

    let mut search_roots = Vec::new();
    if let Ok(profile) = std::env::var("USERPROFILE") {
        search_roots.push(
            PathBuf::from(profile)
                .join(".gemini")
                .join("antigravity")
                .join("aps_cuda_venv")
                .join("Lib")
                .join("site-packages")
                .join("imageio_ffmpeg")
                .join("binaries"),
        );
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            search_roots.push(
                dir.join(".venv")
                    .join("Lib")
                    .join("site-packages")
                    .join("imageio_ffmpeg")
                    .join("binaries"),
            );
        }
    }
    search_roots.push(
        PathBuf::from("..")
            .join(".venv")
            .join("Lib")
            .join("site-packages")
            .join("imageio_ffmpeg")
            .join("binaries"),
    );

    for root in search_roots {
        if let Ok(rd) = std::fs::read_dir(&root) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.extension()
                    .and_then(|s| s.to_str())
                    .map(|s| s.eq_ignore_ascii_case("exe"))
                    .unwrap_or(false)
                {
                    return Some(p);
                }
            }
        }
    }
    None
}

pub struct Mp4Pipe {
    child: Child,
    stdin: Option<ChildStdin>,
}

pub struct GifPipe {
    encoder: GifEncoder<BufWriter<File>>,
}

pub enum VideoSink {
    Mp4(Mp4Pipe),
    Gif(GifPipe),
}

impl VideoSink {
    pub fn open_mp4(path: &Path, width: u32, height: u32, fps: u32) -> Result<Self, String> {
        let ffmpeg = find_ffmpeg().ok_or_else(|| {
            "ffmpeg not found (install ffmpeg on PATH or use imageio_ffmpeg in aps_cuda_venv)".to_string()
        })?;
        let mut child = Command::new(ffmpeg)
            .args([
                "-y",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgba",
                "-video_size",
                &format!("{width}x{height}"),
                "-framerate",
                &fps.max(1).to_string(),
                "-i",
                "pipe:0",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                "-preset",
                "fast",
                "-movflags",
                "+faststart",
            ])
            .arg(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Failed to spawn ffmpeg: {e}"))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "Failed to capture ffmpeg stdin pipe".to_string())?;
        Ok(Self::Mp4(Mp4Pipe {
            child,
            stdin: Some(stdin),
        }))
    }

    pub fn open_gif(path: &Path) -> Result<Self, String> {
        let file = File::create(path)
            .map_err(|e| format!("Failed to create GIF {}: {e}", path.display()))?;
        let mut encoder = GifEncoder::new_with_speed(BufWriter::new(file), 10);
        encoder
            .set_repeat(Repeat::Infinite)
            .map_err(|e| format!("GIF repeat setup failed: {e}"))?;
        Ok(Self::Gif(GifPipe { encoder }))
    }

    pub fn write_frame(&mut self, width: u32, height: u32, rgba: Vec<u8>, fps: u32) -> Result<(), String> {
        match self {
            VideoSink::Mp4(mp4) => {
                let stdin = mp4
                    .stdin
                    .as_mut()
                    .ok_or_else(|| "MP4 ffmpeg pipe already closed".to_string())?;
                stdin
                    .write_all(&rgba)
                    .map_err(|e| format!("ffmpeg write failed: {e}"))
            }
            VideoSink::Gif(gif) => {
                let img = RgbaImage::from_raw(width, height, rgba)
                    .ok_or_else(|| format!("Invalid RGBA buffer size for {width}x{height} GIF"))?;
                let delay = Delay::from_numer_denom_ms(1000, fps.max(1));
                gif.encoder
                    .encode_frame(Frame::from_parts(img, 0, 0, delay))
                    .map_err(|e| format!("GIF encode frame failed: {e}"))
            }
        }
    }

    pub fn finish(self) -> Result<(), String> {
        match self {
            VideoSink::Mp4(mut mp4) => {
                drop(mp4.stdin.take());
                let status = mp4
                    .child
                    .wait()
                    .map_err(|e| format!("ffmpeg wait failed: {e}"))?;
                if status.success() {
                    Ok(())
                } else {
                    Err(format!("ffmpeg exited with status {status}"))
                }
            }
            VideoSink::Gif(gif) => {
                drop(gif.encoder);
                Ok(())
            }
        }
    }
}
