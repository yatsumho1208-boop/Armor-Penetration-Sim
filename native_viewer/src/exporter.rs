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

/// Compact 5x7 ASCII bitmap font (each byte is a 5-bit row, MSB = leftmost pixel).
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        ',' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00110, 0b00100, 0b01000],
        ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
        '|' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '_' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111],
        '=' => [0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000],
        '%' => [0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        'µ' => [0b00000, 0b10010, 0b10010, 0b10010, 0b11110, 0b10000, 0b10000],
        '°' => [0b00110, 0b01001, 0b00110, 0b00000, 0b00000, 0b00000, 0b00000],
        _ => [0u8; 7],
    }
}

/// Stamps a crisp translucent telemetry HUD box onto an exported RGBA framebuffer (zero extra crates).
pub fn burn_telemetry_hud(
    rgba: &mut [u8],
    width: u32,
    height: u32,
    line1: &str,
    line2: &str,
    light_theme: bool,
) {
    if rgba.len() < (width as usize) * (height as usize) * 4 || width < 160 || height < 80 {
        return;
    }
    let scale: u32 = if width >= 2560 { 4 } else if width >= 1400 { 3 } else { 2 };
    let pad_x = 10 * scale;
    let pad_y = 6 * scale;
    let char_adv = 6 * scale;
    let line_h = 9 * scale;
    let max_chars = line1.chars().count().max(line2.chars().count()) as u32;
    let box_x0 = 14u32;
    let box_y0 = 14u32;
    let box_x1 = (box_x0 + pad_x * 2 + max_chars * char_adv).min(width.saturating_sub(8));
    let box_y1 = (box_y0 + pad_y * 2 + line_h * 2 - 2 * scale).min(height.saturating_sub(8));

    let bg: [u8; 3] = if light_theme { [248, 250, 252] } else { [12, 18, 30] };
    let border: [u8; 3] = if light_theme { [2, 132, 199] } else { [0, 229, 255] };
    let txt1: [u8; 3] = if light_theme { [3, 105, 161] } else { [0, 229, 255] };
    let txt2: [u8; 3] = if light_theme { [15, 23, 42] } else { [241, 245, 249] };
    let bg_a = 0.80f32;
    let inv_a = 1.0 - bg_a;

    for y in box_y0..box_y1 {
        let is_y_edge = y < box_y0 + scale || y + scale >= box_y1;
        for x in box_x0..box_x1 {
            let is_border = is_y_edge || x < box_x0 + scale || x + scale >= box_x1;
            let idx = ((y as usize) * (width as usize) + (x as usize)) * 4;
            if is_border {
                rgba[idx] = border[0];
                rgba[idx + 1] = border[1];
                rgba[idx + 2] = border[2];
                rgba[idx + 3] = 255;
            } else {
                rgba[idx] = (rgba[idx] as f32 * inv_a + bg[0] as f32 * bg_a) as u8;
                rgba[idx + 1] = (rgba[idx + 1] as f32 * inv_a + bg[1] as f32 * bg_a) as u8;
                rgba[idx + 2] = (rgba[idx + 2] as f32 * inv_a + bg[2] as f32 * bg_a) as u8;
                rgba[idx + 3] = 255;
            }
        }
    }

    let mut draw_line = |text: &str, y0: u32, col: [u8; 3]| {
        let mut cx = box_x0 + pad_x;
        for ch in text.chars() {
            if cx + 5 * scale >= box_x1 {
                break;
            }
            let rows = glyph_5x7(ch);
            for (ry, bits) in rows.iter().enumerate() {
                for rx in 0..5u32 {
                    if (bits & (1u8 << (4 - rx))) != 0 {
                        for sy in 0..scale {
                            let py = y0 + (ry as u32) * scale + sy;
                            if py >= box_y1 { continue; }
                            for sx in 0..scale {
                                let px = cx + rx * scale + sx;
                                if px >= box_x1 { continue; }
                                let idx = ((py as usize) * (width as usize) + (px as usize)) * 4;
                                rgba[idx] = col[0];
                                rgba[idx + 1] = col[1];
                                rgba[idx + 2] = col[2];
                                rgba[idx + 3] = 255;
                            }
                        }
                    }
                }
            }
            cx += char_adv;
        }
    };

    draw_line(line1, box_y0 + pad_y, txt1);
    draw_line(line2, box_y0 + pad_y + line_h, txt2);
}

