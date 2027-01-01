//! High-speed pure-Rust decoder for APS V9.2.0 deduplicated `static_meta.npz`
//! + `frame_XXXX.npz` archives, legacy `.npz`, `telemetry.csv`, and `armor_config_3d.json`.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use half::f16;
use zip::ZipArchive;

/// Bitmask controlling which per-particle arrays to decompress from `.npz`.
/// In Material mode we skip `vel_shuf`, `pressure_sqi8`, `stress_squ8`, `temp_shuf`
/// for a 3-5x faster frame load rate on dual-core CPUs like Surface Pro 5.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NeededFields(pub u32);

impl NeededFields {
    pub const NONE: Self = Self(0);
    pub const VEL: Self = Self(1 << 0);
    pub const DAMAGE: Self = Self(1 << 1);
    pub const PRESSURE: Self = Self(1 << 2);
    pub const STRESS: Self = Self(1 << 3);
    pub const TEMP: Self = Self(1 << 4);
    pub const ALL: Self = Self(0b1_1111);

    pub fn has(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }
}

#[derive(Debug, Clone)]
pub struct StaticMeta {
    pub mat_id: Vec<u8>,
    pub is_proj: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct DecodedFrame {
    pub frame_idx: usize,
    pub num_particles: usize,
    /// Interleaved xyz positions in meters (`len == num_particles * 3`).
    pub pos: Vec<f32>,
    pub pos_min: [f32; 3],
    pub pos_max: [f32; 3],
    pub mat_id: Arc<Vec<u8>>,
    pub is_proj: Arc<Vec<u8>>,
    /// Optional scalar/vector channels (`len == num_particles`, `vel` is interleaved xyz `3 * num_particles`).
    pub vel: Option<Vec<f32>>,
    pub speed: Option<Vec<f32>>,
    pub damage: Option<Vec<f32>>,
    pub pressure_gpa: Option<Vec<f32>>,
    pub stress_gpa: Option<Vec<f32>>,
    pub temp_k: Option<Vec<f32>>,
    /// Fields actually decoded in this frame.
    pub fields: NeededFields,
    pub load_ms: f32,
}

impl DecodedFrame {
    pub fn approx_bytes(&self) -> usize {
        let mut b = self.pos.len() * 4;
        if let Some(v) = &self.vel { b += v.len() * 4; }
        if let Some(v) = &self.speed { b += v.len() * 4; }
        if let Some(v) = &self.damage { b += v.len() * 4; }
        if let Some(v) = &self.pressure_gpa { b += v.len() * 4; }
        if let Some(v) = &self.stress_gpa { b += v.len() * 4; }
        if let Some(v) = &self.temp_k { b += v.len() * 4; }
        b
    }

    /// Mean position of projectile particles (`is_proj > 0`) for Follow Shell camera.
    pub fn projectile_centroid(&self) -> Option<[f32; 3]> {
        let mut sum = [0.0f64; 3];
        let mut cnt = 0u64;
        for i in 0..self.num_particles {
            if self.is_proj.get(i).copied().unwrap_or(0) > 0 {
                sum[0] += self.pos[i * 3] as f64;
                sum[1] += self.pos[i * 3 + 1] as f64;
                sum[2] += self.pos[i * 3 + 2] as f64;
                cnt += 1;
            }
        }
        if cnt == 0 {
            None
        } else {
            let inv = 1.0 / cnt as f64;
            Some([(sum[0] * inv) as f32, (sum[1] * inv) as f32, (sum[2] * inv) as f32])
        }
    }

    /// Mean position of target armor particles (`is_proj == 0`) for Follow Armor camera.
    pub fn armor_centroid(&self) -> Option<[f32; 3]> {
        let mut sum = [0.0f64; 3];
        let mut cnt = 0u64;
        let stride = (self.num_particles / 15_000).max(1);
        let mut i = 0;
        while i < self.num_particles {
            if self.is_proj.get(i).copied().unwrap_or(0) == 0 {
                sum[0] += self.pos[i * 3] as f64;
                sum[1] += self.pos[i * 3 + 1] as f64;
                sum[2] += self.pos[i * 3 + 2] as f64;
                cnt += 1;
            }
            i += stride;
        }
        if cnt == 0 {
            None
        } else {
            let inv = 1.0 / cnt as f64;
            Some([(sum[0] * inv) as f32, (sum[1] * inv) as f32, (sum[2] * inv) as f32])
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct TelemetryRow {
    pub frame: usize,
    pub time_us: f32,
    pub v_pen_ms: f32,
    pub v_max_ms: f32,
    pub d_max: f32,
    pub t_max_k: f32,
    pub p_max_gpa: f32,
    pub ke_kj: f32,
    pub mass_kg: f32,
}

#[derive(Debug)]
struct NpyArray {
    descr: String,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn parse_npy(buf: &[u8]) -> Result<NpyArray, String> {
    if buf.len() < 10 || &buf[0..6] != b"\x93NUMPY" {
        return Err("Invalid .npy magic header".into());
    }
    let major = buf[6];
    let (header_len, data_start) = if major == 1 {
        let hl = u16::from_le_bytes([buf[8], buf[9]]) as usize;
        (hl, 10 + hl)
    } else if major == 2 || major == 3 {
        if buf.len() < 12 {
            return Err("Truncated .npy v2/v3 header".into());
        }
        let hl = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize;
        (hl, 12 + hl)
    } else {
        return Err(format!("Unsupported .npy version {major}"));
    };
    if buf.len() < data_start {
        return Err("Truncated .npy header bytes".into());
    }
    let header_str = std::str::from_utf8(&buf[data_start - header_len..data_start])
        .map_err(|e| format!("Invalid UTF-8 in .npy header: {e}"))?;

    let descr = extract_py_str(header_str, "'descr'")
        .or_else(|| extract_py_str(header_str, "\"descr\""))
        .ok_or_else(|| "Missing 'descr' in .npy header".to_string())?;
    let shape = extract_py_shape(header_str)
        .ok_or_else(|| "Missing 'shape' in .npy header".to_string())?;

    Ok(NpyArray {
        descr,
        shape,
        data: buf[data_start..].to_vec(),
    })
}

fn extract_py_str(s: &str, key: &str) -> Option<String> {
    let idx = s.find(key)?;
    let rest = &s[idx + key.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let quote = after.chars().next()?;
    if quote != '\'' && quote != '"' {
        return None;
    }
    let inner = &after[1..];
    let end = inner.find(quote)?;
    Some(inner[..end].to_string())
}

fn extract_py_shape(s: &str) -> Option<Vec<usize>> {
    let idx = s.find("shape")?;
    let rest = &s[idx..];
    let lp = rest.find('(')?;
    let rp = rest[lp..].find(')')?;
    let inner = &rest[lp + 1..lp + rp];
    let mut dims = Vec::new();
    for part in inner.split(',') {
        let t = part.trim();
        if !t.is_empty() {
            dims.push(t.parse::<usize>().ok()?);
        }
    }
    Some(dims)
}

fn read_zip_npy(archive: &mut ZipArchive<BufReader<File>>, name: &str) -> Option<NpyArray> {
    let mut entry = archive.by_name(name).ok()?;
    let mut raw = Vec::with_capacity(entry.size() as usize);
    entry.read_to_end(&mut raw).ok()?;
    parse_npy(&raw).ok()
}

fn read_f32_le(data: &[u8]) -> Vec<f32> {
    let n = data.len() / 4;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let o = i * 4;
        out.push(f32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]));
    }
    out
}

fn read_int_as_u8(arr: &NpyArray) -> Vec<u8> {
    match arr.descr.as_str() {
        "|i1" | "<i1" | ">i1" => arr.data.iter().map(|&b| (b as i8).max(0) as u8).collect(),
        "|u1" | "<u1" | ">u1" => arr.data.clone(),
        "<i4" | "=i4" => arr
            .data
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]).clamp(0, 255) as u8)
            .collect(),
        "<i8" | "=i8" => arr
            .data
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]).clamp(0, 255) as u8)
            .collect(),
        _ => Vec::new(),
    }
}

pub fn load_static_meta(run_dir: &Path) -> Option<StaticMeta> {
    let meta_path = run_dir.join("static_meta.npz");
    let file = File::open(&meta_path).ok()?;
    let mut archive = ZipArchive::new(BufReader::new(file)).ok()?;
    let mat_arr = read_zip_npy(&mut archive, "mat_id.npy")?;
    let mat_id = read_int_as_u8(&mat_arr);
    let is_proj = read_zip_npy(&mut archive, "is_proj.npy")
        .map(|a| read_int_as_u8(&a))
        .unwrap_or_else(|| vec![0u8; mat_id.len()]);
    Some(StaticMeta { mat_id, is_proj })
}

fn decode_pos_dshuf(dshuf: &NpyArray, bounds: &NpyArray) -> Result<(Vec<f32>, [f32; 3], [f32; 3], usize), String> {
    if dshuf.shape.len() != 3 || dshuf.shape[0] != 3 || dshuf.shape[1] != 2 {
        return Err(format!("Unexpected pos_dshuf shape: {:?}", dshuf.shape));
    }
    let n = dshuf.shape[2];
    let b = read_f32_le(&bounds.data);
    if b.len() < 6 {
        return Err("pos_bounds too short".into());
    }
    let pmin = [b[0], b[1], b[2]];
    let pmax = [b[3], b[4], b[5]];
    let scale = [
        (pmax[0] - pmin[0]).max(1e-6) / 65535.0,
        (pmax[1] - pmin[1]).max(1e-6) / 65535.0,
        (pmax[2] - pmin[2]).max(1e-6) / 65535.0,
    ];

    let mut pos = vec![0.0f32; n * 3];
    // Layout is (3, 2, N) C-contiguous:
    // axis ax, byte lo at ax * 2 * N + i, byte hi at ax * 2 * N + N + i
    let d = &dshuf.data;
    if d.len() < 3 * 2 * n {
        return Err("pos_dshuf buffer truncated".into());
    }
    for ax in 0..3 {
        let lo_base = ax * 2 * n;
        let hi_base = lo_base + n;
        let mut acc: u16 = 0;
        let sc = scale[ax];
        let mn = pmin[ax];
        for i in 0..n {
            let delta = u16::from_le_bytes([d[lo_base + i], d[hi_base + i]]);
            acc = acc.wrapping_add(delta);
            pos[i * 3 + ax] = (acc as f32) * sc + mn;
        }
    }
    Ok((pos, pmin, pmax, n))
}

fn decode_pos_u16(arr: &NpyArray, bounds: &NpyArray) -> Result<(Vec<f32>, [f32; 3], [f32; 3], usize), String> {
    if arr.shape.len() != 2 || arr.shape[1] != 3 {
        return Err(format!("Unexpected pos_u16 shape: {:?}", arr.shape));
    }
    let n = arr.shape[0];
    let b = read_f32_le(&bounds.data);
    if b.len() < 6 {
        return Err("pos_bounds too short".into());
    }
    let pmin = [b[0], b[1], b[2]];
    let pmax = [b[3], b[4], b[5]];
    let scale = [
        (pmax[0] - pmin[0]).max(1e-6) / 65535.0,
        (pmax[1] - pmin[1]).max(1e-6) / 65535.0,
        (pmax[2] - pmin[2]).max(1e-6) / 65535.0,
    ];
    let mut pos = Vec::with_capacity(n * 3);
    for (idx, chunk) in arr.data.chunks_exact(2).take(n * 3).enumerate() {
        let ax = idx % 3;
        let v = u16::from_le_bytes([chunk[0], chunk[1]]) as f32;
        pos.push(v * scale[ax] + pmin[ax]);
    }
    Ok((pos, pmin, pmax, n))
}

fn decode_vel_shuf(arr: &NpyArray) -> Option<(Vec<f32>, Vec<f32>)> {
    if arr.shape.len() != 3 || arr.shape[0] != 3 || arr.shape[1] != 2 {
        return None;
    }
    let n = arr.shape[2];
    let d = &arr.data;
    if d.len() < 6 * n {
        return None;
    }
    let mut vel = Vec::with_capacity(n * 3);
    let mut speed = Vec::with_capacity(n);
    let x_lo = 0;
    let x_hi = n;
    let y_lo = 2 * n;
    let y_hi = 3 * n;
    let z_lo = 4 * n;
    let z_hi = 5 * n;
    for i in 0..n {
        let vx = f16::from_le_bytes([d[x_lo + i], d[x_hi + i]]).to_f32();
        let vy = f16::from_le_bytes([d[y_lo + i], d[y_hi + i]]).to_f32();
        let vz = f16::from_le_bytes([d[z_lo + i], d[z_hi + i]]).to_f32();
        vel.push(vx);
        vel.push(vy);
        vel.push(vz);
        speed.push((vx * vx + vy * vy + vz * vz).sqrt());
    }
    Some((vel, speed))
}

fn decode_temp_shuf(arr: &NpyArray) -> Option<Vec<f32>> {
    if arr.shape.len() != 2 || arr.shape[0] != 2 {
        return None;
    }
    let n = arr.shape[1];
    let d = &arr.data;
    if d.len() < 2 * n {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(f16::from_le_bytes([d[i], d[n + i]]).to_f32());
    }
    Some(out)
}

pub fn load_frame_npz(
    path: &Path,
    frame_idx: usize,
    needed: NeededFields,
    cached_meta: Option<&Arc<StaticMeta>>,
) -> Result<DecodedFrame, String> {
    let t0 = std::time::Instant::now();
    let file = File::open(path).map_err(|e| format!("Failed to open {}: {e}", path.display()))?;
    let mut archive = ZipArchive::new(BufReader::with_capacity(1 << 18, file))
        .map_err(|e| format!("Invalid zip archive {}: {e}", path.display()))?;

    // Decode positions (always needed)
    let (pos, pos_min, pos_max, n) = if let (Some(dshuf), Some(bounds)) = (
        read_zip_npy(&mut archive, "pos_dshuf.npy"),
        read_zip_npy(&mut archive, "pos_bounds.npy"),
    ) {
        decode_pos_dshuf(&dshuf, &bounds)?
    } else if let (Some(u16a), Some(bounds)) = (
        read_zip_npy(&mut archive, "pos_u16.npy"),
        read_zip_npy(&mut archive, "pos_bounds.npy"),
    ) {
        decode_pos_u16(&u16a, &bounds)?
    } else if let Some(pa) = read_zip_npy(&mut archive, "pos.npy") {
        let p = read_f32_le(&pa.data);
        let n = p.len() / 3;
        let mut mn = [f32::INFINITY; 3];
        let mut mx = [f32::NEG_INFINITY; 3];
        for i in 0..n {
            for ax in 0..3 {
                let v = p[i * 3 + ax];
                mn[ax] = mn[ax].min(v);
                mx[ax] = mx[ax].max(v);
            }
        }
        (p, mn, mx, n)
    } else {
        return Err(format!("No position array found in {}", path.display()));
    };

    // Static metadata (mat_id, is_proj): prefer frame-local if present, else cached static_meta.npz
    let (mat_id, is_proj) = if let Some(ma) = read_zip_npy(&mut archive, "mat_id.npy") {
        let m = read_int_as_u8(&ma);
        let ip = read_zip_npy(&mut archive, "is_proj.npy")
            .map(|a| read_int_as_u8(&a))
            .unwrap_or_else(|| vec![0u8; n]);
        (Arc::new(m), Arc::new(ip))
    } else if let Some(meta) = cached_meta {
        if meta.mat_id.len() == n {
            (Arc::new(meta.mat_id.clone()), Arc::new(meta.is_proj.clone()))
        } else {
            (Arc::new(vec![0u8; n]), Arc::new(vec![0u8; n]))
        }
    } else {
        (Arc::new(vec![0u8; n]), Arc::new(vec![0u8; n]))
    };

    // Optional selective fields
    let (vel, speed) = if needed.has(NeededFields::VEL) {
        if let Some(vs) = read_zip_npy(&mut archive, "vel_shuf.npy") {
            match decode_vel_shuf(&vs) {
                Some((v, s)) => (Some(v), Some(s)),
                None => (None, None),
            }
        } else if let Some(va) = read_zip_npy(&mut archive, "vel.npy") {
            let vf = read_f32_le(&va.data);
            let sp = vf
                .chunks_exact(3)
                .map(|c| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt())
                .collect();
            (Some(vf), Some(sp))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    let damage = if needed.has(NeededFields::DAMAGE) {
        if let Some(da) = read_zip_npy(&mut archive, "damage_u8.npy") {
            Some(da.data.iter().map(|&b| b as f32 * (1.0 / 255.0)).collect())
        } else {
            read_zip_npy(&mut archive, "damage.npy").map(|a| read_f32_le(&a.data))
        }
    } else {
        None
    };

    let pressure_gpa = if needed.has(NeededFields::PRESSURE) {
        if let Some(pa) = read_zip_npy(&mut archive, "pressure_sqi8.npy") {
            Some(
                pa.data
                    .iter()
                    .map(|&b| {
                        let pq = (b as i8) as f32 * 0.1;
                        pq.signum() * pq * pq
                    })
                    .collect(),
            )
        } else {
            read_zip_npy(&mut archive, "pressure_gpa.npy").map(|a| read_f32_le(&a.data))
        }
    } else {
        None
    };

    let stress_gpa = if needed.has(NeededFields::STRESS) {
        if let Some(sa) = read_zip_npy(&mut archive, "stress_squ8.npy") {
            Some(
                sa.data
                    .iter()
                    .map(|&b| {
                        let sq = b as f32 * 0.05;
                        sq * sq
                    })
                    .collect(),
            )
        } else {
            read_zip_npy(&mut archive, "stress_gpa.npy").map(|a| read_f32_le(&a.data))
        }
    } else {
        None
    };

    let temp_k = if needed.has(NeededFields::TEMP) {
        if let Some(ta) = read_zip_npy(&mut archive, "temp_shuf.npy") {
            decode_temp_shuf(&ta)
        } else {
            read_zip_npy(&mut archive, "temp.npy").map(|a| read_f32_le(&a.data))
        }
    } else {
        None
    };

    let load_ms = t0.elapsed().as_secs_f32() * 1000.0;
    Ok(DecodedFrame {
        frame_idx,
        num_particles: n,
        pos,
        pos_min,
        pos_max,
        mat_id,
        is_proj,
        vel,
        speed,
        damage,
        pressure_gpa,
        stress_gpa,
        temp_k,
        fields: needed,
        load_ms,
    })
}

pub fn scan_frame_files(run_dir: &Path) -> Vec<(usize, PathBuf)> {
    let Ok(rd) = fs::read_dir(run_dir) else {
        return Vec::new();
    };
    let mut frames = Vec::new();
    for entry in rd.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name.starts_with("frame_") && (name.ends_with(".npz") || name.ends_with(".v8z")) {
            let digits: String = name["frame_".len()..]
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if let Ok(idx) = digits.parse::<usize>() {
                frames.push((idx, p));
            }
        }
    }
    frames.sort_by_key(|(idx, _)| *idx);
    frames
}

pub fn load_telemetry_csv(run_dir: &Path) -> HashMap<usize, TelemetryRow> {
    let mut map = HashMap::new();
    let Ok(txt) = fs::read_to_string(run_dir.join("telemetry.csv")) else {
        return map;
    };
    let mut lines = txt.lines();
    let Some(header) = lines.next() else {
        return map;
    };
    let cols: HashMap<&str, usize> = header
        .split(',')
        .enumerate()
        .map(|(i, k)| (k.trim(), i))
        .collect();
    let get_f = |parts: &[&str], name: &str| -> f32 {
        cols.get(name)
            .and_then(|&i| parts.get(i))
            .and_then(|s| s.trim().parse::<f32>().ok())
            .unwrap_or(0.0)
    };
    for line in lines {
        let parts: Vec<&str> = line.split(',').collect();
        let Some(&fi) = cols.get("frame") else { continue };
        let Some(frame) = parts.get(fi).and_then(|s| s.trim().parse::<usize>().ok()) else {
            continue;
        };
        map.insert(
            frame,
            TelemetryRow {
                frame,
                time_us: get_f(&parts, "time_us"),
                v_pen_ms: get_f(&parts, "v_pen_ms"),
                v_max_ms: get_f(&parts, "v_max_ms"),
                d_max: get_f(&parts, "d_max"),
                t_max_k: get_f(&parts, "t_max_k"),
                p_max_gpa: get_f(&parts, "p_max_gpa"),
                ke_kj: get_f(&parts, "ke_kj"),
                mass_kg: get_f(&parts, "mass_kg"),
            },
        );
    }
    map
}

pub fn load_domain_size(run_dir: &Path) -> Option<[f32; 3]> {
    let cands = [
        run_dir.join("armor_config_3d.json"),
        run_dir.parent().map(|p| p.join("armor_config_3d.json")).unwrap_or_default(),
    ];
    for p in cands {
        if let Ok(txt) = fs::read_to_string(&p) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                if let Some(a) = v.get("arena") {
                    let w = a.get("width_m").and_then(|x| x.as_f64());
                    let h = a.get("height_m").and_then(|x| x.as_f64());
                    let d = a.get("depth_m").and_then(|x| x.as_f64());
                    if let (Some(w), Some(h), Some(d)) = (w, h, d) {
                        return Some([w as f32, h as f32, d as f32]);
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_npy_v1(descr: &str, shape: &[usize], raw: &[u8]) -> Vec<u8> {
        let shape_str = if shape.len() == 1 {
            format!("({},)", shape[0])
        } else {
            format!(
                "({})",
                shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", ")
            )
        };
        let mut dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}");
        // Pad so 10 + header_len is a multiple of 64 bytes
        while (10 + dict.len() + 1) % 64 != 0 {
            dict.push(' ');
        }
        dict.push('\n');
        let mut out = Vec::with_capacity(10 + dict.len() + raw.len());
        out.extend_from_slice(b"\x93NUMPY\x01\x00");
        out.extend_from_slice(&(dict.len() as u16).to_le_bytes());
        out.extend_from_slice(dict.as_bytes());
        out.extend_from_slice(raw);
        out
    }

    #[test]
    fn parse_npy_and_decode_pos_dshuf_synthetic() {
        // 3 particles with known u16 quantized positions on [0, 1]^3:
        // x: [0, 32768, 65535] -> deltas: [0, 32768, 32767]
        // y: [1000, 1000, 1000] -> deltas: [1000, 0, 0]
        // z: [65535, 0, 1] -> deltas: [65535, 1, 1] (tests wrapping u16 cumsum!)
        let x_d: [u16; 3] = [0, 32768, 32767];
        let y_d: [u16; 3] = [1000, 0, 0];
        let z_d: [u16; 3] = [65535, 1, 1];
        let mut dshuf_bytes = Vec::with_capacity(18);
        for axis in [x_d, y_d, z_d] {
            for v in axis {
                dshuf_bytes.push(v.to_le_bytes()[0]);
            }
            for v in axis {
                dshuf_bytes.push(v.to_le_bytes()[1]);
            }
        }
        let bounds_vals: [f32; 6] = [0.0, 0.0, 0.0, 1.0, 2.0, 4.0];
        let mut bounds_bytes = Vec::with_capacity(24);
        for v in bounds_vals {
            bounds_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let dshuf_arr = parse_npy(&build_npy_v1("|u1", &[3, 2, 3], &dshuf_bytes)).unwrap();
        let bounds_arr = parse_npy(&build_npy_v1("<f4", &[2, 3], &bounds_bytes)).unwrap();
        let (pos, mn, mx, n) = decode_pos_dshuf(&dshuf_arr, &bounds_arr).unwrap();

        assert_eq!(n, 3);
        assert_eq!(mn, [0.0, 0.0, 0.0]);
        assert_eq!(mx, [1.0, 2.0, 4.0]);
        assert!((pos[0] - 0.0).abs() < 1e-4);
        assert!((pos[3] - 32768.0 / 65535.0).abs() < 1e-4);
        assert!((pos[6] - 1.0).abs() < 1e-4);
        assert!((pos[1] - 1000.0 / 65535.0 * 2.0).abs() < 1e-4);
        assert!((pos[4] - pos[1]).abs() < 1e-6);
        assert!((pos[2] - 4.0).abs() < 1e-4);
        assert!((pos[5] - 0.0).abs() < 1e-4);
        assert!((pos[8] - 4.0 / 65535.0).abs() < 1e-4);
    }

    #[test]
    fn decode_real_v92_frames() {
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("scratch");
        for sub in ["reg_logs_ap_rha", "reg_logs_jhp_sapi_gel"] {
            let dir = base.join(sub);
            if !dir.exists() {
                continue;
            }
            let frames = scan_frame_files(&dir);
            assert!(!frames.is_empty(), "No frames found in {}", dir.display());
            let meta = load_static_meta(&dir).map(Arc::new);
            let f = load_frame_npz(&frames[0].1, frames[0].0, NeededFields::ALL, meta.as_ref())
                .expect("Failed to decode frame_0000.npz");
            assert!(f.num_particles > 0);
            assert_eq!(f.pos.len(), f.num_particles * 3);
            assert!(f.pos.iter().all(|v| v.is_finite()), "Non-finite position!");
            assert!(f.mat_id.iter().all(|&m| (m as usize) < 30), "Invalid mat_id!");
            println!(
                "Decoded {sub}: {} pts in {:.2} ms (bounds {:?}..{:?})",
                f.num_particles, f.load_ms, f.pos_min, f.pos_max
            );
        }
    }
}
