use crate::{
    dsp,
    models::{find_audiocpp_cli, find_ffmpeg},
    types::{HardwareStatus, Preset},
};
use parking_lot::Mutex;
use serde_json::Value;
use std::{
    io::{BufRead, BufReader, Read},
    path::Path,
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

pub struct ActiveJobHandle {
    pub cancel: Arc<AtomicBool>,
    pub child_pid: Arc<Mutex<Option<u32>>>,
}
impl ActiveJobHandle {
    pub fn new() -> Self {
        Self {
            cancel: Arc::new(AtomicBool::new(false)),
            child_pid: Arc::new(Mutex::new(None)),
        }
    }
    pub fn request_cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
        if let Some(pid) = *self.child_pid.lock() {
            #[cfg(windows)]
            {
                let _ = Command::new("taskkill")
                    .args(["/PID", &pid.to_string(), "/T", "/F"])
                    .output();
            }
            #[cfg(unix)]
            {
                let _ = Command::new("kill").args(["-9", &pid.to_string()]).output();
            }
        }
    }
    pub fn reset(&self) {
        self.cancel.store(false, Ordering::Relaxed);
        *self.child_pid.lock() = None;
    }
}
fn hidden(c: &mut Command) -> &mut Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x08000000);
    }
    c
}
fn parse_devices(text: &str) -> Option<(String, u64)> {
    for line in text.lines().rev() {
        let t = line.trim();
        if let Ok(v) = serde_json::from_str::<Value>(t) {
            let dev = v
                .get("devices")
                .and_then(|x| x.as_array())
                .and_then(|x| {
                    x.iter().find(|d| {
                        d.get("type")
                            .and_then(|x| x.as_str())
                            .map(|s| s.to_ascii_lowercase().contains("gpu"))
                            .unwrap_or(true)
                    })
                })
                .or_else(|| v.as_array().and_then(|x| x.first()));
            if let Some(d) = dev {
                let free_bytes = d
                    .get("memory")
                    .and_then(|m| m.get("free_bytes"))
                    .or_else(|| d.get("free_bytes"))
                    .and_then(|x| x.as_u64())
                    .unwrap_or(0);
                return Some((
                    d.get("description")
                        .or_else(|| d.get("name"))
                        .and_then(|x| x.as_str())
                        .unwrap_or("GPU")
                        .into(),
                    free_bytes / 1_048_576,
                ));
            }
        }
    }
    None
}
pub fn detect_hardware() -> HardwareStatus {
    let cli = find_audiocpp_cli();
    let ff = find_ffmpeg();
    let mut gpu = None;
    let mut vram = None;
    if let Some(ref p) = cli {
        if let Ok(o) = hidden(&mut Command::new(p))
            .args(["--list-devices", "--json"])
            .output()
        {
            if let Some((n, m)) = parse_devices(&format!(
                "{}\n{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            )) {
                gpu = Some(n);
                vram = Some(m);
            }
        }
    }
    HardwareStatus {
        gpu_name: gpu,
        free_vram_mb: vram,
        backend: if cfg!(windows) && vram.is_some() {
            "vulkan".into()
        } else if cfg!(target_os = "macos") {
            "metal".into()
        } else {
            "cpu".into()
        },
        audiocpp_available: cli.is_some(),
        ffmpeg_available: ff.is_some(),
    }
}
pub fn choose_reuse_chunk_sec(free_vram_mb: Option<u64>) -> f32 {
    match free_vram_mb {
        Some(x) if x < 2200 => 2.0,
        Some(x) if x < 3500 => 3.0,
        _ => 4.0,
    }
}
pub struct InferenceOutcome {
    pub backend_used: String,
    pub used_cpu_fallback: bool,
}
fn pipe_lines<R: Read + Send + 'static>(reader: R, tx: std::sync::mpsc::Sender<String>) {
    std::thread::spawn(move || {
        for line in BufReader::new(reader).lines().flatten() {
            let _ = tx.send(line);
        }
    });
}
fn run_cli(
    args: &[String],
    job: &ActiveJobHandle,
    on_progress: &dyn Fn(f32, &str),
) -> Result<bool, String> {
    let exe = find_audiocpp_cli().ok_or("audiocpp_cli was not found")?;
    let mut c = Command::new(exe);
    c.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = hidden(&mut c).spawn().map_err(|e| e.to_string())?;
    *job.child_pid.lock() = child.id().into();
    let (tx, rx) = std::sync::mpsc::channel();
    if let Some(out) = child.stdout.take() {
        pipe_lines(out, tx.clone());
    }
    if let Some(err) = child.stderr.take() {
        pipe_lines(err, tx.clone());
    }
    drop(tx);
    for line in rx {
        if job.cancel.load(Ordering::Relaxed) {
            job.request_cancel();
            let _ = child.wait();
            *job.child_pid.lock() = None;
            return Err("Cancelled".into());
        }
        on_progress(0.0, &line);
    }
    let status = child.wait().map_err(|e| e.to_string())?;
    *job.child_pid.lock() = None;
    Ok(status.success())
}
struct TempDirGuard(std::path::PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub fn run_inference<F>(
    preset: Preset,
    model_path: &Path,
    input_wav: &Path,
    output_wav: &Path,
    duration_sec: f64,
    free_vram_mb: Option<u64>,
    job: &ActiveJobHandle,
    on_progress: F,
) -> Result<InferenceOutcome, String>
where
    F: Fn(f32, &str) + Send + Sync,
{
    let backend = if cfg!(windows) && free_vram_mb.is_some() {
        "vulkan"
    } else if cfg!(target_os = "macos") {
        "metal"
    } else {
        "cpu"
    };
    let mut args = vec![
        "--task".into(),
        "s2s".into(),
        "--family".into(),
        preset.family().into(),
        "--model".into(),
        model_path.to_string_lossy().into_owned(),
        "--audio".into(),
        input_wav.to_string_lossy().into_owned(),
        "--out".into(),
        output_wav.to_string_lossy().into_owned(),
        "--out-format".into(),
        "float32".into(),
        "--backend".into(),
        backend.into(),
        "--log".into(),
        "--metrics".into(),
    ];
    if preset == Preset::Enhance {
        let chunk = choose_reuse_chunk_sec(free_vram_mb);
        args.extend([
            "--request-option".into(),
            format!("audio_chunk_duration_sec={chunk}"),
            "--request-option".into(),
            "audio_chunk_overlap_sec=0.5".into(),
        ]);
    }
    if preset == Preset::Rescue && duration_sec > 25.0 {
        let (samples, rate, _) = dsp::read_wav_f32(input_wav)?;
        let chunk_len = (25.0 * rate as f64) as usize;
        let overlap = (2.0 * rate as f64) as usize;
        let hop = chunk_len.saturating_sub(overlap).max(1);
        let temp_guard = TempDirGuard(
            std::env::temp_dir().join(format!("audio-polish-{}", uuid::Uuid::new_v4())),
        );
        std::fs::create_dir_all(&temp_guard.0).map_err(|e| e.to_string())?;
        let total = ((samples.len().saturating_sub(1)) / hop + 1).max(1);
        let mut chunks = Vec::new();
        let mut start = 0usize;
        let mut index = 0usize;
        let mut used_fallback = false;
        while start < samples.len() {
            if job.cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
            let end = (start + chunk_len).min(samples.len());
            let in_chunk = temp_guard.0.join(format!("in_{index}.wav"));
            let out_chunk = temp_guard.0.join(format!("out_{index}.wav"));
            dsp::write_wav_f32(&in_chunk, &samples[start..end], rate, 1)?;
            let mut chunk_args = args.clone();
            if used_fallback {
                if let Some(i) = chunk_args.iter().position(|x| x == "--backend") {
                    chunk_args[i + 1] = "cpu".into();
                }
            }
            let input_pos = chunk_args.iter().position(|x| x == "--audio").unwrap();
            chunk_args[input_pos + 1] = in_chunk.to_string_lossy().into_owned();
            let output_pos = chunk_args.iter().position(|x| x == "--out").unwrap();
            chunk_args[output_pos + 1] = out_chunk.to_string_lossy().into_owned();
            let mut ok = run_cli(&chunk_args, job, &|_, line| {
                on_progress(index as f32 / total as f32, line)
            })
            .unwrap_or(false);
            if job.cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
            if ok {
                if let Ok((out, _, _)) = dsp::read_wav_f32(&out_chunk) {
                    if dsp::validate_output_samples(&samples[start..end], &out).is_err() {
                        ok = false;
                    }
                } else {
                    ok = false;
                }
            }
            if !ok && !job.cancel.load(Ordering::Relaxed) && !used_fallback && backend != "cpu" {
                used_fallback = true;
                if let Some(i) = chunk_args.iter().position(|x| x == "--backend") {
                    chunk_args[i + 1] = "cpu".into();
                }
                ok = run_cli(&chunk_args, job, &|_, line| {
                    on_progress(index as f32 / total as f32, line)
                })
                .unwrap_or(false);
            }
            if job.cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
            if !ok {
                return Err("Inference failed".into());
            }
            let (out, _, _) = dsp::read_wav_f32(&out_chunk)?;
            chunks.push(out);
            index += 1;
            on_progress(index as f32 / total as f32, "sidon chunk complete");
            if end == samples.len() {
                break;
            }
            start += hop;
        }
        if job.cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        let merged = dsp::overlap_add_chunks(&chunks, hop, overlap, samples.len());
        dsp::write_wav_f32(output_wav, &merged, rate, 1)?;
        return Ok(InferenceOutcome {
            backend_used: if used_fallback {
                "cpu".into()
            } else {
                backend.into()
            },
            used_cpu_fallback: used_fallback,
        });
    }
    let mut used_fallback = false;
    let reuse_total = if preset == Preset::Enhance {
        ((duration_sec / choose_reuse_chunk_sec(free_vram_mb) as f64).ceil() as usize).max(1)
    } else {
        0
    };
    let reuse_done = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let reuse_done_cb = reuse_done.clone();
    let mut ok = run_cli(&args, job, &|_, s| {
        if preset == Preset::Enhance && s.contains("reuse.synthesis.ms") {
            let n = reuse_done_cb.fetch_add(1, Ordering::Relaxed) + 1;
            on_progress((n as f32 / reuse_total as f32).min(1.0), s);
        } else {
            on_progress(0.0, s);
        }
    })
    .unwrap_or(false);
    if ok {
        if let Ok((i, _, _)) = dsp::read_wav_f32(input_wav) {
            if let Ok((o, _, _)) = dsp::read_wav_f32(output_wav) {
                ok = dsp::validate_output_samples(&i, &o).is_ok();
            }
        } else {
            ok = false;
        }
    }
    if !ok && !job.cancel.load(Ordering::Relaxed) && backend != "cpu" {
        let mut cpu = args.clone();
        if let Some(i) = cpu.iter().position(|x| x == "--backend") {
            cpu[i + 1] = "cpu".into();
        }
        ok = run_cli(&cpu, job, &|p, s| on_progress(p, s)).unwrap_or(false);
        used_fallback = true;
    }
    if job.cancel.load(Ordering::Relaxed) {
        return Err("Cancelled".into());
    }
    if !ok {
        return Err("Inference failed".into());
    }
    Ok(InferenceOutcome {
        backend_used: if used_fallback {
            "cpu".into()
        } else {
            backend.into()
        },
        used_cpu_fallback: used_fallback,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chunks() {
        assert_eq!(choose_reuse_chunk_sec(None), 4.0);
        assert_eq!(choose_reuse_chunk_sec(Some(2199)), 2.0);
        assert_eq!(choose_reuse_chunk_sec(Some(3000)), 3.0);
    }
    #[test]
    fn noisy_json() {
        let x =
            "ggml_vulkan: init\n{\"devices\":[{\"description\":\"RTX\",\"free_bytes\":2097152}]}";
        assert_eq!(parse_devices(x).unwrap().1, 2);
    }
}
