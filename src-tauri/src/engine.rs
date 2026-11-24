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
        mpsc::RecvTimeoutError,
        Arc,
    },
    time::{Duration, Instant},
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
                use std::os::windows::process::CommandExt;
                let _ = Command::new("taskkill")
                    .args(["/PID", &pid.to_string(), "/T", "/F"])
                    .creation_flags(0x08000000)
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

/// Monotonic progress estimator combining real `audiocpp_cli --log` stage/chunk events
/// with smooth intra-chunk interpolation so progress never freezes or jumps backward.
struct ProgressTracker {
    preset: Preset,
    duration_sec: f64,
    is_gpu: bool,
    reuse_total: usize,
    reuse_done: usize,
    avg_chunk_sec: f64,
    infer_started: Option<Instant>,
    chunk_started: Option<Instant>,
    stage_started: Instant,
    stage_floor: f32,
    stage_ceiling: f32,
    stage_est_sec: f64,
    monotonic: f32,
}

impl ProgressTracker {
    fn new(preset: Preset, duration_sec: f64, is_gpu: bool, reuse_chunk_sec: f32) -> Self {
        let hop = (reuse_chunk_sec as f64 - 0.5).max(0.5);
        let reuse_total = if preset == Preset::Enhance {
            (((duration_sec - 0.5).max(0.1) / hop).ceil() as usize).max(1)
        } else {
            1
        };
        let initial_chunk_est = if is_gpu { 1.35 } else { 4.5 };
        Self {
            preset,
            duration_sec: duration_sec.max(0.5),
            is_gpu,
            reuse_total,
            reuse_done: 0,
            avg_chunk_sec: initial_chunk_est,
            infer_started: None,
            chunk_started: None,
            stage_started: Instant::now(),
            stage_floor: 0.0,
            stage_ceiling: 0.08,
            stage_est_sec: 1.0,
            monotonic: 0.0,
        }
    }

    fn raise(&mut self, p: f32) -> f32 {
        self.monotonic = self.monotonic.max(p.clamp(0.0, 0.99));
        self.monotonic
    }

    fn parse_ms(line: &str) -> Option<f64> {
        line.split_whitespace().last()?.parse::<f64>().ok()
    }

    fn on_line(&mut self, line: &str) -> f32 {
        match self.preset {
            Preset::Enhance => {
                if line.contains("reuse.weights.buffer_mb") {
                    return self.raise(0.06);
                }
                if line.contains("reuse.graph.workspace_bytes") {
                    let now = Instant::now();
                    self.infer_started = Some(now);
                    self.chunk_started = Some(now);
                    return self.raise(0.10);
                }
                if line.contains("reuse.network.ms") {
                    if let Some(ms) = Self::parse_ms(line) {
                        let s = (ms / 1000.0).clamp(0.15, 60.0);
                        self.avg_chunk_sec = if self.reuse_done == 0 {
                            s
                        } else {
                            self.avg_chunk_sec * 0.6 + s * 0.4
                        };
                    }
                    let frac = ((self.reuse_done as f32) + 0.92) / (self.reuse_total as f32);
                    return self.raise(0.10 + frac.min(1.0) * 0.87);
                }
                if line.contains("reuse.synthesis.ms") {
                    self.reuse_done = (self.reuse_done + 1).min(self.reuse_total);
                    self.chunk_started = Some(Instant::now());
                    let frac = (self.reuse_done as f32) / (self.reuse_total as f32);
                    return self.raise(0.10 + frac.min(1.0) * 0.87);
                }
                if line.contains("session.wall_ms") {
                    return self.raise(0.99);
                }
                self.monotonic
            }
            Preset::Isolate => {
                if line.contains("voice_isolator.weights.buffer_mb") {
                    return self.raise(0.08);
                }
                if line.contains("voice_isolator.offline.buffer_mb") {
                    self.infer_started = Some(Instant::now());
                    return self.raise(0.14);
                }
                if line.contains("session.wall_ms") {
                    return self.raise(0.99);
                }
                self.monotonic
            }
            Preset::Rescue => {
                if line.contains("sidon.decoder.buffer_mb") {
                    self.stage_started = Instant::now();
                    self.stage_floor = 0.12;
                    self.stage_ceiling = 0.24;
                    self.stage_est_sec = 0.6;
                    return self.raise(0.12);
                }
                if line.contains("framework.wav2vec2bert.weights.buffer_mb") {
                    self.stage_started = Instant::now();
                    self.stage_floor = 0.25;
                    self.stage_ceiling = 0.54;
                    self.stage_est_sec = if self.is_gpu {
                        (self.duration_sec / 22.0).max(0.3)
                    } else {
                        (self.duration_sec / 2.5).max(1.0)
                    };
                    return self.raise(0.25);
                }
                if line.contains("framework.wav2vec2bert.graph.compute_ms") {
                    self.stage_started = Instant::now();
                    self.stage_floor = 0.56;
                    self.stage_ceiling = 0.93;
                    self.stage_est_sec = if self.is_gpu {
                        (self.duration_sec / 11.0).max(0.4)
                    } else {
                        (self.duration_sec / 1.5).max(1.5)
                    };
                    return self.raise(0.56);
                }
                if line.contains("sidon.decoder.graph.compute_ms") {
                    return self.raise(0.95);
                }
                if line.contains("session.wall_ms") {
                    return self.raise(0.99);
                }
                self.monotonic
            }
        }
    }

    fn on_tick(&mut self) -> f32 {
        match self.preset {
            Preset::Enhance => {
                if let Some(cs) = self.chunk_started {
                    if self.reuse_done < self.reuse_total {
                        let elapsed = cs.elapsed().as_secs_f64();
                        let frac_in_chunk =
                            (1.0 - (-elapsed / self.avg_chunk_sec.max(0.25) * 1.6).exp()) as f32
                                * 0.88;
                        let total_frac =
                            (self.reuse_done as f32 + frac_in_chunk) / (self.reuse_total as f32);
                        return self.raise(0.10 + total_frac.min(0.99) * 0.87);
                    }
                }
                self.monotonic
            }
            Preset::Isolate => {
                if let Some(t0) = self.infer_started {
                    let elapsed = t0.elapsed().as_secs_f64();
                    // Calibrated from RTX 3070 Vulkan (~6.5x RT) and modern CPU (~1.5x RT)
                    let est_sec = if self.is_gpu {
                        (self.duration_sec / 6.2).max(0.8)
                    } else {
                        (self.duration_sec / 1.5).max(2.0)
                    };
                    // Smooth ease-out that hits ~76% at est_sec and approaches 95% asymptotically
                    let curve = (1.0 - (-elapsed / est_sec * 1.45).exp()) as f32;
                    return self.raise(0.14 + curve * 0.81);
                }
                self.monotonic
            }
            Preset::Rescue => {
                let elapsed = self.stage_started.elapsed().as_secs_f64();
                let curve = (1.0 - (-elapsed / self.stage_est_sec.max(0.25) * 1.4).exp()) as f32;
                let span = (self.stage_ceiling - self.stage_floor).max(0.0);
                self.raise(self.stage_floor + curve * span)
            }
        }
    }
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
    on_event: &mut dyn FnMut(Option<&str>),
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
    loop {
        if job.cancel.load(Ordering::Relaxed) {
            job.request_cancel();
            let _ = child.wait();
            *job.child_pid.lock() = None;
            return Err("Cancelled".into());
        }
        match rx.recv_timeout(Duration::from_millis(80)) {
            Ok(line) => on_event(Some(&line)),
            Err(RecvTimeoutError::Timeout) => on_event(None),
            Err(RecvTimeoutError::Disconnected) => break,
        }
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
    let reuse_chunk_sec = choose_reuse_chunk_sec(free_vram_mb);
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
        args.extend([
            "--request-option".into(),
            format!("audio_chunk_duration_sec={reuse_chunk_sec}"),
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
        let mut overall_max = 0.0_f32;
        while start < samples.len() {
            if job.cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
            let end = (start + chunk_len).min(samples.len());
            let chunk_dur = (end - start) as f64 / rate.max(1) as f64;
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

            let mut tracker = ProgressTracker::new(
                Preset::Rescue,
                chunk_dur,
                !used_fallback && backend != "cpu",
                reuse_chunk_sec,
            );
            let mut ok = run_cli(&chunk_args, job, &mut |ev| {
                let local = match ev {
                    Some(line) => tracker.on_line(line),
                    None => tracker.on_tick(),
                };
                let p = ((index as f32 + local) / total as f32).min(0.99);
                if p > overall_max + 0.002 {
                    overall_max = p;
                    on_progress(overall_max, ev.unwrap_or(""));
                }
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
                let mut cpu_tracker =
                    ProgressTracker::new(Preset::Rescue, chunk_dur, false, reuse_chunk_sec);
                ok = run_cli(&chunk_args, job, &mut |ev| {
                    let local = match ev {
                        Some(line) => cpu_tracker.on_line(line),
                        None => cpu_tracker.on_tick(),
                    };
                    let p = ((index as f32 + local) / total as f32).min(0.99);
                    if p > overall_max + 0.002 {
                        overall_max = p;
                        on_progress(overall_max, ev.unwrap_or(""));
                    }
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
            let done_p = (index as f32 / total as f32).min(1.0);
            overall_max = overall_max.max(done_p);
            on_progress(overall_max, "sidon chunk complete");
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
    let mut tracker =
        ProgressTracker::new(preset, duration_sec, backend != "cpu", reuse_chunk_sec);
    let mut last_sent = -1.0_f32;
    let mut ok = run_cli(&args, job, &mut |ev| {
        let p = match ev {
            Some(line) => tracker.on_line(line),
            None => tracker.on_tick(),
        };
        if p > last_sent + 0.004 {
            last_sent = p;
            on_progress(p, ev.unwrap_or(""));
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
        let mut cpu_tracker = ProgressTracker::new(preset, duration_sec, false, reuse_chunk_sec);
        let mut cpu_last = -1.0_f32;
        ok = run_cli(&cpu, job, &mut |ev| {
            let p = match ev {
                Some(line) => cpu_tracker.on_line(line),
                None => cpu_tracker.on_tick(),
            };
            if p > cpu_last + 0.004 {
                cpu_last = p;
                on_progress(p, ev.unwrap_or(""));
            }
        })
        .unwrap_or(false);
        used_fallback = true;
    }
    if job.cancel.load(Ordering::Relaxed) {
        return Err("Cancelled".into());
    }
    if !ok {
        return Err("Inference failed".into());
    }
    on_progress(1.0, "complete");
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
    #[test]
    fn reuse_progress_is_monotonic_across_non_matching_lines() {
        let mut t = ProgressTracker::new(Preset::Enhance, 10.0, true, 4.0);
        assert_eq!(t.reuse_total, 3);
        let p0 = t.on_line("[TIMING] reuse.weights.buffer_mb 36.6");
        let p1 = t.on_line("[TIMING] reuse.graph.workspace_bytes 1815543856");
        let p2 = t.on_line("[TIMING] reuse.network.ms 1300.0");
        let p3 = t.on_line("[TIMING] reuse.synthesis.ms 9.1");
        let p4 = t.on_line("[TIMING] reuse.frontend.ms 11.2");
        assert!(p0 > 0.0 && p1 >= p0 && p2 > p1 && p3 >= p2);
        // Non-matching log line must NEVER reset progress back to 0
        assert_eq!(p4, p3);
    }
    #[test]
    fn sidon_progress_advances_through_stages() {
        let mut t = ProgressTracker::new(Preset::Rescue, 10.0, true, 4.0);
        let a = t.on_line("[TIMING] sidon.decoder.buffer_mb 200");
        let b = t.on_line("[TIMING] framework.wav2vec2bert.weights.buffer_mb 738");
        let c = t.on_line("[TIMING] framework.wav2vec2bert.graph.compute_ms 46");
        let d = t.on_line("[TIMING] sidon.decoder.graph.compute_ms 252");
        assert!(a < b && b < c && c < d && d >= 0.9);
    }
}
