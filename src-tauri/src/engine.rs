use crate::{
    dsp, media,
    models::{find_audiocpp_cli, find_cuda_audiocpp_cli, find_ffmpeg},
    types::{HardwareStatus, Preset},
};
use parking_lot::Mutex;
use serde_json::{json, Value};
use std::{
    io::{BufRead, BufReader, Read},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::RecvTimeoutError,
        Arc,
    },
    time::{Duration, Instant},
};

pub const REUSE_MIN_SAMPLE_RATE: u32 = 16_000;
pub const REUSE_MAX_SAMPLE_RATE: u32 = 32_000;
pub const SIDON_MAX_BATCH_CHUNKS: usize = 8;

const HARDWARE_PROBE_TIMEOUT: Duration = Duration::from_secs(10);

fn kill_process_tree(pid: u32) {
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
            kill_process_tree(pid);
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

fn run_probe_with_timeout(exe: &Path, args: &[&str], timeout: Duration) -> Option<(bool, String)> {
    let mut c = Command::new(exe);
    c.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = hidden(&mut c).spawn().ok()?;
    let pid = child.id();
    let stdout_h = child.stdout.take().map(|mut s| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = s.read_to_end(&mut buf);
            String::from_utf8_lossy(&buf).into_owned()
        })
    });
    let stderr_h = child.stderr.take().map(|mut s| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = s.read_to_end(&mut buf);
            String::from_utf8_lossy(&buf).into_owned()
        })
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                if Instant::now() >= deadline {
                    kill_process_tree(pid);
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(_) => {
                kill_process_tree(pid);
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };

    let st = status?;
    let stdout = stdout_h.and_then(|h| h.join().ok()).unwrap_or_default();
    let stderr = stderr_h.and_then(|h| h.join().ok()).unwrap_or_default();
    Some((st.success(), format!("{stdout}\n{stderr}")))
}

/// Detect whether a GPU description belongs to an NVIDIA adapter.
pub fn is_nvidia_gpu_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    ["nvidia", "geforce", "rtx", "gtx", "quadro", "tesla"]
        .iter()
        .any(|kw| lower.contains(kw))
}

fn is_software_renderer_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    [
        "microsoft basic render",
        "llvmpipe",
        "swiftshader",
        "lavapipe",
        "software",
    ]
    .iter()
    .any(|kw| lower.contains(kw))
}

fn is_likely_igpu_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    (lower.contains("intel") && !lower.contains("arc"))
        || lower.contains("integrated")
        || lower.contains("uhd graphics")
        || lower.contains("iris")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedGpuDevices {
    pub best_name: String,
    pub best_free_vram_mb: u64,
    pub nvidia_detected: bool,
}

fn is_cuda_device_entry(d: &Value) -> bool {
    d.get("backend")
        .and_then(|x| x.as_str())
        .map(|s| s.eq_ignore_ascii_case("cuda"))
        .unwrap_or(false)
        || d.get("registry")
            .and_then(|x| x.as_str())
            .map(|s| s.eq_ignore_ascii_case("cuda"))
            .unwrap_or(false)
        || d.get("name")
            .and_then(|x| x.as_str())
            .map(|s| s.to_ascii_lowercase().starts_with("cuda"))
            .unwrap_or(false)
}

fn device_free_bytes(d: &Value) -> u64 {
    d.get("memory")
        .and_then(|m| m.get("free_bytes"))
        .or_else(|| d.get("free_bytes"))
        .and_then(|x| x.as_u64())
        .unwrap_or(0)
}

/// Scan ALL GPU devices from `--list-devices --json`, detecting whether ANY adapter is NVIDIA
/// and picking the strongest GPU (preferring discrete/CUDA adapters with the most free VRAM
/// over integrated or software renderers — critical on hybrid iGPU + dGPU laptops).
pub fn parse_devices(text: &str) -> Option<ParsedGpuDevices> {
    for line in text.lines().rev() {
        let t = line.trim();
        let Ok(v) = serde_json::from_str::<Value>(t) else {
            continue;
        };
        let Some(devices) = v
            .get("devices")
            .and_then(|x| x.as_array())
            .or_else(|| v.as_array())
        else {
            continue;
        };

        let mut nvidia_detected = false;
        let mut best: Option<((bool, bool, bool, bool, u64, bool), String, u64)> = None;

        for d in devices {
            let backend_is_cpu = d
                .get("backend")
                .and_then(|x| x.as_str())
                .map(|s| s.eq_ignore_ascii_case("cpu"))
                .unwrap_or(false)
                || d.get("registry")
                    .and_then(|x| x.as_str())
                    .map(|s| s.eq_ignore_ascii_case("cpu"))
                    .unwrap_or(false);
            if backend_is_cpu {
                continue;
            }
            let dev_type = d
                .get("type")
                .and_then(|x| x.as_str())
                .map(|s| s.to_ascii_lowercase());
            if let Some(ref ty) = dev_type {
                if !ty.contains("gpu") {
                    continue;
                }
            }

            let name = d
                .get("description")
                .or_else(|| d.get("name"))
                .and_then(|x| x.as_str())
                .unwrap_or("GPU")
                .to_string();
            let free_bytes = device_free_bytes(d);
            let is_cuda = is_cuda_device_entry(d);
            let is_nvidia = is_cuda || is_nvidia_gpu_name(&name);
            if is_nvidia {
                nvidia_detected = true;
            }
            let is_software = is_software_renderer_name(&name);
            let is_igpu = dev_type.as_deref() == Some("igpu") || is_likely_igpu_name(&name);

            let rank = (
                free_bytes > 0,
                !is_software,
                !is_igpu,
                is_cuda,
                free_bytes,
                is_nvidia,
            );
            let replace = match &best {
                None => true,
                Some((best_rank, _, _)) => rank > *best_rank,
            };
            if replace {
                best = Some((rank, name, free_bytes / 1_048_576));
            }
        }

        if let Some((_, best_name, best_free_vram_mb)) = best {
            return Some(ParsedGpuDevices {
                best_name,
                best_free_vram_mb,
                nvidia_detected,
            });
        }
    }
    None
}

/// Parse `--list-devices --json` output specifically for the best working CUDA GPU with `free_bytes > 0`.
pub fn parse_cuda_device(text: &str) -> Option<(String, u64)> {
    for line in text.lines().rev() {
        let t = line.trim();
        if let Ok(v) = serde_json::from_str::<Value>(t) {
            let devices = v
                .get("devices")
                .and_then(|x| x.as_array())
                .or_else(|| v.as_array())?;
            let mut best: Option<(u64, String)> = None;
            for d in devices {
                if !is_cuda_device_entry(d) {
                    continue;
                }
                let is_gpu = d
                    .get("type")
                    .and_then(|x| x.as_str())
                    .map(|s| s.to_ascii_lowercase().contains("gpu"))
                    .unwrap_or(true);
                if !is_gpu {
                    continue;
                }
                let free_bytes = device_free_bytes(d);
                if free_bytes == 0 {
                    continue;
                }
                let name = d
                    .get("description")
                    .or_else(|| d.get("name"))
                    .and_then(|x| x.as_str())
                    .unwrap_or("NVIDIA CUDA GPU")
                    .to_string();
                if best.as_ref().map_or(true, |(b, _)| free_bytes > *b) {
                    best = Some((free_bytes, name));
                }
            }
            if let Some((free_bytes, name)) = best {
                return Some((name, free_bytes / 1_048_576));
            }
        }
    }
    None
}

/// Probe a CUDA `audiocpp_cli.exe` binary by running `--list-devices --json` with a bounded timeout
/// and verifying it exits cleanly with at least one CUDA GPU reporting `free_bytes > 0`.
pub fn probe_cuda_binary(cuda_cli: &Path) -> Option<(String, u64)> {
    let (ok, combined) =
        run_probe_with_timeout(cuda_cli, &["--list-devices", "--json"], HARDWARE_PROBE_TIMEOUT)?;
    if !ok {
        return None;
    }
    parse_cuda_device(&combined)
}

pub fn detect_hardware() -> HardwareStatus {
    let cli = find_audiocpp_cli();
    let ff = find_ffmpeg();
    let mut gpu = None;
    let mut vram = None;
    let mut nvidia_from_probe = false;
    if let Some(ref p) = cli {
        if let Some((ok, combined)) =
            run_probe_with_timeout(p, &["--list-devices", "--json"], HARDWARE_PROBE_TIMEOUT)
        {
            if ok {
                if let Some(parsed) = parse_devices(&combined) {
                    gpu = Some(parsed.best_name);
                    vram = Some(parsed.best_free_vram_mb);
                    nvidia_from_probe = parsed.nvidia_detected;
                }
            }
        }
    }

    let cuda_cli = find_cuda_audiocpp_cli();
    let cuda_installed = cuda_cli.is_some();
    let cuda_removable = cfg!(windows)
        && crate::models::is_cuda_path_removable(
            cuda_cli.as_deref(),
            crate::models::cuda_install_dir().as_deref(),
        );
    let mut cuda_active = false;
    if cfg!(windows) {
        if let Some(ref cuda_p) = cuda_cli {
            if let Some((cuda_gpu, cuda_vram)) = probe_cuda_binary(cuda_p) {
                cuda_active = true;
                gpu = Some(cuda_gpu);
                vram = Some(cuda_vram);
            }
        }
    }

    let nvidia_detected = cfg!(windows)
        && (cuda_active
            || nvidia_from_probe
            || gpu.as_deref().map_or(false, is_nvidia_gpu_name));

    let backend = if cfg!(windows) && cuda_active {
        "cuda".into()
    } else if cfg!(windows) && vram.is_some() {
        "vulkan".into()
    } else if cfg!(target_os = "macos") && vram.is_some() {
        "metal".into()
    } else {
        "cpu".into()
    };

    HardwareStatus {
        gpu_name: gpu,
        free_vram_mb: vram,
        backend,
        audiocpp_available: cli.is_some() || cuda_active,
        ffmpeg_available: ff.is_some(),
        nvidia_detected,
        cuda_installed,
        cuda_active,
        cuda_removable,
    }
}

pub fn choose_reuse_chunk_sec(free_vram_mb: Option<u64>) -> f32 {
    match free_vram_mb {
        Some(x) if x < 2200 => 2.0,
        Some(x) if x < 3500 => 3.0,
        _ => 4.0,
    }
}

/// Choose the optimal sample rate for Sample-Frequency-Independent RE-USE inference.
/// Clamps to `16_000..=32_000` Hz (defaulting to `32_000` Hz when source is `>= 32 kHz` or unknown).
pub fn choose_reuse_sample_rate(source_sample_rate: Option<u32>) -> u32 {
    match source_sample_rate {
        Some(sr) if sr > 0 => sr.clamp(REUSE_MIN_SAMPLE_RATE, REUSE_MAX_SAMPLE_RATE),
        _ => REUSE_MAX_SAMPLE_RATE,
    }
}

/// Choose Sidon chunk duration and whether to force CPU based on available GPU VRAM
/// so 4–6 GB GPUs never OOM on long podcasts.
/// Returns `(chunk_sec, force_cpu)`.
pub fn choose_sidon_chunk_sec(free_vram_mb: Option<u64>) -> (f64, bool) {
    match free_vram_mb {
        Some(vram) if vram < 1800 => (25.0, true),
        Some(vram) if vram < 3500 => (12.0, false),
        Some(vram) if vram < 5000 => (18.0, false),
        _ => (25.0, false),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendCandidate {
    pub backend: &'static str,
    pub exe: PathBuf,
    pub is_cpu_fallback: bool,
}

/// Build the ordered runtime inference fallback chain (e.g., Windows NVIDIA: `cuda -> vulkan -> cpu`).
pub fn build_backend_candidates(
    os: &str,
    default_cli: Option<PathBuf>,
    cuda_cli: Option<PathBuf>,
    cuda_active: bool,
    has_gpu_vram: bool,
    force_cpu: bool,
) -> Vec<BackendCandidate> {
    let mut out = Vec::new();
    if force_cpu {
        if let Some(exe) = default_cli.or(cuda_cli) {
            out.push(BackendCandidate {
                backend: "cpu",
                exe,
                is_cpu_fallback: true,
            });
        }
        return out;
    }

    match os {
        "windows" => {
            if cuda_active {
                if let Some(c_exe) = cuda_cli.clone() {
                    out.push(BackendCandidate {
                        backend: "cuda",
                        exe: c_exe,
                        is_cpu_fallback: false,
                    });
                }
            }
            if has_gpu_vram {
                if let Some(d_exe) = default_cli.clone() {
                    out.push(BackendCandidate {
                        backend: "vulkan",
                        exe: d_exe,
                        is_cpu_fallback: false,
                    });
                }
            }
            if let Some(cpu_exe) = default_cli.or(cuda_cli) {
                let is_fallback = !out.is_empty();
                out.push(BackendCandidate {
                    backend: "cpu",
                    exe: cpu_exe,
                    is_cpu_fallback: is_fallback,
                });
            }
        }
        "macos" => {
            if let Some(d_exe) = default_cli {
                if has_gpu_vram {
                    out.push(BackendCandidate {
                        backend: "metal",
                        exe: d_exe.clone(),
                        is_cpu_fallback: false,
                    });
                }
                let is_fallback = !out.is_empty();
                out.push(BackendCandidate {
                    backend: "cpu",
                    exe: d_exe,
                    is_cpu_fallback: is_fallback,
                });
            }
        }
        _ => {
            if let Some(d_exe) = default_cli {
                out.push(BackendCandidate {
                    backend: "cpu",
                    exe: d_exe,
                    is_cpu_fallback: false,
                });
            }
        }
    }
    out
}

/// Return backend-specific `--session-option` arguments for `audiocpp_cli`.
/// Uses `voice_isolator.weight_type=bf16` ONLY on CUDA (never on Vulkan/Metal/CPU).
pub fn extra_session_args(preset: Preset, backend: &str) -> &'static [&'static str] {
    if preset == Preset::Isolate && backend == "cuda" {
        &["--session-option", "voice_isolator.weight_type=bf16"]
    } else {
        &[]
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidonChunkSpec {
    pub index: usize,
    pub start_frame: usize,
    pub end_frame: usize,
    pub is_last: bool,
}

/// Compute exact overlapping chunk frame windows for Sidon long-form processing.
pub fn plan_sidon_chunks(total_frames: usize, chunk_len: usize, hop: usize) -> Vec<SidonChunkSpec> {
    if total_frames == 0 {
        return Vec::new();
    }
    let chunk_len = chunk_len.max(1);
    let hop = hop.max(1);
    let mut chunks = Vec::new();
    let mut start = 0usize;
    let mut index = 0usize;
    while start < total_frames {
        let end = (start + chunk_len).min(total_frames);
        let is_last = end == total_frames;
        chunks.push(SidonChunkSpec {
            index,
            start_frame: start,
            end_frame: end,
            is_last,
        });
        if is_last {
            break;
        }
        start += hop;
        index += 1;
    }
    chunks
}

/// Split Sidon chunk specs into bounded mini-batches (at most `max_batch_chunks` per `--request-sequence`).
pub fn plan_sidon_batches(
    chunks: &[SidonChunkSpec],
    max_batch_chunks: usize,
) -> Vec<&[SidonChunkSpec]> {
    if chunks.is_empty() {
        return Vec::new();
    }
    chunks.chunks(max_batch_chunks.max(1)).collect()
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
        let initial_chunk_est = if is_gpu { 0.9 } else { 4.5 };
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
                        let s = (ms / 1000.0).clamp(0.10, 60.0);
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
                    let est_sec = if self.is_gpu {
                        (self.duration_sec / 6.2).max(0.8)
                    } else {
                        (self.duration_sec / 1.5).max(2.0)
                    };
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

/// Tracks live monotonic progress across all chunks inside a single Sidon `--request-sequence` mini-batch.
struct SidonBatchProgressTracker {
    batch_len: usize,
    avg_chunk_dur_sec: f64,
    is_gpu: bool,
    done_in_batch: usize,
    stage_started: Instant,
    stage_floor: f32,
    stage_ceiling: f32,
    stage_est_sec: f64,
    monotonic_chunks: f32,
}

impl SidonBatchProgressTracker {
    fn new(batch_len: usize, avg_chunk_dur_sec: f64, is_gpu: bool) -> Self {
        Self {
            batch_len: batch_len.max(1),
            avg_chunk_dur_sec: avg_chunk_dur_sec.max(1.0),
            is_gpu,
            done_in_batch: 0,
            stage_started: Instant::now(),
            stage_floor: 0.0,
            stage_ceiling: 0.10,
            stage_est_sec: 0.8,
            monotonic_chunks: 0.0,
        }
    }

    fn raise_chunks(&mut self, completed_chunks: f32) -> f32 {
        let cap = (self.batch_len as f32 - 0.01).max(0.0);
        self.monotonic_chunks = self.monotonic_chunks.max(completed_chunks.clamp(0.0, cap));
        self.monotonic_chunks
    }

    fn on_line(&mut self, line: &str) -> f32 {
        if line.contains("sidon.decoder.buffer_mb") {
            self.stage_started = Instant::now();
            self.stage_floor = 0.06;
            self.stage_ceiling = 0.16;
            self.stage_est_sec = 0.5;
            return self.raise_chunks(self.done_in_batch as f32 + 0.06);
        }
        if line.contains("framework.wav2vec2bert.weights.buffer_mb") {
            self.stage_started = Instant::now();
            self.stage_floor = 0.18;
            self.stage_ceiling = 0.54;
            self.stage_est_sec = if self.is_gpu {
                (self.avg_chunk_dur_sec / 22.0).max(0.25)
            } else {
                (self.avg_chunk_dur_sec / 2.5).max(1.0)
            };
            return self.raise_chunks(self.done_in_batch as f32 + 0.18);
        }
        if line.contains("framework.wav2vec2bert.graph.compute_ms") {
            self.stage_started = Instant::now();
            self.stage_floor = 0.56;
            self.stage_ceiling = 0.93;
            self.stage_est_sec = if self.is_gpu {
                (self.avg_chunk_dur_sec / 12.0).max(0.3)
            } else {
                (self.avg_chunk_dur_sec / 1.5).max(1.2)
            };
            return self.raise_chunks(self.done_in_batch as f32 + 0.56);
        }
        if line.contains("sidon.decoder.graph.compute_ms") {
            self.stage_started = Instant::now();
            self.stage_floor = 0.94;
            self.stage_ceiling = 0.98;
            self.stage_est_sec = 0.15;
            return self.raise_chunks(self.done_in_batch as f32 + 0.94);
        }
        if line.contains("session.wall_ms") {
            self.done_in_batch = (self.done_in_batch + 1).min(self.batch_len);
            self.stage_started = Instant::now();
            self.stage_floor = 0.04;
            self.stage_ceiling = 0.54;
            self.stage_est_sec = if self.is_gpu {
                (self.avg_chunk_dur_sec / 24.0).max(0.2)
            } else {
                (self.avg_chunk_dur_sec / 2.5).max(1.0)
            };
            return self.raise_chunks(self.done_in_batch as f32);
        }
        self.monotonic_chunks
    }

    fn on_tick(&mut self) -> f32 {
        if self.done_in_batch >= self.batch_len {
            return self.monotonic_chunks;
        }
        let elapsed = self.stage_started.elapsed().as_secs_f64();
        let curve = (1.0 - (-elapsed / self.stage_est_sec.max(0.2) * 1.4).exp()) as f32;
        let span = (self.stage_ceiling - self.stage_floor).max(0.0);
        self.raise_chunks(self.done_in_batch as f32 + self.stage_floor + curve * span)
    }
}

fn pipe_lines<R: Read + Send + 'static>(
    reader: R,
    tx: std::sync::mpsc::Sender<String>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        for line in BufReader::new(reader).lines().flatten() {
            let _ = tx.send(line);
        }
    })
}

fn run_cli_with_exe(
    exe: &Path,
    args: &[String],
    job: &ActiveJobHandle,
    on_event: &mut dyn FnMut(Option<&str>),
) -> Result<bool, String> {
    let mut c = Command::new(exe);
    c.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = hidden(&mut c).spawn().map_err(|e| e.to_string())?;
    *job.child_pid.lock() = child.id().into();
    let (tx, rx) = std::sync::mpsc::channel();
    let stdout_handle = child.stdout.take().map(|out| pipe_lines(out, tx.clone()));
    let stderr_handle = child.stderr.take().map(|err| pipe_lines(err, tx.clone()));
    drop(tx);
    let mut cancelled = false;
    loop {
        if job.cancel.load(Ordering::Relaxed) {
            job.request_cancel();
            cancelled = true;
            break;
        }
        match rx.recv_timeout(Duration::from_millis(80)) {
            Ok(line) => on_event(Some(&line)),
            Err(RecvTimeoutError::Timeout) => on_event(None),
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
    let status = child.wait();
    *job.child_pid.lock() = None;
    drop(rx);
    if let Some(h) = stdout_handle {
        let _ = h.join();
    }
    if let Some(h) = stderr_handle {
        let _ = h.join();
    }
    if cancelled {
        return Err("Cancelled".into());
    }
    let status = status.map_err(|e| e.to_string())?;
    Ok(status.success())
}

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn build_single_shot_args(
    preset: Preset,
    model_path: &Path,
    input_wav: &Path,
    output_wav: &Path,
    backend: &str,
    reuse_chunk_sec: f32,
) -> Vec<String> {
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
    for extra in extra_session_args(preset, backend) {
        args.push((*extra).to_string());
    }
    if preset == Preset::Enhance {
        args.extend([
            "--request-option".into(),
            format!("audio_chunk_duration_sec={reuse_chunk_sec}"),
            "--request-option".into(),
            "audio_chunk_overlap_sec=0.5".into(),
        ]);
    }
    args
}

#[allow(clippy::too_many_arguments)]
fn run_single_shot_with_fallback<F>(
    preset: Preset,
    model_path: &Path,
    input_wav: &Path,
    output_wav: &Path,
    duration_sec: f64,
    reuse_chunk_sec: f32,
    candidates: &[BackendCandidate],
    job: &ActiveJobHandle,
    progress_floor: f32,
    progress_span: f32,
    on_progress: &F,
) -> Result<InferenceOutcome, String>
where
    F: Fn(f32, &str) + Send + Sync,
{
    for cand in candidates {
        if job.cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        let _ = std::fs::remove_file(output_wav);
        let args = build_single_shot_args(
            preset,
            model_path,
            input_wav,
            output_wav,
            cand.backend,
            reuse_chunk_sec,
        );
        let mut tracker =
            ProgressTracker::new(preset, duration_sec, cand.backend != "cpu", reuse_chunk_sec);
        let mut last_sent = -1.0_f32;
        let run_res = run_cli_with_exe(&cand.exe, &args, job, &mut |ev| {
            let local = match ev {
                Some(line) => tracker.on_line(line),
                None => tracker.on_tick(),
            };
            let p = (progress_floor + local * progress_span).clamp(0.0, 0.99);
            if p > last_sent + 0.004 {
                last_sent = p;
                on_progress(p, ev.unwrap_or(""));
            }
        });
        if job.cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        let ok = match run_res {
            Ok(true) => dsp::validate_output_wav(input_wav, output_wav).is_ok(),
            Ok(false) => false,
            Err(e) if e == "Cancelled" => return Err("Cancelled".into()),
            Err(_) => false,
        };
        if ok {
            return Ok(InferenceOutcome {
                backend_used: cand.backend.into(),
                used_cpu_fallback: cand.is_cpu_fallback,
            });
        }
    }
    Err("Inference failed".into())
}

#[allow(clippy::too_many_arguments)]
pub fn run_inference<F>(
    preset: Preset,
    model_path: &Path,
    input_wav: &Path,
    output_wav: &Path,
    duration_sec: f64,
    source_sample_rate: Option<u32>,
    hw: &HardwareStatus,
    job: &ActiveJobHandle,
    on_progress: F,
) -> Result<InferenceOutcome, String>
where
    F: Fn(f32, &str) + Send + Sync,
{
    let (sidon_chunk_sec, sidon_force_cpu) = if preset == Preset::Rescue {
        choose_sidon_chunk_sec(hw.free_vram_mb)
    } else {
        (25.0, false)
    };
    let candidates = build_backend_candidates(
        std::env::consts::OS,
        find_audiocpp_cli(),
        find_cuda_audiocpp_cli(),
        hw.cuda_active,
        hw.free_vram_mb.is_some(),
        sidon_force_cpu,
    );
    if candidates.is_empty() {
        return Err("audiocpp_cli was not found".into());
    }
    let reuse_chunk_sec = choose_reuse_chunk_sec(hw.free_vram_mb);

    // Warm bounded-batch `--request-sequence` path for long-form Full Rescue (Sidon)
    if preset == Preset::Rescue && duration_sec > sidon_chunk_sec {
        let (total_frames, rate, _) = dsp::wav_info(input_wav)?;
        if total_frames == 0 {
            return Err("Input WAV is empty".into());
        }
        let chunk_len = (sidon_chunk_sec * rate as f64).round().max(1.0) as usize;
        let overlap = ((2.0 * rate as f64).round() as usize)
            .min(chunk_len / 2)
            .max(1);
        let hop = chunk_len.saturating_sub(overlap).max(1);
        let chunks = plan_sidon_chunks(total_frames, chunk_len, hop);
        let total_chunks = chunks.len().max(1);
        let batches = plan_sidon_batches(&chunks, SIDON_MAX_BATCH_CHUNKS);

        let root_guard = TempDirGuard(
            std::env::temp_dir().join(format!("audio-polish-sidon-{}", uuid::Uuid::new_v4())),
        );
        std::fs::create_dir_all(&root_guard.0).map_err(|e| e.to_string())?;

        let out_spec = hound::WavSpec {
            channels: 1,
            sample_rate: rate,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut writer =
            hound::WavWriter::create(output_wav, out_spec).map_err(|e| e.to_string())?;
        let mut adder = dsp::IncrementalOverlapAdder::new(hop, overlap, total_frames);

        let mut active_cand_idx = 0usize;
        let mut overall_max = 0.0_f32;

        for (batch_idx, batch) in batches.iter().enumerate() {
            if job.cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
            let batch_guard = TempDirGuard(root_guard.0.join(format!("batch_{batch_idx}")));
            let in_dir = batch_guard.0.join("in");
            let out_dir = batch_guard.0.join("out");
            std::fs::create_dir_all(&in_dir).map_err(|e| e.to_string())?;

            let mut requests = Vec::with_capacity(batch.len());
            let mut in_paths = Vec::with_capacity(batch.len());
            let mut out_paths = Vec::with_capacity(batch.len());
            let mut total_batch_dur = 0.0_f64;

            for spec in *batch {
                if job.cancel.load(Ordering::Relaxed) {
                    return Err("Cancelled".into());
                }
                let frame_count = spec.end_frame - spec.start_frame;
                total_batch_dur += frame_count as f64 / rate.max(1) as f64;
                let (in_samples, _, _) =
                    dsp::read_wav_range_f32(input_wav, spec.start_frame, frame_count)?;
                let chunk_id = format!("chunk_{}", spec.index);
                let in_path = in_dir.join(format!("{chunk_id}.wav"));
                let out_path = out_dir.join(format!("{chunk_id}.wav"));
                dsp::write_wav_f32(&in_path, &in_samples, rate, 1)?;
                requests.push(json!({
                    "id": chunk_id,
                    "audio": in_path.to_string_lossy(),
                }));
                in_paths.push(in_path);
                out_paths.push(out_path);
            }

            let seq_json = batch_guard.0.join("seq.json");
            let payload = json!({ "requests": requests });
            std::fs::write(
                &seq_json,
                serde_json::to_vec(&payload).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;

            let batch_start_chunk = batch[0].index;
            let avg_chunk_dur = total_batch_dur / batch.len().max(1) as f64;
            let mut batch_succeeded = false;

            for cand_idx in active_cand_idx..candidates.len() {
                if job.cancel.load(Ordering::Relaxed) {
                    return Err("Cancelled".into());
                }
                let _ = std::fs::remove_dir_all(&out_dir);
                std::fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;

                let cand = &candidates[cand_idx];
                let batch_args = vec![
                    "--task".into(),
                    "s2s".into(),
                    "--family".into(),
                    "sidon".into(),
                    "--model".into(),
                    model_path.to_string_lossy().into_owned(),
                    "--request-sequence".into(),
                    seq_json.to_string_lossy().into_owned(),
                    "--out-dir".into(),
                    out_dir.to_string_lossy().into_owned(),
                    "--out-format".into(),
                    "float32".into(),
                    "--backend".into(),
                    cand.backend.into(),
                    "--log".into(),
                    "--metrics".into(),
                ];

                let mut tracker = SidonBatchProgressTracker::new(
                    batch.len(),
                    avg_chunk_dur,
                    cand.backend != "cpu",
                );
                let run_res = run_cli_with_exe(&cand.exe, &batch_args, job, &mut |ev| {
                    let done_in_batch = match ev {
                        Some(line) => tracker.on_line(line),
                        None => tracker.on_tick(),
                    };
                    let p = ((batch_start_chunk as f32 + done_in_batch) / total_chunks as f32)
                        .min(0.99);
                    if p > overall_max + 0.002 {
                        overall_max = p;
                        on_progress(overall_max, ev.unwrap_or(""));
                    }
                });
                if job.cancel.load(Ordering::Relaxed) {
                    return Err("Cancelled".into());
                }
                let cli_ok = match run_res {
                    Ok(true) => true,
                    Ok(false) => false,
                    Err(e) if e == "Cancelled" => return Err("Cancelled".into()),
                    Err(_) => false,
                };
                if !cli_ok {
                    continue;
                }

                let mut all_valid = true;
                for (in_p, out_p) in in_paths.iter().zip(out_paths.iter()) {
                    if !out_p.is_file() || dsp::validate_output_wav(in_p, out_p).is_err() {
                        all_valid = false;
                        break;
                    }
                }
                if all_valid {
                    active_cand_idx = cand_idx;
                    batch_succeeded = true;
                    break;
                }
            }

            if !batch_succeeded {
                return Err("Inference failed".into());
            }

            // Stream validated batch outputs into OverlapAdder and reclaim temp WAVs immediately
            for (i, spec) in batch.iter().enumerate() {
                if job.cancel.load(Ordering::Relaxed) {
                    return Err("Cancelled".into());
                }
                let (out_samples, _, _) = dsp::read_wav_f32(&out_paths[i])?;
                let _ = std::fs::remove_file(&in_paths[i]);
                let _ = std::fs::remove_file(&out_paths[i]);
                adder.push_chunk(&out_samples, spec.is_last, |s| {
                    writer.write_sample(s).map_err(|e| e.to_string())
                })?;
                let done_p = ((spec.index + 1) as f32 / total_chunks as f32).min(0.99);
                if done_p > overall_max {
                    overall_max = done_p;
                    on_progress(overall_max, "sidon chunk complete");
                }
            }
            drop(batch_guard);
        }

        if job.cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        writer.finalize().map_err(|e| e.to_string())?;
        on_progress(1.0, "complete");
        let chosen = &candidates[active_cand_idx];
        return Ok(InferenceOutcome {
            backend_used: chosen.backend.into(),
            used_cpu_fallback: chosen.is_cpu_fallback,
        });
    }

    // RE-USE (Clean & Enhance): run at 32 kHz (or native 16–32 kHz) and round-trip cleanly to 48 kHz
    if preset == Preset::Enhance {
        let target_sr = choose_reuse_sample_rate(source_sample_rate);
        let (orig_frames, orig_sr, _) = dsp::wav_info(input_wav)?;
        if orig_frames == 0 {
            return Err("Input WAV is empty".into());
        }
        if orig_sr != target_sr {
            let temp_guard = TempDirGuard(
                std::env::temp_dir().join(format!("audio-polish-reuse-{}", uuid::Uuid::new_v4())),
            );
            std::fs::create_dir_all(&temp_guard.0).map_err(|e| e.to_string())?;
            let down_in = temp_guard.0.join("in_sfi.wav");
            let down_out = temp_guard.0.join("out_sfi.wav");
            let up_out = temp_guard.0.join("out_48k.wav");

            media::resample_wav_soxr(input_wav, &down_in, target_sr, Some(job))?;
            if job.cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
            on_progress(0.03, "resampled for enhance");

            let outcome = run_single_shot_with_fallback(
                preset,
                model_path,
                &down_in,
                &down_out,
                duration_sec,
                reuse_chunk_sec,
                &candidates,
                job,
                0.03,
                0.93,
                &on_progress,
            )?;

            if job.cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
            media::resample_wav_soxr(&down_out, &up_out, orig_sr, Some(job))?;
            if job.cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
            dsp::match_wav_frame_count(&up_out, output_wav, orig_frames, Some(&job.cancel))?;
            dsp::validate_output_wav(input_wav, output_wav)?;
            drop(temp_guard);

            on_progress(1.0, "complete");
            return Ok(outcome);
        }
    }

    let outcome = run_single_shot_with_fallback(
        preset,
        model_path,
        input_wav,
        output_wav,
        duration_sec,
        reuse_chunk_sec,
        &candidates,
        job,
        0.0,
        0.99,
        &on_progress,
    )?;
    on_progress(1.0, "complete");
    Ok(outcome)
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
    fn reuse_sample_rate_clamps_to_sfi_band() {
        assert_eq!(choose_reuse_sample_rate(Some(48_000)), 32_000);
        assert_eq!(choose_reuse_sample_rate(Some(44_100)), 32_000);
        assert_eq!(choose_reuse_sample_rate(Some(32_000)), 32_000);
        assert_eq!(choose_reuse_sample_rate(Some(24_000)), 24_000);
        assert_eq!(choose_reuse_sample_rate(Some(16_000)), 16_000);
        assert_eq!(choose_reuse_sample_rate(Some(8_000)), 16_000);
        assert_eq!(choose_reuse_sample_rate(Some(0)), 32_000);
        assert_eq!(choose_reuse_sample_rate(None), 32_000);
    }

    #[test]
    fn sidon_vram_chunk_scaling() {
        assert_eq!(choose_sidon_chunk_sec(Some(1200)), (25.0, true));
        assert_eq!(choose_sidon_chunk_sec(Some(2400)), (12.0, false));
        assert_eq!(choose_sidon_chunk_sec(Some(4200)), (18.0, false));
        assert_eq!(choose_sidon_chunk_sec(Some(6000)), (25.0, false));
        assert_eq!(choose_sidon_chunk_sec(None), (25.0, false));
    }

    #[test]
    fn sidon_batching_plan_and_chunk_indexing() {
        // 60s at 48k = 2_880_000 frames; chunk=25s (1_200_000), overlap=2s (96_000), hop=23s (1_104_000)
        let chunks = plan_sidon_chunks(2_880_000, 1_200_000, 1_104_000);
        assert_eq!(chunks.len(), 3);
        assert_eq!(
            chunks[0],
            SidonChunkSpec {
                index: 0,
                start_frame: 0,
                end_frame: 1_200_000,
                is_last: false
            }
        );
        assert_eq!(
            chunks[1],
            SidonChunkSpec {
                index: 1,
                start_frame: 1_104_000,
                end_frame: 2_304_000,
                is_last: false
            }
        );
        assert_eq!(
            chunks[2],
            SidonChunkSpec {
                index: 2,
                start_frame: 2_208_000,
                end_frame: 2_880_000,
                is_last: true
            }
        );

        // 19 chunks should split into bounded batches of [8, 8, 3] preserving contiguous indices
        let many = plan_sidon_chunks(20_000_000, 1_200_000, 1_104_000);
        assert_eq!(many.len(), 19);
        let batches = plan_sidon_batches(&many, SIDON_MAX_BATCH_CHUNKS);
        let sizes: Vec<usize> = batches.iter().map(|b| b.len()).collect();
        assert_eq!(sizes, vec![8, 8, 3]);
        let flat_indices: Vec<usize> = batches
            .iter()
            .flat_map(|b| b.iter().map(|c| c.index))
            .collect();
        assert_eq!(flat_indices, (0..19).collect::<Vec<_>>());
        assert!(batches.last().unwrap().last().unwrap().is_last);
        assert!(!batches[0][0].is_last);
    }

    #[test]
    fn backend_fallback_chain_and_bf16_session_options() {
        let vk = PathBuf::from("vk/audiocpp_cli.exe");
        let cu = PathBuf::from("cuda/audiocpp_cli.exe");

        // Windows NVIDIA with active CUDA -> cuda -> vulkan -> cpu
        let win_cuda =
            build_backend_candidates("windows", Some(vk.clone()), Some(cu.clone()), true, true, false);
        assert_eq!(
            win_cuda
                .iter()
                .map(|c| (c.backend, c.exe.clone(), c.is_cpu_fallback))
                .collect::<Vec<_>>(),
            vec![
                ("cuda", cu.clone(), false),
                ("vulkan", vk.clone(), false),
                ("cpu", vk.clone(), true),
            ]
        );

        // Windows without active CUDA -> vulkan -> cpu
        let win_vk =
            build_backend_candidates("windows", Some(vk.clone()), Some(cu.clone()), false, true, false);
        assert_eq!(
            win_vk.iter().map(|c| (c.backend, c.is_cpu_fallback)).collect::<Vec<_>>(),
            vec![("vulkan", false), ("cpu", true)]
        );

        // Low-VRAM forced CPU -> cpu only
        let forced =
            build_backend_candidates("windows", Some(vk.clone()), Some(cu.clone()), true, true, true);
        assert_eq!(
            forced.iter().map(|c| (c.backend, c.is_cpu_fallback)).collect::<Vec<_>>(),
            vec![("cpu", true)]
        );

        // macOS with Metal GPU -> metal -> cpu
        let mac = build_backend_candidates("macos", Some(vk.clone()), None, false, true, false);
        assert_eq!(
            mac.iter().map(|c| (c.backend, c.is_cpu_fallback)).collect::<Vec<_>>(),
            vec![("metal", false), ("cpu", true)]
        );

        // macOS without detected GPU -> straight to cpu (not marked fallback)
        let mac_no_gpu =
            build_backend_candidates("macos", Some(vk.clone()), None, false, false, false);
        assert_eq!(
            mac_no_gpu
                .iter()
                .map(|c| (c.backend, c.is_cpu_fallback))
                .collect::<Vec<_>>(),
            vec![("cpu", false)]
        );

        // bf16 session option ONLY for Voice Isolator on CUDA (never Vulkan/Metal/CPU)
        assert_eq!(
            extra_session_args(Preset::Isolate, "cuda"),
            &["--session-option", "voice_isolator.weight_type=bf16"]
        );
        assert!(extra_session_args(Preset::Isolate, "vulkan").is_empty());
        assert!(extra_session_args(Preset::Isolate, "metal").is_empty());
        assert!(extra_session_args(Preset::Isolate, "cpu").is_empty());
        assert!(extra_session_args(Preset::Enhance, "cuda").is_empty());
        assert!(extra_session_args(Preset::Rescue, "cuda").is_empty());
    }

    #[test]
    fn cuda_and_nvidia_device_parsing() {
        assert!(is_nvidia_gpu_name("NVIDIA GeForce RTX 3070"));
        assert!(is_nvidia_gpu_name("GeForce GTX 1660"));
        assert!(!is_nvidia_gpu_name("AMD Radeon RX 7800 XT"));
        assert!(!is_nvidia_gpu_name("Apple M3 Max"));

        let cuda_json = "load_backend: loaded CUDA\n{\"schema_version\":1,\"devices\":[{\"backend\":\"cuda\",\"registry\":\"CUDA\",\"name\":\"CUDA0\",\"description\":\"NVIDIA GeForce RTX 3070\",\"type\":\"gpu\",\"memory\":{\"free_bytes\":7459569664}},{\"backend\":\"cpu\",\"type\":\"cpu\",\"memory\":{\"free_bytes\":4722655232}}]}";
        let (name, mb) = parse_cuda_device(cuda_json).unwrap();
        assert_eq!(name, "NVIDIA GeForce RTX 3070");
        assert_eq!(mb, 7459569664 / 1_048_576);

        let zero_vram = "{\"devices\":[{\"backend\":\"cuda\",\"type\":\"gpu\",\"memory\":{\"free_bytes\":0}}]}";
        assert!(parse_cuda_device(zero_vram).is_none());

        let vulkan_only = "{\"devices\":[{\"backend\":\"vulkan\",\"type\":\"gpu\",\"memory\":{\"free_bytes\":7459569664}}]}";
        assert!(parse_cuda_device(vulkan_only).is_none());

        // Multi-CUDA chooses the GPU with the most free VRAM
        let multi_cuda = "{\"devices\":[{\"backend\":\"cuda\",\"type\":\"gpu\",\"description\":\"NVIDIA GeForce RTX 3060\",\"memory\":{\"free_bytes\":4294967296}},{\"backend\":\"cuda\",\"type\":\"gpu\",\"description\":\"NVIDIA GeForce RTX 4090\",\"memory\":{\"free_bytes\":21474836480}}]}";
        let (best_cuda, best_mb) = parse_cuda_device(multi_cuda).unwrap();
        assert_eq!(best_cuda, "NVIDIA GeForce RTX 4090");
        assert_eq!(best_mb, 20480);
    }

    #[test]
    fn multi_gpu_laptop_detects_nvidia_and_prefers_discrete_gpu() {
        // Hybrid laptop: Intel iGPU at index 0 (higher shared bytes) + NVIDIA dGPU at index 1
        let hybrid = "{\"devices\":[\
            {\"backend\":\"vulkan\",\"type\":\"igpu\",\"description\":\"Intel(R) Iris(R) Xe Graphics\",\"memory\":{\"free_bytes\":8589934592}},\
            {\"backend\":\"vulkan\",\"type\":\"gpu\",\"description\":\"NVIDIA GeForce RTX 4060 Laptop GPU\",\"memory\":{\"free_bytes\":6442450944}},\
            {\"backend\":\"cpu\",\"type\":\"cpu\",\"description\":\"CPU\",\"memory\":{\"free_bytes\":17179869184}}\
        ]}";
        let parsed = parse_devices(hybrid).unwrap();
        assert!(parsed.nvidia_detected);
        assert_eq!(parsed.best_name, "NVIDIA GeForce RTX 4060 Laptop GPU");
        assert_eq!(parsed.best_free_vram_mb, 6144);

        // Even when Intel iGPU is tagged generic "gpu", still prefers discrete NVIDIA dGPU
        let hybrid_generic = "{\"devices\":[\
            {\"backend\":\"vulkan\",\"type\":\"gpu\",\"description\":\"Intel(R) UHD Graphics\",\"memory\":{\"free_bytes\":8589934592}},\
            {\"backend\":\"vulkan\",\"type\":\"gpu\",\"description\":\"NVIDIA GeForce RTX 3070\",\"memory\":{\"free_bytes\":7516192768}}\
        ]}";
        let parsed2 = parse_devices(hybrid_generic).unwrap();
        assert!(parsed2.nvidia_detected);
        assert_eq!(parsed2.best_name, "NVIDIA GeForce RTX 3070");

        // Multi-discrete: AMD 24GB + NVIDIA 2GB -> picks largest VRAM discrete GPU, still flags nvidia_detected
        let mixed_discrete = "{\"devices\":[\
            {\"backend\":\"vulkan\",\"type\":\"gpu\",\"description\":\"AMD Radeon RX 7900 XTX\",\"memory\":{\"free_bytes\":25769803776}},\
            {\"backend\":\"vulkan\",\"type\":\"gpu\",\"description\":\"NVIDIA GeForce GT 1030\",\"memory\":{\"free_bytes\":2147483648}}\
        ]}";
        let parsed3 = parse_devices(mixed_discrete).unwrap();
        assert!(parsed3.nvidia_detected);
        assert_eq!(parsed3.best_name, "AMD Radeon RX 7900 XTX");
        assert_eq!(parsed3.best_free_vram_mb, 24576);
    }

    #[test]
    fn noisy_json() {
        let x =
            "ggml_vulkan: init\n{\"devices\":[{\"description\":\"RTX\",\"free_bytes\":2097152}]}";
        let parsed = parse_devices(x).unwrap();
        assert_eq!(parsed.best_free_vram_mb, 2);
        assert!(parsed.nvidia_detected);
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

    #[test]
    fn sidon_batch_progress_advances_across_chunks() {
        let mut t = SidonBatchProgressTracker::new(3, 25.0, true);
        let a = t.on_line("[TIMING] framework.wav2vec2bert.weights.buffer_mb 738");
        let b = t.on_line("[TIMING] framework.wav2vec2bert.graph.compute_ms 46");
        let c = t.on_line("[TIMING] session.wall_ms 150");
        let d = t.on_line("[TIMING] framework.wav2vec2bert.graph.compute_ms 20");
        let e = t.on_line("[TIMING] session.wall_ms 90");
        assert!(a < b && b < c && c >= 1.0 && d > 1.5 && e >= 2.0);
    }

    #[test]
    #[ignore]
    fn live_e2e_speedup_verification() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
        let wav10 = root.join("spike/corpus/neville_10s_48k.wav");
        let wav60 = root.join("spike/corpus/neville_60s_48k.wav");
        let reuse_mdl = root.join("spike/models/RE-USE-GGUF/reuse-nemotronlabs-f32.gguf");
        let sidon_mdl = root.join("spike/models/Sidon-GGUF/sidon-v0.1-f32.gguf");
        let vi_mdl = root.join("spike/models/voice-isolator-GGUF/voice-isolator-offline-f32.gguf");

        let hw = detect_hardware();
        println!(
            "HW: backend={} gpu={:?} vram={:?}MB nvidia={} cuda_installed={} cuda_active={} cuda_removable={}",
            hw.backend,
            hw.gpu_name,
            hw.free_vram_mb,
            hw.nvidia_detected,
            hw.cuda_installed,
            hw.cuda_active,
            hw.cuda_removable
        );

        let tmp = TempDirGuard(
            std::env::temp_dir().join(format!("ap-e2e-{}", uuid::Uuid::new_v4())),
        );
        std::fs::create_dir_all(&tmp.0).unwrap();
        let job = ActiveJobHandle::new();

        // 1. RE-USE 48k -> 32k -> RE-USE -> 48k round-trip sample count + phase correlation
        let reuse_out = tmp.0.join("reuse_10s_out.wav");
        let t0 = Instant::now();
        let reuse_res = run_inference(
            Preset::Enhance,
            &reuse_mdl,
            &wav10,
            &reuse_out,
            10.0,
            Some(48_000),
            &hw,
            &job,
            |_, _| {},
        )
        .expect("RE-USE inference failed");
        let reuse_dt = t0.elapsed().as_secs_f64();

        let (orig, orig_sr, _) = dsp::read_wav_f32(&wav10).unwrap();
        let (clean, clean_sr, _) = dsp::read_wav_f32(&reuse_out).unwrap();
        assert_eq!(orig_sr, 48_000);
        assert_eq!(clean_sr, 48_000);
        assert_eq!(
            orig.len(),
            clean.len(),
            "RE-USE 32k round-trip must preserve exact sample count"
        );
        let lag = dsp::estimate_lag_samples(&orig, &clean, 24);
        let aligned = dsp::align_signal(&orig, lag, clean.len());
        let mut dot = 0.0_f64;
        let mut oa = 0.0_f64;
        let mut ca = 0.0_f64;
        for (&a, &b) in aligned.iter().zip(clean.iter()) {
            dot += (a as f64) * (b as f64);
            oa += (a as f64) * (a as f64);
            ca += (b as f64) * (b as f64);
        }
        let corr = dot / (oa.sqrt() * ca.sqrt());
        println!(
            "E2E RE-USE 10s (32k round-trip): backend={} dt={:.3}s samples={} lag={} corr={:.4}",
            reuse_res.backend_used,
            reuse_dt,
            clean.len(),
            lag,
            corr
        );
        assert!(
            corr > 0.90,
            "Expected high phase correlation (>0.90) after lag alignment, got {corr:.4}"
        );

        // 2. Voice Isolator 10s (bf16 on CUDA)
        let vi_out = tmp.0.join("vi_10s_out.wav");
        let t1 = Instant::now();
        let vi_res = run_inference(
            Preset::Isolate,
            &vi_mdl,
            &wav10,
            &vi_out,
            10.0,
            Some(48_000),
            &hw,
            &job,
            |_, _| {},
        )
        .expect("Voice Isolator inference failed");
        println!(
            "E2E Voice Isolator 10s: backend={} dt={:.3}s",
            vi_res.backend_used,
            t1.elapsed().as_secs_f64()
        );

        // 3. Sidon 60s (3 chunks in 1 warm --request-sequence batch)
        let sidon_out = tmp.0.join("sidon_60s_out.wav");
        let t2 = Instant::now();
        let sidon_res = run_inference(
            Preset::Rescue,
            &sidon_mdl,
            &wav60,
            &sidon_out,
            60.0,
            Some(48_000),
            &hw,
            &job,
            |_, _| {},
        )
        .expect("Sidon batched inference failed");
        let (orig60_frames, _, _) = dsp::wav_info(&wav60).unwrap();
        let (sidon_frames, sidon_sr, _) = dsp::wav_info(&sidon_out).unwrap();
        assert_eq!(sidon_sr, 48_000);
        assert_eq!(sidon_frames, orig60_frames);
        println!(
            "E2E Sidon 60s (batched --request-sequence): backend={} dt={:.3}s frames={}",
            sidon_res.backend_used,
            t2.elapsed().as_secs_f64(),
            sidon_frames
        );
    }
}
