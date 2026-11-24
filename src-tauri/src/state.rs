use crate::engine::ActiveJobHandle;
use crate::media::{self, ProbedMedia};
use crate::playback::AudioPlayer;
use crate::types::{
    ExportSettings, HardwareStatus, MediaInfo, Preset, PreviewResult, QueueProbeEvent,
};
use parking_lot::{Condvar, Mutex};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};
use tauri::{AppHandle, Emitter};

const MAX_PROBE_WORKERS: usize = 3;
const STALE_TEMP_AGE: Duration = Duration::from_secs(24 * 60 * 60);
const STALE_CUDA_DIR_AGE: Duration = Duration::from_secs(60 * 60);
const HARDWARE_CACHE_TTL: Duration = Duration::from_secs(30);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PreviewCacheKey {
    pub media_path: String,
    pub preset: Preset,
    pub start_tenths: i64,
    pub dur_tenths: i64,
}

#[derive(Debug, Clone)]
pub struct CachedPreview {
    pub result: PreviewResult,
    pub orig_samples: Arc<Vec<f32>>,
    pub clean_samples: Arc<Vec<f32>>,
    pub noise_samples: Arc<Vec<f32>>,
    /// Precomputed STFT original-phase spectral buffer for real-time 0–99% blending on Full Rescue (Sidon).
    pub blend_samples: Option<Arc<Vec<f32>>>,
    pub sample_rate: u32,
}

impl CachedPreview {
    pub fn approx_bytes(&self) -> usize {
        let blend_len = self.blend_samples.as_ref().map_or(0, |v| v.len());
        (self.orig_samples.len() + self.clean_samples.len() + self.noise_samples.len() + blend_len)
            * std::mem::size_of::<f32>()
    }
}

/// Bounded LRU preview cache so A/B/C switching across Isolate / Clean & Enhance / Full Rescue
/// on the same bracket is instant without unbounded RAM growth.
pub struct PreviewCache {
    entries: HashMap<PreviewCacheKey, CachedPreview>,
    order: VecDeque<PreviewCacheKey>,
    total_bytes: usize,
    max_entries: usize,
    max_bytes: usize,
}

impl PreviewCache {
    pub const DEFAULT_MAX_ENTRIES: usize = 12;
    pub const DEFAULT_MAX_BYTES: usize = 64 * 1024 * 1024; // 64 MB cap

    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            total_bytes: 0,
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1),
        }
    }

    pub fn get(&mut self, key: &PreviewCacheKey) -> Option<CachedPreview> {
        let val = self.entries.get(key)?.clone();
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key.clone());
        Some(val)
    }

    pub fn insert(&mut self, key: PreviewCacheKey, val: CachedPreview) {
        let new_bytes = val.approx_bytes();
        if new_bytes > self.max_bytes {
            // Never exceed the configured byte budget with an oversized single entry
            return;
        }
        if let Some(old) = self.entries.insert(key.clone(), val) {
            self.total_bytes = self.total_bytes.saturating_sub(old.approx_bytes());
            if let Some(pos) = self.order.iter().position(|k| k == &key) {
                self.order.remove(pos);
            }
        }
        self.total_bytes += new_bytes;
        self.order.push_back(key);

        while self.entries.len() > self.max_entries || self.total_bytes > self.max_bytes {
            if let Some(oldest) = self.order.pop_front() {
                if let Some(removed) = self.entries.remove(&oldest) {
                    self.total_bytes = self.total_bytes.saturating_sub(removed.approx_bytes());
                }
            } else {
                break;
            }
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.total_bytes = 0;
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }
}

#[derive(Debug, Clone)]
pub struct LoadedMediaSession {
    pub generation: u64,
    pub info: MediaInfo,
    pub probed: ProbedMedia,
    pub working_wav: PathBuf,
    pub working_samples_len: usize,
}

struct ProbeQueueInner {
    pending: VecDeque<(u64, String)>,
    app: Option<AppHandle>,
}

/// Shared bounded worker pool (max 3 concurrent `ffprobe` processes) with generation filtering
/// so superseded queue loads never waste CPU or emit stale probe events.
pub struct ProbePool {
    gen: AtomicU64,
    workers_started: AtomicUsize,
    inner: Mutex<ProbeQueueInner>,
    cv: Condvar,
}

impl ProbePool {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            gen: AtomicU64::new(0),
            workers_started: AtomicUsize::new(0),
            inner: Mutex::new(ProbeQueueInner {
                pending: VecDeque::new(),
                app: None,
            }),
            cv: Condvar::new(),
        })
    }

    pub fn enqueue(self: &Arc<Self>, app: AppHandle, paths: Vec<String>, reset: bool) {
        let target_gen = if reset {
            self.gen.fetch_add(1, Ordering::SeqCst) + 1
        } else {
            self.gen.load(Ordering::SeqCst)
        };
        let to_spawn = {
            let mut inner = self.inner.lock();
            inner.app = Some(app);
            if reset {
                inner.pending.clear();
            }
            for p in paths {
                inner.pending.push_back((target_gen, p));
            }
            let queued = inner.pending.len();
            if queued == 0 {
                0
            } else {
                let desired = queued.min(MAX_PROBE_WORKERS);
                let mut cur = self.workers_started.load(Ordering::Acquire);
                let mut spawn = 0;
                while cur < desired {
                    match self.workers_started.compare_exchange(
                        cur,
                        desired,
                        Ordering::SeqCst,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => {
                            spawn = desired - cur;
                            break;
                        }
                        Err(actual) => cur = actual,
                    }
                }
                spawn
            }
        };

        for idx in 0..to_spawn {
            let pool = Arc::clone(self);
            let _ = std::thread::Builder::new()
                .name(format!("audiopolish-probe-{idx}"))
                .spawn(move || pool.worker_loop());
        }
        self.cv.notify_all();
    }

    fn worker_loop(self: Arc<Self>) {
        loop {
            let (gen, path, app) = {
                let mut inner = self.inner.lock();
                while inner.pending.is_empty() {
                    self.cv.wait(&mut inner);
                }
                let Some((gen, path)) = inner.pending.pop_front() else {
                    continue;
                };
                let app = inner.app.clone();
                (gen, path, app)
            };
            if gen != self.gen.load(Ordering::SeqCst) {
                continue;
            }
            let ev = match media::probe_media(Path::new(&path)) {
                Ok(m) => QueueProbeEvent {
                    path,
                    duration_sec: Some(m.duration_sec),
                    is_video: m.is_video,
                    error: None,
                },
                Err(e) => QueueProbeEvent {
                    path,
                    duration_sec: None,
                    is_video: false,
                    error: Some(e),
                },
            };
            if gen != self.gen.load(Ordering::SeqCst) {
                continue;
            }
            if let Some(app) = app {
                let _ = app.emit("queue-probe", ev);
            }
        }
    }
}

fn cleanup_stale_cuda_dirs_in(bin_dir: &Path, max_age: Duration) {
    let now = SystemTime::now();
    let Ok(entries) = std::fs::read_dir(bin_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if !name_str.starts_with("cuda.staging.") && !name_str.starts_with("cuda.bak.") {
            continue;
        }
        let stale = std::fs::metadata(&path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|mod_time| now.duration_since(mod_time).ok())
            .map_or(false, |age| age > max_age);
        if stale {
            let _ = std::fs::remove_dir_all(&path);
        }
    }
}

fn cleanup_stale_temp_dirs(current_session_dir: &Path) {
    let now = SystemTime::now();
    let is_stale = |path: &Path| -> bool {
        let Ok(meta) = std::fs::metadata(path) else {
            return false;
        };
        let Ok(modified) = meta.modified() else {
            return false;
        };
        now.duration_since(modified).map_or(false, |age| age > STALE_TEMP_AGE)
    };

    let tmp_root = std::env::temp_dir();
    let ap_root = tmp_root.join("AudioPolish");
    if let Ok(entries) = std::fs::read_dir(&ap_root) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path == current_session_dir {
                continue;
            }
            let name = entry.file_name();
            if name.to_string_lossy().starts_with("session-") && is_stale(&path) {
                let _ = std::fs::remove_dir_all(&path);
            }
        }
    }
    if let Ok(entries) = std::fs::read_dir(&tmp_root) {
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name();
            if name.to_string_lossy().starts_with("audio-polish-")
                && path.is_dir()
                && is_stale(&path)
            {
                let _ = std::fs::remove_dir_all(&path);
            }
        }
    }
    if let Some(cuda_bin_parent) = crate::models::cuda_install_dir()
        .as_deref()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
    {
        cleanup_stale_cuda_dirs_in(&cuda_bin_parent, STALE_CUDA_DIR_AGE);
    }
}

#[derive(Default)]
struct InferenceCudaGate {
    active_inferences: usize,
    cuda_op_in_flight: bool,
}

/// Shared synchronization gate preventing CUDA install/remove from racing with active inference,
/// while holding the optional cancellation token for an in-flight CUDA install.
pub struct InferenceCudaController {
    gate: Mutex<InferenceCudaGate>,
    cuda_install_cancel: Mutex<Option<Arc<AtomicBool>>>,
}

impl InferenceCudaController {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            gate: Mutex::new(InferenceCudaGate::default()),
            cuda_install_cancel: Mutex::new(None),
        })
    }

    pub fn try_begin_inference(self: &Arc<Self>) -> Result<InferenceGuard, String> {
        let mut gate = self.gate.lock();
        if gate.cuda_op_in_flight {
            return Err("NVIDIA CUDA update is in progress — please wait".into());
        }
        gate.active_inferences += 1;
        Ok(InferenceGuard(Arc::clone(self)))
    }

    pub fn try_begin_cuda_op(
        self: &Arc<Self>,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<CudaOpGuard, String> {
        let mut gate = self.gate.lock();
        if gate.cuda_op_in_flight {
            return Err("CUDA operation is already in progress".into());
        }
        if gate.active_inferences > 0 {
            return Err(
                "Wait for active audio processing to finish before changing NVIDIA CUDA".into(),
            );
        }
        gate.cuda_op_in_flight = true;
        drop(gate);
        *self.cuda_install_cancel.lock() = cancel;
        Ok(CudaOpGuard(Arc::clone(self)))
    }

    pub fn cancel_cuda_install(&self) {
        if let Some(cancel) = self.cuda_install_cancel.lock().as_ref() {
            cancel.store(true, Ordering::SeqCst);
        }
    }
}

/// RAII guard tracking an active preview/clean inference so CUDA install/remove cannot race with it.
pub struct InferenceGuard(Arc<InferenceCudaController>);
impl Drop for InferenceGuard {
    fn drop(&mut self) {
        let mut gate = self.0.gate.lock();
        gate.active_inferences = gate.active_inferences.saturating_sub(1);
    }
}

/// RAII guard tracking an in-flight CUDA install/remove so inference cannot start while binaries are being swapped.
pub struct CudaOpGuard(Arc<InferenceCudaController>);
impl Drop for CudaOpGuard {
    fn drop(&mut self) {
        {
            let mut gate = self.0.gate.lock();
            gate.cuda_op_in_flight = false;
        }
        *self.0.cuda_install_cancel.lock() = None;
    }
}

pub struct AppState {
    pub temp_dir: PathBuf,
    pub settings: Mutex<ExportSettings>,
    pub current_media: Mutex<Option<LoadedMediaSession>>,
    pub preview_cache: Mutex<PreviewCache>,
    pub last_cleaned_output: Mutex<Option<PathBuf>>,
    /// Monotonic session, preview, and clean generation counters preventing stale background jobs from overwriting newer state.
    pub media_gen: AtomicU64,
    pub preview_gen: AtomicU64,
    pub clean_job_id: AtomicU64,
    /// Independent per-invocation job handles so cancelling an old job never races with a newly started one.
    pub active_preview_job: Mutex<Option<Arc<ActiveJobHandle>>>,
    pub active_clean_job: Mutex<Option<Arc<ActiveJobHandle>>>,
    pub probe_pool: Arc<ProbePool>,
    pub player: Arc<AudioPlayer>,
    pub diagnostics: Mutex<VecDeque<String>>,
    pub hardware_cache: Mutex<Option<(Instant, HardwareStatus)>>,
    pub inference_cuda: Arc<InferenceCudaController>,
}

impl AppState {
    pub fn new() -> Self {
        let temp_dir = std::env::temp_dir()
            .join("AudioPolish")
            .join(format!("session-{}", uuid::Uuid::new_v4()));
        let _ = std::fs::create_dir_all(&temp_dir);

        // Reap orphaned temp directories (>24h old) and stale CUDA staging dirs (>1h old) from prior crashes without blocking startup.
        let current_for_cleanup = temp_dir.clone();
        let _ = std::thread::Builder::new()
            .name("audiopolish-temp-cleanup".into())
            .spawn(move || cleanup_stale_temp_dirs(&current_for_cleanup));

        let settings = Self::load_persisted_settings().unwrap_or_default();

        Self {
            temp_dir,
            settings: Mutex::new(settings),
            current_media: Mutex::new(None),
            preview_cache: Mutex::new(PreviewCache::new(
                PreviewCache::DEFAULT_MAX_ENTRIES,
                PreviewCache::DEFAULT_MAX_BYTES,
            )),
            last_cleaned_output: Mutex::new(None),
            media_gen: AtomicU64::new(0),
            preview_gen: AtomicU64::new(0),
            clean_job_id: AtomicU64::new(0),
            active_preview_job: Mutex::new(None),
            active_clean_job: Mutex::new(None),
            probe_pool: ProbePool::new(),
            player: Arc::new(AudioPlayer::new()),
            diagnostics: Mutex::new(VecDeque::with_capacity(64)),
            hardware_cache: Mutex::new(None),
            inference_cuda: InferenceCudaController::new(),
        }
    }

    pub fn try_begin_inference(&self) -> Result<InferenceGuard, String> {
        self.inference_cuda.try_begin_inference()
    }

    pub fn try_begin_cuda_op(
        &self,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<CudaOpGuard, String> {
        self.inference_cuda.try_begin_cuda_op(cancel)
    }

    pub fn cancel_cuda_install(&self) {
        self.inference_cuda.cancel_cuda_install();
    }

    pub fn get_hardware_status(&self) -> HardwareStatus {
        {
            let guard = self.hardware_cache.lock();
            if let Some((cached_at, cached)) = guard.as_ref() {
                if cached_at.elapsed() < HARDWARE_CACHE_TTL {
                    return cached.clone();
                }
            }
        }
        self.refresh_hardware_status()
    }

    pub fn refresh_hardware_status(&self) -> HardwareStatus {
        let detected = crate::engine::detect_hardware();
        *self.hardware_cache.lock() = Some((Instant::now(), detected.clone()));
        detected
    }

    pub fn invalidate_hardware_cache(&self) {
        *self.hardware_cache.lock() = None;
    }

    pub fn next_media_gen(&self) -> u64 {
        self.media_gen.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub fn current_media_gen(&self) -> u64 {
        self.media_gen.load(Ordering::SeqCst)
    }

    pub fn next_preview_gen(&self) -> u64 {
        self.preview_gen.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub fn current_preview_gen(&self) -> u64 {
        self.preview_gen.load(Ordering::SeqCst)
    }

    pub fn current_clean_job_id(&self) -> u64 {
        self.clean_job_id.load(Ordering::SeqCst)
    }

    /// Replace the active preview job handle, cancelling the previous one cleanly without resetting it.
    pub fn start_preview_job(&self) -> (u64, Arc<ActiveJobHandle>) {
        let gen = self.next_preview_gen();
        let new_handle = Arc::new(ActiveJobHandle::new());
        let prev = self.active_preview_job.lock().replace(Arc::clone(&new_handle));
        if let Some(old) = prev {
            old.request_cancel();
        }
        (gen, new_handle)
    }

    pub fn cancel_preview_job(&self) {
        self.next_preview_gen();
        if let Some(old) = self.active_preview_job.lock().take() {
            old.request_cancel();
        }
    }

    pub fn start_clean_job(&self) -> (u64, Arc<ActiveJobHandle>) {
        self.cancel_preview_job();
        let job_id = self.clean_job_id.fetch_add(1, Ordering::SeqCst) + 1;
        let new_handle = Arc::new(ActiveJobHandle::new());
        let prev = self.active_clean_job.lock().replace(Arc::clone(&new_handle));
        if let Some(old) = prev {
            old.request_cancel();
        }
        (job_id, new_handle)
    }

    pub fn cancel_all_jobs(&self) {
        self.cancel_preview_job();
        self.clean_job_id.fetch_add(1, Ordering::SeqCst);
        if let Some(old) = self.active_clean_job.lock().take() {
            old.request_cancel();
        }
    }

    pub fn push_log(&self, line: impl Into<String>) {
        let mut d = self.diagnostics.lock();
        if d.len() >= 64 {
            d.pop_front();
        }
        d.push_back(line.into());
    }

    fn settings_file_path() -> Option<PathBuf> {
        dirs::config_dir().map(|d| d.join("AudioPolish").join("settings.json"))
    }

    fn load_persisted_settings() -> Option<ExportSettings> {
        let p = Self::settings_file_path()?;
        let text = std::fs::read_to_string(p).ok()?;
        serde_json::from_str(&text).ok()
    }

    pub fn save_settings(&self, settings: &ExportSettings) {
        if let Some(p) = Self::settings_file_path() {
            if let Some(parent) = p.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            if let Ok(json) = serde_json::to_string_pretty(settings) {
                let _ = std::fs::write(p, json);
            }
        }
    }

    pub fn cleanup_temp(&self) {
        self.cancel_all_jobs();
        self.cancel_cuda_install();
        let _ = std::fs::remove_dir_all(&self.temp_dir);
    }
}

impl Drop for AppState {
    fn drop(&mut self) {
        self.cleanup_temp();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_key(start_tenths: i64, preset: Preset) -> PreviewCacheKey {
        PreviewCacheKey {
            media_path: "clip.wav".into(),
            preset,
            start_tenths,
            dur_tenths: 100,
        }
    }

    fn dummy_val(preset: Preset, samples: usize) -> CachedPreview {
        CachedPreview {
            result: PreviewResult {
                preset,
                start_sec: 0.0,
                duration_sec: 10.0,
                waveform_clean: vec![0.1; 4],
                waveform_noise: vec![0.0; 4],
                lag_samples: 0,
                gain_match_db: 0.0,
                backend_used: "CPU".into(),
                used_cpu_fallback: false,
            },
            orig_samples: Arc::new(vec![0.0; samples]),
            clean_samples: Arc::new(vec![0.0; samples]),
            noise_samples: Arc::new(vec![0.0; samples]),
            blend_samples: None,
            sample_rate: 48_000,
        }
    }

    #[test]
    fn preview_cache_enforces_lru_and_entry_limit() {
        let mut cache = PreviewCache::new(2, 1024 * 1024);
        let k1 = dummy_key(0, Preset::Isolate);
        let k2 = dummy_key(0, Preset::Enhance);
        let k3 = dummy_key(0, Preset::Rescue);

        cache.insert(k1.clone(), dummy_val(Preset::Isolate, 10));
        cache.insert(k2.clone(), dummy_val(Preset::Enhance, 10));
        // Touch k1 so k2 becomes least-recently used
        assert!(cache.get(&k1).is_some());

        cache.insert(k3.clone(), dummy_val(Preset::Rescue, 10));
        assert_eq!(cache.len(), 2);
        assert!(cache.get(&k1).is_some());
        assert!(cache.get(&k3).is_some());
        assert!(cache.get(&k2).is_none());
    }

    #[test]
    fn preview_cache_enforces_byte_budget() {
        // Each sample across 3 buffers = 12 bytes; 100 samples = 1200 bytes
        let mut cache = PreviewCache::new(10, 2500);
        let k1 = dummy_key(0, Preset::Isolate);
        let k2 = dummy_key(0, Preset::Enhance);
        let k3 = dummy_key(0, Preset::Rescue);

        cache.insert(k1.clone(), dummy_val(Preset::Isolate, 100));
        cache.insert(k2.clone(), dummy_val(Preset::Enhance, 100));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.total_bytes(), 2400);

        cache.insert(k3.clone(), dummy_val(Preset::Rescue, 100));
        assert_eq!(cache.len(), 2);
        assert!(cache.total_bytes() <= 2500);
        assert!(cache.get(&k1).is_none());
        assert!(cache.get(&k2).is_some());
        assert!(cache.get(&k3).is_some());
    }

    #[test]
    fn inference_and_cuda_guards_enforce_mutual_exclusion() {
        let gate = InferenceCudaController::new();
        let cancel = Arc::new(AtomicBool::new(false));

        // Active inference blocks CUDA op until dropped
        let g1 = gate.try_begin_inference().unwrap();
        let g2 = gate.try_begin_inference().unwrap();
        assert!(gate.try_begin_cuda_op(Some(Arc::clone(&cancel))).is_err());
        drop(g1);
        assert!(gate.try_begin_cuda_op(Some(Arc::clone(&cancel))).is_err());
        drop(g2);

        // Active CUDA op blocks inference and duplicate CUDA ops, and wires cancel handle
        let cg = gate.try_begin_cuda_op(Some(Arc::clone(&cancel))).unwrap();
        assert!(gate.try_begin_inference().is_err());
        assert!(gate.try_begin_cuda_op(None).is_err());
        assert!(!cancel.load(Ordering::SeqCst));
        gate.cancel_cuda_install();
        assert!(cancel.load(Ordering::SeqCst));
        drop(cg);

        // Both work again cleanly after drop
        assert!(gate.try_begin_inference().is_ok());
    }

    #[test]
    fn cleanup_stale_cuda_dirs_removes_staging_and_bak_only() {
        let root = std::env::temp_dir().join(format!("ap_cuda_clean_{}", uuid::Uuid::new_v4()));
        let live = root.join("cuda");
        let staging = root.join("cuda.staging.123");
        let bak = root.join("cuda.bak.456");
        std::fs::create_dir_all(&live).unwrap();
        std::fs::create_dir_all(&staging).unwrap();
        std::fs::create_dir_all(&bak).unwrap();

        // With Duration::ZERO, newly created staging/bak dirs are older than 0ns and removed; live `cuda` stays
        std::thread::sleep(Duration::from_millis(10));
        cleanup_stale_cuda_dirs_in(&root, Duration::ZERO);
        assert!(live.is_dir());
        assert!(!staging.exists());
        assert!(!bak.exists());

        let _ = std::fs::remove_dir_all(&root);
    }
}
