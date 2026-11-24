use crate::engine::ActiveJobHandle;
use crate::media::ProbedMedia;
use crate::playback::AudioPlayer;
use crate::types::{ExportSettings, MediaInfo, Preset, PreviewResult};
use parking_lot::Mutex;
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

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
    pub orig_samples: Vec<f32>,
    pub clean_samples: Vec<f32>,
    pub noise_samples: Vec<f32>,
    /// Precomputed STFT original-phase spectral buffer for real-time 0–99% blending on Full Rescue (Sidon).
    pub blend_samples: Option<Vec<f32>>,
    pub sample_rate: u32,
}

impl CachedPreview {
    pub fn approx_bytes(&self) -> usize {
        let blend_len = self.blend_samples.as_ref().map_or(0, Vec::len);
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

pub struct AppState {
    pub temp_dir: PathBuf,
    pub settings: Mutex<ExportSettings>,
    pub current_media: Mutex<Option<LoadedMediaSession>>,
    pub preview_cache: Mutex<PreviewCache>,
    pub last_cleaned_output: Mutex<Option<PathBuf>>,
    /// Monotonic session & preview generation counters preventing stale background jobs from overwriting newer state.
    pub media_gen: AtomicU64,
    pub preview_gen: AtomicU64,
    /// Independent per-invocation job handles so cancelling an old job never races with a newly started one.
    pub active_preview_job: Mutex<Option<Arc<ActiveJobHandle>>>,
    pub active_clean_job: Mutex<Option<Arc<ActiveJobHandle>>>,
    pub player: Arc<AudioPlayer>,
    pub diagnostics: Mutex<VecDeque<String>>,
}

impl AppState {
    pub fn new() -> Self {
        let temp_dir = std::env::temp_dir()
            .join("AudioPolish")
            .join(format!("session-{}", uuid::Uuid::new_v4()));
        let _ = std::fs::create_dir_all(&temp_dir);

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
            active_preview_job: Mutex::new(None),
            active_clean_job: Mutex::new(None),
            player: Arc::new(AudioPlayer::new()),
            diagnostics: Mutex::new(VecDeque::with_capacity(64)),
        }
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

    pub fn start_clean_job(&self) -> Arc<ActiveJobHandle> {
        self.cancel_preview_job();
        let new_handle = Arc::new(ActiveJobHandle::new());
        let prev = self.active_clean_job.lock().replace(Arc::clone(&new_handle));
        if let Some(old) = prev {
            old.request_cancel();
        }
        new_handle
    }

    pub fn cancel_all_jobs(&self) {
        self.cancel_preview_job();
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
            orig_samples: vec![0.0; samples],
            clean_samples: vec![0.0; samples],
            noise_samples: vec![0.0; samples],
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
}
