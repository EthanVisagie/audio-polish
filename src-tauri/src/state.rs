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
    pub sample_rate: u32,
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
    pub preview_cache: Mutex<HashMap<PreviewCacheKey, CachedPreview>>,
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
            preview_cache: Mutex::new(HashMap::new()),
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
