use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Preset {
    Isolate,
    Enhance,
    Rescue,
}

impl Preset {
    pub fn as_str(&self) -> &'static str {
        match self {
            Preset::Isolate => "isolate",
            Preset::Enhance => "enhance",
            Preset::Rescue => "rescue",
        }
    }

    pub fn family(&self) -> &'static str {
        match self {
            Preset::Isolate => "voice_isolator",
            Preset::Enhance => "reuse",
            Preset::Rescue => "sidon",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ListenMode {
    Original,
    Cleaned,
    Noise,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputLocationMode {
    NextToSource,
    CleanedSubfolder,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FillerMode {
    KeepTiming,
    TightCut,
}

impl Default for FillerMode {
    fn default() -> Self {
        FillerMode::KeepTiming
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FillerSensitivity {
    Safe,
    Balanced,
}

impl Default for FillerSensitivity {
    fn default() -> Self {
        FillerSensitivity::Safe
    }
}

impl FillerSensitivity {
    pub fn threshold(self) -> f32 {
        match self {
            FillerSensitivity::Safe => 0.90,
            FillerSensitivity::Balanced => 0.85,
        }
    }
}

fn default_target_lufs() -> f32 {
    -14.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportSettings {
    pub output_location: OutputLocationMode,
    pub auto_level: bool,
    #[serde(default = "default_target_lufs")]
    pub target_lufs: f32,
    pub dual_track: bool,
    pub wav_only: bool,
    pub models_dir: String,
    #[serde(default)]
    pub remove_fillers: bool,
    #[serde(default)]
    pub filler_mode: FillerMode,
    #[serde(default)]
    pub filler_sensitivity: FillerSensitivity,
    #[serde(default)]
    pub tighten_pauses: bool,
}

impl Default for ExportSettings {
    fn default() -> Self {
        let default_models = dirs::data_local_dir()
            .unwrap_or_else(|| std::path::PathBuf::from("."))
            .join("AudioPolish")
            .join("models");
        Self {
            output_location: OutputLocationMode::NextToSource,
            auto_level: false,
            target_lufs: default_target_lufs(),
            dual_track: false,
            wav_only: false,
            models_dir: default_models.to_string_lossy().to_string(),
            remove_fillers: false,
            filler_mode: FillerMode::KeepTiming,
            filler_sensitivity: FillerSensitivity::Safe,
            tighten_pauses: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaInfo {
    pub path: String,
    pub file_name: String,
    pub extension: String,
    pub is_video: bool,
    pub video_codec: Option<String>,
    pub duration_sec: f64,
    pub sample_rate: u32,
    pub channels: u16,
    pub waveform_orig: Vec<f32>,
    pub first_speech_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreviewResult {
    pub preset: Preset,
    pub start_sec: f64,
    pub duration_sec: f64,
    pub waveform_clean: Vec<f32>,
    pub waveform_noise: Vec<f32>,
    pub lag_samples: i32,
    pub gain_match_db: f32,
    pub backend_used: String,
    pub used_cpu_fallback: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CleanResult {
    pub output_path: String,
    pub file_name: String,
    pub extension: String,
    pub duration_sec: f64,
    pub preset: Preset,
    pub backend_used: String,
    pub elapsed_ms: u64,
    pub waveform_clean: Vec<f32>,
    #[serde(default)]
    pub fillers_removed: u32,
    #[serde(default)]
    pub pauses_tightened: u32,
    #[serde(default)]
    pub time_saved_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FillerModelStatus {
    pub display_name: String,
    pub installed: bool,
    pub size_mb: u32,
    pub path: Option<String>,
    pub downloading: bool,
    pub progress: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FillerModelDownloadProgressEvent {
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub progress: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelStatus {
    pub preset: Preset,
    pub display_name: String,
    pub installed: bool,
    pub size_mb: u32,
    pub path: Option<String>,
    pub downloading: bool,
    pub progress: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareStatus {
    pub gpu_name: Option<String>,
    pub free_vram_mb: Option<u64>,
    pub backend: String,
    pub audiocpp_available: bool,
    pub ffmpeg_available: bool,
    pub nvidia_detected: bool,
    pub cuda_installed: bool,
    pub cuda_active: bool,
    pub cuda_removable: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlaybackState {
    pub playing: bool,
    pub position_sec: f64,
    pub mode: ListenMode,
    pub strength: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CleanProgressEvent {
    pub job_id: u64,
    pub progress: f32,
    pub stage: String,
    pub eta_sec: Option<f64>,
    pub source_path: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ScannedFile {
    pub path: String,
    pub file_name: String,
    pub extension: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ScanResult {
    pub files: Vec<ScannedFile>,
    pub skipped_unsupported: u32,
    pub skipped_raw: u32,
    pub skipped_cleaned: u32,
    pub truncated: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct QueueProbeEvent {
    pub path: String,
    pub duration_sec: Option<f64>,
    pub is_video: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreviewProgressEvent {
    pub preset: Preset,
    pub start_sec: f64,
    pub duration_sec: f64,
    pub progress: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelDownloadProgressEvent {
    pub preset: Preset,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub progress: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CudaDownloadProgressEvent {
    pub stage: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub progress: f32,
}
