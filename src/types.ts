export type Preset = "isolate" | "enhance" | "rescue";
export type ListenMode = "original" | "cleaned" | "noise";
export type OutputLocationMode = "next_to_source" | "cleaned_subfolder";
export type FillerMode = "keep_timing" | "tight_cut";
export type FillerSensitivity = "safe" | "balanced";

export interface ExportSettings {
  output_location: OutputLocationMode;
  auto_level: boolean;
  target_lufs: number;
  dual_track: boolean;
  wav_only: boolean;
  models_dir: string;
  remove_fillers: boolean;
  filler_mode: FillerMode;
  filler_sensitivity: FillerSensitivity;
  tighten_pauses: boolean;
}

export interface MediaInfo {
  path: string;
  file_name: string;
  extension: string;
  is_video: boolean;
  video_codec: string | null;
  duration_sec: number;
  sample_rate: number;
  channels: number;
  waveform_orig: number[];
  first_speech_sec: number;
}

export interface PreviewResult {
  preset: Preset;
  start_sec: number;
  duration_sec: number;
  waveform_clean: number[];
  waveform_noise: number[];
  lag_samples: number;
  gain_match_db: number;
  backend_used: string;
  used_cpu_fallback: boolean;
}

export interface CleanResult {
  output_path: string;
  file_name: string;
  extension: string;
  duration_sec: number;
  preset: Preset;
  backend_used: string;
  elapsed_ms: number;
  waveform_clean: number[];
  fillers_removed?: number;
  pauses_tightened?: number;
  time_saved_sec?: number;
}

export interface FillerModelStatus {
  display_name: string;
  installed: boolean;
  size_mb: number;
  path: string | null;
  downloading: boolean;
  progress: number;
}

export interface FillerModelDownloadProgressEvent {
  downloaded_bytes: number;
  total_bytes: number;
  progress: number;
}

export interface ModelStatus {
  preset: Preset;
  display_name: string;
  installed: boolean;
  size_mb: number;
  path: string | null;
  downloading: boolean;
  progress: number;
}

export interface HardwareStatus {
  gpu_name: string | null;
  free_vram_mb: number | null;
  backend: string;
  audiocpp_available: boolean;
  ffmpeg_available: boolean;
  nvidia_detected: boolean;
  cuda_installed: boolean;
  cuda_active: boolean;
  cuda_removable: boolean;
}

export interface PlaybackState {
  playing: boolean;
  position_sec: number;
  mode: ListenMode;
  strength: number;
}

export interface CleanProgressEvent {
  job_id: number;
  progress: number;
  stage: string;
  eta_sec: number | null;
  source_path: string;
}

export interface ScannedFile {
  path: string;
  file_name: string;
  extension: string;
  size_bytes: number;
}

export interface ScanResult {
  files: ScannedFile[];
  skipped_unsupported: number;
  skipped_raw: number;
  skipped_cleaned: number;
  truncated: boolean;
}

export interface QueueProbeEvent {
  path: string;
  duration_sec: number | null;
  is_video: boolean;
  error: string | null;
}

export interface PreviewProgressEvent {
  preset: Preset;
  start_sec: number;
  duration_sec: number;
  progress: number;
}

export interface ModelDownloadProgressEvent {
  preset: Preset;
  downloaded_bytes: number;
  total_bytes: number;
  progress: number;
}

export interface CudaDownloadProgressEvent {
  stage: string;
  downloaded_bytes: number;
  total_bytes: number;
  progress: number;
}
