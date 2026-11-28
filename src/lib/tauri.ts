import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { open, save } from "@tauri-apps/plugin-dialog";
import { startDrag } from "@crabnebula/tauri-plugin-drag";
import type {
  CleanProgressEvent,
  CleanResult,
  CudaDownloadProgressEvent,
  ExportSettings,
  FillerModelDownloadProgressEvent,
  FillerModelStatus,
  HardwareStatus,
  MediaInfo,
  ModelDownloadProgressEvent,
  ModelStatus,
  PlaybackState,
  PreviewProgressEvent,
  PreviewResult,
  Preset,
  QueueProbeEvent,
  ScanResult,
} from "../types";

export const isTauri = (): boolean => typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;

async function call<T>(cmd: string, args?: Record<string, unknown>): Promise<T> {
  if (!isTauri()) throw new Error("Backend unavailable (not running inside Tauri)");
  try {
    return await invoke<T>(cmd, args);
  } catch (e) {
    throw new Error(typeof e === "string" ? e : e instanceof Error ? e.message : JSON.stringify(e));
  }
}

export const getHardwareStatus = () => call<HardwareStatus>("get_hardware_status");
export const installCudaAccelerator = () => call<HardwareStatus>("install_cuda_accelerator");
export const cancelCudaInstall = () => call<void>("cancel_cuda_install");
export const removeCudaAccelerator = () => call<HardwareStatus>("remove_cuda_accelerator");
export const getModelsStatus = () => call<ModelStatus[]>("get_models_status");
export const downloadModel = (preset: Preset) => call<ModelStatus>("download_model", { preset });
export const getFillerModelStatus = () => call<FillerModelStatus>("get_filler_model_status");
export const downloadFillerModel = () => call<FillerModelStatus>("download_filler_model");
export const getSettings = () => call<ExportSettings>("get_settings");
export const updateSettings = (settings: ExportSettings) => call<ExportSettings>("update_settings", { settings });
export const loadMedia = (path: string) => call<MediaInfo>("load_media", { path });
export const loadSampleClip = () => call<MediaInfo>("load_sample_clip");
export const renderPreview = (preset: Preset, startSec: number, durationSec: number) =>
  call<PreviewResult>("render_preview", { preset, startSec, durationSec });

export type PlaybackAction = "play" | "pause" | "seek" | "set_mode" | "set_strength" | "set_loop";
export const playbackControl = (action: PlaybackAction, value: number | string | boolean | null = null) =>
  call<PlaybackState>("playback_control", { action, value });

export const cleanAudio = (
  preset: Preset,
  strength: number,
  settings: ExportSettings,
  expectedPath?: string,
  jobId?: number,
) =>
  call<CleanResult>("clean_audio", {
    preset,
    strength,
    settings,
    expectedPath: expectedPath ?? null,
    jobId: jobId ?? null,
  });
export const cancelActiveJob = () => call<void>("cancel_active_job");
export const scanMediaPaths = (paths: string[]) => call<ScanResult>("scan_media_paths", { paths });
export const probeMediaPaths = (paths: string[], reset = false) =>
  call<void>("probe_media_paths", { paths, reset });
export const copyFileToClipboard = (path: string) => call<void>("copy_file_to_clipboard", { path });
export const copyFilesToClipboard = (paths: string[]) => call<void>("copy_files_to_clipboard", { paths });
export const exportSaveAs = (sourcePath: string, destPath: string) =>
  call<string>("export_save_as", { sourcePath, destPath });
export const exportFilesToFolder = (paths: string[], destDir: string) =>
  call<string[]>("export_files_to_folder", { paths, destDir });
export const revealInFolder = (path: string) => call<void>("reveal_in_folder", { path });
export const copyDiagnostics = () => call<string>("copy_diagnostics");
export const getDragIconPath = () => call<string>("get_drag_icon_path");

export async function startNativeDrag(paths: string | string[], iconPath: string): Promise<void> {
  if (!isTauri()) throw new Error("Backend unavailable (not running inside Tauri)");
  await startDrag({ item: Array.isArray(paths) ? paths : [paths], icon: iconPath, mode: "copy" });
}

const noop = () => {};

async function on<T>(event: string, cb: (p: T) => void): Promise<() => void> {
  if (!isTauri()) return noop;
  return listen<T>(event, (e) => cb(e.payload));
}
export const onCleanProgress = (cb: (e: CleanProgressEvent) => void) => on("clean-progress", cb);
export const onPreviewProgress = (cb: (e: PreviewProgressEvent) => void) => on("preview-progress", cb);
export const onModelDownloadProgress = (cb: (e: ModelDownloadProgressEvent) => void) =>
  on("model-download-progress", cb);
export const onFillerModelDownloadProgress = (cb: (e: FillerModelDownloadProgressEvent) => void) =>
  on("filler-model-download-progress", cb);
export const onCudaDownloadProgress = (cb: (e: CudaDownloadProgressEvent) => void) =>
  on("cuda-download-progress", cb);
export const onPlaybackPosition = (cb: (e: { position_sec: number; playing: boolean }) => void) =>
  on("playback-position", cb);
export const onQueueProbe = (cb: (e: QueueProbeEvent) => void) => on("queue-probe", cb);

export const MEDIA_EXTENSIONS = ["mp4", "mov", "mkv", "mxf", "webm", "wav", "flac", "aiff", "aif", "mp3", "m4a"];

export async function pickMediaFiles(): Promise<string[]> {
  if (!isTauri()) return [];
  const r = await open({
    multiple: true,
    directory: false,
    filters: [{ name: "Audio / Video", extensions: MEDIA_EXTENSIONS }],
  });
  return Array.isArray(r) ? r : typeof r === "string" ? [r] : [];
}

export async function pickFolder(title = "Choose folder"): Promise<string | null> {
  if (!isTauri()) return null;
  const r = await open({ directory: true, multiple: false, title });
  return typeof r === "string" ? r : null;
}

export async function pickSavePath(defaultPath: string, ext: string): Promise<string | null> {
  if (!isTauri()) return null;
  return save({ defaultPath, filters: [{ name: ext.toUpperCase(), extensions: [ext] }] });
}

export async function onFileDrop(
  handler: (e: { type: "enter" | "over" | "drop" | "leave"; paths?: string[] }) => void,
): Promise<() => void> {
  if (!isTauri()) return noop;
  return getCurrentWebview().onDragDropEvent((ev) => {
    const p = ev.payload;
    if (p.type === "drop") handler({ type: "drop", paths: p.paths });
    else if (p.type === "enter") handler({ type: "enter", paths: p.paths });
    else if (p.type === "over") handler({ type: "over" });
    else handler({ type: "leave" });
  });
}
