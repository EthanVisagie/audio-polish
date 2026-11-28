pub mod dsp;
pub mod engine;
pub mod filler;
pub mod media;
pub mod models;
pub mod playback;
pub mod state;
pub mod types;

use crate::state::{AppState, CachedPreview, LoadedMediaSession, PreviewCacheKey};
use crate::types::{
    CleanProgressEvent, CleanResult, CudaDownloadProgressEvent, ExportSettings,
    FillerModelDownloadProgressEvent, FillerModelStatus, HardwareStatus,
    ListenMode, MediaInfo, ModelDownloadProgressEvent, ModelStatus, PlaybackState, Preset,
    PreviewProgressEvent, PreviewResult, ScanResult,
};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;
use tauri::{AppHandle, Emitter, Manager, State};

const WAVEFORM_BARS: usize = 240;

struct TempFileGuard(PathBuf);
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[tauri::command]
async fn get_hardware_status(state: State<'_, Arc<AppState>>) -> Result<HardwareStatus, String> {
    let st = Arc::clone(state.inner());
    tokio::task::spawn_blocking(move || st.get_hardware_status())
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn install_cuda_accelerator(
    app: AppHandle,
    state: State<'_, Arc<AppState>>,
) -> Result<HardwareStatus, String> {
    let st = Arc::clone(state.inner());
    let cancel = Arc::new(AtomicBool::new(false));
    let _op_guard = st.try_begin_cuda_op(Some(Arc::clone(&cancel)))?;
    let app_cb = app.clone();
    st.push_log("Installing optional NVIDIA CUDA 12.4 accelerator");

    let dest = models::install_cuda_accelerator(cancel, move |stage, downloaded, total, progress| {
        let _ = app_cb.emit(
            "cuda-download-progress",
            CudaDownloadProgressEvent {
                stage: stage.to_string(),
                downloaded_bytes: downloaded,
                total_bytes: total,
                progress: progress.clamp(0.0, 1.0),
            },
        );
    })
    .await?;

    st.push_log(format!("Installed NVIDIA CUDA accelerator to {}", dest.display()));
    let st_hw = Arc::clone(&st);
    tokio::task::spawn_blocking(move || st_hw.refresh_hardware_status())
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn cancel_cuda_install(state: State<'_, Arc<AppState>>) {
    state.cancel_cuda_install();
    state.push_log("Cancelled NVIDIA CUDA installation");
}

#[tauri::command]
async fn remove_cuda_accelerator(
    state: State<'_, Arc<AppState>>,
) -> Result<HardwareStatus, String> {
    let st = Arc::clone(state.inner());
    let _op_guard = st.try_begin_cuda_op(None)?;
    tokio::task::spawn_blocking(models::remove_cuda_accelerator)
        .await
        .map_err(|e| e.to_string())??;

    st.push_log("Removed NVIDIA CUDA accelerator");
    let st_hw = Arc::clone(&st);
    tokio::task::spawn_blocking(move || st_hw.refresh_hardware_status())
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn get_models_status(state: State<'_, Arc<AppState>>) -> Result<Vec<ModelStatus>, String> {
    let dir = PathBuf::from(&state.settings.lock().models_dir);
    Ok(models::list_model_statuses(&dir))
}

#[tauri::command]
async fn download_model(
    app: AppHandle,
    state: State<'_, Arc<AppState>>,
    preset: Preset,
) -> Result<ModelStatus, String> {
    let dir = PathBuf::from(&state.settings.lock().models_dir);
    let cancel = Arc::new(AtomicBool::new(false));
    let app_cb = app.clone();
    state.push_log(format!("Downloading model for preset {:?}", preset));
    let dest = models::download_model(preset, &dir, cancel, move |downloaded, total| {
        let progress = if total > 0 {
            (downloaded as f32 / total as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let _ = app_cb.emit(
            "model-download-progress",
            ModelDownloadProgressEvent {
                preset,
                downloaded_bytes: downloaded,
                total_bytes: total,
                progress,
            },
        );
    })
    .await?;

    state.push_log(format!("Downloaded {:?} to {}", preset, dest.display()));
    models::list_model_statuses(&dir)
        .into_iter()
        .find(|m| m.preset == preset)
        .ok_or_else(|| "Model status unavailable after download".into())
}


#[tauri::command]
async fn get_filler_model_status(
    state: State<'_, Arc<AppState>>,
) -> Result<FillerModelStatus, String> {
    let dir = PathBuf::from(&state.settings.lock().models_dir);
    Ok(models::get_filler_model_status(&dir))
}

#[tauri::command]
async fn download_filler_model(
    app: AppHandle,
    state: State<'_, Arc<AppState>>,
) -> Result<FillerModelStatus, String> {
    let dir = PathBuf::from(&state.settings.lock().models_dir);
    let cancel = Arc::new(AtomicBool::new(false));
    let app_cb = app.clone();
    state.push_log("Downloading Filler Detector model");
    let dest = models::download_filler_model(&dir, cancel, move |downloaded, total| {
        let progress = if total > 0 {
            (downloaded as f32 / total as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let _ = app_cb.emit(
            "filler-model-download-progress",
            FillerModelDownloadProgressEvent {
                downloaded_bytes: downloaded,
                total_bytes: total,
                progress,
            },
        );
    })
    .await?;

    state.push_log(format!("Downloaded Filler Detector to {}", dest.display()));
    Ok(models::get_filler_model_status(&dir))
}

#[tauri::command]
fn get_settings(state: State<'_, Arc<AppState>>) -> ExportSettings {
    state.settings.lock().clone()
}

#[tauri::command]
fn update_settings(
    state: State<'_, Arc<AppState>>,
    mut settings: ExportSettings,
) -> ExportSettings {
    settings.target_lufs = if settings.target_lufs.is_finite() {
        settings.target_lufs.clamp(-30.0, -6.0)
    } else {
        -14.0
    };
    *state.settings.lock() = settings.clone();
    state.save_settings(&settings);
    settings
}

fn load_media_sync(state: &AppState, path: &Path) -> Result<MediaInfo, String> {
    let norm = media::normalize_os_path(path);
    let path = norm.as_path();
    if !path.is_file() {
        return Err(format!("File not found: {}", path.display()));
    }
    // Invalidate all in-flight previews immediately before probing/extracting the new clip
    let media_gen = state.next_media_gen();
    state.cancel_preview_job();
    state.player.invalidate_media(media_gen);

    let probed = media::probe_media(path)?;
    let working_wav = state
        .temp_dir
        .join(format!("working_{}.wav", uuid::Uuid::new_v4()));
    if let Err(e) = media::extract_working_wav(path, &working_wav, None, None) {
        let _ = std::fs::remove_file(&working_wav);
        return Err(e);
    }

    let (waveform_orig, total_frames, sr, _ch) =
        match dsp::compute_peaks_from_wav(&working_wav, WAVEFORM_BARS) {
            Ok(v) => v,
            Err(e) => {
                let _ = std::fs::remove_file(&working_wav);
                return Err(e);
            }
        };

    // If another load_media superseded us while we were extracting, discard cleanly
    if state.current_media_gen() != media_gen {
        let _ = std::fs::remove_file(&working_wav);
        return Err("Superseded by newer file load".into());
    }

    let duration_sec = if probed.duration_sec > 0.0 {
        probed.duration_sec
    } else {
        total_frames as f64 / sr.max(1) as f64
    };
    let first_speech_sec = dsp::detect_first_speech_sec(&waveform_orig, duration_sec, 10.0);

    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("audio")
        .to_string();

    let info = MediaInfo {
        path: path.to_string_lossy().to_string(),
        file_name,
        extension: probed.extension.clone(),
        is_video: probed.is_video,
        video_codec: probed.video_codec.clone(),
        duration_sec,
        sample_rate: probed.sample_rate,
        channels: probed.channels,
        waveform_orig,
        first_speech_sec,
    };

    // Load only the initial 10s preview slice so Play works immediately with ~2 MB RAM even on 2-hour podcasts
    let slice_start = ((first_speech_sec * sr as f64) as usize).min(total_frames);
    let slice_frames = (10.0 * sr as f64) as usize;
    let (initial_orig, _, _) = match dsp::read_wav_range_f32(&working_wav, slice_start, slice_frames)
    {
        Ok(v) => v,
        Err(e) => {
            let _ = std::fs::remove_file(&working_wav);
            return Err(e);
        }
    };
    let orig_arc = Arc::new(initial_orig);
    let clean_arc = Arc::clone(&orig_arc);
    let noise_arc = Arc::new(vec![0.0; orig_arc.len()]);
    state.player.load_buffers(
        media_gen,
        0,
        sr,
        first_speech_sec,
        orig_arc,
        clean_arc,
        noise_arc,
        None,
        true,
        0.0,
        false,
    );

    // Replace active session and clean up the previous working WAV immediately
    let prev = state.current_media.lock().replace(LoadedMediaSession {
        generation: media_gen,
        info: info.clone(),
        probed,
        working_wav,
        working_samples_len: total_frames,
    });
    if let Some(old_session) = prev {
        let _ = std::fs::remove_file(&old_session.working_wav);
    }
    state.push_log(format!(
        "Loaded media: {} ({:.1}s)",
        info.file_name, duration_sec
    ));
    Ok(info)
}

#[tauri::command]
async fn load_media(state: State<'_, Arc<AppState>>, path: String) -> Result<MediaInfo, String> {
    let st = Arc::clone(state.inner());
    let pb = PathBuf::from(path);
    tokio::task::spawn_blocking(move || load_media_sync(&st, &pb))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn load_sample_clip(state: State<'_, Arc<AppState>>) -> Result<MediaInfo, String> {
    let st = Arc::clone(state.inner());
    tokio::task::spawn_blocking(move || {
        let sample = models::find_sample_clip().ok_or_else(|| {
            "No sample clip found. Drop any audio or video file to get started.".to_string()
        })?;
        load_media_sync(&st, &sample)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn render_preview(
    app: AppHandle,
    state: State<'_, Arc<AppState>>,
    preset: Preset,
    start_sec: f64,
    duration_sec: f64,
) -> Result<PreviewResult, String> {
    let st = Arc::clone(state.inner());
    tokio::task::spawn_blocking(move || {
        let session = st
            .current_media
            .lock()
            .clone()
            .ok_or_else(|| "No media loaded".to_string())?;
        let expected_media_gen = session.generation;

        let clamped_start = start_sec.clamp(0.0, (session.info.duration_sec - 0.5).max(0.0));
        let clamped_dur = duration_sec
            .clamp(1.0, 60.0)
            .min((session.info.duration_sec - clamped_start).max(1.0));

        let cache_key = PreviewCacheKey {
            media_path: session.info.path.clone(),
            preset,
            start_tenths: (clamped_start * 10.0).round() as i64,
            dur_tenths: (clamped_dur * 10.0).round() as i64,
        };

        // Always advance preview generation & cancel any older in-flight preview
        let (preview_gen, job_handle) = st.start_preview_job();

        // Fast path: instant cache hit when switching presets or revisiting bracket (keeps playback seamless)
        if let Some(cached) = st.preview_cache.lock().get(&cache_key) {
            if st.current_media_gen() != expected_media_gen
                || st.current_preview_gen() != preview_gen
            {
                return Err("Cancelled".into());
            }
            let phase_coherent = preset != Preset::Rescue;
            let applied = st.player.load_buffers(
                expected_media_gen,
                preview_gen,
                cached.sample_rate,
                cached.result.start_sec,
                cached.orig_samples,
                cached.clean_samples,
                cached.noise_samples,
                cached.blend_samples,
                phase_coherent,
                cached.result.gain_match_db,
                true,
            );
            if !applied {
                return Err("Cancelled".into());
            }
            return Ok(cached.result);
        }

        // Cache miss: guard against concurrent CUDA install/remove and stop stale playback while rendering
        let _infer_guard = st.try_begin_inference()?;
        st.player.pause();

        let models_dir = PathBuf::from(&st.settings.lock().models_dir);
        let model_path = models::find_model_path(preset, &models_dir)
            .ok_or_else(|| format!("Model for {:?} is not downloaded yet.", preset))?;

        // Extract ±2s context-padded slice from working WAV via seeking range read (~2.6 MB vs ~1.4 GB on 2h podcasts)
        let pad_sec = 2.0_f64;
        let pad_start = (clamped_start - pad_sec).max(0.0);
        let pad_end = (clamped_start + clamped_dur + pad_sec).min(session.info.duration_sec);
        let pad_dur = (pad_end - pad_start).max(0.5);

        let (total_frames, sr, _) = dsp::wav_info(&session.working_wav)?;
        let s0 = ((pad_start * sr as f64).round() as usize).min(total_frames);
        let s1 = ((pad_end * sr as f64).round() as usize).min(total_frames);
        if s1 <= s0 {
            return Err("Preview window is empty".into());
        }
        let (padded_orig, sr, _) = dsp::read_wav_range_f32(&session.working_wav, s0, s1 - s0)?;

        let id = uuid::Uuid::new_v4();
        let slice_in = TempFileGuard(st.temp_dir.join(format!("prev_in_{id}.wav")));
        let slice_out = TempFileGuard(st.temp_dir.join(format!("prev_out_{id}.wav")));
        dsp::write_wav_f32(&slice_in.0, &padded_orig, sr, 1)?;

        let hw = st.get_hardware_status();
        let app_cb = app.clone();
        let st_cb = Arc::clone(&st);
        let last_permille = std::sync::atomic::AtomicU32::new(0);
        let _ = app.emit(
            "preview-progress",
            PreviewProgressEvent {
                preset,
                start_sec: clamped_start,
                duration_sec: clamped_dur,
                progress: 0.04,
            },
        );
        let outcome = engine::run_inference(
            preset,
            &model_path,
            &slice_in.0,
            &slice_out.0,
            pad_dur,
            Some(session.probed.sample_rate),
            &hw,
            &job_handle,
            move |p, _| {
                if st_cb.current_media_gen() != expected_media_gen
                    || st_cb.current_preview_gen() != preview_gen
                {
                    return;
                }
                let scaled = (0.04 + p * 0.90).clamp(0.04, 0.96);
                let pm = (scaled * 1000.0) as u32;
                let prev = last_permille.load(std::sync::atomic::Ordering::Relaxed);
                if pm > prev + 4 {
                    last_permille.store(pm, std::sync::atomic::Ordering::Relaxed);
                    let _ = app_cb.emit(
                        "preview-progress",
                        PreviewProgressEvent {
                            preset,
                            start_sec: clamped_start,
                            duration_sec: clamped_dur,
                            progress: scaled,
                        },
                    );
                }
            },
        )?;

        // Drop stale result if user switched file or moved bracket while inference ran
        if st.current_media_gen() != expected_media_gen
            || st.current_preview_gen() != preview_gen
        {
            return Err("Cancelled".into());
        }

        let (cleaned_padded, out_sr, _) = dsp::read_wav_f32(&slice_out.0)?;

        // Trim context padding back to the exact requested preview window
        let trim_lead = (((clamped_start - pad_start) * out_sr as f64).round() as usize)
            .min(cleaned_padded.len())
            .min(padded_orig.len());
        let target_len = ((clamped_dur * out_sr as f64).round() as usize)
            .min(cleaned_padded.len().saturating_sub(trim_lead))
            .min(padded_orig.len().saturating_sub(trim_lead));

        let orig_trim = padded_orig[trim_lead..trim_lead + target_len].to_vec();
        let clean_trim = cleaned_padded[trim_lead..trim_lead + target_len].to_vec();
        let common_len = orig_trim.len().min(clean_trim.len());

        let phase_coherent = preset != Preset::Rescue;
        let lag_samples = if phase_coherent {
            dsp::estimate_lag_samples(&orig_trim, &clean_trim, 24)
        } else {
            dsp::estimate_envelope_lag_samples(&orig_trim, &clean_trim, out_sr, 40)
        };

        let orig_aligned = if lag_samples != 0 {
            dsp::align_signal(&orig_trim, lag_samples, common_len)
        } else {
            orig_trim.clone()
        };

        let noise_samples = dsp::compute_noise_residual(&orig_trim, &clean_trim, lag_samples);
        let gain_match_db = dsp::compute_speech_gated_gain_db(&orig_aligned, &clean_trim, out_sr);
        let clean_gain_lin = 10f32.powf(gain_match_db / 20.0);

        // For Full Rescue (Sidon), precompute a single STFT original-phase buffer so dragging Strength 0..99%
        // runs sample-by-sample in real time with zero comb-filtering or phase warping.
        let blend_clean = if !phase_coherent {
            let clean_matched: Vec<f32> = clean_trim.iter().map(|&s| s * clean_gain_lin).collect();
            Some(Arc::new(dsp::stft_magnitude_with_orig_phase(
                &orig_aligned,
                &clean_matched,
            )))
        } else {
            None
        };

        let mut full_clean_bars = session.info.waveform_orig.clone();
        let mut full_noise_bars = vec![0.0_f32; WAVEFORM_BARS];
        let b0 = ((clamped_start / session.info.duration_sec.max(0.001)) * WAVEFORM_BARS as f64)
            .floor() as usize;
        let b1 = (((clamped_start + clamped_dur) / session.info.duration_sec.max(0.001))
            * WAVEFORM_BARS as f64)
            .ceil() as usize;
        let b0 = b0.min(WAVEFORM_BARS.saturating_sub(1));
        let b1 = b1.clamp(b0 + 1, WAVEFORM_BARS);
        let span = b1 - b0;

        let clean_vis: Vec<f32> = clean_trim
            .iter()
            .map(|s| (s * clean_gain_lin).clamp(-1.0, 1.0))
            .collect();
        let bracket_clean_bars = dsp::compute_peaks(&clean_vis, span);
        let bracket_noise_bars = dsp::compute_peaks(&noise_samples, span);
        for (idx, bar_idx) in (b0..b1).enumerate() {
            full_clean_bars[bar_idx] = bracket_clean_bars[idx];
            full_noise_bars[bar_idx] = bracket_noise_bars[idx];
        }

        let result = PreviewResult {
            preset,
            start_sec: clamped_start,
            duration_sec: clamped_dur,
            waveform_clean: full_clean_bars,
            waveform_noise: full_noise_bars,
            lag_samples,
            gain_match_db,
            backend_used: outcome.backend_used,
            used_cpu_fallback: outcome.used_cpu_fallback,
        };

        // Final generation check + atomic player commit so stale renders can never overwrite newer audio
        if st.current_media_gen() != expected_media_gen
            || st.current_preview_gen() != preview_gen
        {
            return Err("Cancelled".into());
        }

        let orig_arc = Arc::new(orig_aligned);
        let clean_arc = Arc::new(clean_trim);
        let noise_arc = Arc::new(noise_samples);

        let applied = st.player.load_buffers(
            expected_media_gen,
            preview_gen,
            out_sr,
            clamped_start,
            Arc::clone(&orig_arc),
            Arc::clone(&clean_arc),
            Arc::clone(&noise_arc),
            blend_clean.clone(),
            phase_coherent,
            gain_match_db,
            true,
        );
        if !applied {
            return Err("Cancelled".into());
        }

        st.preview_cache.lock().insert(
            cache_key,
            CachedPreview {
                result: result.clone(),
                orig_samples: orig_arc,
                clean_samples: clean_arc,
                noise_samples: noise_arc,
                blend_samples: blend_clean,
                sample_rate: out_sr,
            },
        );

        Ok(result)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
fn playback_control(
    state: State<'_, Arc<AppState>>,
    action: String,
    value: Option<serde_json::Value>,
) -> Result<PlaybackState, String> {
    let ps = match action.as_str() {
        "play" => state.player.play(),
        "pause" => state.player.pause(),
        "seek" => {
            let sec = value
                .and_then(|v| v.as_f64())
                .ok_or("seek requires numeric seconds")?;
            state.player.seek_timeline_sec(sec)
        }
        "set_mode" => {
            let s = value
                .and_then(|v| v.as_str().map(str::to_string))
                .ok_or("set_mode requires string")?;
            let mode = match s.as_str() {
                "original" => ListenMode::Original,
                "cleaned" => ListenMode::Cleaned,
                "noise" => ListenMode::Noise,
                other => return Err(format!("Unknown listen mode: {other}")),
            };
            state.player.set_mode(mode)
        }
        "set_strength" => {
            let s = value
                .and_then(|v| v.as_f64())
                .ok_or("set_strength requires numeric 0..1")?;
            state.player.set_strength(s as f32)
        }
        "set_loop" => {
            let enabled = value
                .map(|v| v.as_bool().unwrap_or(true))
                .unwrap_or(true);
            state.player.set_loop(enabled)
        }
        other => return Err(format!("Unknown playback action: {other}")),
    };
    Ok(ps)
}

#[tauri::command]
async fn clean_audio(
    app: AppHandle,
    state: State<'_, Arc<AppState>>,
    preset: Preset,
    strength: f32,
    settings: ExportSettings,
    expected_path: Option<String>,
    job_id: Option<u64>,
) -> Result<CleanResult, String> {
    let st = Arc::clone(state.inner());
    tokio::task::spawn_blocking(move || {
        let session = st
            .current_media
            .lock()
            .clone()
            .ok_or_else(|| "No media loaded".to_string())?;

        if let Some(exp) = expected_path.as_deref() {
            let exp_n = media::normalize_os_path(Path::new(exp))
                .to_string_lossy()
                .to_string();
            if !media::paths_equal(&exp_n, &session.info.path) {
                return Err("Queue out of sync — try again".into());
            }
        }

        let models_dir = PathBuf::from(&settings.models_dir);
        let model_path = models::find_model_path(preset, &models_dir)
            .ok_or_else(|| format!("Model for {:?} is not downloaded yet.", preset))?;
        let filler_model_path = if settings.remove_fillers {
            Some(
                models::find_filler_model_path(&models_dir)
                    .ok_or_else(|| "Filler Detector model is not downloaded yet. Download it in Settings.".to_string())?,
            )
        } else {
            None
        };

        let _infer_guard = st.try_begin_inference()?;
        let (rust_job_id, job_handle) = st.start_clean_job();
        let event_job_id = job_id.unwrap_or(rust_job_id);
        st.player.pause();

        let started = Instant::now();
        let id = uuid::Uuid::new_v4();
        let raw_out_wav = TempFileGuard(st.temp_dir.join(format!("clean_raw_{id}.wav")));
        let blended_wav = TempFileGuard(st.temp_dir.join(format!("clean_blend_{id}.wav")));
        let progress_source_path = session.info.path.clone();

        if st.current_clean_job_id() == rust_job_id {
            let _ = app.emit(
                "clean-progress",
                CleanProgressEvent {
                    job_id: event_job_id,
                    progress: 0.02,
                    stage: "Starting".into(),
                    eta_sec: None,
                    source_path: progress_source_path.clone(),
                },
            );
        }

        let hw = st.refresh_hardware_status();
        let app_cb = app.clone();
        let st_cb = Arc::clone(&st);
        let cb_source_path = progress_source_path.clone();
        let t0 = started;
        let last_permille = std::sync::atomic::AtomicU32::new(0);
        let outcome = engine::run_inference(
            preset,
            &model_path,
            &session.working_wav,
            &raw_out_wav.0,
            session.info.duration_sec,
            Some(session.probed.sample_rate),
            &hw,
            &job_handle,
            move |p, _line| {
                if st_cb.current_clean_job_id() != rust_job_id {
                    return;
                }
                let scaled = (0.05 + p * 0.85).clamp(0.05, 0.90);
                let pm = (scaled * 1000.0) as u32;
                let prev = last_permille.load(std::sync::atomic::Ordering::Relaxed);
                if pm <= prev + 4 {
                    return;
                }
                last_permille.store(pm, std::sync::atomic::Ordering::Relaxed);
                let eta = if p > 0.05 {
                    let elapsed = t0.elapsed().as_secs_f64();
                    Some((elapsed / p as f64) * (1.0 - p as f64))
                } else {
                    None
                };
                let _ = app_cb.emit(
                    "clean-progress",
                    CleanProgressEvent {
                        job_id: event_job_id,
                        progress: scaled,
                        stage: "Cleaning".into(),
                        eta_sec: eta,
                        source_path: cb_source_path.clone(),
                    },
                );
            },
        )?;

        if job_handle.cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return Err("Cancelled".into());
        }

        if st.current_clean_job_id() == rust_job_id {
            let _ = app.emit(
                "clean-progress",
                CleanProgressEvent {
                    job_id: event_job_id,
                    progress: 0.92,
                    stage: "Finalizing".into(),
                    eta_sec: None,
                    source_path: progress_source_path.clone(),
                },
            );
        }

        let clamped_strength = if strength.is_finite() {
            strength.clamp(0.0, 1.0)
        } else {
            1.0
        };

        // Fully streaming finalize path: zero full-file sample Vecs in RAM (drops 2h podcast peak from ~5.5 GB to ~12 MB)
        let base_wav_path: &Path = if clamped_strength >= 0.999 {
            &raw_out_wav.0
        } else if clamped_strength <= 0.001 {
            &session.working_wav
        } else {
            if preset != Preset::Rescue {
                dsp::blend_wav_phase_coherent_streaming(
                    &session.working_wav,
                    &raw_out_wav.0,
                    &blended_wav.0,
                    clamped_strength,
                    Some(&job_handle.cancel),
                )?;
            } else {
                dsp::blend_wav_spectral_streaming(
                    &session.working_wav,
                    &raw_out_wav.0,
                    &blended_wav.0,
                    clamped_strength,
                    Some(&job_handle.cancel),
                )?;
            }
            if job_handle.cancel.load(std::sync::atomic::Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
            &blended_wav.0
        };

        let filler_wav = TempFileGuard(st.temp_dir.join(format!("clean_filler_{id}.wav")));
        let mut fillers_removed = 0u32;
        let mut pauses_tightened = 0u32;
        let mut time_saved_sec = 0.0_f64;
        let mut final_duration_sec = session.info.duration_sec;
        let mut video_keep_segments: Option<Vec<(f64, f64)>> = None;

        let export_wav_path: &Path = if let Some(ref fm_path) = filler_model_path {
            if st.current_clean_job_id() == rust_job_id {
                let _ = app.emit(
                    "clean-progress",
                    CleanProgressEvent {
                        job_id: event_job_id,
                        progress: 0.92,
                        stage: "Removing fillers".into(),
                        eta_sec: None,
                        source_path: progress_source_path.clone(),
                    },
                );
            }
            let app_f = app.clone();
            let st_f = Arc::clone(&st);
            let src_f = progress_source_path.clone();
            let outcome_f = filler::process_wav_file(
                base_wav_path,
                &filler_wav.0,
                fm_path,
                settings.filler_mode,
                settings.filler_sensitivity,
                settings.tighten_pauses,
                &st.temp_dir,
                Some(&job_handle),
                move |p| {
                    if st_f.current_clean_job_id() == rust_job_id {
                        let _ = app_f.emit(
                            "clean-progress",
                            CleanProgressEvent {
                                job_id: event_job_id,
                                progress: (0.92 + p * 0.05).clamp(0.92, 0.97),
                                stage: "Removing fillers".into(),
                                eta_sec: None,
                                source_path: src_f.clone(),
                            },
                        );
                    }
                },
            )?;
            fillers_removed = outcome_f.fillers_removed;
            pauses_tightened = outcome_f.pauses_tightened;
            time_saved_sec = outcome_f.time_saved_sec;
            final_duration_sec = outcome_f.output_duration_sec;
            video_keep_segments = outcome_f.keep_segments_sec;
            &filler_wav.0
        } else {
            base_wav_path
        };

        if job_handle.cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return Err("Cancelled".into());
        }

        let (waveform_clean, _, _, _) = dsp::compute_peaks_from_wav(export_wav_path, WAVEFORM_BARS)?;

        if video_keep_segments.is_some() && session.info.is_video && !settings.wav_only {
            if st.current_clean_job_id() == rust_job_id {
                let _ = app.emit(
                    "clean-progress",
                    CleanProgressEvent {
                        job_id: event_job_id,
                        progress: 0.97,
                        stage: "Cutting video".into(),
                        eta_sec: None,
                        source_path: progress_source_path.clone(),
                    },
                );
            }
        }

        let source_path = PathBuf::from(&session.info.path);
        let out_path = media::resolve_output_path(&source_path, &settings, session.info.is_video)?;
        let final_path = media::export_final_media(
            &source_path,
            export_wav_path,
            &session.probed,
            &settings,
            &out_path,
            video_keep_segments.as_deref(),
            Some(&job_handle),
        )?;

        if st.current_clean_job_id() == rust_job_id {
            let _ = app.emit(
                "clean-progress",
                CleanProgressEvent {
                    job_id: event_job_id,
                    progress: 1.0,
                    stage: "Done".into(),
                    eta_sec: Some(0.0),
                    source_path: progress_source_path,
                },
            );
        }

        let file_name = final_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("cleaned")
            .to_string();
        let extension = final_path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("wav")
            .to_string();

        *st.last_cleaned_output.lock() = Some(final_path.clone());
        st.push_log(format!(
            "Cleaned {} -> {} ({}ms, {})",
            session.info.file_name,
            final_path.display(),
            started.elapsed().as_millis(),
            outcome.backend_used
        ));

        Ok(CleanResult {
            output_path: final_path.to_string_lossy().to_string(),
            file_name,
            extension,
            duration_sec: final_duration_sec,
            preset,
            backend_used: outcome.backend_used,
            elapsed_ms: started.elapsed().as_millis() as u64,
            waveform_clean,
            fillers_removed,
            pauses_tightened,
            time_saved_sec,
        })
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
fn cancel_active_job(state: State<'_, Arc<AppState>>) {
    state.cancel_all_jobs();
    state.push_log("Cancelled active job");
}

#[tauri::command]
fn get_drag_icon_path(state: State<'_, Arc<AppState>>) -> Result<String, String> {
    let icon_path = state.temp_dir.join("drag-icon.png");
    if !icon_path.exists() {
        const ICON_BYTES: &[u8] = include_bytes!("../icons/32x32.png");
        std::fs::write(&icon_path, ICON_BYTES).map_err(|e| e.to_string())?;
    }
    Ok(media::normalize_os_path(&icon_path)
        .to_string_lossy()
        .to_string())
}

#[tauri::command]
async fn scan_media_paths(paths: Vec<String>) -> Result<ScanResult, String> {
    tokio::task::spawn_blocking(move || {
        let inputs: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
        media::scan_paths(&inputs)
    })
    .await
    .map_err(|e| e.to_string())
}

/// Fire-and-forget: enqueues media paths into the shared bounded probe pool (max 3 concurrent `ffprobe` workers).
/// Passing `reset = true` advances the probe generation and drops any pending/in-flight probes from a prior queue.
#[tauri::command]
fn probe_media_paths(
    app: AppHandle,
    state: State<'_, Arc<AppState>>,
    paths: Vec<String>,
    reset: Option<bool>,
) {
    let do_reset = reset.unwrap_or(false);
    if paths.is_empty() && !do_reset {
        return;
    }
    state.probe_pool.enqueue(app, paths, do_reset);
}

fn copy_files_to_clipboard_sync(temp_dir: &Path, paths: Vec<String>) -> Result<(), String> {
    if paths.is_empty() {
        return Err("No files to copy".into());
    }
    let mut clean_paths = Vec::with_capacity(paths.len());
    for raw in paths {
        let p = media::normalize_os_path(Path::new(&raw));
        if !p.exists() {
            return Err(format!("Output file no longer exists: {}", p.display()));
        }
        clean_paths.push(p.to_string_lossy().to_string());
    }

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let list_file = TempFileGuard(temp_dir.join(format!("clip_{}.txt", uuid::Uuid::new_v4())));
        std::fs::write(&list_file.0, clean_paths.join("\r\n")).map_err(|e| e.to_string())?;
        let escaped = list_file.0.to_string_lossy().replace('\'', "''");
        let ps = format!(
            "Add-Type -AssemblyName System.Windows.Forms; $c = New-Object System.Collections.Specialized.StringCollection; Get-Content -LiteralPath '{}' -Encoding UTF8 | Where-Object {{ $_ -ne '' }} | ForEach-Object {{ [void]$c.Add($_) }}; [System.Windows.Forms.Clipboard]::SetFileDropList($c)",
            escaped
        );
        let out = std::process::Command::new("powershell")
            .args(["-NoProfile", "-STA", "-Command", &ps])
            .creation_flags(0x08000000)
            .output()
            .map_err(|e| e.to_string())?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).into_owned());
        }
        Ok(())
    }
    #[cfg(target_os = "macos")]
    {
        let _ = temp_dir;
        let json_paths = serde_json::to_string(&clean_paths).map_err(|e| e.to_string())?;
        let script = "function run(argv) { ObjC.import('AppKit'); var paths = JSON.parse(argv[0]); var pb = $.NSPasteboard.generalPasteboard; pb.clearContents; pb.writeObjects($(paths.map(function(p) { return $.NSURL.fileURLWithPath(p); }))); }";
        let out = std::process::Command::new("osascript")
            .args(["-l", "JavaScript", "-e", script, &json_paths])
            .output()
            .map_err(|e| e.to_string())?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).into_owned());
        }
        Ok(())
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        let _ = (temp_dir, clean_paths);
        Err("File clipboard copy is supported on Windows and macOS".into())
    }
}

#[tauri::command]
async fn copy_files_to_clipboard(
    state: State<'_, Arc<AppState>>,
    paths: Vec<String>,
) -> Result<(), String> {
    let temp_dir = state.temp_dir.clone();
    tokio::task::spawn_blocking(move || copy_files_to_clipboard_sync(&temp_dir, paths))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn copy_file_to_clipboard(
    state: State<'_, Arc<AppState>>,
    path: String,
) -> Result<(), String> {
    copy_files_to_clipboard(state, vec![path]).await
}

#[tauri::command]
async fn export_files_to_folder(
    paths: Vec<String>,
    dest_dir: String,
) -> Result<Vec<String>, String> {
    tokio::task::spawn_blocking(move || {
        let dest = media::normalize_os_path(Path::new(&dest_dir));
        std::fs::create_dir_all(&dest).map_err(|e| format!("Couldn't create folder: {e}"))?;
        let total = paths.len();
        let mut saved = Vec::with_capacity(total);
        let fmt_err = |saved_count: usize, file_name: &str, reason: &str| {
            if saved_count > 0 {
                format!("Saved {saved_count} of {total} files before error on {file_name}: {reason}")
            } else {
                format!("Couldn't save {file_name}: {reason}")
            }
        };
        for raw in paths {
            let src = media::normalize_os_path(Path::new(&raw));
            let file_name = src
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("cleaned.wav")
                .to_string();
            if !src.exists() {
                return Err(fmt_err(saved.len(), &file_name, "file not found"));
            }
            let direct = dest.join(&file_name);
            if let (Ok(cs), Ok(cd)) = (std::fs::canonicalize(&src), std::fs::canonicalize(&direct)) {
                if cs == cd {
                    saved.push(src.to_string_lossy().to_string());
                    continue;
                }
            }
            let dst = media::unique_path_in(&dest, &file_name);
            if let (Ok(cs), Ok(cd)) = (std::fs::canonicalize(&src), std::fs::canonicalize(&dst)) {
                if cs == cd {
                    saved.push(dst.to_string_lossy().to_string());
                    continue;
                }
            }
            let tmp = dest.join(format!(
                "{file_name}.audiopolish.{}.tmp",
                uuid::Uuid::new_v4()
            ));
            if let Err(e) = std::fs::copy(&src, &tmp) {
                let _ = std::fs::remove_file(&tmp);
                return Err(fmt_err(saved.len(), &file_name, &e.to_string()));
            }
            if let Err(e) = media::replace_file_atomic(&tmp, &dst) {
                return Err(fmt_err(saved.len(), &file_name, &e));
            }
            saved.push(dst.to_string_lossy().to_string());
        }
        Ok(saved)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn export_save_as(source_path: String, dest_path: String) -> Result<String, String> {
    tokio::task::spawn_blocking(move || {
        let src = media::normalize_os_path(Path::new(&source_path));
        let dst = media::normalize_os_path(Path::new(&dest_path));
        if !src.exists() {
            return Err("Cleaned file not found".into());
        }
        if let (Ok(cs), Ok(cd)) = (std::fs::canonicalize(&src), std::fs::canonicalize(&dst)) {
            if cs == cd {
                return Ok(dst.to_string_lossy().to_string());
            }
        }
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let tmp = dst.with_extension(format!("audiopolish.{}.tmp", uuid::Uuid::new_v4()));
        std::fs::copy(&src, &tmp).map_err(|e| e.to_string())?;
        media::replace_file_atomic(&tmp, &dst)?;
        Ok(dst.to_string_lossy().to_string())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
fn reveal_in_folder(path: String) -> Result<(), String> {
    let p = media::normalize_os_path(Path::new(&path));
    if !p.exists() {
        return Err(format!("File not found: {}", p.display()));
    }
    let clean_path = p.to_string_lossy().to_string();
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        std::process::Command::new("explorer.exe")
            .raw_arg(format!("/select,\"{}\"", clean_path.replace('"', "")))
            .spawn()
            .map_err(|e| e.to_string())?;
        Ok(())
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open")
            .args(["-R", &clean_path])
            .spawn()
            .map_err(|e| e.to_string())?;
        Ok(())
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        if let Some(parent) = p.parent() {
            let _ = std::process::Command::new("xdg-open").arg(parent).spawn();
        }
        Ok(())
    }
}

#[tauri::command]
async fn copy_diagnostics(state: State<'_, Arc<AppState>>) -> Result<String, String> {
    let st = Arc::clone(state.inner());
    tokio::task::spawn_blocking(move || {
        let hw = st.refresh_hardware_status();
        let settings = st.settings.lock().clone();
        let ms = models::list_model_statuses(Path::new(&settings.models_dir));
        let fm = models::get_filler_model_status(Path::new(&settings.models_dir));
        let logs: Vec<String> = st.diagnostics.lock().iter().cloned().collect();
        format!(
            "Audio Polish v0.1.0\nOS: {} ({})\nBackend: {} | GPU: {:?} | Free VRAM: {:?} MB\nNVIDIA: {} | CUDA installed: {} | CUDA active: {} | CUDA removable: {}\naudio.cpp: {} | ffmpeg: {}\ncpal available: {}\nModels: {:?} | Filler: {}\nRecent logs:\n{}",
            std::env::consts::OS,
            std::env::consts::ARCH,
            hw.backend,
            hw.gpu_name,
            hw.free_vram_mb,
            hw.nvidia_detected,
            hw.cuda_installed,
            hw.cuda_active,
            hw.cuda_removable,
            hw.audiocpp_available,
            hw.ffmpeg_available,
            st.player.is_available(),
            ms.iter()
                .map(|m| format!("{}:{}", m.display_name, m.installed))
                .collect::<Vec<_>>(),
            fm.installed,
            logs.join("\n")
        )
    })
    .await
    .map_err(|e| e.to_string())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app_state = Arc::new(AppState::new());
    let player_for_ticker = Arc::clone(&app_state.player);

    tauri::Builder::default()
        .manage(app_state)
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_drag::init())
        .setup(move |app| {
            if let Some(win) = app.get_webview_window("main") {
                let _ = win.unminimize();
                let _ = win.show();
                let _ = win.set_focus();
            }
            let handle = app.handle().clone();
            let player = Arc::clone(&player_for_ticker);
            std::thread::spawn(move || {
                let mut was_playing = false;
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(40));
                    let s = player.state();
                    if s.playing || was_playing {
                        was_playing = s.playing;
                        let _ = handle.emit(
                            "playback-position",
                            serde_json::json!({
                                "position_sec": s.position_sec,
                                "playing": s.playing
                            }),
                        );
                    }
                }
            });
            Ok(())
        })
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::Destroyed = event {
                if let Some(st) = window.try_state::<Arc<AppState>>() {
                    st.cleanup_temp();
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            get_hardware_status,
            install_cuda_accelerator,
            cancel_cuda_install,
            remove_cuda_accelerator,
            get_models_status,
            download_model,
            get_filler_model_status,
            download_filler_model,
            get_settings,
            update_settings,
            load_media,
            load_sample_clip,
            render_preview,
            playback_control,
            clean_audio,
            cancel_active_job,
            get_drag_icon_path,
            scan_media_paths,
            probe_media_paths,
            copy_files_to_clipboard,
            copy_file_to_clipboard,
            export_save_as,
            export_files_to_folder,
            reveal_in_folder,
            copy_diagnostics
        ])
        .run(tauri::generate_context!())
        .expect("error while running Audio Polish");
}
