use crate::dsp;
use crate::engine::ActiveJobHandle;
use crate::media;
use crate::types::{FillerMode, FillerSensitivity};
use ort::{
    environment::Environment,
    session::{builder::GraphOptimizationLevel, Session},
    value::TensorRef,
};
use parking_lot::Mutex;
use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use uuid::Uuid;

pub const MODEL_SR: u32 = 16_000;
pub const FRAME_STRIDE: usize = 320; // 20 ms @ 16 kHz (50 Hz)
pub const FRAME_RATE: f64 = 50.0;
pub const WINDOW_SAMPLES: usize = 160_000; // 10.0 s
pub const CONTEXT_SAMPLES: usize = 32_000; // 2.0 s per side
pub const STEP_SAMPLES: usize = 96_000; // 6.0 s stride
pub const MERGE_GAP_FRAMES: usize = 3; // 60 ms
pub const MIN_SPAN_FRAMES: usize = 4; // 80 ms
pub const RMS_FLOOR_DBFS: f32 = -45.0;

const FILLER_PAD_SEC: f64 = 0.015;
const ROOM_TONE_FADE_SEC: f64 = 0.025;
const ROOM_TONE_OLA_SEC: f64 = 0.035;
const TIGHT_CUT_FADE_SEC: f64 = 0.020;
const PAUSE_TRIGGER_SEC: f64 = 0.70;
const PAUSE_KEEP_SIDE_SEC: f64 = 0.15;
const PAUSE_EDGE_GUARD_SEC: f64 = 0.15;
const MIN_KEEP_SLIVER_SEC: f64 = 0.040;
const MERGE_CUT_GAP_SEC: f64 = 0.060;

#[derive(Debug, Clone, PartialEq)]
pub struct FillerSpan {
    pub start_sec: f64,
    pub end_sec: f64,
    pub class_id: usize,
    pub mean_prob: f32,
}

#[derive(Debug, Clone)]
pub struct FillerProcessOutcome {
    pub fillers_removed: u32,
    pub pauses_tightened: u32,
    pub time_saved_sec: f64,
    pub output_duration_sec: f64,
    /// Present only in TightCut mode when at least one cut occurred; matches output WAV duration exactly.
    pub keep_segments_sec: Option<Vec<(f64, f64)>>,
}

struct TempGuard(PathBuf);
impl Drop for TempGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn get_ort_env() -> Result<&'static Environment, String> {
    static ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
    match ENV.get_or_init(|| {
        let dylib = crate::models::find_onnxruntime_dylib().ok_or_else(|| {
            "ONNX Runtime library (onnxruntime.dll) was not found in resources/bin.".to_string()
        })?;
        ort::init_from(&dylib)
            .map_err(|e| format!("Failed to load ONNX Runtime from {}: {e}", dylib.display()))?
            .with_name("AudioPolish")
            .build()
            .map_err(|e| format!("Failed to initialize ONNX Runtime: {e}"))
    }) {
        Ok(env) => Ok(env),
        Err(e) => Err(e.clone()),
    }
}

fn cached_session_slot() -> &'static Mutex<Option<(PathBuf, Session)>> {
    static SLOT: OnceLock<Mutex<Option<(PathBuf, Session)>>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

fn ensure_session<'a>(
    slot: &'a mut Option<(PathBuf, Session)>,
    model_path: &Path,
) -> Result<&'a mut Session, String> {
    let needs_load = slot
        .as_ref()
        .map_or(true, |(cached_path, _)| cached_path != model_path);
    if needs_load {
        let env = get_ort_env()?;
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 4))
            .unwrap_or(4);
        let session = Session::builder(env)
            .map_err(|e| format!("ONNX session builder failed: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| format!("ONNX optimization level failed: {e}"))?
            .with_intra_threads(threads)
            .map_err(|e| format!("ONNX intra-threads failed: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| format!("Failed to load filler detector model: {e}"))?;
        *slot = Some((model_path.to_path_buf(), session));
    }
    Ok(&mut slot.as_mut().unwrap().1)
}

fn run_chunk(session: &mut Session, chunk: &[f32]) -> Result<Vec<[f32; 4]>, String> {
    let input = TensorRef::from_array_view(([1usize, chunk.len()], chunk))
        .map_err(|e| format!("Failed to create ONNX input tensor: {e}"))?;
    let outputs = session
        .run(ort::inputs!["audio" => input])
        .map_err(|e| format!("Filler detector inference failed: {e}"))?;
    let (shape, data) = outputs["logits"]
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("Failed to read filler detector logits: {e}"))?;
    let dims = shape.as_ref();
    if dims.len() != 3 || dims[2] != 4 {
        return Err(format!("Unexpected filler logits shape: {dims:?}"));
    }
    let frames = dims[1] as usize;
    let mut probs = Vec::with_capacity(frames);
    for f in 0..frames {
        let base = f * 4;
        let l0 = data[base];
        let l1 = data[base + 1];
        let l2 = data[base + 2];
        let l3 = data[base + 3];
        let m = l0.max(l1).max(l2).max(l3);
        let e0 = (l0 - m).exp();
        let e1 = (l1 - m).exp();
        let e2 = (l2 - m).exp();
        let e3 = (l3 - m).exp();
        let sum = (e0 + e1 + e2 + e3).max(1e-12);
        probs.push([e0 / sum, e1 / sum, e2 / sum, e3 / sum]);
    }
    Ok(probs)
}

fn rms_dbfs(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return -120.0;
    }
    let mut acc = 0.0_f64;
    for &s in samples {
        let v = s as f64;
        acc += v * v;
    }
    let mean_sq = acc / samples.len() as f64;
    if mean_sq <= 1e-12 {
        -120.0
    } else {
        (10.0 * mean_sq.log10()) as f32
    }
}

/// Decode 50 Hz frame probabilities into verified filler spans with gap merging,
/// minimum-duration filtering, and `-45 dBFS` RMS silence gating.
pub fn decode_frame_probs(
    frame_probs: &[[f32; 4]],
    samples_16k: &[f32],
    threshold: f32,
) -> Vec<FillerSpan> {
    let n = frame_probs.len();
    if n == 0 {
        return Vec::new();
    }

    let mut active = vec![false; n];
    for (i, p) in frame_probs.iter().enumerate() {
        let p_filler = 1.0 - p[0];
        if p_filler >= threshold {
            active[i] = true;
        }
    }

    // Extract raw runs
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < n {
        if active[i] {
            let start = i;
            while i < n && active[i] {
                i += 1;
            }
            runs.push((start, i));
        } else {
            i += 1;
        }
    }
    if runs.is_empty() {
        return Vec::new();
    }

    // Merge gaps <= MERGE_GAP_FRAMES (60 ms)
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
    for (s, e) in runs {
        if let Some(last) = merged.last_mut() {
            if s.saturating_sub(last.1) <= MERGE_GAP_FRAMES {
                last.1 = e;
                continue;
            }
        }
        merged.push((s, e));
    }

    let dur_sec = samples_16k.len() as f64 / MODEL_SR as f64;
    let mut spans = Vec::new();
    for (s_f, e_f) in merged {
        if e_f.saturating_sub(s_f) < MIN_SPAN_FRAMES {
            continue;
        }
        let s_idx = (s_f * FRAME_STRIDE).min(samples_16k.len());
        let e_idx = (e_f * FRAME_STRIDE).min(samples_16k.len());
        if e_idx <= s_idx {
            continue;
        }
        if rms_dbfs(&samples_16k[s_idx..e_idx]) < RMS_FLOOR_DBFS {
            continue;
        }

        let mut mean_p = 0.0_f32;
        let mut class_sum = [0.0_f32; 4];
        for f in s_f..e_f {
            let p = frame_probs[f];
            mean_p += 1.0 - p[0];
            for c in 1..4 {
                class_sum[c] += p[c];
            }
        }
        let count = (e_f - s_f) as f32;
        mean_p /= count;
        let mut best_c = 1usize;
        for c in 2..4 {
            if class_sum[c] > class_sum[best_c] {
                best_c = c;
            }
        }

        spans.push(FillerSpan {
            start_sec: (s_f as f64 / FRAME_RATE).clamp(0.0, dur_sec),
            end_sec: (e_f as f64 / FRAME_RATE).clamp(0.0, dur_sec),
            class_id: best_c,
            mean_prob: mean_p,
        });
    }
    spans
}

pub fn detect_fillers_16k<F>(
    model_path: &Path,
    samples_16k: &[f32],
    sensitivity: FillerSensitivity,
    cancel: Option<&AtomicBool>,
    mut on_progress: F,
) -> Result<Vec<FillerSpan>, String>
where
    F: FnMut(f32),
{
    let total_samples = samples_16k.len();
    if total_samples < MODEL_SR as usize / 2 {
        return Ok(Vec::new());
    }

    let total_frames = total_samples / FRAME_STRIDE;
    let mut full_probs = vec![[1.0_f32, 0.0, 0.0, 0.0]; total_frames];

    let mut slot = cached_session_slot().lock();
    let session = ensure_session(&mut slot, model_path)?;

    if total_samples <= WINDOW_SAMPLES + CONTEXT_SAMPLES {
        if cancel.map_or(false, |c| c.load(Ordering::Relaxed)) {
            return Err("Cancelled".into());
        }
        let chunk_probs = run_chunk(session, samples_16k)?;
        let copy_len = chunk_probs.len().min(total_frames);
        full_probs[..copy_len].copy_from_slice(&chunk_probs[..copy_len]);
        on_progress(1.0);
    } else {
        let mut center_start = 0usize;
        while center_start < total_samples {
            if cancel.map_or(false, |c| c.load(Ordering::Relaxed)) {
                return Err("Cancelled".into());
            }
            let center_end = (center_start + STEP_SAMPLES).min(total_samples);
            let win_start = center_start.saturating_sub(CONTEXT_SAMPLES);
            let win_end = (center_end + CONTEXT_SAMPLES).min(total_samples);

            // Ensure chunk is at least 0.5s so DistilHuBERT CNN downsampling never underflows
            if win_end - win_start < 8_000 {
                break;
            }
            let chunk = &samples_16k[win_start..win_end];
            let chunk_probs = run_chunk(session, chunk)?;

            let keep_start_rel = (center_start - win_start) / FRAME_STRIDE;
            let keep_end_rel = ((center_end - win_start) / FRAME_STRIDE).min(chunk_probs.len());
            let dst_start = center_start / FRAME_STRIDE;
            for (offset, src_f) in (keep_start_rel..keep_end_rel).enumerate() {
                let dst_f = dst_start + offset;
                if dst_f < total_frames {
                    full_probs[dst_f] = chunk_probs[src_f];
                }
            }

            on_progress((center_end as f32 / total_samples as f32).clamp(0.0, 1.0));
            if center_end >= total_samples {
                break;
            }
            center_start = center_end;
        }
    }

    Ok(decode_frame_probs(
        &full_probs,
        samples_16k,
        sensitivity.threshold(),
    ))
}

struct FrameAnalysis {
    frame_len: usize,
    frame_db: Vec<f32>,
    speech_thr_db: f32,
    room_hi_db: f32,
    room_lo_db: f32,
}

fn percentile_sorted(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return -60.0;
    }
    let idx = ((sorted.len() - 1) as f32 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn analyze_frame_energies(samples: &[f32], sr: u32) -> FrameAnalysis {
    let frame_len = ((sr as f64 * 0.020).round() as usize).max(160);
    let n_frames = samples.len() / frame_len;
    let mut frame_db = Vec::with_capacity(n_frames);
    let mut active_db = Vec::with_capacity(n_frames);

    for f in 0..n_frames {
        let s0 = f * frame_len;
        let db = rms_dbfs(&samples[s0..s0 + frame_len]);
        frame_db.push(db);
        if db > -85.0 {
            active_db.push(db);
        }
    }

    active_db.sort_by(|a, b| a.total_cmp(b));
    let p15 = percentile_sorted(&active_db, 0.15);
    let p90 = percentile_sorted(&active_db, 0.90);
    let speech_thr_db = (p90 - 22.0).clamp(-44.0, -28.0);
    let room_hi_db = (speech_thr_db - 4.0).min(p15 + 8.0);
    let room_lo_db = -80.0;

    FrameAnalysis {
        frame_len,
        frame_db,
        speech_thr_db,
        room_hi_db,
        room_lo_db,
    }
}

fn harvest_room_tone_snippets(
    samples: &[f32],
    sr: u32,
    analysis: &FrameAnalysis,
) -> (Vec<Vec<f32>>, f32) {
    let n_frames = analysis.frame_db.len();
    if n_frames == 0 {
        return (Vec::new(), 1e-4);
    }

    // Mark speech frames and dilate by 150 ms (8 frames) on both sides
    let dilate = 8usize;
    let mut near_speech = vec![false; n_frames];
    for (i, &db) in analysis.frame_db.iter().enumerate() {
        if db >= analysis.speech_thr_db {
            let lo = i.saturating_sub(dilate);
            let hi = (i + dilate + 1).min(n_frames);
            for flag in &mut near_speech[lo..hi] {
                *flag = true;
            }
        }
    }

    // Collect contiguous quiet non-speech runs >= 120 ms (6 frames)
    let min_run_frames = 6usize;
    let mut candidates: Vec<(usize, usize, f32)> = Vec::new();
    let mut i = 0;
    while i < n_frames {
        let ok = !near_speech[i]
            && analysis.frame_db[i] >= analysis.room_lo_db
            && analysis.frame_db[i] <= analysis.room_hi_db;
        if ok {
            let start = i;
            let mut db_sum = 0.0_f32;
            while i < n_frames
                && !near_speech[i]
                && analysis.frame_db[i] >= analysis.room_lo_db
                && analysis.frame_db[i] <= analysis.room_hi_db
            {
                db_sum += analysis.frame_db[i];
                i += 1;
            }
            if i - start >= min_run_frames {
                let mean_db = db_sum / (i - start) as f32;
                candidates.push((start, i, mean_db));
            }
        } else {
            i += 1;
        }
    }

    // Discard the loudest 15% of runs when we have plenty so transient rustles/bumps don't get reused
    if candidates.len() >= 6 {
        candidates.sort_by(|a, b| a.2.total_cmp(&b.2));
        let keep = ((candidates.len() as f32) * 0.85).ceil() as usize;
        candidates.truncate(keep.max(3));
    }

    let max_pool_samples = (sr as usize) * 12;
    let mut collected = 0usize;
    let mut snippets: Vec<Vec<f32>> = Vec::new();
    let mut sq_sum = 0.0_f64;

    for (sf, ef, _) in candidates {
        if collected >= max_pool_samples {
            break;
        }
        let s0 = sf * analysis.frame_len;
        let s1 = (ef * analysis.frame_len).min(samples.len());
        let take = (s1 - s0).min(max_pool_samples - collected);
        if take < (sr as usize / 10) {
            continue;
        }
        let slice = &samples[s0..s0 + take];
        for &x in slice {
            let v = x as f64;
            sq_sum += v * v;
        }
        snippets.push(slice.to_vec());
        collected += take;
    }

    let pool_rms = if collected > 0 {
        (sq_sum / collected as f64).sqrt().max(1e-5) as f32
    } else {
        1e-4
    };
    (snippets, pool_rms)
}

fn synth_room_tone_bed(
    snippets: &[Vec<f32>],
    pool_rms: f32,
    target_len: usize,
    target_rms: f32,
    ola_samples: usize,
    seed: u64,
) -> Vec<f32> {
    if target_len == 0 {
        return Vec::new();
    }

    // Warm low-passed fallback noise if the recording had zero quiet non-speech pauses
    if snippets.is_empty() {
        let mut state = seed.wrapping_add(0x9E3779B97F4A7C15);
        let mut out = vec![0.0_f32; target_len];
        let mut lp = 0.0_f32;
        let mut sq = 0.0_f64;
        for sample in &mut out {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f32 / (u32::MAX as f32)) * 2.0 - 1.0;
            lp = 0.85 * lp + 0.15 * u;
            *sample = lp;
            sq += (lp as f64) * (lp as f64);
        }
        let cur_rms = (sq / target_len as f64).sqrt().max(1e-6) as f32;
        let gain = (target_rms.min(0.002) / cur_rms).min(1.0);
        for s in &mut out {
            *s *= gain;
        }
        return out;
    }

    let mut out = vec![0.0_f32; target_len];
    let mut written = 0usize;
    let mut rng = seed.wrapping_add(0xD1B54A32D192ED03);
    let mut reverse = false;

    while written < target_len {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let idx = ((rng >> 32) as usize) % snippets.len();
        let clip = &snippets[idx];
        let clip_len = clip.len();
        if clip_len == 0 {
            break;
        }

        let take = clip_len.min(target_len - written + ola_samples);
        let start_off = if clip_len > take {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 32) as usize) % (clip_len - take + 1)
        } else {
            0
        };

        let sample_at = |k: usize| -> f32 {
            if reverse {
                clip[start_off + take - 1 - k]
            } else {
                clip[start_off + k]
            }
        };

        if written == 0 {
            let copy_n = take.min(target_len);
            for k in 0..copy_n {
                out[k] = sample_at(k);
            }
            written = copy_n;
        } else {
            let fade = ola_samples.min(written).min(take / 2).max(1);
            let start_dst = written - fade;
            for k in 0..fade {
                let t = (k as f32 + 0.5) / fade as f32;
                let w_in = 0.5 - 0.5 * (PI * t).cos();
                let w_out = 1.0 - w_in;
                out[start_dst + k] = out[start_dst + k] * w_out + sample_at(k) * w_in;
            }
            let rem = (take - fade).min(target_len - written);
            for k in 0..rem {
                out[written + k] = sample_at(fade + k);
            }
            written += rem;
        }
        reverse = !reverse;
    }

    let gain = (target_rms / pool_rms.max(1e-5)).clamp(0.45, 1.45);
    for s in &mut out {
        *s = (*s * gain).clamp(-0.98, 0.98);
    }
    out
}

fn normalize_and_merge_spans(
    spans: &[(usize, usize)],
    total_len: usize,
    merge_gap: usize,
) -> Vec<(usize, usize)> {
    let mut items: Vec<(usize, usize)> = spans
        .iter()
        .filter_map(|&(s, e)| {
            let cs = s.min(total_len);
            let ce = e.min(total_len);
            if ce > cs {
                Some((cs, ce))
            } else {
                None
            }
        })
        .collect();
    items.sort_by_key(|&(s, _)| s);

    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(items.len());
    for (s, e) in items {
        if let Some(last) = merged.last_mut() {
            if s <= last.1.saturating_add(merge_gap) {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    merged
}

/// Mode 1 (Keep Timing): Replaces each detected filler span in-place with level-matched,
/// overlap-added natural room tone harvested from the same recording. Preserves exact sample count.
pub fn apply_room_tone_fill(samples: &[f32], sr: u32, fillers: &[FillerSpan]) -> (Vec<f32>, u32) {
    let mut out = samples.to_vec();
    if fillers.is_empty() || samples.is_empty() {
        return (out, 0);
    }

    let analysis = analyze_frame_energies(samples, sr);
    let (snippets, pool_rms) = harvest_room_tone_snippets(samples, sr, &analysis);
    let pad = (FILLER_PAD_SEC * sr as f64).round() as usize;
    let fade = ((ROOM_TONE_FADE_SEC * sr as f64).round() as usize).max(16);
    let ola = ((ROOM_TONE_OLA_SEC * sr as f64).round() as usize).max(32);
    let edge_win = ((0.040 * sr as f64).round() as usize).max(64);
    let room_hi_lin = 10f32.powf((analysis.room_hi_db + 6.0) / 20.0);

    let raw_spans: Vec<(usize, usize)> = fillers
        .iter()
        .map(|f| {
            let s = ((f.start_sec * sr as f64).round() as usize).saturating_sub(pad);
            let e = ((f.end_sec * sr as f64).round() as usize)
                .saturating_add(pad)
                .min(samples.len());
            (s, e)
        })
        .collect();
    let merged = normalize_and_merge_spans(&raw_spans, samples.len(), fade);

    for (idx, &(s0, s1)) in merged.iter().enumerate() {
        let span_len = s1.saturating_sub(s0);
        if span_len < 16 {
            continue;
        }

        // Estimate local edge floor from immediate neighbors (ignoring high-energy speech edges)
        let mut edge_rms_vals = Vec::new();
        if s0 >= edge_win {
            let r = 10f32.powf(rms_dbfs(&samples[s0 - edge_win..s0]) / 20.0);
            if r <= room_hi_lin {
                edge_rms_vals.push(r);
            }
        }
        if s1 + edge_win <= samples.len() {
            let r = 10f32.powf(rms_dbfs(&samples[s1..s1 + edge_win]) / 20.0);
            if r <= room_hi_lin {
                edge_rms_vals.push(r);
            }
        }
        let target_rms = if !edge_rms_vals.is_empty() {
            let avg = edge_rms_vals.iter().sum::<f32>() / edge_rms_vals.len() as f32;
            avg.clamp(pool_rms * 0.5, pool_rms * 1.4)
        } else {
            pool_rms
        };

        let bed = synth_room_tone_bed(
            &snippets,
            pool_rms,
            span_len,
            target_rms,
            ola,
            (idx as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15) ^ (s0 as u64),
        );

        let f_len = fade.min(span_len / 2);
        for k in 0..span_len {
            let w_bed = if k < f_len {
                let t = (k as f32 + 0.5) / f_len as f32;
                0.5 - 0.5 * (PI * t).cos()
            } else if k >= span_len - f_len {
                let t = ((span_len - 1 - k) as f32 + 0.5) / f_len as f32;
                0.5 - 0.5 * (PI * t).cos()
            } else {
                1.0
            };
            out[s0 + k] = out[s0 + k] * (1.0 - w_bed) + bed[k] * w_bed;
        }
    }

    (out, fillers.len() as u32)
}

/// Mode 2 (Tight Cut): Splices out filler spans and (optionally) trims long pauses (> 0.70 s -> 0.30 s)
/// using centered 20 ms cosine crossfades so total audio length equals the exact sum of keep segments
/// (0.0 ms cumulative A/V drift on video exports).
pub fn apply_tight_cut(
    samples: &[f32],
    sr: u32,
    fillers: &[FillerSpan],
    tighten_pauses: bool,
) -> (Vec<f32>, Vec<(f64, f64)>, u32, u32) {
    let total = samples.len();
    if total == 0 {
        return (Vec::new(), Vec::new(), 0, 0);
    }

    let pad = (FILLER_PAD_SEC * sr as f64).round() as usize;
    let mut cuts: Vec<(usize, usize)> = fillers
        .iter()
        .map(|f| {
            let s = ((f.start_sec * sr as f64).round() as usize).saturating_sub(pad);
            let e = ((f.end_sec * sr as f64).round() as usize)
                .saturating_add(pad)
                .min(total);
            (s, e)
        })
        .collect();

    let mut pauses_tightened = 0u32;
    if tighten_pauses {
        let analysis = analyze_frame_energies(samples, sr);
        let n_frames = analysis.frame_db.len();
        let edge_guard = (PAUSE_EDGE_GUARD_SEC * sr as f64).round() as usize;
        let trigger_samples = (PAUSE_TRIGGER_SEC * sr as f64).round() as usize;
        let keep_side = (PAUSE_KEEP_SIDE_SEC * sr as f64).round() as usize;

        let mut i = 0;
        while i < n_frames {
            if analysis.frame_db[i] < analysis.speech_thr_db {
                let sf = i;
                while i < n_frames && analysis.frame_db[i] < analysis.speech_thr_db {
                    i += 1;
                }
                let p0 = sf * analysis.frame_len;
                let p1 = (i * analysis.frame_len).min(total);
                if p0 >= edge_guard
                    && p1 + edge_guard <= total
                    && p1.saturating_sub(p0) > trigger_samples
                {
                    let cut_s = p0 + keep_side;
                    let cut_e = p1.saturating_sub(keep_side);
                    if cut_e > cut_s {
                        cuts.push((cut_s, cut_e));
                        pauses_tightened += 1;
                    }
                }
            } else {
                i += 1;
            }
        }
    }

    if cuts.is_empty() {
        return (samples.to_vec(), Vec::new(), 0, 0);
    }

    let merge_gap = (MERGE_CUT_GAP_SEC * sr as f64).round() as usize;
    let merged_cuts = normalize_and_merge_spans(&cuts, total, merge_gap);
    if merged_cuts.is_empty() {
        return (samples.to_vec(), Vec::new(), 0, 0);
    }

    // Invert merged cuts into keep segments, dropping ultra-tiny keep slivers between cuts
    let min_sliver = (MIN_KEEP_SLIVER_SEC * sr as f64).round() as usize;
    let mut keeps: Vec<(usize, usize)> = Vec::new();
    let mut cursor = 0usize;
    for (cs, ce) in merged_cuts {
        if cs > cursor {
            if cs - cursor >= min_sliver || cursor == 0 {
                keeps.push((cursor, cs));
            }
        }
        cursor = cursor.max(ce);
    }
    if cursor < total && (total - cursor >= min_sliver || keeps.is_empty()) {
        keeps.push((cursor, total));
    }

    if keeps.is_empty() {
        return (samples.to_vec(), Vec::new(), 0, 0);
    }

    let out_len: usize = keeps.iter().map(|&(s, e)| e - s).sum();
    let mut out = Vec::with_capacity(out_len);
    let mut seam_positions = Vec::with_capacity(keeps.len().saturating_sub(1));

    for (idx, &(s, e)) in keeps.iter().enumerate() {
        if idx > 0 {
            seam_positions.push(out.len());
        }
        out.extend_from_slice(&samples[s..e]);
    }

    // Apply centered raised-cosine crossfades across every splice seam without changing total length
    let max_half = ((TIGHT_CUT_FADE_SEC * sr as f64).round() as usize / 2).max(8);
    for (seam_idx, &pos) in seam_positions.iter().enumerate() {
        let (prev_s, prev_e) = keeps[seam_idx];
        let (next_s, next_e) = keeps[seam_idx + 1];
        let half = max_half
            .min((prev_e - prev_s) / 2)
            .min((next_e - next_s) / 2);
        if half == 0 {
            continue;
        }
        let fade_len = 2 * half;
        let out_start = pos - half;
        for k in 0..fade_len {
            let t = (k as f32 + 0.5) / fade_len as f32;
            let w_in = 0.5 - 0.5 * (PI * t).cos();
            let w_out = 1.0 - w_in;
            let p_idx = (prev_e as isize - half as isize + k as isize)
                .clamp(0, (total - 1) as isize) as usize;
            let n_idx = (next_s as isize - half as isize + k as isize)
                .clamp(0, (total - 1) as isize) as usize;
            out[out_start + k] = samples[p_idx] * w_out + samples[n_idx] * w_in;
        }
    }

    let keep_sec: Vec<(f64, f64)> = keeps
        .into_iter()
        .map(|(s, e)| (s as f64 / sr as f64, e as f64 / sr as f64))
        .collect();

    (out, keep_sec, fillers.len() as u32, pauses_tightened)
}

/// Run the full filler-removal pass on a cleaned mono WAV file, writing the processed result to `output_wav`.
pub fn process_wav_file<F>(
    input_wav: &Path,
    output_wav: &Path,
    model_path: &Path,
    mode: FillerMode,
    sensitivity: FillerSensitivity,
    tighten_pauses: bool,
    temp_dir: &Path,
    job: Option<&ActiveJobHandle>,
    mut on_progress: F,
) -> Result<FillerProcessOutcome, String>
where
    F: FnMut(f32),
{
    let cancel = job.map(|j| j.cancel.as_ref());
    if cancel.map_or(false, |c| c.load(Ordering::Relaxed)) {
        return Err("Cancelled".into());
    }

    // Resample to 16 kHz mono for DistilHuBERT ONNX inference via FFmpeg soxr
    let wav_16k = TempGuard(temp_dir.join(format!("filler_16k_{}.wav", Uuid::new_v4())));
    media::resample_wav_soxr(input_wav, &wav_16k.0, MODEL_SR, job)?;
    let (samples_16k, _, _) = dsp::read_wav_f32(&wav_16k.0)?;
    drop(wav_16k);
    on_progress(0.10);

    let fillers = detect_fillers_16k(model_path, &samples_16k, sensitivity, cancel, |p| {
        on_progress(0.10 + p * 0.70);
    })?;
    drop(samples_16k);

    if cancel.map_or(false, |c| c.load(Ordering::Relaxed)) {
        return Err("Cancelled".into());
    }

    let (samples, sr, channels) = dsp::read_wav_f32(input_wav)?;
    let orig_dur = samples.len() as f64 / sr.max(1) as f64;

    if fillers.is_empty() && !(mode == FillerMode::TightCut && tighten_pauses) {
        std::fs::copy(input_wav, output_wav).map_err(|e| e.to_string())?;
        on_progress(1.0);
        return Ok(FillerProcessOutcome {
            fillers_removed: 0,
            pauses_tightened: 0,
            time_saved_sec: 0.0,
            output_duration_sec: orig_dur,
            keep_segments_sec: None,
        });
    }

    match mode {
        FillerMode::KeepTiming => {
            let (out_samples, removed) = apply_room_tone_fill(&samples, sr, &fillers);
            dsp::write_wav_f32(output_wav, &out_samples, sr, channels)?;
            on_progress(1.0);
            Ok(FillerProcessOutcome {
                fillers_removed: removed,
                pauses_tightened: 0,
                time_saved_sec: 0.0,
                output_duration_sec: orig_dur,
                keep_segments_sec: None,
            })
        }
        FillerMode::TightCut => {
            let (out_samples, keep_sec, removed, pauses) =
                apply_tight_cut(&samples, sr, &fillers, tighten_pauses);
            let out_dur = out_samples.len() as f64 / sr.max(1) as f64;
            let saved = (orig_dur - out_dur).max(0.0);
            dsp::write_wav_f32(output_wav, &out_samples, sr, channels)?;
            on_progress(1.0);
            Ok(FillerProcessOutcome {
                fillers_removed: removed,
                pauses_tightened: pauses,
                time_saved_sec: saved,
                output_duration_sec: out_dur,
                keep_segments_sec: if keep_sec.is_empty() || saved < 0.01 {
                    None
                } else {
                    Some(keep_sec)
                },
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_merges_gaps_filters_short_and_gates_silence() {
        // 100 frames = 2.0 s @ 16 kHz (32,000 samples)
        let mut probs = vec![[0.99, 0.005, 0.003, 0.002]; 100];
        let mut audio = vec![0.0_f32; 100 * FRAME_STRIDE];

        // Real loud filler at frames 10..20 with a 2-frame (40ms) dip inside -> should merge to 10..20
        for f in [10, 11, 12, 13, 16, 17, 18, 19] {
            probs[f] = [0.04, 0.92, 0.02, 0.02];
        }
        for s in (10 * FRAME_STRIDE)..(20 * FRAME_STRIDE) {
            audio[s] = 0.1 * ((s as f32) * 0.05).sin();
        }

        // Short 2-frame blip (40 ms < 80 ms) -> should be discarded
        for f in 40..42 {
            probs[f] = [0.02, 0.02, 0.94, 0.02];
        }
        for s in (40 * FRAME_STRIDE)..(42 * FRAME_STRIDE) {
            audio[s] = 0.1;
        }

        // Silent false positive at frames 60..75 (-60 dBFS < -45 dBFS) -> should be gated out
        for f in 60..75 {
            probs[f] = [0.03, 0.95, 0.01, 0.01];
        }
        for s in (60 * FRAME_STRIDE)..(75 * FRAME_STRIDE) {
            audio[s] = 0.0005;
        }

        let spans = decode_frame_probs(&probs, &audio, 0.90);
        assert_eq!(spans.len(), 1);
        assert!((spans[0].start_sec - 0.20).abs() < 1e-6);
        assert!((spans[0].end_sec - 0.40).abs() < 1e-6);
        assert_eq!(spans[0].class_id, 1);
    }

    #[test]
    fn room_tone_fill_preserves_exact_length_and_attenuates_filler() {
        let sr = 48_000u32;
        let total = sr as usize * 4; // 4 seconds
        let mut audio = vec![0.0_f32; total];
        // Quiet room tone across whole clip (-52 dBFS)
        let mut rng = 12345u64;
        for s in &mut audio {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((rng >> 33) as f32 / (u32::MAX as f32)) * 2.0 - 1.0;
            *s = u * 0.0025;
        }
        // Speech bursts at 0.2..0.8s and 2.5..3.5s, filler burst at 1.4..1.7s
        for &(a, b) in &[(0.2, 0.8), (1.4, 1.7), (2.5, 3.5)] {
            let s0 = (a * sr as f64) as usize;
            let s1 = (b * sr as f64) as usize;
            for i in s0..s1 {
                audio[i] += 0.20 * ((i as f32) * 0.03).sin();
            }
        }

        let filler = FillerSpan {
            start_sec: 1.4,
            end_sec: 1.7,
            class_id: 2,
            mean_prob: 0.96,
        };
        let (out, removed) = apply_room_tone_fill(&audio, sr, &[filler]);
        assert_eq!(removed, 1);
        assert_eq!(out.len(), audio.len());

        let s0 = (1.45 * sr as f64) as usize;
        let s1 = (1.65 * sr as f64) as usize;
        let before_db = rms_dbfs(&audio[s0..s1]);
        let after_db = rms_dbfs(&out[s0..s1]);
        assert!(before_db > -20.0);
        assert!(after_db < -40.0, "expected attenuated room tone, got {after_db} dB");
    }

    #[test]
    fn tight_cut_and_pause_tightening_maintain_zero_av_drift() {
        let sr = 48_000u32;
        let total = sr as usize * 5; // 5 seconds
        let mut audio = vec![0.001_f32; total];
        // Speech at 0.2..1.0s, long silence 1.0..2.6s (1.6s pause), speech 2.6..4.6s
        for &(a, b) in &[(0.2, 1.0), (2.6, 4.6)] {
            for i in ((a * sr as f64) as usize)..((b * sr as f64) as usize) {
                audio[i] = 0.18 * ((i as f32) * 0.02).sin();
            }
        }

        let filler = FillerSpan {
            start_sec: 3.2,
            end_sec: 3.5,
            class_id: 1,
            mean_prob: 0.95,
        };
        let (out, keep_sec, removed, pauses) = apply_tight_cut(&audio, sr, &[filler], true);
        assert_eq!(removed, 1);
        assert_eq!(pauses, 1);
        assert!(out.len() < audio.len());

        // Output duration must equal sum of keep_sec intervals to within 1 sample (0.0 ms drift)
        let keep_total_sec: f64 = keep_sec.iter().map(|(s, e)| e - s).sum();
        let out_dur_sec = out.len() as f64 / sr as f64;
        assert!(
            (keep_total_sec - out_dur_sec).abs() < 1e-4,
            "A/V drift mismatch: keep={keep_total_sec:.6} vs out={out_dur_sec:.6}"
        );
    }

    #[test]
    #[ignore]
    fn live_e2e_onnx_and_video_tight_cut() {
        let models_dir = dirs::data_local_dir()
            .unwrap()
            .join("AudioPolish")
            .join("models");
        let model_path = crate::models::find_filler_model_path(&models_dir)
            .expect("filler_detector_int8.onnx must be installed");
        let dylib_path = crate::models::find_onnxruntime_dylib()
            .expect("onnxruntime.dll must be staged in resources/bin");
        println!("Using ORT dylib: {}", dylib_path.display());
        println!("Using filler model: {}", model_path.display());

        let tmp = std::env::temp_dir().join(format!("ap_filler_e2e_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).unwrap();

        // 1. Real ONNX inference + KeepTiming on sample.wav
        let sample_wav = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("resources/sample.wav");
        let keep_out = tmp.join("sample_keep.wav");
        let t0 = std::time::Instant::now();
        let keep_res = process_wav_file(
            &sample_wav,
            &keep_out,
            &model_path,
            FillerMode::KeepTiming,
            FillerSensitivity::Safe,
            false,
            &tmp,
            None,
            |_| {},
        )
        .expect("KeepTiming ONNX inference failed");
        println!(
            "KeepTiming sample.wav: {:.2}s in {} ms (fillers={}, saved={:.2}s)",
            keep_res.output_duration_sec,
            t0.elapsed().as_millis(),
            keep_res.fillers_removed,
            keep_res.time_saved_sec
        );
        assert!(keep_out.is_file());
        assert_eq!(keep_res.fillers_removed, 0);

        // 2. Real ONNX inference + TightCut + Tighten Pauses + MP4 video cut export
        let video_src = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("spike/corpus/neville_30s_video.mp4");
        if video_src.is_file() {
            let probed = media::probe_media(&video_src).expect("probe video failed");
            let extracted_wav = tmp.join("video_in.wav");
            media::extract_working_wav(&video_src, &extracted_wav, None, None)
                .expect("extract wav failed");

            let cut_wav = tmp.join("video_cut.wav");
            let t1 = std::time::Instant::now();
            let cut_res = process_wav_file(
                &extracted_wav,
                &cut_wav,
                &model_path,
                FillerMode::TightCut,
                FillerSensitivity::Safe,
                true,
                &tmp,
                None,
                |_| {},
            )
            .expect("TightCut ONNX inference failed");
            println!(
                "TightCut neville_30s_video: orig={:.2}s -> out={:.2}s in {} ms (fillers={}, pauses={}, saved={:.2}s, segs={})",
                probed.duration_sec,
                cut_res.output_duration_sec,
                t1.elapsed().as_millis(),
                cut_res.fillers_removed,
                cut_res.pauses_tightened,
                cut_res.time_saved_sec,
                cut_res.keep_segments_sec.as_ref().map_or(0, |s| s.len())
            );

            let out_mp4 = tmp.join("neville_tightcut.mp4");
            let settings = crate::types::ExportSettings {
                auto_level: false,
                dual_track: false,
                wav_only: false,
                ..crate::types::ExportSettings::default()
            };
            let t2 = std::time::Instant::now();
            let final_mp4 = media::export_final_media(
                &video_src,
                &cut_wav,
                &probed,
                &settings,
                &out_mp4,
                cut_res.keep_segments_sec.as_deref(),
                None,
            )
            .expect("TightCut video export failed");
            let out_probed = media::probe_media(&final_mp4).expect("probe output mp4 failed");
            println!(
                "Exported MP4 in {} ms: dur={:.2}s (expected ~{:.2}s)",
                t2.elapsed().as_millis(),
                out_probed.duration_sec,
                cut_res.output_duration_sec
            );
            assert!(out_probed.is_video);
            assert!(
                (out_probed.duration_sec - cut_res.output_duration_sec).abs() < 0.25,
                "MP4 duration {:.2}s drifted from audio {:.2}s",
                out_probed.duration_sec,
                cut_res.output_duration_sec
            );
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
