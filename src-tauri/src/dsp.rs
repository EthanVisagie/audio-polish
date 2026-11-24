use rustfft::{num_complex::Complex, FftPlanner};
use std::io::{Read, Seek};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

const STREAM_BLOCK_FRAMES: usize = 65_536;

/// Read WAV header metadata without decoding samples: returns `(total_frames, sample_rate, channels)`.
pub fn wav_info(path: &Path) -> Result<(usize, u32, u16), String> {
    let reader = hound::WavReader::open(path).map_err(|e| e.to_string())?;
    let spec = reader.spec();
    if spec.channels == 0 {
        return Err("WAV has no channels".into());
    }
    Ok((reader.duration() as usize, spec.sample_rate, spec.channels))
}

/// Stream up to `max_frames` frames from an open `WavReader`, folding multi-channel frames to mono on the fly
/// without allocating a duplicate interleaved buffer.
fn read_mono_frames_from_reader<R: Read + Seek>(
    reader: &mut hound::WavReader<R>,
    max_frames: usize,
    out: &mut Vec<f32>,
) -> Result<usize, String> {
    out.clear();
    if max_frames == 0 {
        return Ok(0);
    }
    let spec = reader.spec();
    let channels = spec.channels as usize;
    if channels == 0 {
        return Err("WAV has no channels".into());
    }
    let inv_ch = 1.0_f32 / channels as f32;

    macro_rules! fold_samples {
        ($ty:ty, $scale:expr) => {{
            let mut iter = reader.samples::<$ty>();
            if channels == 1 {
                for _ in 0..max_frames {
                    match iter.next() {
                        Some(Ok(v)) => out.push(v as f32 * $scale),
                        Some(Err(e)) => return Err(e.to_string()),
                        None => break,
                    }
                }
            } else {
                'frames: for _ in 0..max_frames {
                    let mut sum = 0.0_f32;
                    for _ in 0..channels {
                        match iter.next() {
                            Some(Ok(v)) => sum += v as f32 * $scale,
                            Some(Err(e)) => return Err(e.to_string()),
                            None => break 'frames,
                        }
                    }
                    out.push(sum * inv_ch);
                }
            }
        }};
    }

    match spec.sample_format {
        hound::SampleFormat::Float => fold_samples!(f32, 1.0_f32),
        hound::SampleFormat::Int => match spec.bits_per_sample {
            8 => fold_samples!(i8, 1.0_f32 / 128.0_f32),
            16 => fold_samples!(i16, 1.0_f32 / 32_768.0_f32),
            24 => fold_samples!(i32, 1.0_f32 / 8_388_608.0_f32),
            32 => fold_samples!(i32, 1.0_f32 / 2_147_483_648.0_f32),
            b => return Err(format!("Unsupported PCM bit depth: {b}")),
        },
    }
    Ok(out.len())
}

pub fn read_wav_f32(path: &Path) -> Result<(Vec<f32>, u32, u16), String> {
    let mut reader = hound::WavReader::open(path).map_err(|e| e.to_string())?;
    let spec = reader.spec();
    if spec.channels == 0 {
        return Err("WAV has no channels".into());
    }
    let total_frames = reader.duration() as usize;
    let mut mono = Vec::with_capacity(total_frames);
    read_mono_frames_from_reader(&mut reader, total_frames, &mut mono)?;
    Ok((mono, spec.sample_rate, spec.channels))
}

/// Seek to `start_frame` and read up to `num_frames` mono f32 frames without loading the entire WAV.
pub fn read_wav_range_f32(
    path: &Path,
    start_frame: usize,
    num_frames: usize,
) -> Result<(Vec<f32>, u32, u16), String> {
    let mut reader = hound::WavReader::open(path).map_err(|e| e.to_string())?;
    let spec = reader.spec();
    if spec.channels == 0 {
        return Err("WAV has no channels".into());
    }
    let total_frames = reader.duration() as usize;
    if start_frame >= total_frames || num_frames == 0 {
        return Ok((Vec::new(), spec.sample_rate, spec.channels));
    }
    let seek_pos =
        u32::try_from(start_frame).map_err(|_| "WAV frame offset exceeds u32 range".to_string())?;
    reader.seek(seek_pos).map_err(|e| e.to_string())?;
    let count = num_frames.min(total_frames - start_frame);
    let mut mono = Vec::with_capacity(count);
    read_mono_frames_from_reader(&mut reader, count, &mut mono)?;
    Ok((mono, spec.sample_rate, spec.channels))
}

/// Compute waveform peaks by streaming the WAV in 64k-frame (~256 KB) blocks.
/// Returns `(peaks, total_frames, sample_rate, channels)`.
pub fn compute_peaks_from_wav(
    path: &Path,
    num_bars: usize,
) -> Result<(Vec<f32>, usize, u32, u16), String> {
    let mut reader = hound::WavReader::open(path).map_err(|e| e.to_string())?;
    let spec = reader.spec();
    if spec.channels == 0 {
        return Err("WAV has no channels".into());
    }
    let total_frames = reader.duration() as usize;
    if num_bars == 0 {
        return Ok((Vec::new(), total_frames, spec.sample_rate, spec.channels));
    }
    if total_frames == 0 {
        return Ok((vec![0.0; num_bars], 0, spec.sample_rate, spec.channels));
    }
    if total_frames < num_bars {
        let mut buf = Vec::with_capacity(total_frames);
        read_mono_frames_from_reader(&mut reader, total_frames, &mut buf)?;
        let actual = buf.len();
        let peaks = compute_peaks(&buf, num_bars);
        return Ok((peaks, actual, spec.sample_rate, spec.channels));
    }

    let mut peaks = vec![0.0_f32; num_bars];
    let mut buf = Vec::with_capacity(STREAM_BLOCK_FRAMES);
    let mut frame_idx: usize = 0;
    let mut bar: usize = 0;
    let mut bar_end: usize = ((bar as u128 + 1) * total_frames as u128 / num_bars as u128) as usize;

    loop {
        let n = read_mono_frames_from_reader(&mut reader, STREAM_BLOCK_FRAMES, &mut buf)?;
        if n == 0 {
            break;
        }
        for &s in &buf {
            while bar + 1 < num_bars && frame_idx >= bar_end {
                bar += 1;
                bar_end = ((bar as u128 + 1) * total_frames as u128 / num_bars as u128) as usize;
            }
            let a = s.abs();
            if a > peaks[bar] {
                peaks[bar] = a;
            }
            frame_idx += 1;
        }
    }
    for p in &mut peaks {
        *p = p.min(1.0);
    }
    Ok((peaks, frame_idx, spec.sample_rate, spec.channels))
}

/// Validate an inference output WAV against its input WAV using bounded 64k-frame streaming blocks (~256 KB RAM).
/// Checks sample rate match, finite samples, sane duration/frame count within model pad/trim tolerance,
/// and non-silent output for non-silent input.
pub fn validate_output_wav(input_path: &Path, output_path: &Path) -> Result<(), String> {
    let (in_frames, in_sr, _) = wav_info(input_path)?;
    let mut out_reader = hound::WavReader::open(output_path).map_err(|e| e.to_string())?;
    let out_spec = out_reader.spec();
    if out_spec.channels == 0 {
        return Err("Inference output WAV has no channels".into());
    }
    if out_spec.sample_rate != in_sr {
        return Err(format!(
            "Inference output sample rate mismatch: expected {} Hz, got {} Hz",
            in_sr, out_spec.sample_rate
        ));
    }
    let mut buf = Vec::with_capacity(STREAM_BLOCK_FRAMES);
    let mut out_frames = 0usize;
    let mut out_peak = 0.0_f32;
    loop {
        let n = read_mono_frames_from_reader(&mut out_reader, STREAM_BLOCK_FRAMES, &mut buf)?;
        if n == 0 {
            break;
        }
        out_frames += n;
        for &v in &buf {
            if !v.is_finite() {
                return Err("Inference output contains NaN or infinity".into());
            }
            let a = v.abs();
            if a > out_peak {
                out_peak = a;
            }
        }
    }
    if out_frames == 0 {
        return Err("Inference output is empty".into());
    }
    if in_frames > 0 {
        let allowed_diff = (in_frames / 20)
            .max((in_sr as usize) / 10)
            .min(in_frames / 3);
        if out_frames.abs_diff(in_frames) > allowed_diff {
            return Err(format!(
                "Inference output length mismatch: expected ~{in_frames} frames, got {out_frames} frames"
            ));
        }
    }
    if out_peak >= 1e-6 {
        return Ok(());
    }
    // Only scan input WAV when output appears silent
    let mut in_reader = hound::WavReader::open(input_path).map_err(|e| e.to_string())?;
    loop {
        let n = read_mono_frames_from_reader(&mut in_reader, STREAM_BLOCK_FRAMES, &mut buf)?;
        if n == 0 {
            break;
        }
        if buf.iter().any(|v| v.abs() > 1e-3) {
            return Err("Inference output is silent".into());
        }
    }
    Ok(())
}

pub fn write_wav_f32(
    path: &Path,
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
) -> Result<(), String> {
    let spec = hound::WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(path, spec).map_err(|e| e.to_string())?;
    for &sample in samples {
        writer.write_sample(sample).map_err(|e| e.to_string())?;
    }
    writer.finalize().map_err(|e| e.to_string())
}

/// Write `src_wav` to `dst_wav` as mono float32 WAV with exact `expected_frames` length
/// (streaming in 64k-frame blocks so memory stays bounded even on multi-hour files).
/// Trims excess frames or zero-pads missing frames from resampler boundary rounding,
/// honoring optional `cancel` per block and before finalization.
pub fn match_wav_frame_count(
    src_wav: &Path,
    dst_wav: &Path,
    expected_frames: usize,
    cancel: Option<&AtomicBool>,
) -> Result<(), String> {
    let is_cancelled = || cancel.map_or(false, |c| c.load(Ordering::Relaxed));
    if is_cancelled() {
        return Err("Cancelled".into());
    }
    let mut reader = hound::WavReader::open(src_wav).map_err(|e| e.to_string())?;
    let spec = reader.spec();
    if spec.channels == 0 {
        return Err("WAV has no channels".into());
    }
    let src_frames = reader.duration() as usize;
    if src_frames == expected_frames
        && spec.channels == 1
        && spec.sample_format == hound::SampleFormat::Float
        && spec.bits_per_sample == 32
    {
        drop(reader);
        if is_cancelled() {
            return Err("Cancelled".into());
        }
        if crate::media::replace_file_atomic(src_wav, dst_wav).is_ok() {
            return Ok(());
        }
        std::fs::copy(src_wav, dst_wav).map_err(|e| e.to_string())?;
        let _ = std::fs::remove_file(src_wav);
        return Ok(());
    }

    let out_spec = hound::WavSpec {
        channels: 1,
        sample_rate: spec.sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(dst_wav, out_spec).map_err(|e| e.to_string())?;
    let mut buf = Vec::with_capacity(STREAM_BLOCK_FRAMES);
    let mut written = 0usize;
    while written < expected_frames {
        if is_cancelled() {
            drop(writer);
            let _ = std::fs::remove_file(dst_wav);
            return Err("Cancelled".into());
        }
        let want = (expected_frames - written).min(STREAM_BLOCK_FRAMES);
        let n = read_mono_frames_from_reader(&mut reader, want, &mut buf)?;
        if n == 0 {
            break;
        }
        for &s in &buf {
            writer.write_sample(s).map_err(|e| e.to_string())?;
        }
        written += n;
    }
    while written < expected_frames {
        if is_cancelled() {
            drop(writer);
            let _ = std::fs::remove_file(dst_wav);
            return Err("Cancelled".into());
        }
        let pad_block = (expected_frames - written).min(STREAM_BLOCK_FRAMES);
        for _ in 0..pad_block {
            writer.write_sample(0.0_f32).map_err(|e| e.to_string())?;
        }
        written += pad_block;
    }
    if is_cancelled() {
        drop(writer);
        let _ = std::fs::remove_file(dst_wav);
        return Err("Cancelled".into());
    }
    writer.finalize().map_err(|e| e.to_string())
}

pub fn compute_peaks(samples: &[f32], num_bars: usize) -> Vec<f32> {
    if num_bars == 0 {
        return Vec::new();
    }
    if samples.is_empty() {
        return vec![0.0; num_bars];
    }
    (0..num_bars)
        .map(|bar| {
            let start = bar * samples.len() / num_bars;
            let end = ((bar + 1) * samples.len() / num_bars)
                .max(start + 1)
                .min(samples.len());
            samples[start..end]
                .iter()
                .map(|v| v.abs())
                .fold(0.0, f32::max)
                .min(1.0)
        })
        .collect()
}

pub fn detect_first_speech_sec(peaks: &[f32], duration_sec: f64, preview_len_sec: f64) -> f64 {
    if peaks.is_empty() {
        return 0.0;
    }
    let global_max = peaks.iter().copied().fold(0.0, f32::max);
    let threshold = 0.18_f32.max(global_max * 0.35);
    let first = (0..peaks.len()).find(|&i| {
        let lo = i.saturating_sub(1);
        let hi = (i + 2).min(peaks.len());
        peaks[lo..hi].iter().sum::<f32>() / (hi - lo) as f32 >= threshold
    });
    let at = first
        .map(|i| i as f64 * duration_sec / peaks.len() as f64 - 1.0)
        .unwrap_or(0.0);
    at.max(0.0).min((duration_sec - preview_len_sec).max(0.0))
}

pub fn validate_output_samples(input: &[f32], output: &[f32]) -> Result<(), String> {
    if output.is_empty() {
        return Err("Inference output is empty".into());
    }
    if output.iter().any(|v| !v.is_finite()) {
        return Err("Inference output contains NaN or infinity".into());
    }
    let in_peak = input.iter().map(|v| v.abs()).fold(0.0, f32::max);
    let out_peak = output.iter().map(|v| v.abs()).fold(0.0, f32::max);
    if in_peak > 1e-3 && out_peak < 1e-6 {
        return Err("Inference output is silent".into());
    }
    Ok(())
}

pub fn estimate_lag_samples(orig: &[f32], clean: &[f32], max_lag: i32) -> i32 {
    let n = orig.len().min(clean.len()).min(96_000);
    if n == 0 || max_lag < 0 {
        return 0;
    }
    let start = orig.len().saturating_sub(n) / 2;
    let mut best = (0, f32::NEG_INFINITY);
    for lag in -max_lag..=max_lag {
        let mut dot = 0.0;
        let mut oa = 0.0;
        let mut ca = 0.0;
        let mut count = 0;
        for i in 0..n {
            let ci = (start + i) as i32 + lag;
            if ci < 0 || ci >= clean.len() as i32 {
                continue;
            }
            let a = orig[start + i];
            let b = clean[ci as usize];
            dot += a * b;
            oa += a * a;
            ca += b * b;
            count += 1;
        }
        if count > 0 && oa > 0.0 && ca > 0.0 {
            let corr = dot / (oa.sqrt() * ca.sqrt());
            if corr > best.1 {
                best = (lag, corr);
            }
        }
    }
    best.0
}

/// Maps normalized strength `0.0..=1.0` to a perceptual dry-mix factor (`0.0` = 100% clean, `1.0` = 100% dry).
/// Uses a logarithmic dB curve (`50% -> ~-15.5 dB`, `75% -> ~-25.8 dB`, `100% -> -inf dB`) so slider travel feels natural.
pub fn perceptual_dry_mix(strength: f32) -> f32 {
    if !strength.is_finite() {
        return 0.0;
    }
    let s = strength.clamp(0.0, 1.0);
    if s >= 0.999 {
        return 0.0;
    }
    if s <= 0.001 {
        return 1.0;
    }
    10.0_f32.powf(-30.0 * s / 20.0) * (1.0 - s.powi(4))
}

/// Shift `samples` so that `out[i] = samples[i - lag_samples]`, aligning `orig` onto `clean`.
pub fn align_signal(samples: &[f32], lag_samples: i32, out_len: usize) -> Vec<f32> {
    (0..out_len)
        .map(|i| {
            let oi = i as i32 - lag_samples;
            if oi >= 0 && (oi as usize) < samples.len() {
                samples[oi as usize]
            } else {
                0.0
            }
        })
        .collect()
}

/// Estimate coarse RMS-envelope delay (in samples) for non-phase-aligned resynthesis models (Sidon).
/// Uses the same sign convention as `estimate_lag_samples`: `clean[i + lag]` matches `orig[i]`,
/// so `align_signal(orig, lag, len)` aligns `orig` onto `clean`.
pub fn estimate_envelope_lag_samples(
    orig: &[f32],
    clean: &[f32],
    sample_rate: u32,
    max_ms: i32,
) -> i32 {
    let common = orig.len().min(clean.len());
    let hop = ((sample_rate as usize) / 500).max(1); // 2 ms frames
    let win_samples = common.min((sample_rate as usize).saturating_mul(30));
    let n_frames = win_samples / hop;
    if n_frames < 4 || max_ms <= 0 {
        return 0;
    }
    let start = common.saturating_sub(n_frames * hop) / 2;
    let mut eo = Vec::with_capacity(n_frames);
    let mut ec = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let base = start + f * hop;
        let ro = (orig[base..base + hop].iter().map(|v| v * v).sum::<f32>() / hop as f32).sqrt();
        let rc = (clean[base..base + hop].iter().map(|v| v * v).sum::<f32>() / hop as f32).sqrt();
        eo.push(ro);
        ec.push(rc);
    }
    let mo = eo.iter().sum::<f32>() / n_frames as f32;
    let mc = ec.iter().sum::<f32>() / n_frames as f32;
    for v in &mut eo {
        *v -= mo;
    }
    for v in &mut ec {
        *v -= mc;
    }
    let max_f = ((max_ms as f32 * sample_rate as f32 / 1000.0) / hop as f32)
        .round()
        .max(1.0) as i32;
    let max_f = max_f.min((n_frames as i32) - 1);
    let mut best = (0_i32, f32::NEG_INFINITY);
    for lag_f in -max_f..=max_f {
        let mut dot = 0.0_f32;
        let mut oa = 0.0_f32;
        let mut ca = 0.0_f32;
        for f in 0..n_frames {
            let cf = f as i32 + lag_f;
            if cf < 0 || cf >= n_frames as i32 {
                continue;
            }
            let a = eo[f];
            let b = ec[cf as usize];
            dot += a * b;
            oa += a * a;
            ca += b * b;
        }
        if oa > 1e-12 && ca > 1e-12 {
            let corr = dot / (oa.sqrt() * ca.sqrt());
            if corr > best.1 {
                best = (lag_f, corr);
            }
        }
    }
    best.0 * hop as i32
}

/// Streaming, bounded-memory STFT spectral magnitude transfer using a 2048-sample ring buffer
/// (~32 KB working RAM regardless of file length, so even 2-hour podcasts use negligible extra memory).
/// Combines `|STFT(target_matched)|` with `Original`'s exact real phase (`∠STFT(orig_aligned)`),
/// invoking `emit(idx, orig_sample, stft_sample)` for every sample `0..len` and checking `cancel` periodically.
fn stream_stft_orig_phase<FOrig, FTarget, FEmit>(
    len: usize,
    cancel: Option<&AtomicBool>,
    mut get_orig: FOrig,
    mut get_target: FTarget,
    mut emit: FEmit,
) -> Result<(), String>
where
    FOrig: FnMut(usize) -> Result<f32, String>,
    FTarget: FnMut(usize) -> Result<f32, String>,
    FEmit: FnMut(usize, f32, f32) -> Result<(), String>,
{
    if len == 0 {
        return Ok(());
    }
    const N_FFT: usize = 2048;
    const HOP: usize = 512;
    const PAD: usize = N_FFT / 2;

    let window: Vec<f32> = (0..N_FFT)
        .map(|k| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * k as f32 / N_FFT as f32).cos()))
        .collect();

    let mut planner = FftPlanner::<f32>::new();
    let fft_fwd = planner.plan_fft_forward(N_FFT);
    let fft_inv = planner.plan_fft_inverse(N_FFT);

    let mut buf_o = vec![Complex::new(0.0_f32, 0.0_f32); N_FFT];
    let mut buf_c = vec![Complex::new(0.0_f32, 0.0_f32); N_FFT];
    let mut orig_unwindowed = vec![0.0_f32; N_FFT];
    // Sliding overlap-add accumulator of size N_FFT: after each hop we emit the oldest HOP finalized samples.
    let mut ola = vec![0.0_f32; N_FFT];
    let mut win_sum = vec![0.0_f32; N_FFT];

    let padded_len = len + 2 * PAD;
    let inv_scale = 1.0 / N_FFT as f32;
    let mut pos = 0usize;
    let mut hop_count = 0usize;

    while pos < padded_len {
        if hop_count % 128 == 0 {
            if let Some(c) = cancel {
                if c.load(Ordering::Relaxed) {
                    return Err("Cancelled".into());
                }
            }
        }
        hop_count += 1;

        for k in 0..N_FFT {
            let src_i = (pos + k) as isize - PAD as isize;
            let (so, sc) = if src_i >= 0 && (src_i as usize) < len {
                let idx = src_i as usize;
                (get_orig(idx)?, get_target(idx)?)
            } else {
                (0.0, 0.0)
            };
            orig_unwindowed[k] = so;
            let w = window[k];
            buf_o[k] = Complex::new(so * w, 0.0);
            buf_c[k] = Complex::new(sc * w, 0.0);
        }

        fft_fwd.process(&mut buf_o);
        fft_fwd.process(&mut buf_c);

        for k in 0..N_FFT {
            let mo = buf_o[k].norm();
            let mc = buf_c[k].norm();
            if mo > 1e-8 {
                buf_o[k] *= mc / mo;
            } else {
                buf_o[k] = Complex::new(0.0, 0.0);
            }
        }

        fft_inv.process(&mut buf_o);

        for k in 0..N_FFT {
            let w = window[k];
            ola[k] += buf_o[k].re * inv_scale * w;
            win_sum[k] += w * w;
        }

        // Emit HOP finalized samples at `pos..pos+HOP` (after left PAD offset)
        for k in 0..HOP {
            let abs_pos = pos + k;
            if abs_pos >= PAD && abs_pos < PAD + len {
                let out_idx = abs_pos - PAD;
                let denom = win_sum[k];
                let sample = if denom > 1e-6 { ola[k] / denom } else { 0.0 };
                emit(out_idx, orig_unwindowed[k], sample)?;
            }
        }

        // Shift sliding accumulator left by HOP
        ola.copy_within(HOP..N_FFT, 0);
        ola[N_FFT - HOP..].fill(0.0);
        win_sum.copy_within(HOP..N_FFT, 0);
        win_sum[N_FFT - HOP..].fill(0.0);
        orig_unwindowed.copy_within(HOP..N_FFT, 0);
        orig_unwindowed[N_FFT - HOP..].fill(0.0);

        pos += HOP;
    }

    // Flush any remaining finalized samples still in the accumulator within `PAD..PAD+len`
    for k in 0..N_FFT {
        let abs_pos = pos + k;
        if abs_pos >= PAD && abs_pos < PAD + len {
            let out_idx = abs_pos - PAD;
            let denom = win_sum[k];
            let sample = if denom > 1e-6 { ola[k] / denom } else { 0.0 };
            emit(out_idx, orig_unwindowed[k], sample)?;
        }
    }

    Ok(())
}

/// Phase-safe STFT spectral magnitude transfer for preview buffers: combines `|STFT(target_matched)|`
/// with `Original`'s exact real phase (`∠STFT(orig_aligned)`).
pub fn stft_magnitude_with_orig_phase(orig_aligned: &[f32], target_matched: &[f32]) -> Vec<f32> {
    let n = orig_aligned.len().min(target_matched.len());
    let mut out = vec![0.0_f32; n];
    let _ = stream_stft_orig_phase(
        n,
        None,
        |i| Ok(orig_aligned[i]),
        |i| Ok(target_matched[i]),
        |i, _o, v| {
            out[i] = v;
            Ok(())
        },
    );
    out
}

/// Bounded-memory sliding WAV reader supporting arbitrary integer lag shift (`sample(i) = wav[i - lag]`).
/// Keeps ~280 KB resident while streaming sequentially across multi-hour WAVs.
struct ShiftedSlidingWav {
    reader: hound::WavReader<std::io::BufReader<std::fs::File>>,
    total_frames: usize,
    lag: isize,
    buf: Vec<f32>,
    buf_start_raw: usize,
    next_raw_frame: usize,
    scratch: Vec<f32>,
}

impl ShiftedSlidingWav {
    const KEEP_BACK: usize = 4096;

    fn open(path: &Path, lag: i32) -> Result<Self, String> {
        let reader = hound::WavReader::open(path).map_err(|e| e.to_string())?;
        let spec = reader.spec();
        if spec.channels == 0 {
            return Err("WAV has no channels".into());
        }
        let total_frames = reader.duration() as usize;
        Ok(Self {
            reader,
            total_frames,
            lag: lag as isize,
            buf: Vec::with_capacity(STREAM_BLOCK_FRAMES + Self::KEEP_BACK),
            buf_start_raw: 0,
            next_raw_frame: 0,
            scratch: Vec::with_capacity(STREAM_BLOCK_FRAMES),
        })
    }

    fn sample_at(&mut self, i: usize) -> Result<f32, String> {
        let raw = i as isize - self.lag;
        if raw < 0 || raw as usize >= self.total_frames {
            return Ok(0.0);
        }
        let raw_u = raw as usize;
        if raw_u >= self.buf_start_raw && raw_u < self.buf_start_raw + self.buf.len() {
            return Ok(self.buf[raw_u - self.buf_start_raw]);
        }
        // Handle initial non-zero offset or unexpected backward access cleanly via seek
        if self.buf.is_empty() || raw_u < self.buf_start_raw {
            let seek_pos =
                u32::try_from(raw_u).map_err(|_| "WAV frame offset exceeds u32 range".to_string())?;
            self.reader.seek(seek_pos).map_err(|e| e.to_string())?;
            self.buf.clear();
            self.buf_start_raw = raw_u;
            self.next_raw_frame = raw_u;
        }
        while raw_u >= self.buf_start_raw + self.buf.len() {
            if self.buf.len() > Self::KEEP_BACK {
                let drop_n = self.buf.len() - Self::KEEP_BACK;
                self.buf.drain(..drop_n);
                self.buf_start_raw += drop_n;
            }
            let n = read_mono_frames_from_reader(
                &mut self.reader,
                STREAM_BLOCK_FRAMES,
                &mut self.scratch,
            )?;
            if n == 0 {
                return Ok(0.0);
            }
            self.buf.extend_from_slice(&self.scratch);
            self.next_raw_frame += n;
        }
        Ok(self.buf.get(raw_u - self.buf_start_raw).copied().unwrap_or(0.0))
    }
}

/// Read an aligned slice of `orig_path` corresponding to `[win_start..win_start + win_len]`
/// shifted by `lag` (`out[k] = orig[win_start + k - lag]`) using a single bounded range read.
fn read_aligned_window(
    orig_path: &Path,
    orig_total: usize,
    win_start: usize,
    win_len: usize,
    lag: i32,
) -> Result<Vec<f32>, String> {
    let mut out = vec![0.0_f32; win_len];
    if win_len == 0 || orig_total == 0 {
        return Ok(out);
    }
    let first_raw = win_start as isize - lag as isize;
    let last_raw = first_raw + win_len as isize;
    let clamped_lo = first_raw.max(0).min(orig_total as isize) as usize;
    let clamped_hi = last_raw.max(0).min(orig_total as isize) as usize;
    if clamped_hi <= clamped_lo {
        return Ok(out);
    }
    let (chunk, _, _) = read_wav_range_f32(orig_path, clamped_lo, clamped_hi - clamped_lo)?;
    let dst_off = (clamped_lo as isize - first_raw) as usize;
    let copy_len = chunk.len().min(win_len.saturating_sub(dst_off));
    out[dst_off..dst_off + copy_len].copy_from_slice(&chunk[..copy_len]);
    Ok(out)
}

/// Level-matched, perceptual dB strength blend for phase-coherent models (Isolate Voice & Clean & Enhance).
/// Exact original samples at `0%`, exact raw model output at `100%`, and level-matched dry/wet ratio everywhere between.
pub fn blend_strength_phase_coherent(
    orig: &[f32],
    clean: &[f32],
    lag_samples: i32,
    gain_match_db: f32,
    strength: f32,
) -> Vec<f32> {
    let s = if strength.is_finite() {
        strength.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let dry = perceptual_dry_mix(s);
    if dry <= 0.0 {
        return clean.to_vec();
    }
    if dry >= 1.0 {
        return orig.to_vec();
    }
    let gain_lin = 10.0_f32.powf(gain_match_db / 20.0);
    // Smooth output scale: 1.0 at s=0 (exact original level), 1/gain_lin at s=1 (exact raw model level)
    let out_scale = gain_lin.powf(-s);
    clean
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let oi = i as i32 - lag_samples;
            let o = if oi >= 0 && (oi as usize) < orig.len() {
                orig[oi as usize]
            } else {
                0.0
            };
            let c_matched = c * gain_lin;
            (c_matched + dry * (o - c_matched)) * out_scale
        })
        .collect()
}

/// Streaming, bounded-memory phase-coherent blend from `orig_path` + `clean_path` directly to `out_path`.
/// Estimates lag and speech-gated gain from a capped 30s center window (~11 MB peak), then streams in 64k blocks (~512 KB).
pub fn blend_wav_phase_coherent_streaming(
    orig_path: &Path,
    clean_path: &Path,
    out_path: &Path,
    strength: f32,
    cancel: Option<&AtomicBool>,
) -> Result<(), String> {
    let s = if strength.is_finite() {
        strength.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let dry = perceptual_dry_mix(s);
    let (orig_len, orig_sr, _) = wav_info(orig_path)?;
    let (clean_len, clean_sr, _) = wav_info(clean_path)?;
    let sr = clean_sr.max(orig_sr);

    let common = orig_len.min(clean_len);
    let win_len = common.min((sr as usize).saturating_mul(30));
    let win_start = common.saturating_sub(win_len) / 2;

    let (lag, gain_db) = if win_len > 0 {
        let (orig_win, _, _) = read_wav_range_f32(orig_path, win_start, win_len)?;
        let (clean_win, _, _) = read_wav_range_f32(clean_path, win_start, win_len)?;
        let lag = estimate_lag_samples(&orig_win, &clean_win, 24);
        let orig_al = read_aligned_window(orig_path, orig_len, win_start, clean_win.len(), lag)?;
        let gain_db = compute_speech_gated_gain_db(&orig_al, &clean_win, sr);
        (lag, gain_db)
    } else {
        (0, 0.0)
    };

    if let Some(c) = cancel {
        if c.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
    }

    let gain_lin = 10.0_f32.powf(gain_db / 20.0);
    let out_scale = gain_lin.powf(-s);

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sr,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(out_path, spec).map_err(|e| e.to_string())?;
    let mut orig_stream = ShiftedSlidingWav::open(orig_path, lag)?;
    let mut clean_reader = hound::WavReader::open(clean_path).map_err(|e| e.to_string())?;
    let mut clean_buf = Vec::with_capacity(STREAM_BLOCK_FRAMES);
    let mut idx = 0usize;

    loop {
        if let Some(c) = cancel {
            if c.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
        }
        let n = read_mono_frames_from_reader(&mut clean_reader, STREAM_BLOCK_FRAMES, &mut clean_buf)?;
        if n == 0 {
            break;
        }
        for &c_val in &clean_buf {
            let o_val = orig_stream.sample_at(idx)?;
            let c_matched = c_val * gain_lin;
            let blended = (c_matched + dry * (o_val - c_matched)) * out_scale;
            writer.write_sample(blended).map_err(|e| e.to_string())?;
            idx += 1;
        }
    }
    writer.finalize().map_err(|e| e.to_string())
}

/// Cancellable, bounded-memory STFT spectral strength blend for non-phase-aligned resynthesis models (Full Rescue / Sidon).
/// At `0%` returns exact original samples immediately; at `100%` returns raw Sidon resynthesis immediately;
/// in between streams `|STFT(Sidon)| × ∠Original` with ~32 KB working RAM and zero comb-filtering or phase warping.
pub fn blend_strength_spectral(
    orig: &[f32],
    clean: &[f32],
    sample_rate: u32,
    strength: f32,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<f32>, String> {
    let s = if strength.is_finite() {
        strength.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let dry = perceptual_dry_mix(s);
    if dry <= 0.0 {
        return Ok(clean.to_vec());
    }
    if dry >= 1.0 {
        return Ok(orig.to_vec());
    }
    let out_len = clean.len();
    if out_len == 0 {
        return Ok(Vec::new());
    }
    let env_lag = estimate_envelope_lag_samples(orig, clean, sample_rate, 40);
    // Compute speech-gated gain on a capped 30s center slice without cloning the full file
    let common = orig.len().min(clean.len());
    let sample_win = common.min((sample_rate as usize).saturating_mul(30));
    let win_start = common.saturating_sub(sample_win) / 2;
    let orig_win: Vec<f32> = (0..sample_win)
        .map(|k| {
            let oi = (win_start + k) as i32 - env_lag;
            if oi >= 0 && (oi as usize) < orig.len() {
                orig[oi as usize]
            } else {
                0.0
            }
        })
        .collect();
    let gain_db = compute_speech_gated_gain_db(
        &orig_win,
        &clean[win_start..win_start + sample_win],
        sample_rate,
    );
    let gain_lin = 10.0_f32.powf(gain_db / 20.0);
    let out_scale = gain_lin.powf(-s);

    let orig_at = |i: usize| -> Result<f32, String> {
        let oi = i as i32 - env_lag;
        if oi >= 0 && (oi as usize) < orig.len() {
            Ok(orig[oi as usize])
        } else {
            Ok(0.0)
        }
    };

    let mut out = vec![0.0_f32; out_len];
    stream_stft_orig_phase(
        out_len,
        cancel,
        orig_at,
        |i| Ok(clean[i] * gain_lin),
        |i, o, sc| {
            out[i] = (sc + dry * (o - sc)) * out_scale;
            Ok(())
        },
    )?;
    Ok(out)
}

/// Streaming, bounded-memory STFT spectral blend from `orig_path` + `clean_path` directly to `out_path`.
/// Uses a capped 30s center slice for envelope lag & gain estimation (~11 MB peak), then streams STFT + WavWriter in <1 MB RAM.
pub fn blend_wav_spectral_streaming(
    orig_path: &Path,
    clean_path: &Path,
    out_path: &Path,
    strength: f32,
    cancel: Option<&AtomicBool>,
) -> Result<(), String> {
    let s = if strength.is_finite() {
        strength.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let dry = perceptual_dry_mix(s);
    let (orig_len, orig_sr, _) = wav_info(orig_path)?;
    let (clean_len, clean_sr, _) = wav_info(clean_path)?;
    let sr = clean_sr.max(orig_sr);

    let common = orig_len.min(clean_len);
    let win_len = common.min((sr as usize).saturating_mul(30));
    let win_start = common.saturating_sub(win_len) / 2;

    let (env_lag, gain_db) = if win_len > 0 {
        let (orig_win, _, _) = read_wav_range_f32(orig_path, win_start, win_len)?;
        let (clean_win, _, _) = read_wav_range_f32(clean_path, win_start, win_len)?;
        let env_lag = estimate_envelope_lag_samples(&orig_win, &clean_win, sr, 40);
        let orig_al = read_aligned_window(orig_path, orig_len, win_start, clean_win.len(), env_lag)?;
        let gain_db = compute_speech_gated_gain_db(&orig_al, &clean_win, sr);
        (env_lag, gain_db)
    } else {
        (0, 0.0)
    };

    if let Some(c) = cancel {
        if c.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
    }

    let gain_lin = 10.0_f32.powf(gain_db / 20.0);
    let out_scale = gain_lin.powf(-s);

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sr,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(out_path, spec).map_err(|e| e.to_string())?;
    let mut orig_stream = ShiftedSlidingWav::open(orig_path, env_lag)?;
    let mut clean_stream = ShiftedSlidingWav::open(clean_path, 0)?;

    stream_stft_orig_phase(
        clean_len,
        cancel,
        |i| orig_stream.sample_at(i),
        |i| Ok(clean_stream.sample_at(i)? * gain_lin),
        |_i, o, sc| {
            let v = (sc + dry * (o - sc)) * out_scale;
            writer.write_sample(v).map_err(|e| e.to_string())
        },
    )?;

    writer.finalize().map_err(|e| e.to_string())
}

pub fn compute_noise_residual(orig: &[f32], clean: &[f32], lag_samples: i32) -> Vec<f32> {
    clean
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let oi = i as i32 - lag_samples;
            let o = if oi >= 0 && (oi as usize) < orig.len() {
                orig[oi as usize]
            } else {
                0.0
            };
            o - c
        })
        .collect()
}

pub fn compute_speech_gated_gain_db(orig: &[f32], clean: &[f32], sample_rate: u32) -> f32 {
    let frame = ((sample_rate as usize) / 20).max(1);
    let count = orig.len().min(clean.len()) / frame;
    if count == 0 {
        return 0.0;
    }
    let mut pairs = Vec::with_capacity(count);
    for i in 0..count {
        let r = |x: &[f32]| {
            (x[i * frame..(i + 1) * frame]
                .iter()
                .map(|v| v * v)
                .sum::<f32>()
                / frame as f32)
                .sqrt()
        };
        pairs.push((r(&orig[..count * frame]), r(&clean[..count * frame])));
    }
    let mut energies: Vec<f32> = pairs.iter().map(|p| p.1).collect();
    energies.sort_by(|a, b| a.total_cmp(b));
    let cutoff = energies[((count as f32 * 0.70) as usize).min(count - 1)];
    let mut o = pairs
        .iter()
        .filter(|p| p.1 >= cutoff)
        .map(|p| p.0)
        .collect::<Vec<_>>();
    let mut c = pairs
        .iter()
        .filter(|p| p.1 >= cutoff)
        .map(|p| p.1)
        .collect::<Vec<_>>();
    if o.is_empty() {
        return 0.0;
    }
    o.sort_by(|a, b| a.total_cmp(b));
    c.sort_by(|a, b| a.total_cmp(b));
    let om = o[o.len() / 2];
    let cm = c[c.len() / 2];
    if om <= 1e-9 || cm <= 1e-9 {
        0.0
    } else {
        (20.0 * (om / cm).log10()).clamp(-18.0, 18.0)
    }
}

/// Bounded-memory incremental overlap-add accumulator for streaming chunked inference (e.g. Sidon on 2-hour audio).
/// Emits finalized samples immediately as each chunk completes, keeping only the overlap tail (~2s) in RAM.
pub struct IncrementalOverlapAdder {
    hop_samples: usize,
    overlap: usize,
    total_len: usize,
    chunk_index: usize,
    emitted: usize,
    pending: Vec<f32>,
}

impl IncrementalOverlapAdder {
    pub fn new(hop_samples: usize, overlap_samples: usize, total_len: usize) -> Self {
        let hop = hop_samples.max(1);
        let overlap = overlap_samples.min(hop).max(1);
        Self {
            hop_samples: hop,
            overlap,
            total_len,
            chunk_index: 0,
            emitted: 0,
            pending: Vec::with_capacity(hop + overlap),
        }
    }

    pub fn push_chunk<F>(&mut self, chunk: &[f32], is_last: bool, mut emit: F) -> Result<(), String>
    where
        F: FnMut(f32) -> Result<(), String>,
    {
        let base = self.chunk_index * self.hop_samples;
        if base < self.total_len {
            let remaining = self.total_len - base;
            let useful_len = chunk.len().min(remaining);
            if self.pending.len() < useful_len {
                self.pending.resize(useful_len, 0.0);
            }
            for (j, &sample) in chunk.iter().take(useful_len).enumerate() {
                let mut w = 1.0_f32;
                if self.chunk_index > 0 && j < self.overlap {
                    let t = (j + 1) as f32 / self.overlap as f32;
                    w *= (std::f32::consts::FRAC_PI_2 * t).sin().powi(2);
                }
                if !is_last && j + self.overlap >= chunk.len() {
                    let t = (chunk.len() - j - 1) as f32 / self.overlap as f32;
                    w *= (std::f32::consts::FRAC_PI_2 * t).sin().powi(2);
                }
                self.pending[j] += sample * w;
            }
            let emit_count = if is_last {
                remaining
            } else {
                self.hop_samples.min(remaining)
            };
            if self.pending.len() < emit_count {
                self.pending.resize(emit_count, 0.0);
            }
            for &s in &self.pending[..emit_count] {
                emit(s)?;
            }
            self.pending.drain(..emit_count);
            self.emitted += emit_count;
        }
        self.chunk_index += 1;
        Ok(())
    }

    pub fn emitted(&self) -> usize {
        self.emitted
    }
}

pub fn overlap_add_chunks(
    chunks: &[Vec<f32>],
    hop_samples: usize,
    overlap_samples: usize,
    total_len: usize,
) -> Vec<f32> {
    let mut out = vec![0.0; total_len];
    if chunks.is_empty() {
        return out;
    }
    let overlap = overlap_samples.min(hop_samples).max(1);
    for (ci, chunk) in chunks.iter().enumerate() {
        let base = ci * hop_samples;
        for (j, &sample) in chunk.iter().enumerate() {
            let pos = base + j;
            if pos >= total_len {
                break;
            }
            let mut w = 1.0;
            if ci > 0 && j < overlap {
                let t = (j + 1) as f32 / overlap as f32;
                w *= (std::f32::consts::FRAC_PI_2 * t).sin().powi(2);
            }
            if ci + 1 < chunks.len() && j + overlap >= chunk.len() {
                let t = (chunk.len() - j - 1) as f32 / overlap as f32;
                w *= (std::f32::consts::FRAC_PI_2 * t).sin().powi(2);
            }
            out[pos] += sample * w;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp_wav(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("ap_dsp_{tag}_{}.wav", uuid::Uuid::new_v4()))
    }

    #[test]
    fn peaks_and_speech() {
        assert_eq!(compute_peaks(&[], 3), vec![0.0; 3]);
        assert!(detect_first_speech_sec(&[0.0, 0.0, 1.0], 3.0, 1.0) <= 2.0);
    }
    #[test]
    fn validates_nan_and_silence() {
        assert!(validate_output_samples(&[1.0], &[f32::NAN]).is_err());
        assert!(validate_output_samples(&[1.0], &[0.0]).is_err());
    }
    #[test]
    fn lag_known_shift() {
        let a: Vec<f32> = (0..100).map(|i| (i as f32).sin()).collect();
        let mut b = vec![0.0; 100];
        b[4..].copy_from_slice(&a[..96]);
        assert_eq!(estimate_lag_samples(&a, &b, 8), 4);
    }
    #[test]
    fn blend_and_residual() {
        assert_eq!(
            blend_strength_phase_coherent(&[1.0], &[0.0], 0, 0.0, 1.0),
            vec![0.0]
        );
        assert_eq!(
            blend_strength_phase_coherent(&[1.0], &[0.0], 0, 0.0, 0.0),
            vec![1.0]
        );
        assert_eq!(compute_noise_residual(&[1.0], &[0.2], 0), vec![0.8]);
    }
    #[test]
    fn perceptual_curve_endpoints_and_monotonic() {
        assert_eq!(perceptual_dry_mix(0.0), 1.0);
        assert_eq!(perceptual_dry_mix(1.0), 0.0);
        assert!(perceptual_dry_mix(0.25) > perceptual_dry_mix(0.5));
        assert!(perceptual_dry_mix(0.5) > perceptual_dry_mix(0.75));
        assert!(perceptual_dry_mix(0.75) < 0.08);
    }
    #[test]
    fn stft_identity_reconstructs_signal() {
        let sr = 48_000;
        let x: Vec<f32> = (0..8192)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin() * 0.5)
            .collect();
        let y = stft_magnitude_with_orig_phase(&x, &x);
        assert_eq!(y.len(), x.len());
        let max_err = x
            .iter()
            .zip(y.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 1e-3, "max STFT reconstruction error too high: {max_err}");
    }
    #[test]
    fn envelope_lag_detects_shift() {
        let sr = 48_000;
        let len = sr as usize; // 1s
        let mut orig = vec![0.0_f32; len];
        let mut clean = vec![0.0_f32; len];
        // Short burst around 0.2s in orig, shifted +8ms (384 samples) in clean
        for i in 9600..14400 {
            let v = (i as f32 * 0.1).sin();
            orig[i] = v;
            clean[i + 384] = v;
        }
        let lag = estimate_envelope_lag_samples(&orig, &clean, sr, 40);
        assert!((lag - 384).abs() <= 96, "expected ~384 sample lag, got {lag}");
    }
    #[test]
    fn zero_strength_returns_exact_original_and_spectral_cancel_works() {
        let orig = vec![0.1, -0.2, 0.3, -0.4, 0.5];
        let clean = vec![0.0; 3];
        assert_eq!(
            blend_strength_phase_coherent(&orig, &clean, 2, 6.0, 0.0),
            orig
        );
        assert_eq!(
            blend_strength_spectral(&orig, &clean, 48_000, 0.0, None).unwrap(),
            orig
        );
        let cancel = AtomicBool::new(true);
        let long_o = vec![0.25_f32; 4096];
        let long_c = vec![0.15_f32; 4096];
        assert!(blend_strength_spectral(&long_o, &long_c, 48_000, 0.5, Some(&cancel)).is_err());
    }
    #[test]
    fn gain_match() {
        assert!(
            (compute_speech_gated_gain_db(&vec![0.5; 4800], &vec![0.25; 4800], 48000) - 6.02).abs()
                < 0.1
        );
    }
    #[test]
    fn unity_crossfade() {
        let a = vec![1.0; 8];
        let b = vec![1.0; 8];
        let y = overlap_add_chunks(&[a, b], 4, 4, 12);
        assert!(y.iter().all(|v| (*v - 1.0).abs() < 0.01));
    }

    #[test]
    fn read_wav_range_and_stereo_fold_match_full_read() {
        let p = temp_wav("range_stereo");
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 48_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut w = hound::WavWriter::create(&p, spec).unwrap();
        let frames = 10_000usize;
        let mut expected = Vec::with_capacity(frames);
        for i in 0..frames {
            let l = ((i as f32) * 0.01).sin() * 0.6;
            let r = ((i as f32) * 0.02).cos() * 0.4;
            w.write_sample(l).unwrap();
            w.write_sample(r).unwrap();
            expected.push((l + r) * 0.5);
        }
        w.finalize().unwrap();

        let (full, sr, ch) = read_wav_f32(&p).unwrap();
        assert_eq!((sr, ch), (48_000, 2));
        assert_eq!(full.len(), frames);
        for (a, b) in full.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        let (slice, sr2, ch2) = read_wav_range_f32(&p, 1234, 2500).unwrap();
        assert_eq!((sr2, ch2), (48_000, 2));
        assert_eq!(slice.len(), 2500);
        for (a, b) in slice.iter().zip(expected[1234..3734].iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        // Range past EOF returns empty safely
        let (empty, _, _) = read_wav_range_f32(&p, frames + 50, 100).unwrap();
        assert!(empty.is_empty());

        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn compute_peaks_from_wav_matches_in_memory_peaks() {
        let p = temp_wav("peaks");
        // Larger than STREAM_BLOCK_FRAMES (65536) to exercise multi-block streaming
        let samples: Vec<f32> = (0..150_000)
            .map(|i| {
                let env = ((i as f32) / 150_000.0 * 9.0).sin().abs();
                ((i as f32) * 0.07).sin() * env
            })
            .collect();
        write_wav_f32(&p, &samples, 48_000, 1).unwrap();

        let expected = compute_peaks(&samples, 240);
        let (streamed, total_frames, sr, ch) = compute_peaks_from_wav(&p, 240).unwrap();
        assert_eq!((total_frames, sr, ch), (samples.len(), 48_000, 1));
        assert_eq!(streamed.len(), expected.len());
        for (idx, (a, b)) in streamed.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-6,
                "bar {idx} mismatch: streamed={a} vs in_mem={b}"
            );
        }

        // Also test small file where total_frames < num_bars
        let p_small = temp_wav("peaks_small");
        let tiny = vec![0.1_f32, -0.5, 0.8, 0.2];
        write_wav_f32(&p_small, &tiny, 48_000, 1).unwrap();
        let (s_small, n_small, _, _) = compute_peaks_from_wav(&p_small, 16).unwrap();
        assert_eq!(n_small, 4);
        assert_eq!(s_small, compute_peaks(&tiny, 16));

        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_file(&p_small);
    }

    #[test]
    fn validate_output_wav_catches_nan_silence_and_accepts_valid() {
        let p_in = temp_wav("val_in");
        let p_ok = temp_wav("val_ok");
        let p_nan = temp_wav("val_nan");
        let p_silent = temp_wav("val_silent");

        let active: Vec<f32> = (0..70_000).map(|i| (i as f32 * 0.03).sin() * 0.4).collect();
        let mut with_nan = active.clone();
        with_nan[69_000] = f32::NAN;
        let silent = vec![0.0_f32; 70_000];

        write_wav_f32(&p_in, &active, 48_000, 1).unwrap();
        write_wav_f32(&p_ok, &active, 48_000, 1).unwrap();
        write_wav_f32(&p_nan, &with_nan, 48_000, 1).unwrap();
        write_wav_f32(&p_silent, &silent, 48_000, 1).unwrap();

        assert!(validate_output_wav(&p_in, &p_ok).is_ok());
        assert!(validate_output_wav(&p_in, &p_nan).is_err());
        assert!(validate_output_wav(&p_in, &p_silent).is_err());
        // Silent input + silent output is allowed
        assert!(validate_output_wav(&p_silent, &p_silent).is_ok());

        // Wrong sample rate is rejected
        let p_wrong_sr = temp_wav("val_wrong_sr");
        write_wav_f32(&p_wrong_sr, &active, 32_000, 1).unwrap();
        assert!(validate_output_wav(&p_in, &p_wrong_sr).is_err());

        // Severely truncated (half-length) output is rejected
        let p_trunc = temp_wav("val_trunc");
        write_wav_f32(&p_trunc, &active[..35_000], 48_000, 1).unwrap();
        assert!(validate_output_wav(&p_in, &p_trunc).is_err());

        // Slight model framing pad/trim (within 100ms / 4800 frames) is accepted
        let p_slight_trim = temp_wav("val_slight_trim");
        write_wav_f32(&p_slight_trim, &active[..69_000], 48_000, 1).unwrap();
        assert!(validate_output_wav(&p_in, &p_slight_trim).is_ok());

        let _ = std::fs::remove_file(&p_in);
        let _ = std::fs::remove_file(&p_ok);
        let _ = std::fs::remove_file(&p_nan);
        let _ = std::fs::remove_file(&p_silent);
        let _ = std::fs::remove_file(&p_wrong_sr);
        let _ = std::fs::remove_file(&p_trunc);
        let _ = std::fs::remove_file(&p_slight_trim);
    }

    #[test]
    fn match_wav_frame_count_respects_cancellation_and_pads_or_trims() {
        let p_src = temp_wav("match_src");
        let p_dst = temp_wav("match_dst");
        let samples: Vec<f32> = (0..10_000).map(|i| (i as f32 * 0.02).sin() * 0.5).collect();
        write_wav_f32(&p_src, &samples, 48_000, 1).unwrap();

        let cancel = AtomicBool::new(true);
        assert!(match_wav_frame_count(&p_src, &p_dst, 12_000, Some(&cancel)).is_err());
        assert!(!p_dst.exists());

        cancel.store(false, Ordering::Relaxed);
        match_wav_frame_count(&p_src, &p_dst, 12_000, Some(&cancel)).unwrap();
        let (padded, sr, ch) = read_wav_f32(&p_dst).unwrap();
        assert_eq!((padded.len(), sr, ch), (12_000, 48_000, 1));
        assert_eq!(padded[11_999], 0.0);

        let _ = std::fs::remove_file(&p_src);
        let _ = std::fs::remove_file(&p_dst);
    }

    #[test]
    fn streaming_blends_match_in_memory_blends() {
        let sr = 48_000;
        let len = 80_000usize; // > STREAM_BLOCK_FRAMES (65536) to test sliding window refill
        let orig: Vec<f32> = (0..len)
            .map(|i| {
                let t = i as f32 / sr as f32;
                (2.0 * std::f32::consts::PI * 300.0 * t).sin() * 0.4
                    + (2.0 * std::f32::consts::PI * 1100.0 * t).sin() * 0.15
            })
            .collect();
        // Create clean shifted by +6 samples and attenuated slightly
        let mut clean = vec![0.0_f32; len];
        for i in 6..len {
            let t = (i - 6) as f32 / sr as f32;
            clean[i] = (2.0 * std::f32::consts::PI * 300.0 * t).sin() * 0.3;
        }

        let p_orig = temp_wav("blend_orig");
        let p_clean = temp_wav("blend_clean");
        let p_out_pc = temp_wav("blend_out_pc");
        let p_out_sp = temp_wav("blend_out_sp");
        write_wav_f32(&p_orig, &orig, sr, 1).unwrap();
        write_wav_f32(&p_clean, &clean, sr, 1).unwrap();

        // Phase-coherent streaming vs in-memory
        let lag = estimate_lag_samples(&orig, &clean, 24);
        let orig_al = align_signal(&orig, lag, len);
        let gain_db = compute_speech_gated_gain_db(&orig_al, &clean, sr);
        let mem_pc = blend_strength_phase_coherent(&orig, &clean, lag, gain_db, 0.55);
        blend_wav_phase_coherent_streaming(&p_orig, &p_clean, &p_out_pc, 0.55, None).unwrap();
        let (str_pc, _, _) = read_wav_f32(&p_out_pc).unwrap();
        assert_eq!(str_pc.len(), mem_pc.len());
        let max_err_pc = str_pc
            .iter()
            .zip(mem_pc.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err_pc < 1e-4, "phase-coherent streaming mismatch: {max_err_pc}");

        // Spectral streaming vs in-memory
        let mem_sp = blend_strength_spectral(&orig, &clean, sr, 0.55, None).unwrap();
        blend_wav_spectral_streaming(&p_orig, &p_clean, &p_out_sp, 0.55, None).unwrap();
        let (str_sp, _, _) = read_wav_f32(&p_out_sp).unwrap();
        assert_eq!(str_sp.len(), mem_sp.len());
        let max_err_sp = str_sp
            .iter()
            .zip(mem_sp.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err_sp < 1e-4, "spectral streaming mismatch: {max_err_sp}");

        // Cancellation check
        let cancel = AtomicBool::new(true);
        assert!(
            blend_wav_phase_coherent_streaming(&p_orig, &p_clean, &p_out_pc, 0.5, Some(&cancel))
                .is_err()
        );
        assert!(
            blend_wav_spectral_streaming(&p_orig, &p_clean, &p_out_sp, 0.5, Some(&cancel)).is_err()
        );

        let _ = std::fs::remove_file(&p_orig);
        let _ = std::fs::remove_file(&p_clean);
        let _ = std::fs::remove_file(&p_out_pc);
        let _ = std::fs::remove_file(&p_out_sp);
    }

    #[test]
    fn incremental_overlap_add_matches_batch_overlap_add() {
        let chunks: Vec<Vec<f32>> = (0..5)
            .map(|ci| {
                let len = if ci == 4 { 73 } else { 120 };
                (0..len)
                    .map(|j| ((ci * 100 + j) as f32 * 0.13).sin() * 0.7)
                    .collect()
            })
            .collect();
        let hop = 96;
        let overlap = 24;
        let total_len = 4 * hop + 73;

        let expected = overlap_add_chunks(&chunks, hop, overlap, total_len);
        let mut adder = IncrementalOverlapAdder::new(hop, overlap, total_len);
        let mut actual = Vec::with_capacity(total_len);
        for (i, ch) in chunks.iter().enumerate() {
            adder
                .push_chunk(ch, i + 1 == chunks.len(), |s| {
                    actual.push(s);
                    Ok(())
                })
                .unwrap();
        }
        assert_eq!(adder.emitted(), total_len);
        assert_eq!(actual.len(), expected.len());
        let max_err = actual
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 1e-6, "incremental overlap-add mismatch: {max_err}");
    }
}
