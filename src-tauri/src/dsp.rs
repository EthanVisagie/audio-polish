use rustfft::{num_complex::Complex, FftPlanner};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

pub fn read_wav_f32(path: &Path) -> Result<(Vec<f32>, u32, u16), String> {
    let mut reader = hound::WavReader::open(path).map_err(|e| e.to_string())?;
    let spec = reader.spec();
    if spec.channels == 0 {
        return Err("WAV has no channels".into());
    }
    let mut interleaved = Vec::new();
    match spec.sample_format {
        hound::SampleFormat::Float => {
            for s in reader.samples::<f32>() {
                interleaved.push(s.map_err(|e| e.to_string())?);
            }
        }
        hound::SampleFormat::Int => match spec.bits_per_sample {
            8 => {
                for s in reader.samples::<i8>() {
                    interleaved.push(s.map_err(|e| e.to_string())? as f32 / 128.0);
                }
            }
            16 => {
                for s in reader.samples::<i16>() {
                    interleaved.push(s.map_err(|e| e.to_string())? as f32 / 32768.0);
                }
            }
            24 => {
                for s in reader.samples::<i32>() {
                    interleaved.push(s.map_err(|e| e.to_string())? as f32 / 8_388_608.0);
                }
            }
            32 => {
                for s in reader.samples::<i32>() {
                    interleaved.push(s.map_err(|e| e.to_string())? as f32 / 2_147_483_648.0);
                }
            }
            b => return Err(format!("Unsupported PCM bit depth: {b}")),
        },
    }
    let channels = spec.channels as usize;
    let frames = interleaved.len() / channels;
    let mut mono = Vec::with_capacity(frames);
    for frame in interleaved.chunks(channels) {
        mono.push(frame.iter().sum::<f32>() / channels as f32);
    }
    Ok((mono, spec.sample_rate, spec.channels))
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
/// invoking `emit(idx, stft_sample)` for every sample `0..len` and checking `cancel` periodically.
fn stream_stft_orig_phase<FOrig, FTarget, FEmit>(
    len: usize,
    cancel: Option<&AtomicBool>,
    mut get_orig: FOrig,
    mut get_target: FTarget,
    mut emit: FEmit,
) -> Result<(), String>
where
    FOrig: FnMut(usize) -> f32,
    FTarget: FnMut(usize) -> f32,
    FEmit: FnMut(usize, f32),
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
                (get_orig(idx), get_target(idx))
            } else {
                (0.0, 0.0)
            };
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
                emit(out_idx, sample);
            }
        }

        // Shift sliding accumulator left by HOP
        ola.copy_within(HOP..N_FFT, 0);
        ola[N_FFT - HOP..].fill(0.0);
        win_sum.copy_within(HOP..N_FFT, 0);
        win_sum[N_FFT - HOP..].fill(0.0);

        pos += HOP;
    }

    // Flush any remaining finalized samples still in the accumulator within `PAD..PAD+len`
    for k in 0..N_FFT {
        let abs_pos = pos + k;
        if abs_pos >= PAD && abs_pos < PAD + len {
            let out_idx = abs_pos - PAD;
            let denom = win_sum[k];
            let sample = if denom > 1e-6 { ola[k] / denom } else { 0.0 };
            emit(out_idx, sample);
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
        |i| orig_aligned[i],
        |i| target_matched[i],
        |i, v| out[i] = v,
    );
    out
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

    let orig_at = |i: usize| -> f32 {
        let oi = i as i32 - env_lag;
        if oi >= 0 && (oi as usize) < orig.len() {
            orig[oi as usize]
        } else {
            0.0
        }
    };

    let mut out = vec![0.0_f32; out_len];
    stream_stft_orig_phase(
        out_len,
        cancel,
        orig_at,
        |i| clean[i] * gain_lin,
        |i, sc| {
            let o = orig_at(i);
            out[i] = (sc + dry * (o - sc)) * out_scale;
        },
    )?;
    Ok(out)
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
}
