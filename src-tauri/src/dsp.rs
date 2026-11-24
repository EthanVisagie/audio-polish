use std::path::Path;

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

pub fn blend_room_tone(orig: &[f32], clean: &[f32], lag_samples: i32, room_mix: f32) -> Vec<f32> {
    if room_mix <= 0.0 {
        return clean.to_vec();
    }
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
            c + room_mix * (o - c)
        })
        .collect()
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
        assert_eq!(blend_room_tone(&[1.0], &[0.0], 0, 0.0), vec![0.0]);
        assert_eq!(compute_noise_residual(&[1.0], &[0.2], 0), vec![0.8]);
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
