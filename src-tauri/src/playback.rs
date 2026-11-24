use crate::dsp;
use crate::types::{ListenMode, PlaybackState};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Thread-safe shared audio playback state read directly by the cpal audio callback.
struct AudioShared {
    sample_rate: u32,
    /// Original 48 kHz mono float32 samples for the loaded playback window (aligned to clean).
    orig: Arc<Vec<f32>>,
    /// Cleaned 48 kHz mono float32 samples (lag-aligned to orig when phase-coherent).
    clean: Arc<Vec<f32>>,
    /// Noise-only residual (orig_aligned - clean) for Isolate Voice.
    noise: Arc<Vec<f32>>,
    /// Precomputed STFT original-phase target buffer (`|STFT(sidon)| × ∠Original`) for 0..99% Full Rescue blending.
    blend_clean: Option<Arc<Vec<f32>>>,
    /// Whether time-domain dry/wet blending is phase-coherent (`true` for Isolate/Enhance, `false` for Sidon).
    phase_coherent: bool,
    /// Linear gain multiplier applied to `clean` during A/B preview for speech-gated LUFS matching.
    clean_gain_linear: f32,
    /// Start offset of this playback buffer inside the full media timeline (seconds).
    window_start_sec: f64,
    /// Current sample cursor relative to `orig` (0..orig.len()).
    cursor: usize,
    /// Loop start and end sample indices relative to `orig`.
    loop_start: usize,
    loop_end: usize,
    loop_enabled: bool,
    playing: bool,
    mode: ListenMode,
    prev_mode: ListenMode,
    /// Crossfade progress (0..CROSSFADE_SAMPLES) on mode changes for click-free A/B switches.
    xfade_pos: usize,
    /// Normalized cleaning strength in `0.0..=1.0` (`1.0` = 100% full clean).
    strength: f32,
    /// Continuous 0..1 crossfade state slewing smoothly between STFT original-phase (0.0) and pure Sidon (1.0),
    /// preventing discontinuities even when rapidly reversing across the 99% <-> 100% boundary.
    sidon_full_mix: f32,
    /// Monotonic generations committed to this player so stale background jobs can never overwrite newer audio.
    applied_media_gen: u64,
    applied_preview_gen: u64,
    /// Deferred seek target when the user clicks outside the currently loaded bracket before the new preview arrives.
    pending_seek_sec: Option<f64>,
}

const CROSSFADE_SAMPLES: usize = 480; // 10 ms at 48 kHz

impl AudioShared {
    fn sample_for_mode(&self, idx: usize, mode: ListenMode) -> f32 {
        let orig = self.orig.get(idx).copied().unwrap_or(0.0);
        let clean = self.clean.get(idx).copied().unwrap_or(0.0);
        match mode {
            ListenMode::Original => orig,
            ListenMode::Cleaned => {
                let c_matched = clean * self.clean_gain_linear;
                let dry = dsp::perceptual_dry_mix(self.strength);
                let out = if self.phase_coherent {
                    if dry > 0.0 {
                        c_matched + dry * (orig - c_matched)
                    } else {
                        c_matched
                    }
                } else {
                    let stft_full = self
                        .blend_clean
                        .as_ref()
                        .and_then(|v| v.get(idx).copied())
                        .unwrap_or(c_matched);
                    let stft_blended = if dry > 0.0 {
                        stft_full + dry * (orig - stft_full)
                    } else {
                        stft_full
                    };
                    let m = self.sidon_full_mix;
                    if m >= 0.9999 {
                        c_matched
                    } else if m <= 0.0001 {
                        stft_blended
                    } else {
                        stft_blended * (1.0 - m) + c_matched * m
                    }
                };
                out.clamp(-0.98, 0.98)
            }
            ListenMode::Noise => {
                let n = self.noise.get(idx).copied().unwrap_or(orig - clean);
                n.clamp(-0.98, 0.98)
            }
        }
    }

    fn next_sample(&mut self) -> f32 {
        if !self.playing || self.orig.is_empty() {
            return 0.0;
        }
        let len = self.orig.len();
        let end = self.loop_end.min(len);
        let start = self.loop_start.min(end);
        if end == 0 {
            self.playing = false;
            return 0.0;
        }
        if self.cursor >= end {
            if self.loop_enabled {
                self.cursor = start;
            } else {
                self.playing = false;
                return 0.0;
            }
        }
        let idx = self.cursor;
        let out = if self.xfade_pos < CROSSFADE_SAMPLES && self.prev_mode != self.mode {
            let t = self.xfade_pos as f32 / CROSSFADE_SAMPLES as f32;
            let a = self.sample_for_mode(idx, self.prev_mode);
            let b = self.sample_for_mode(idx, self.mode);
            self.xfade_pos += 1;
            a * (1.0 - t) + b * t
        } else {
            self.prev_mode = self.mode;
            self.sample_for_mode(idx, self.mode)
        };
        let target_full = if self.strength >= 0.995 { 1.0_f32 } else { 0.0_f32 };
        let step = 1.0_f32 / CROSSFADE_SAMPLES as f32;
        if (self.sidon_full_mix - target_full).abs() <= step {
            self.sidon_full_mix = target_full;
        } else if self.sidon_full_mix < target_full {
            self.sidon_full_mix += step;
        } else {
            self.sidon_full_mix -= step;
        }
        self.cursor += 1;
        out
    }
}

/// Native Rust cpal A/B/Noise streaming player.
/// Owns a dedicated OS thread holding the `!Send` cpal::Stream so AppState remains Send + Sync.
pub struct AudioPlayer {
    shared: Arc<Mutex<AudioShared>>,
    stream_ok: Arc<AtomicBool>,
}

impl AudioPlayer {
    pub fn new() -> Self {
        let empty = Arc::new(Vec::new());
        let shared = Arc::new(Mutex::new(AudioShared {
            sample_rate: 48_000,
            orig: Arc::clone(&empty),
            clean: Arc::clone(&empty),
            noise: empty,
            blend_clean: None,
            phase_coherent: true,
            clean_gain_linear: 1.0,
            window_start_sec: 0.0,
            cursor: 0,
            loop_start: 0,
            loop_end: 0,
            loop_enabled: true,
            playing: false,
            mode: ListenMode::Cleaned,
            prev_mode: ListenMode::Cleaned,
            xfade_pos: CROSSFADE_SAMPLES,
            strength: 1.0,
            sidon_full_mix: 1.0,
            applied_media_gen: 0,
            applied_preview_gen: 0,
            pending_seek_sec: None,
        }));
        let stream_ok = Arc::new(AtomicBool::new(false));

        let shared_thread = Arc::clone(&shared);
        let ok_thread = Arc::clone(&stream_ok);
        std::thread::Builder::new()
            .name("audiopolish-cpal".into())
            .spawn(move || {
                Self::run_audio_thread(shared_thread, ok_thread);
            })
            .ok();

        Self { shared, stream_ok }
    }

    fn run_audio_thread(shared: Arc<Mutex<AudioShared>>, stream_ok: Arc<AtomicBool>) {
        let host = cpal::default_host();
        let Some(device) = host.default_output_device() else {
            return;
        };
        let Ok(default_cfg) = device.default_output_config() else {
            return;
        };

        let channels = default_cfg.channels() as usize;
        let device_sr = default_cfg.sample_rate().0;
        let config: cpal::StreamConfig = default_cfg.into();

        // Linear resampler state in case OS output device runs at 44.1 kHz instead of 48 kHz
        let mut frac_pos: f64 = 0.0;
        let mut cur_s: f32 = 0.0;
        let mut next_s: f32 = 0.0;

        let shared_cb = Arc::clone(&shared);
        let stream = device.build_output_stream(
            &config,
            move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                let mut guard = shared_cb.lock();
                let src_sr = guard.sample_rate.max(8_000) as f64;
                let ratio = src_sr / (device_sr.max(8_000) as f64);

                for frame in data.chunks_mut(channels) {
                    let s = if (ratio - 1.0).abs() < 1e-4 {
                        guard.next_sample()
                    } else {
                        while frac_pos >= 1.0 {
                            cur_s = next_s;
                            next_s = guard.next_sample();
                            frac_pos -= 1.0;
                        }
                        let interp = cur_s + (next_s - cur_s) * (frac_pos as f32);
                        frac_pos += ratio;
                        interp
                    };
                    for ch in frame.iter_mut() {
                        *ch = s;
                    }
                }
            },
            |_err| {},
            None,
        );

        if let Ok(stream) = stream {
            if stream.play().is_ok() {
                stream_ok.store(true, Ordering::Relaxed);
                // Keep thread alive for the lifetime of the application
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(3600));
                }
            }
        }
    }

    pub fn is_available(&self) -> bool {
        self.stream_ok.load(Ordering::Relaxed)
    }

    /// Atomically invalidate older media sessions and pause playback before loading a new clip.
    pub fn invalidate_media(&self, media_gen: u64) {
        let mut g = self.shared.lock();
        if media_gen > g.applied_media_gen {
            g.applied_media_gen = media_gen;
            g.applied_preview_gen = 0;
        }
        g.pending_seek_sec = None;
        g.playing = false;
    }

    /// Load a sample-locked Original + Cleaned + Noise preview window into the native player.
    /// Atomically checks `(media_gen, preview_gen)` under the player lock so stale renders can never overwrite newer audio.
    /// Drops replaced audio buffers *after* releasing the mutex so the real-time cpal callback never stalls on deallocation.
    /// Returns `true` if applied, `false` if rejected as stale.
    #[allow(clippy::too_many_arguments)]
    pub fn load_buffers(
        &self,
        media_gen: u64,
        preview_gen: u64,
        sample_rate: u32,
        window_start_sec: f64,
        orig: Arc<Vec<f32>>,
        clean: Arc<Vec<f32>>,
        noise: Arc<Vec<f32>>,
        blend_clean: Option<Arc<Vec<f32>>>,
        phase_coherent: bool,
        gain_match_db: f32,
        preserve_playing: bool,
    ) -> bool {
        let old_buffers = {
            let mut g = self.shared.lock();
            if media_gen < g.applied_media_gen
                || (media_gen == g.applied_media_gen && preview_gen < g.applied_preview_gen)
            {
                return false;
            }
            let old_media_gen = g.applied_media_gen;
            let old_window_start = g.window_start_sec;
            let old_abs_sec = old_window_start + (g.cursor as f64 / g.sample_rate.max(1) as f64);

            g.applied_media_gen = media_gen;
            g.applied_preview_gen = preview_gen;

            let len = orig.len().min(clean.len());
            let was_playing = g.playing;
            let new_dur_sec = len as f64 / sample_rate.max(1) as f64;
            let new_window_end = window_start_sec + new_dur_sec;

            g.sample_rate = sample_rate;
            g.window_start_sec = window_start_sec;
            let old_orig = std::mem::replace(&mut g.orig, orig);
            let old_clean = std::mem::replace(&mut g.clean, clean);
            let old_noise = std::mem::replace(&mut g.noise, noise);
            let old_blend = std::mem::replace(&mut g.blend_clean, blend_clean);
            g.phase_coherent = phase_coherent;
            g.clean_gain_linear = 10f32.powf(gain_match_db / 20.0);
            g.sidon_full_mix = if g.strength >= 0.995 { 1.0 } else { 0.0 };
            g.loop_start = 0;
            g.loop_end = len;

            if len == 0 {
                g.cursor = 0;
                g.pending_seek_sec = None;
            } else if let Some(target_sec) = g.pending_seek_sec.take() {
                if target_sec >= window_start_sec - 0.05 && target_sec <= new_window_end + 0.05 {
                    let rel = (target_sec - window_start_sec).max(0.0);
                    g.cursor = ((rel * sample_rate as f64) as usize).min(len.saturating_sub(1));
                } else {
                    g.cursor = 0;
                }
            } else if old_media_gen == media_gen
                && (window_start_sec - old_window_start).abs() < 0.05
            {
                // Same bracket (e.g. A/B/C preset switch): preserve exact sample cursor seamlessly
                if g.cursor >= len {
                    g.cursor = 0;
                }
            } else if old_media_gen == media_gen
                && old_abs_sec >= window_start_sec
                && old_abs_sec < new_window_end
            {
                // Overlapping bracket shift: preserve absolute timeline position
                let rel = (old_abs_sec - window_start_sec).max(0.0);
                g.cursor = ((rel * sample_rate as f64) as usize).min(len.saturating_sub(1));
            } else {
                g.cursor = 0;
            }

            g.playing = preserve_playing && was_playing && len > 0;
            (old_orig, old_clean, old_noise, old_blend)
        };
        drop(old_buffers);
        true
    }

    pub fn play(&self) -> PlaybackState {
        let mut g = self.shared.lock();
        if !g.orig.is_empty() {
            if g.cursor >= g.loop_end {
                g.cursor = g.loop_start;
            }
            g.playing = true;
        }
        Self::snapshot(&g)
    }

    pub fn pause(&self) -> PlaybackState {
        let mut g = self.shared.lock();
        g.playing = false;
        Self::snapshot(&g)
    }

    pub fn seek_timeline_sec(&self, timeline_sec: f64) -> PlaybackState {
        let mut g = self.shared.lock();
        let dur_sec = g.orig.len() as f64 / g.sample_rate.max(1) as f64;
        let window_end = g.window_start_sec + dur_sec;
        if !g.orig.is_empty()
            && timeline_sec >= g.window_start_sec - 0.05
            && timeline_sec <= window_end + 0.05
        {
            let rel = (timeline_sec - g.window_start_sec).max(0.0);
            let idx = (rel * g.sample_rate as f64) as usize;
            g.cursor = idx.min(g.orig.len().saturating_sub(1));
            g.pending_seek_sec = None;
        } else {
            // Clicked outside current buffer; apply once the new bracket loads
            g.pending_seek_sec = Some(timeline_sec.max(0.0));
        }
        Self::snapshot(&g)
    }

    pub fn set_mode(&self, mode: ListenMode) -> PlaybackState {
        let mut g = self.shared.lock();
        if g.mode != mode {
            g.prev_mode = g.mode;
            g.mode = mode;
            g.xfade_pos = 0;
        }
        Self::snapshot(&g)
    }

    pub fn set_strength(&self, strength: f32) -> PlaybackState {
        let mut g = self.shared.lock();
        let s = if strength.is_finite() {
            strength.clamp(0.0, 1.0)
        } else {
            1.0
        };
        g.strength = s;
        if !g.playing {
            g.sidon_full_mix = if s >= 0.995 { 1.0 } else { 0.0 };
        }
        Self::snapshot(&g)
    }

    pub fn set_loop(&self, enabled: bool) -> PlaybackState {
        let mut g = self.shared.lock();
        g.loop_enabled = enabled;
        Self::snapshot(&g)
    }

    pub fn state(&self) -> PlaybackState {
        let g = self.shared.lock();
        Self::snapshot(&g)
    }

    fn snapshot(g: &AudioShared) -> PlaybackState {
        let pos = g.window_start_sec + (g.cursor as f64 / g.sample_rate.max(1) as f64);
        PlaybackState {
            playing: g.playing,
            position_sec: pos,
            mode: g.mode,
            strength: g.strength,
        }
    }
}
