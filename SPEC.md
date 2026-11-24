# Audio Polish — Project Spec (v1)

## 1. Product Concept & Core Positioning

* **Working Name:** Audio Polish *(check naming/trademark before public release; keep primary action button labels as **Clean Audio** / **Clean All (N)** so users never confuse it with "Clear queue" or the Polish language)*
* **Goal:** A dead-simple, open-source, cross-platform desktop app that delivers noticeably better dialogue cleanup than Premiere Pro and DaVinci Resolve's built-in tools—running 100% locally with zero subscriptions, cloud uploads, or Python/Conda setup.
* **Primary Launch Audience:**
  * **Primary:** DaVinci Resolve Free users (locked out of Studio's AI Voice Isolation) and Premiere Pro editors frustrated with Enhance Speech's synthetic artifacts or cloud limits.
  * **Secondary:** Solo video creators, YouTubers, and podcasters who want clean dialogue without learning audio engineering.
* **Design Ethos:** *Apple-level simplicity.* Brutally cut settings and technical jargon from the main interface. Put visual craft into the hero interactive waveform so the app feels polished, responsive, and unmistakably pro—without ever overwhelming a non-technical editor.
* **Form Factor Decision (v1):** Standalone drag-and-drop desktop app, not an NLE audio plugin.
  * **Why:** The highest-quality restoration models (RE-USE and Sidon) use bi-directional/offline architectures that cannot run at low latency inside a live video timeline. Neither Premiere nor Resolve supports ARA2 offline plugin caching, and Resolve locks workflow scripting behind the paid Studio tier.

---

## 2. Core Workflow & UX

### First-Run Experience (Instant Offline Use)
* **Default Model Bundled In-App:** Bundle the default **Clean & Enhance** checkpoint (RE-USE, ~38 MB `f32` / ~19 MB `f16`) directly inside the installer. Users can drop a clip and clean audio **100% offline from second zero** with no first-run download wait.
* **Lazy On-Demand Downloads:** **Isolate** and **Full Rescue** download on demand the first time the user selects those cards, with clear progress, resumable transfers, and SHA-256 verification.

### Single-Screen Main Flow
1. **Drop Zone & Batch Queue:** Drag individual files or an entire shoot folder directly into the app, click **`Open File`** to browse via OS file picker, or click the subtle *"or try a noisy sample clip"* link inside the empty drop zone so first-time users can experience the app in 3 seconds without hunting for test footage.
   * **Supported Formats (v1):** `.mp4`, `.mov`, `.mkv`, `.mxf`, `.webm`, `.wav`, `.flac`, `.aiff`, `.mp3`, `.m4a`.
   * **Explicitly Unsupported (v1):** Proprietary camera RAW containers (`.braw`, `.r3d`) — display a friendly inline message guiding editors to export a dialogue WAV or proxy first.
   * **Visible Per-Clip Override Badges & "Apply to All":** Show subtle compact chips on queue rows whenever a clip has a custom mic channel (`Ch 1`, `Ch 2`) or non-default preset, with a one-click **"Apply to All"** action so editors never accidentally batch-render a shoot with mismatched settings.

### Visual Identity & Window Geometry
* **Aesthetic:** Nothing OS-inspired hyper-minimalism—pure matte OLED black (`#000000`), elevated dark charcoal pills (`#161618`), razor-thin `1px` hairline borders (`rgba(255,255,255,0.16)`), clean bold geometric sans typography (no retro pixel/video-game font, no decorative status dots), high-contrast white Cleaned waveform over faint grey Original ghost waveform, and a single surgical crimson playhead (`#e13b3b`). Zero DAW knobs, zero gradients, zero engineering jargon in the GUI.
* **Compact Horizontal Layout (~760×340 px default floating deck):** Wide rather than tall so it sits cleanly above or below a Premiere/Resolve timeline without covering the video viewer:
  * **1. Drop Screen:** Clean downward drop arrow icon, drag-and-drop frame, **`Open File…`** button, and subtle *"or try a sample clip"* link.
  * **2. Preview & Clean (2-Column):**
    * **Left Column (~220 px):** 3 clean title-only preset buttons (`Isolate Voice`, `Clean & Enhance`, `Full Rescue`—no subtext clutter, no red dots), compact `Room Tone` pill (`Natural | Bal | Full`), and high-contrast white **`Clean Audio`** button.
    * **Right Column (~500 px):** Pure uncluttered ghost-overlay waveform (no marketing captions or floating bracket labels) + compact transport bar (`Play`, `01:42 / 14:22`, clickable loop-length selector `10s / 20s / 30s / 1m`, `Original | Cleaned`, plus a plain-English **`🎧 Noise only`** button on Isolate).
  * **3. Cleaning → Centered Done Screen:** Clicking **`Clean Audio`** sweeps cleanly across the waveform, then transitions into a calm, centered **Done** view: **`Done`** centered at top → one tactile centered draggable file card (*"Drag into your editor or folder"*) → clean **`Copy File`** and **`Export / Save As…`** buttons underneath (with a quiet back/replay link).
  * *(Batch queue UI is kept out of the main single-file header until multiple files are dropped, keeping single-file usage completely distraction-free.)*
2. **Hero Waveform Centerpiece (60fps Canvas):**
   * **Ghost Before/After Overlay:** Displays the Original waveform as a translucent ghost silhouette behind the crisp, bright Cleaned waveform (using color-blind-safe contrast) so users immediately *see* the noise floor disappear between words. *(On Full Rescue/Sidon, render smoothed loudness envelopes rather than raw sample overlay so slight resynthesis timing shifts never look glitchy.)*
   * **Live Clean Sweep:** While processing runs, a glowing scanline sweeps across the waveform, smoothly collapsing the noisy floor into the cleaned waveform as chunks complete (respecting OS `prefers-reduced-motion`).
   * **Tactile 10-Second Preview Bracket:** Automatically jumps to the **first active speech region** on drop (skipping `00:00` pre-roll silence/slates) and loops by default so editors can critically audition breaths, sibilance, and room tails.
3. **3 Outcome-Based Presets + Universal 0%–100% Strength Slider:**
   * Clear, jargon-free preset cards (no model names, bitrates, or ML parameters on the main screen).
   * A single hairline **Strength** slider (`0%–100%`, default **`100%`**) works smoothly across all 3 presets: level-matched perceptual dB blending on phase-coherent presets (**Isolate Voice**, **Clean & Enhance**), and phase-safe STFT spectral magnitude blending (`|STFT(Sidon)| × ∠Original` for `0%–99%`, full neural resynthesis at `100%`) on **Full Rescue**.
4. **Instant Speech-Gated Loudness-Matched A/B Toggle:**
   * Powered by **native Rust streaming audio playback (`cpal`)** with two sample-locked disk streams and a short crossfade (~10 ms) on `Original ↔ Cleaned` switches—zero RAM bloat even on 2-hour stereo recordings (avoids loading multi-gigabyte Web Audio `AudioBuffer`s in the webview).
   * **Zero-Cost Speech-Gated LUFS Matching:** Use the cleaned output's energy envelope as the speech mask for both Original and Cleaned when computing preview gain offset—accurate speech-level matching with no extra VAD model required. Display a subtle *"Level-matched for A/B"* note so users aren't surprised if raw export level differs when Auto-Level is off.
5. **One Primary Action (`Clean Audio` / `Clean All (N)`):**
   * Non-destructive & atomic by default: write exports to a temporary file and **atomically rename** on completion (`clip_cleaned.mov` / `clip_cleaned.wav`, auto-incrementing on collision `_cleaned_2`) so a crash or full disk never leaves a half-written corrupted file in the user's project folder.
   * **Read-Only, Long-Path, Unicode & NAS Safety:** Handle Windows long paths (`\\?\`), Unicode filenames, and SMB/NAS drives cleanly. If a clip is dragged off a locked SD card or read-only volume, automatically fall back to a writable output folder instead of failing.
   * Once finished, users can play and A/B the full cleaned result immediately inside the app, click **Show in Folder**, hit **`Cmd/Ctrl + C` (Copy File)** to paste straight into Premiere/Resolve/Finder, or **drag the finished file directly out of the app into their NLE**.

### 10-Second Preview Mechanics
* **Smart Auto-Jump + Instant Pre-Render on Drop:** On file drop, use the pre-computed Rust peak envelope to place the 10-second bracket on the first high-energy speech region (never dead `00:00` pre-roll) and immediately pre-render just that single 10s slice with the fast bundled RE-USE model—so hitting `Space` right after drop plays clean dialogue with near-zero wait.
* **Looping by Default:** Loop the 10-second preview bracket by default (with a subtle loop icon toggle) so editors can flip `Original ↔ Cleaned` without playback stopping mid-phrase.
* **Instant Cross-Preset Comparison:** Cache each preset's 10-second preview output for the current bracket position so flipping between *Isolate*, *Clean & Enhance*, and *Full Rescue* on the exact same snippet is instantaneous once rendered.
* **Context Padding (`±2s`):** Extract and infer `±2 seconds` of padding around the 10-second bracket and trim it before playback so previews match full-file export without chunk-edge artifacts.
* **Debounce & Cancel:** Moving the preview bracket immediately cancels any in-flight preview inference and debounces before starting the new slice.
* **Latency Target:** `< 3s` on GPU / `< 6s` on modern CPU for a 10s *Clean & Enhance* snippet; show a clear inline "Previewing..." progress indicator for heavier presets (*Full Rescue*).
* *(Note: No unasked full-file background auto-rendering in v1—only the fast 10s preview pre-renders on drop, keeping GPU/VRAM free while NLEs are open and preserving laptop battery.)*

### Keyboard Shortcuts & Accessibility
* `Space`: Play / Pause
* `A` / `B` or `` ` `` (backtick): Flip Original ↔ Cleaned *(never hijack `Tab`, preserving standard keyboard focus navigation; disable all single-key shortcuts whenever any text input has focus)*
* `L`: Toggle 10s preview loop
* `Shift + Left` / `Shift + Right`: Nudge 10s preview bracket (avoids clashing with focused UI controls)
* `Cmd/Ctrl + Enter`: Clean Audio / Clean All
* `Cmd/Ctrl + C`: Copy finished output file to clipboard
* Session/recent-files recovery on reopen, screen-reader labels + keyboard fallback for waveform scrubbing, and color-blind-safe before/after waveform styling.

### Graceful Failure, Chunk Resume & Batch Queue Recovery
* **Per-Item Queue Controls:** Batch processing supports per-item status, **Retry**, **Skip**, **Cancel**, and **Show in Folder**.
* **Chunk-Level Resume:** Persist completed audio chunks to a temporary work directory during long files (e.g., 1–2 hour podcasts/interviews) so a crash, GPU hiccup, or user pause/cancel doesn't force restarting from 0%.
* **Graceful GPU → CPU Fallback (Crash, Shader Error, & NaN Guard):** If Vulkan or Metal fails at startup or mid-run—or silently emits `NaN`/`Inf`/all-zero output buffers due to Windows AMD/Intel `f16` driver quirks—automatically fall back to CPU and update the displayed ETA so the user knows why processing slowed down.
* **Real-World Edge Cases:** Handle corrupted/unsupported files, clips with no detectable speech, insufficient disk space, and guaranteed cleanup of stale temp files after successful export or explicit cancel.

### Subtle Advanced Options (Tucked in Gear / Export Popover)
Hidden from the main screen to keep first-time UX clean:
* **Output Location & Naming:** Choose between **"Save next to original (`_cleaned`)"** *(default)* or **"Save to `/Cleaned` subfolder (keep exact original filename)"**—keeping exact filenames makes batch **Relink Media / Replace Footage** in Resolve and Premiere effortless.
* **NLE Dual-Track Export (Off by default):** Remux both tracks into the video copy with **Track 1 = Cleaned** and **Track 2 = Original (Backup)** so normal players default to clean audio, while NLE editors still have the raw track available if needed. *(Default single-track cleaned export avoids Premiere/Resolve playing Original + Cleaned simultaneously at 0 dB when dragged onto a timeline.)*
* **Export Format Override:** Video pass-through vs. WAV-only sidecar (with preserved BWF/iXML timecode for NLE timeline round-trips); optional `.mov` container wrap for uncompressed 24-bit PCM audio on `.mp4` inputs.
* **Auto-Level Voice Export (Off by default):** Clearly separated from preview loudness matching. Normalizes exported dialogue to `-16 LUFS`. *(True-peak clipping protection at `-1 dBTP` is always active on every export regardless of this toggle.)*
* **Model Manager & Storage Path:** View/manage downloaded presets, choose model storage directory, and verify checksums.
* **Copy Diagnostics:** Zero telemetry or uploads—copies OS, GPU backend, app version, and recent local error logs to the clipboard for easy bug reports.

---

## 3. AI Model Stack & Preset Mapping

All three v1 checkpoints use commercial-friendly licenses to keep future open-core monetization options open. One model maps cleanly to each preset. *(Exact redistribution terms and GGUF conversion fidelity are verified in the Day-1 Spike below before shipping.)*

| UI Preset | Underlying Model | License | Size & Compute | Best For / Behavior |
| :--- | :--- | :--- | :--- | :--- |
| **1. Isolate Voice** | **Inworld Voice Isolator v1** (`voice-isolator-v1` offline) | Apache 2.0 | 64M params; native 48 kHz; 8s chunks; GPU or CPU | True phase-coherent voice isolation (no resynthesis). Strips traffic, AC hum, chatter, and music while keeping laughs, breaths, and natural mic tone intact. Does not fix heavy reverb or bad mics. |
| **2. Clean & Enhance** *(Default — Bundled)* | **NVIDIA NemotronLabs RE-USE** (offline checkpoint) | OpenMDW 1.1 (commercial-ready) | 9.6M params; 8–48 kHz; 30-layer bi-directional Mamba; very fast on CPU | The everyday 80% preset. Multilingual universal speech enhancement: removes noise, room echo, clipping, bandwidth limits, and cheap-mic flaws. Aggressively strips music. *(Avoid the separate real-time RE-USE checkpoint due to non-commercial licensing.)* |
| **3. Full Rescue** | **Sidon v0.1** (`sarulab-speech/sidon-v0.1`) | MIT (code, weights, w2v-BERT 2.0, DAC-style decoder) | ~250M total params; internal 16 kHz → 48 kHz output; offline batch chunks | Last-resort speech reconstruction across 100+ languages for otherwise unusable clips (extreme wind, heavy compression, distant mics). Heaviest compute; neural resynthesis tradeoff in exchange for rescuing otherwise unusable audio. *(Do not bundle DialogueSidon—CC BY-NC 4.0.)* |

### Strength / Room Tone Blending Policy
None of the three models expose a native neural "strength" parameter—each produces a single 100%-cleaned pass.
* **Isolate (Inworld):** Output is phase-aligned with input (`background = original - isolated`), enabling clean **Natural / Balanced / Full** room-tone blending with zero phasing.
* **Clean & Enhance (RE-USE):** Verify phase/group-delay alignment empirically during the Day-1 spike; enable **Natural / Balanced / Full** if phase-aligned (or after fixed delay compensation), otherwise omit.
* **Full Rescue (Sidon):** Resynthesized waveform is *not* phase-aligned with input—linear Dry/Wet blending causes metallic comb-filtering and is **never** offered on this preset.

---

## 4. Media & Audio Pipeline

### Bundled Static FFmpeg (LGPL Build)
* **Licensing:** Ship an **LGPL** static build of FFmpeg (no `--enable-gpl` encoders like `x264`/`x265`) along with required LGPL notices/source link to maintain full commercial/open-core compatibility. Only demuxing, `-c:v copy`, and LGPL audio codecs (`pcm_s24le`, native `aac`, `libmp3lame`, `libopus`, `flac`) are needed.
* **High-Quality Resampling (`soxr`):** Non-48 kHz sources (44.1 kHz podcasts, 96 kHz field recorders) are resampled to 48 kHz float32 for model inference using FFmpeg's `soxr` resampler. Video exports standardize on 48 kHz (video/NLE broadcast standard); audio-only exports default to 48 kHz or match original sample rate via `soxr`.
* **Consistent Cross-Chunk Gain & Overlap-Add:** Long-file chunking must use proper overlap-add crossfading with **fixed gain across chunks** (never independently normalizing each chunk, which causes audible volume pumping between loud and quiet sections).
* **Always-On True-Peak Safety Limiter (`-1 dBTP`):** Applied to every export (not just Auto-Level exports) to guarantee neural model overshoots never clip digitally.
* **Stereo, Dual-Mono & Multi-Track Handling:**
  * **Stereo vs. Dual-Mono (Lav + Boom):** Cameras frequently record dual-mono into a stereo track (Ch 1 = Lav, Ch 2 = Boom, often capturing the same voice with a slight millisecond acoustic delay). Check both channel difference and delay-adjusted correlation on import: if L and R are effectively identical (mono-in-stereo), process once; if distinct, offer a compact inline **Ch 1 / Ch 2 / Both** selector so editors can isolate just their good mic. When **Both** is selected, export Ch 1 and Ch 2 as **discrete cleaned channels**—never sum delayed mics to mono (which causes comb-filtering).
  * **Multi-Track Video (e.g., OBS `.mkv`, multi-track cameras):** Default to cleaning Track 1 (with a simple track selector shown only when `> 1` audio stream exists) and pass all unselected audio streams through untouched (`-c:a copy`).
* **Audio-Only Input Export Rules:**
  * Lossless inputs (`.wav`, `.flac`, `.aiff`) → export as **24-bit WAV** preserving **BWF/iXML timecode** for seamless NLE dialogue-stem round-trips.
  * Lossy inputs (`.mp3`, `.m4a`) → default to **24-bit 48 kHz WAV** (cleanest for dropping into an NLE) with an Export Popover option to match source format (high-bitrate `.m4a`/`.mp3`).
* **Video Pass-Through Remuxing (`-c:v copy`):**
  * Zero video re-encoding, seconds to write, zero lip-sync drift (preserving sample-exact duration, non-zero `start_time` offsets, AAC edit-list priming compensation, and VFR timestamps for Premiere's "Replace Footage" and Resolve timelines).
  * Preserve camera/NLE metadata: `-map_metadata 0` and SMPTE timecode/data streams (`-map 0:d?`) where container-compatible, keeping HDR color tags and rotation flags intact; tag app version and preset in output metadata.
  * **Container-Safe Audio Codecs:**
    * `.mov` / `.mkv` / `.mxf`: Mux uncompressed 24-bit PCM (`pcm_s24le`) for zero codec priming delay and zero audio generation loss.
    * `.mp4`: Mux high-bitrate AAC (`256–320 kbps`) for universal QuickTime / Premiere / Resolve compatibility (video stream is untouched; audio is encoded to AAC to avoid non-standard PCM-in-MP4). *(Note: If Linux support is added later, Resolve Free on Linux lacks AAC decoding—default Linux video output to PCM `.mov`.)*

---

## 5. Technical Architecture & Distribution

* **Desktop Shell:** **Tauri v2** (Rust backend + React/TypeScript frontend).
  * Lean desktop shell (~10–15 MB shell + LGPL FFmpeg + `audio.cpp` + ~38 MB bundled default RE-USE model; heavier models downloaded lazily on demand) and minimal RAM footprint—critical when editors run Premiere Pro or DaVinci Resolve alongside a 250M-parameter restoration model.
  * Rust handles FFmpeg/inference sidecar orchestration, **native streaming audio playback (`cpal`)**, pre-computed waveform peak envelopes (instant scrubbing even on 2-hour podcasts), chunk-level resume state, resumable SHA-256 model downloads, temp-file lifecycle cleanup, OS clipboard file copy, and native OS file drag-out (via Tauri drag plugin).
* **Inference Engine:** **`0xShug0/audio.cpp`** (Apache 2.0).
  * Pure C++ / `ggml` runtime with zero Python dependency.
  * Runs Inworld Voice Isolator, NVIDIA RE-USE, and Sidon v0.1 (`--task s2s`) using pre-converted GGUFs from `audio-cpp/audio.cpp-gguf`.
* **GPU Acceleration & Packaging Strategy:**
  * **macOS (Apple Silicon):** Native Metal backend built in (CPU fallback on Intel).
  * **Windows (x64):** Ship **Vulkan + CPU fallback** by default—covers NVIDIA, AMD, and Intel GPUs with near-zero extra installer bloat (avoids bundling hundreds of MB of CUDA runtime DLLs). Cache compiled Vulkan shaders on disk and warm up asynchronously at app launch to avoid 10–30s first-run stalls on AMD/Intel iGPUs, and guard against `f16` `NaN`/silent outputs with automatic CPU fallback. Optional on-demand CUDA backend download can be added only if Vulkan benchmarks show a major gap on Sidon.
* **Distribution, Platform Matrix & Code Signing (From v1):**
  * **Supported Platforms (v1):** Windows 10/11 (x64; Windows ARM explicitly excluded in v1) and macOS 13+ (Apple Silicon primary; Intel CPU fallback). Linux deferred to post-v1.
  * GitHub Releases with automated CI builds for macOS (`.dmg`) and Windows (`.exe` / `.msi`), zero terminal or runtime prerequisites, and bundled third-party license notices (FFmpeg LGPL, `audio.cpp` Apache 2.0, model licenses).
  * **Sign v1 Public Releases:** Unsigned macOS apps and Windows SmartScreen warnings directly undermine "dead-simple for non-technical editors." Plan for Apple Developer notarization (~$99/yr) and Windows code signing (e.g., SignPath free open-source signing or Azure Trusted Signing) for public v1 installers.

---

## 5.5 Build Phasing (v1.0 MVP → v1.1 Polish)

To ship a rock-solid core fast without scope sprawl:
* **Milestone 1 (v1.0 MVP):** Windows x64 + macOS Apple Silicon · Bundled RE-USE + lazy on-demand Isolate & Sidon · Built-in sample clip · Hero ghost-overlay waveform + smart first-speech looping 10s preview + Rust `cpal` speech-gated LUFS A/B · Atomic single-track video/audio export + `/Cleaned` subfolder mode + basic batch queue (cancel/retry/open folder/Apply to All) · Vulkan NaN/crash → CPU fallback.
* **Milestone 2 (v1.1 Fast-Follow):** Dual-mono Ch 1 / Ch 2 / Both selector · Multi-track OBS/MKV stream selection · Chunk-level crash resume for long files · BWF/iXML WAV timecode round-trip · Native OS drag-out + `Cmd/Ctrl + C` file copy · NLE Dual-Track export toggle · Signed/notarized public installers.

---

## 6. Day-1 Validation Spike — Verified Results (RTX 3070 · Vulkan)

Validated against `0xShug0/audio.cpp` v0.9.6 (`audio-v0.9.6-bin-windows-x64-vulkan-portable.zip`) and a real 46-minute vintage public-domain recording (`44.1 kHz` → `48 kHz` via `soxr`):

1. **Speed, VRAM & Dynamic Chunking (Verified):**
   * **Isolate Voice** (`voice-isolator-offline-f32.gguf`, 244 MB): **6.2×–6.9× RT** on Vulkan (~800 MB VRAM, 954 MB RAM on a full 15-minute 48 kHz WAV, `0.0 ms` drift, `-45.6` to `-52.7 dB` noise floor drop).
   * **Clean & Enhance** (`reuse-f32.gguf`, 37.8 MB): Unchunked 48 kHz OOMs 8 GB VRAM (9.94 GB). With `audio_chunk_duration_sec=4, audio_chunk_overlap_sec=0.5`, workspace drops to **1.82 GB VRAM**, running **1.62× RT** at 48 kHz (6.7× RT at 16 kHz), `0.0 ms` drift, `-53` to `-55 dB` floor drop. Backend queries `audiocpp_cli --list-devices --json` for live free VRAM and auto-scales chunk length safely even with Resolve open.
   * **Full Rescue** (`sidon-v0.1-f32.gguf`, 939 MB): **10.08× RT** on Vulkan (60s in 5.95s, `0.0 ms` drift, `-44 dB` floor drop). Because `sidon.json` lacks a native CLI chunk flag (commit grows from 3.3 GB at 10s to 6.4 GB at 60s), the Rust backend wraps Sidon in **20–30s overlap-add chunks** so VRAM stays bounded on 2-hour files and chunk-level resume works natively.
2. **Phase Coherence, Loudness & Clipping Protection (Verified):**
   * **Isolate Voice:** `r = 0.973` zero-lag phase coherence → supports true `Noise only` residual subtraction and `Natural / Bal / Full` Room Tone blending out of the box. Peaked at **`+6.26 dBFS`** in float32, confirming `--out-format float32` + always-on `-1 dBTP` limiter is mandatory.
   * **Clean & Enhance (RE-USE):** `r = 0.955` at a constant `-4 sample` (0.08 ms) lag and `-8.2 dB` speech level drop → supports clean Room Tone blending after automatic lag alignment, and confirms speech-gated A/B loudness matching is essential.
   * **Full Rescue (Sidon):** `r = -0.05` non-phase-aligned and `-12 dB` speech level drop → Room Tone blending remains hidden; speech-gated A/B loudness matching stays active.
3. **FFmpeg Container Rule (Verified):**
   * `.mp4` pass-through (`av1` + 320k AAC) achieved exact `30.000000s` synced output (`start_time=0.000000`). Wrapping `av1` into `.mov` fails (`av1 only supported in MP4 and AVIF`), so optional `.mov` lossless PCM re-wrap activates only for MOV-safe video codecs (`h264`, `hevc`, `prores`, `dnxhd`, `mjpeg`).
4. **Remaining Pre-Release Gates:** Run final blind A/B preference check against Premiere/Resolve across diverse modern clips + full license/redistribution audit before public GitHub Release.

---

## 7. Scope Boundaries & Future Roadmap

### Explicitly Out of Scope for v1
* No real-time VST3/AU plugin (avoids audio-thread/PDC complexity and keeps access to offline bi-directional restoration models).
* No cloud processing, telemetry/audio uploads, accounts, subscriptions, or BYO-API keys.
* No auto-suggested preset classifier, unasked full-file background rendering, or music-detection popups.
* No DAW-style EQs, compressors, de-essers, spectrograms, or deep parameter panels.

### Potential Phase 2 Expansions (Post-v1 Traction)
* **Premiere Pro UXP Panel:** Docked panel that grabs a selected timeline clip, sends it to the same local `audio.cpp` engine over localhost, and drops the cleaned WAV onto Track A2.
* **OS Integration & Power-User CLI:** Explorer/Finder right-click *"Clean with Audio Polish"*, watch folder, and a thin CLI wrapper around the same pipeline.
* **Hybrid VST3/AU Plugin:** Uses Inworld's 58M streaming checkpoint (20 ms lookahead / 63 ms latency) or future causal restoration models for live timeline playback, with offline caching for heavy presets.
* **Optional Sustainable Monetization:** Keep source code and DIY builds 100% open source; explore optional one-time paid convenience bundles / supporter editions if v1 gets traction.
