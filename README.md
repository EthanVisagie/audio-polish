# Audio Polish

**Dead-simple, local AI voice cleanup for video editors and creators.**

I built this for editors and creators who are tired of bouncing a clip into RX 11 or Audacity, tweaking plugins, exporting it back out, and realigning the timing in their timeline. Drop your video or audio in, preview **Original vs. Cleaned** live, and either drag the finished file straight into Premiere Pro or DaVinci Resolve or export it normally. Everything runs locally on your computer, with no subscriptions.

![Audio Polish UI](docs/screenshot.png)

## Download

- **Windows (x64):** Download the latest installer from [**GitHub Releases**](https://github.com/EthanVisagie/audio-polish/releases/latest) (`Audio Polish_0.1.0_x64-setup.exe`).
- *macOS and Linux builds are not packaged yet, though the Tauri + Rust codebase is cross-platform.*

---

## What It Does

- **3 Cleanup Modes**
  - **Isolate Voice:** Removes heavy background noise, music, and crowds (includes a *Noise only* mode so you can check what is being removed).
  - **Clean & Enhance:** Fast everyday cleanup for room noise, hum, and mild reverb.
  - **Full Rescue:** Heavy restoration for harsh reverb, muffled mics, or phone recordings.
- **Live A/B Preview:** Scrub the waveform, loop any section, and flip between **Original** and **Cleaned** (`A` / `B`) before exporting.
- **Filler & Pause Removal** *(optional, in ⚙ Settings)*: Detects and removes `uh` / `um` fillers locally, either replacing them with matched room tone to preserve A/V sync (**Keep Timing**) or splicing fillers and long pauses out of both audio and video (**Tight Cut**).
- **Built for Video Workflows:** Accepts `.mp4`, `.mov`, `.mkv`, `.mxf`, `.webm`, `.wav`, `.flac`, `.aiff`, `.mp3`, and `.m4a` (single files or whole folders). Video streams are copied without re-encoding unless using *Tight Cut*. Supports Auto-Level (`-14 LUFS`), Dual-Track NLE output (cleaned + original audio), WAV-only export, and optional NVIDIA CUDA acceleration.

---

## Quick Start

1. **Install and open** Audio Polish.
2. **Drop a video or audio file** onto the window (or click *"try a sample clip"* to test immediately).
3. **Pick a preset** (the first time you use a preset, it downloads its local AI model once), dial in **Strength**, and click **Clean Audio**.
4. **Drag the finished card** straight into your editor timeline, or save/export it normally to a folder.

### Handy Shortcuts

| Key | Action |
| :--- | :--- |
| `Space` | Play / Pause |
| `A` / `B` | Switch to Original / Cleaned *(hold to peek)* |
| `1` / `2` / `3` | Switch preset |
| `←` / `→` | Move preview loop window |
| `Ctrl + Enter` | Clean Audio / Cancel |
| `?` | Show all shortcuts |

---

## Local AI Models

Models are downloaded once on demand (stored locally in `%LOCALAPPDATA%\AudioPolish\models\`) and run completely offline afterward:

| Feature | Model | Size |
| :--- | :--- | ---: |
| **Clean & Enhance** | RE-USE (`reuse-nemotronlabs-f32.gguf`) | ~38 MB |
| **Isolate Voice** | Voice Isolator (`voice-isolator-offline-f32.gguf`) | ~244 MB |
| **Full Rescue** | Sidon v0.1 (`sidon-v0.1-f32.gguf`) | ~939 MB |
| **Remove Fillers (`uh`/`um`)** | DistilHuBERT Filler Detector (`filler_detector_int8.onnx`) | ~51 MB |

See [training/filler-detector/MODEL_CARD.md](training/filler-detector/MODEL_CARD.md) for dataset provenance and evaluation metrics for the filler detector.

---

<details>
<summary><strong>Building from Source (Developers)</strong></summary>

### Prerequisites
- [Node.js](https://nodejs.org/) (v20+) and `pnpm` (or `npm`)
- [Rust](https://rustup.rs/) (stable MSVC toolchain on Windows)
- Runtime binaries placed in `src-tauri/resources/bin/`:
  - `audiocpp_cli.exe` (from [0xShug0/audio.cpp](https://github.com/0xShug0/audio.cpp))
  - `ffmpeg.exe` and `ffprobe.exe` (LGPL build from [BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds))
  - `onnxruntime.dll` (v1.23+, from [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime))

### Run & Build
```bash
pnpm install

# Launch in dev mode
pnpm tauri dev

# Build production Windows installer (NSIS)
pnpm tauri build
```

### Tests
```bash
# Type-check & frontend production bundle
npm run build

# Rust unit tests
cd src-tauri && cargo test --lib
```

</details>

---

## License & Third-Party Notices

Audio Polish is source-available under the [**PolyForm Noncommercial License 1.0.0**](LICENSE). It is free for personal, educational, and noncommercial use.

Bundled tools and downloaded AI models remain under their respective licenses. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full details.
