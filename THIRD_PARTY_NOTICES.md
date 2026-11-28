# Third-Party Notices

Audio Polish bundles or downloads the following third-party software and models. Each component remains subject to its own license.

## Bundled Runtime Binaries

### audio.cpp (`audiocpp_cli`)
- **Project:** [0xShug0/audio.cpp](https://github.com/0xShug0/audio.cpp)
- **License:** MIT License (included alongside the binary as `resources/bin/LICENSE`)
- **Optional CUDA Accelerator (Windows):** Downloaded on demand from the official `0xShug0/audio.cpp` GitHub releases (`v0.9.6`).

### FFmpeg (`ffmpeg`, `ffprobe`)
- **Project:** [FFmpeg](https://ffmpeg.org/) (LGPL-only Windows build from [BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds))
- **License:** GNU Lesser General Public License (LGPL) v2.1 or later (included alongside the binary as `resources/bin/FFMPEG_LICENSE.txt`)
- **Usage:** Invoked strictly as standalone external CLI processes for audio/video demuxing, decoding, and remuxing.

### ONNX Runtime (`onnxruntime.dll`)
- **Project:** [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime)
- **License:** MIT License
- **Usage:** Dynamically loaded at runtime for local filler-word (`uh`/`um`) detection inference.

## On-Demand Downloaded AI Models

Models are not bundled in the installer and are downloaded directly by the user from Hugging Face on first use:

- **Isolate Voice:** `voice-isolator-offline-f32.gguf` ([Inworld Voice Isolator](https://huggingface.co/Etherll/voice-isolator-GGUF))
- **Clean & Enhance:** `reuse-nemotronlabs-f32.gguf` ([NVIDIA RE-USE / audio-cpp](https://huggingface.co/audio-cpp/RE-USE-GGUF))
- **Full Rescue:** `sidon-v0.1-f32.gguf` ([Sidon v0.1 / audio-cpp](https://huggingface.co/audio-cpp/audio.cpp-gguf))
- **Filler Detector:** `filler_detector_int8.onnx` (fine-tuned from [`ntu-spml/distilhubert`](https://huggingface.co/ntu-spml/distilhubert), Apache-2.0, on CC-BY-4.0 speech corpora; see [training/filler-detector/MODEL_CARD.md](training/filler-detector/MODEL_CARD.md))
