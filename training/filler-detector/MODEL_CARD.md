# Audio Polish Filler Word Detector — Model Card & Provenance

A lightweight, 20 ms frame-level English filler word detector (`uh`, `um`, `mm`) exported to ONNX for local CPU inference (~35× real-time) inside Audio Polish.

---

## 1. Architecture

- **Backbone:** [`ntu-spml/distilhubert`](https://huggingface.co/ntu-spml/distilhubert) (23.5M params, 2-layer Transformer distilled from HuBERT Base, pre-trained exclusively on LibriSpeech 960h; **Apache-2.0**).
- **Frame Head:** 2-layer `Conv1d` (768 → 256 → 256 → 4, `kernel_size=3`, GELU, dropout `0.15`) operating at the backbone's native **20 ms frame rate (50 Hz)** on 16 kHz mono audio (`24.28M` total parameters).
- **Classes (4):**
  - `0` — `not_filler` (speech, silence, and intentional backchannels such as `mm-hmm` and `uh-huh`)
  - `1` — `uh` (`uh`, `er`, `ah`, `eh`, `uhh`, `ahh`, `err`)
  - `2` — `um` (`um`, `erm`, `em`, `umm`, `ermm`)
  - `3` — `mm` (`mm`, `hmm`, `hm`, `mmm`, `hmmm`, `mhm`, `mm-mm`)

---

## 2. Training Datasets & Sources

All model weights and training datasets are **100% commercially permissive** (Apache-2.0 / CC-BY-4.0). No non-commercial or share-alike corpora (e.g., PodcastFillers, SEP-28k, GigaSpeech/WavLM) were used.

| Dataset | Role | License | Exact Source |
|---|---|---|---|
| **AMI Meeting Corpus (`ihm` — Individual Headset Mic)** | Primary supervised training, validation, and held-out test (~100h, diverse accents) | **CC-BY-4.0** | Audio: [`edinburghcstr/ami`](https://huggingface.co/datasets/edinburghcstr/ami) (`ihm` config)<br>Gold word-level timestamps: [AMI Manual Annotations v1.6.2](https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip) (`687` `.words.xml` files, `43,888` gold filler spans) |
| **ICSI Meeting Corpus** | Supervised US-English conversational training (70 meetings) + held-out US-English evaluation (5 meetings) (~72h) | **CC-BY-4.0** | Audio: [`aaronyee/icsi-meeting-corpus`](https://huggingface.co/datasets/aaronyee/icsi-meeting-corpus) (`75` meetings, `.interaction.wav`)<br>Gold word-level timestamps: [ICSI Core NXT Annotations](https://groups.inf.ed.ac.uk/ami/ICSICorpusAnnotations/ICSI_core_NXT.zip) (`494` `.words.xml` files, `25,136` gold filler spans) |
| **LibriSpeech (`train.100`)** | Clean narration hard negatives (`4,000` clips prioritizing confusable words like *hum*, *home*, *come*, *some*, *mother*, *other*, *up*, *us*) | **CC-BY-4.0** | [`openslr/librispeech_asr`](https://huggingface.co/datasets/openslr/librispeech_asr) (`clean`, `train.100` split) |
| **Synthetic Room Impulse Responses (RIRs)** | On-the-fly acoustic augmentation (`400` synthetic RIRs, RT60 `0.08–0.65 s`) | Self-generated (code) | Generated in-memory in [`train_distilhubert_filler.py`](train_distilhubert_filler.py) |

### Split Breakdown
- **Train pool (`109,318` examples):** `77,133` balanced AMI `ihm` clips (`25,711` positive + hard/easy negatives) + `28,185` ICSI 6-second windows (`17,852` pos / `10,333` neg) + `4,000` LibriSpeech hard negatives.
- **Validation (`12,955` clips):** Official AMI `ihm` `validation` split.
- **Held-out Test:** Official AMI `ihm` `test` split (`12,531` clips, `3,524` gold fillers) + `5` held-out ICSI US-English meetings (`1,893–2,491` windows).

---

## 3. Training Procedure

- **Hardware:** NVIDIA A100-SXM4-40GB (`BF16` mixed precision), ~50 minutes total.
- **Freezing:** DistilHuBERT CNN waveform feature extractor frozen; 2-layer Transformer encoder and 2-layer Conv1d head fine-tuned end-to-end.
- **Optimizer & Schedule:** `AdamW` (`weight_decay=0.01`, backbone LR `1e-4`, head LR `5e-4`), batch size `48`, `6` epochs, cosine decay with `10%` linear warmup, gradient clipping `1.0`.
- **Loss:** Class-weighted frame-level Cross-Entropy (`weights=[1.0, 3.5, 3.5, 2.5]`, `label_smoothing=0.02`).
- **On-the-fly Audio Augmentation:** Synthetic room reverb (`p=0.35`, wet `0.25–0.75`), random pre-emphasis/de-emphasis mic EQ tilt (`p=0.40`), random gain (`-12` to `+6 dB`, `p=0.70`), and additive Gaussian noise (`20–45 dB` SNR, `p=0.40`).
- **Post-processing (Event Decoding):** Threshold on `1 - P(not_filler)`, merge gaps `<= 60 ms`, discard spans `< 80 ms`.

Reproducible training and ONNX export scripts live in:
- [`train_distilhubert_filler.py`](train_distilhubert_filler.py)
- [`export_onnx_local.py`](export_onnx_local.py)

---

## 4. Evaluation & Recommended Presets

### Held-Out AMI `ihm` `test` Split (12,531 clips, FP32/PyTorch)
| Threshold | Precision | Recall | F1 | IoU30 F1 | Onset MAE | Offset MAE | `<= 50 ms` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.70` | 74.9% | 82.0% | 78.3% | 76.0% | 27.9 ms | 62.5 ms | 84.7% |
| `0.75` | 76.7% | 80.9% | 78.7% | 76.5% | 27.4 ms | 61.1 ms | 85.0% |
| `0.80` | 79.2% | 79.1% | 79.2% | 76.8% | 28.0 ms | 61.1 ms | 85.1% |
| `0.85` | 82.1% | 77.4% | 79.7% | 77.3% | 28.2 ms | 62.1 ms | 84.7% |

### Held-Out 5-Meeting ICSI US-English Split (Shipping INT8 ONNX)
| Threshold | Precision | Recall | F1 | IoU30 F1 | Onset MAE | Offset MAE | `<= 50 ms` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.70` | 86.0% | 63.5% | 73.0% | 71.3% | 29.3 ms | 46.4 ms | 81.4% |
| `0.80` | 89.2% | 61.1% | 72.5% | 70.9% | 28.3 ms | 42.6 ms | 83.7% |
| `0.85` | 91.1% | 59.2% | 71.8% | 70.5% | 28.5 ms | 40.6 ms | 84.0% |
| `0.90` | 92.9% | 57.4% | 71.0% | 69.3% | 29.5 ms | 42.6 ms | 83.1% |
| `0.92` | 93.9% | 56.5% | 70.5% | 69.3% | 31.4 ms | 43.3 ms | 82.5% |

### Exported ONNX Models (`out/`)
- `filler_detector_int8.onnx` (`51.1 MB`, MatMul/Gemm INT8 + Conv1d FP32): **`34.7×` real-time on CPU** (`0.288 s` per 10 s audio) — recommended shipping model.
- `filler_detector_fp32.onnx` (`92.7 MB`): **`34.9×` real-time on CPU**, exact PyTorch parity.

### Recommended Threshold Presets
- **Review / Highlight:** `0.70` (highest recall for manual timeline review)
- **Auto-Cut (Balanced):** `0.85`
- **Auto-Cut (Safe):** `0.90`–`0.92`

---

## 5. Attribution Block (Ready for Public GitHub README / NOTICE)

> The Audio Polish filler-word detector is fine-tuned from [DistilHuBERT](https://huggingface.co/ntu-spml/distilhubert) (Apache-2.0) using the [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) (CC-BY-4.0), the [ICSI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/icsi/) (CC-BY-4.0), and [LibriSpeech](https://www.openslr.org/12) (CC-BY-4.0).
