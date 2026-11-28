#!/usr/bin/env python3
"""
Train a commercial-safe, lightweight 20 ms frame-level filler word detector
for Audio Polish (Rust/Tauri + ONNX Runtime).

IP & License Provenance (100% commercial-permissive):
  - Backbone: ntu-spml/distilhubert (Apache-2.0; LibriSpeech-960h CC-BY-4.0)
  - Dataset 1: AMI Meeting Corpus IHM (edinburghcstr/ami + official NXT XML, CC-BY-4.0)
  - Dataset 2: ICSI Meeting Corpus (aaronyee/icsi-meeting-corpus + official NXT XML, CC-BY-4.0)
  - Dataset 3: LibriSpeech train-clean-100 hard negatives (openslr/librispeech_asr, CC-BY-4.0)
  - Aug:       Synthetic RIRs + mic EQ / gain / noise (100% self-contained)

Classes (50 Hz / 20 ms frame grid at 16 kHz):
  0: not_filler
  1: uh   (uh, ah, eh, er)
  2: um   (um, erm)
  3: mm   (mm, hmm, hm)
"""

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from transformers import AutoModel

AMI_XML_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
ICSI_XML_URL = "https://groups.inf.ed.ac.uk/ami/ICSICorpusAnnotations/ICSI_core_NXT.zip"

SAMPLE_RATE = 16_000
FRAME_STRIDE = 320  # 20 ms at 16 kHz (DistilHuBERT conv feature extractor stride)
FRAME_RATE = SAMPLE_RATE / FRAME_STRIDE  # 50.0 Hz

UH_TOKENS = {"uh", "ah", "eh", "er", "uhh", "ahh"}
UM_TOKENS = {"um", "erm", "umm"}
MM_TOKENS = {"mm", "hmm", "hm", "mmm"}

HARD_NEG_PATTERN = re.compile(
    r"\b(umbrella|company|under|some|come|number|another|about|from|them|hum|thumb|sum|drum|gum|rum|mum|mm-hmm|uh-huh)\b",
    re.IGNORECASE,
)


def classify_token(raw: str) -> int:
    t = raw.strip().lower().strip(".,?!;:\"'()")
    if t in UH_TOKENS:
        return 1
    if t in UM_TOKENS:
        return 2
    if t in MM_TOKENS:
        return 3
    return 0


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[cache] {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dest
    print(f"[download] {url} -> {dest}", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    print(f"[download] done: {dest.stat().st_size / 1e6:.1f} MB", flush=True)
    return dest


def parse_ami_gold_fillers(xml_zip: Path):
    by_speaker = defaultdict(list)
    by_channel = defaultdict(list)
    agent_to_meta = {}

    with zipfile.ZipFile(xml_zip) as zf:
        if "corpusResources/meetings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("corpusResources/meetings.xml"))
            for m in root.findall(".//meeting"):
                obs = m.attrib.get("observation", "").strip()
                for sp in m.findall("speaker"):
                    agent = sp.attrib.get("nxt_agent", "").strip()
                    gname = sp.attrib.get("global_name", "").strip()
                    ch = sp.attrib.get("channel", "").strip()
                    ch_int = int(ch) if ch.isdigit() else -1
                    if obs and agent:
                        agent_to_meta[(obs, agent)] = (gname, ch_int)

        word_files = [
            n for n in zf.namelist() if n.startswith("words/") and n.endswith(".words.xml")
        ]
        counts = Counter()
        for wf in word_files:
            base = os.path.basename(wf)
            parts = base.split(".")
            if len(parts) < 3:
                continue
            meeting_id, agent = parts[0], parts[1]
            gname, ch_int = agent_to_meta.get((meeting_id, agent), ("", -1))
            root = ET.fromstring(zf.read(wf))
            spans = []
            for w in root.findall(".//w"):
                cls = classify_token(w.text or "")
                if cls == 0:
                    continue
                st = w.attrib.get("starttime")
                et = w.attrib.get("endtime")
                if not st or not et:
                    continue
                s_val, e_val = float(st), float(et)
                if e_val <= s_val or (e_val - s_val) > 2.5:
                    continue
                spans.append((s_val, e_val, cls))
                counts[cls] += 1
            spans.sort(key=lambda x: x[0])
            if gname:
                by_speaker[(meeting_id, gname)].extend(spans)
            if ch_int >= 0:
                by_channel[(meeting_id, ch_int)].extend(spans)

    for d in (by_speaker, by_channel):
        for k in d:
            d[k].sort(key=lambda x: x[0])
    print(
        f"[ami-xml] parsed {len(word_files)} word files | "
        f"uh={counts[1]} um={counts[2]} mm={counts[3]} total={sum(counts.values())}",
        flush=True,
    )
    return by_speaker, by_channel


def parse_icsi_gold_fillers(xml_zip: Path):
    """Parse official ICSI NXT XML annotations (CC-BY-4.0) merged per meeting."""
    by_meeting_fillers = defaultdict(list)
    by_meeting_words = defaultdict(list)
    counts = Counter()

    with zipfile.ZipFile(xml_zip) as zf:
        word_files = [
            n for n in zf.namelist() if "Words/" in n and n.endswith(".words.xml")
        ]
        for wf in word_files:
            base = os.path.basename(wf)
            meeting_id = base.split(".")[0]
            try:
                root = ET.fromstring(zf.read(wf))
            except Exception:
                continue
            for w in root.findall(".//w"):
                st = w.attrib.get("starttime")
                et = w.attrib.get("endtime")
                if not st or not et:
                    continue
                try:
                    s_val, e_val = float(st), float(et)
                except ValueError:
                    continue
                if e_val <= s_val or (e_val - s_val) > 2.5:
                    continue
                txt = w.text or ""
                cls = classify_token(txt)
                if cls > 0:
                    by_meeting_fillers[meeting_id].append((s_val, e_val, cls))
                    counts[cls] += 1
                else:
                    by_meeting_words[meeting_id].append((s_val, e_val))

    for mid in by_meeting_fillers:
        by_meeting_fillers[mid].sort(key=lambda x: x[0])
    for mid in by_meeting_words:
        by_meeting_words[mid].sort(key=lambda x: x[0])
    print(
        f"[icsi-xml] parsed {len(word_files)} word files across {len(by_meeting_fillers)} meetings | "
        f"uh={counts[1]} um={counts[2]} mm={counts[3]} total={sum(counts.values())}",
        flush=True,
    )
    return by_meeting_fillers, by_meeting_words


def download_icsi_audio(work_dir: Path, meeting_ids: list, max_workers: int = 8):
    """Download ICSI mixed interaction.wav files from aaronyee/icsi-meeting-corpus (CC-BY-4.0)."""
    from huggingface_hub import hf_hub_download

    icsi_dir = work_dir / "icsi_audio"
    icsi_dir.mkdir(parents=True, exist_ok=True)
    wav_map = {}

    def _fetch(mid):
        rel = f"Signals/{mid}/{mid}.interaction.wav"
        try:
            p = hf_hub_download(
                repo_id="aaronyee/icsi-meeting-corpus",
                repo_type="dataset",
                filename=rel,
                local_dir=str(icsi_dir),
            )
            return mid, Path(p)
        except Exception:
            return mid, None

    print(f"[icsi-audio] downloading up to {len(meeting_ids)} meeting WAVs...", flush=True)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for mid, path in ex.map(_fetch, meeting_ids):
            if path is not None and path.exists():
                wav_map[mid] = path
    print(
        f"[icsi-audio] ready: {len(wav_map)}/{len(meeting_ids)} meetings in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return wav_map


def build_icsi_windows(wav_map, by_meeting_fillers, by_meeting_words, win_sec: float = 6.0):
    """
    Slice non-overlapping 6-second training windows around ICSI fillers + clean speech negatives.
    Uses direct WAV seeking at training time (zero extra disk duplication).
    """
    windows = []  # list of (wav_path, sr, start_s, dur_s, rel_spans)
    rng = random.Random(42)
    pos_wins = 0
    neg_wins = 0

    for mid, wav_path in sorted(wav_map.items()):
        try:
            info = sf.info(str(wav_path))
            total_dur = info.frames / max(1, info.samplerate)
            sr = info.samplerate
        except Exception:
            continue
        fillers = by_meeting_fillers.get(mid, [])
        if not fillers:
            continue

        # Build positive windows covering all fillers without duplicating overlapping windows
        covered_until = -1.0
        for s_val, e_val, _ in fillers:
            if s_val < covered_until - 0.5:
                continue
            jitter = rng.uniform(0.8, win_sec - 1.2)
            w_start = max(0.0, s_val - jitter)
            w_end = min(total_dur, w_start + win_sec)
            w_start = max(0.0, w_end - win_sec)
            covered_until = w_end

            rel = []
            for fs, fe, fc in fillers:
                if fe <= w_start:
                    continue
                if fs >= w_end:
                    break
                rs = max(0.0, fs - w_start)
                re_ = min(w_end - w_start, fe - w_start)
                if re_ - rs >= 0.04:
                    rel.append((rs, re_, fc))
            if rel:
                windows.append((str(wav_path), sr, w_start, w_end - w_start, rel))
                pos_wins += 1

        # Sample clean speech negative windows from the same meeting (far from any filler)
        words = by_meeting_words.get(mid, [])
        if words:
            target_negs = max(10, pos_wins // max(1, len(wav_map)) + 25)
            rng.shuffle(words)
            added = 0
            for ws, we in words:
                if added >= target_negs:
                    break
                w_start = max(0.0, ws - rng.uniform(0.5, 2.0))
                w_end = min(total_dur, w_start + win_sec)
                if w_end - w_start < 2.0:
                    continue
                # Ensure zero overlap with any filler (with 0.5s safety margin)
                has_filler = any(
                    not (fe <= w_start - 0.5 or fs >= w_end + 0.5) for fs, fe, _ in fillers
                )
                if not has_filler:
                    windows.append((str(wav_path), sr, w_start, w_end - w_start, []))
                    neg_wins += 1
                    added += 1

    print(
        f"[icsi-windows] built {len(windows)} windows (pos={pos_wins}, neg={neg_wins})",
        flush=True,
    )
    return windows


def lookup_fillers_for_utterance(row, by_speaker, by_channel):
    mid = row["meeting_id"]
    sid = row["speaker_id"]
    b = float(row["begin_time"])
    e = float(row["end_time"])

    spans = by_speaker.get((mid, sid))
    if spans is None:
        mic = str(row.get("microphone_id", ""))
        ch = int(mic[1:]) if mic.startswith("H") and mic[1:].isdigit() else -1
        spans = by_channel.get((mid, ch), [])

    rel = []
    for s_val, e_val, cls in spans:
        if e_val <= b:
            continue
        if s_val >= e:
            break
        rs = max(0.0, s_val - b)
        re_ = min(e - b, e_val - b)
        if re_ - rs >= 0.04:
            rel.append((rs, re_, cls))
    return rel


def generate_synthetic_rirs(num_rirs: int = 400):
    rng = np.random.default_rng(42)
    rirs = []
    for _ in range(num_rirs):
        rt60 = float(rng.uniform(0.08, 0.65))
        n = int(min(0.45, rt60 * 1.1) * SAMPLE_RATE)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        decay = np.exp(-6.907755 * t / max(rt60, 0.05))
        ir = rng.standard_normal(n).astype(np.float32) * decay * 0.35
        ir[0] = 1.0
        for _ in range(int(rng.integers(3, 9))):
            idx = int(rng.integers(int(0.005 * SAMPLE_RATE), min(n, int(0.055 * SAMPLE_RATE))))
            ir[idx] += float(rng.uniform(-0.55, 0.55)) * float(decay[idx])
        a = float(rng.uniform(0.2, 0.65))
        for k in range(1, n):
            ir[k] = (1.0 - a) * ir[k] + a * ir[k - 1]
        norm = float(np.sqrt(np.sum(ir * ir) + 1e-8))
        rirs.append((ir / norm).astype(np.float32))
    print(f"[rirs] generated {len(rirs)} synthetic RIRs (RT60 0.08-0.65s)", flush=True)
    return rirs


def augment_waveform(wav: np.ndarray, rirs: list, rng: random.Random) -> np.ndarray:
    x = wav.astype(np.float32, copy=True)

    if rirs and rng.random() < 0.35:
        rir = rirs[rng.randrange(len(rirs))]
        peak_idx = int(np.argmax(np.abs(rir)))
        conv = np.convolve(x, rir, mode="full")[peak_idx : peak_idx + len(x)]
        wet = rng.uniform(0.25, 0.75)
        x = (1.0 - wet) * x + wet * conv

    if rng.random() < 0.40:
        alpha = rng.uniform(-0.6, 0.6)
        if alpha > 0:
            x[1:] = x[1:] - alpha * x[:-1]
        else:
            a = -alpha * 0.5
            x[1:] = (1.0 - a) * x[1:] + a * x[:-1]

    if rng.random() < 0.70:
        db = rng.uniform(-12.0, 6.0)
        x = x * (10.0 ** (db / 20.0))

    if rng.random() < 0.40:
        sig_rms = float(np.sqrt(np.mean(x * x) + 1e-8))
        snr_db = rng.uniform(20.0, 45.0)
        noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        noise = np.random.normal(0.0, noise_rms, size=x.shape).astype(np.float32)
        x = x + noise

    return np.clip(x, -1.0, 1.0)


class AmiFillerDataset(Dataset):
    def __init__(self, hf_split, indices, filler_spans_map, max_sec=12.0, augment=False, rirs=None):
        self.hf_split = hf_split
        self.indices = indices
        self.filler_spans_map = filler_spans_map
        self.max_samples = int(max_sec * SAMPLE_RATE)
        self.augment = augment
        self.rirs = rirs or []
        self.rng = random.Random(1337)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        try:
            row = self.hf_split[idx]
            wav = np.asarray(row["audio"]["array"], dtype=np.float32)
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            spans = self.filler_spans_map.get(idx, [])
        except Exception:
            return np.zeros(1600, dtype=np.float32), []

        if len(wav) > self.max_samples:
            if self.augment and spans:
                s0, e0, _ = spans[self.rng.randrange(len(spans))]
                center = int(((s0 + e0) * 0.5) * SAMPLE_RATE)
                lo = max(0, center - self.max_samples // 2)
                lo = min(lo, len(wav) - self.max_samples)
            else:
                lo = 0
            hi = lo + self.max_samples
            wav = wav[lo:hi]
            offset_s = lo / SAMPLE_RATE
            dur_s = len(wav) / SAMPLE_RATE
            new_spans = []
            for s, e, c in spans:
                rs = max(0.0, s - offset_s)
                re_ = min(dur_s, e - offset_s)
                if re_ - rs >= 0.04:
                    new_spans.append((rs, re_, c))
            spans = new_spans

        if len(wav) < 1600:
            wav = np.pad(wav, (0, 1600 - len(wav)))

        if self.augment:
            wav = augment_waveform(wav, self.rirs, self.rng)

        return wav, spans


class IcsiWindowDataset(Dataset):
    def __init__(self, windows, augment=True, rirs=None):
        self.windows = windows
        self.augment = augment
        self.rirs = rirs or []
        self.rng = random.Random(2026)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        wav_path, sr, start_s, dur_s, spans = self.windows[i]
        try:
            start_f = int(round(start_s * sr))
            num_f = int(round(dur_s * sr))
            wav, actual_sr = sf.read(wav_path, start=start_f, frames=num_f, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            if actual_sr != SAMPLE_RATE and len(wav) > 0:
                import librosa

                wav = librosa.resample(wav, orig_sr=actual_sr, target_sr=SAMPLE_RATE)
        except Exception:
            return np.zeros(1600, dtype=np.float32), []

        if len(wav) < 1600:
            wav = np.pad(wav, (0, 1600 - len(wav)))

        if self.augment:
            wav = augment_waveform(wav, self.rirs, self.rng)

        return wav, spans


class LibriHardNegDataset(Dataset):
    def __init__(self, hf_split, indices, max_sec=10.0, augment=True, rirs=None):
        self.hf_split = hf_split
        self.indices = indices
        self.max_samples = int(max_sec * SAMPLE_RATE)
        self.augment = augment
        self.rirs = rirs or []
        self.rng = random.Random(9001)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        try:
            row = self.hf_split[idx]
            wav = np.asarray(row["audio"]["array"], dtype=np.float32)
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
        except Exception:
            return np.zeros(1600, dtype=np.float32), []

        if len(wav) > self.max_samples:
            lo = self.rng.randrange(0, len(wav) - self.max_samples + 1)
            wav = wav[lo : lo + self.max_samples]
        if len(wav) < 1600:
            wav = np.pad(wav, (0, 1600 - len(wav)))
        if self.augment:
            wav = augment_waveform(wav, self.rirs, self.rng)
        return wav, []


def collate_batch(batch):
    lengths = [len(w) for w, _ in batch]
    max_len = max(lengths)
    wavs = torch.zeros(len(batch), max_len, dtype=torch.float32)
    attn = torch.zeros(len(batch), max_len, dtype=torch.long)
    spans_list = []
    for i, (w, spans) in enumerate(batch):
        n = len(w)
        wavs[i, :n] = torch.from_numpy(w)
        attn[i, :n] = 1
        spans_list.append((spans, n))
    return wavs, attn, spans_list


def spans_to_frame_labels(spans_list, num_frames: int, device: torch.device):
    B = len(spans_list)
    targets = torch.zeros(B, num_frames, dtype=torch.long)
    valid = torch.zeros(B, num_frames, dtype=torch.bool)
    for i, (spans, n_samples) in enumerate(spans_list):
        valid_frames = min(num_frames, max(1, (n_samples - 80) // FRAME_STRIDE))
        valid[i, :valid_frames] = True
        for s_val, e_val, cls in spans:
            f0 = max(0, int(round(s_val * FRAME_RATE)))
            f1 = min(valid_frames, max(f0 + 1, int(round(e_val * FRAME_RATE))))
            targets[i, f0:f1] = cls
    return targets.to(device), valid.to(device)


class DistilHuBERTFillerDetector(nn.Module):
    def __init__(self, model_name: str = "ntu-spml/distilhubert", num_classes: int = 4):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        self.backbone.feature_extractor._freeze_parameters()
        hidden = self.backbone.config.hidden_size  # 768
        self.head = nn.Sequential(
            nn.Conv1d(hidden, 256, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Conv1d(256, num_classes, kernel_size=1),
        )

    def forward(self, audio: torch.Tensor, attention_mask: torch.Tensor = None):
        mean = audio.mean(dim=-1, keepdim=True)
        var = ((audio - mean) ** 2).mean(dim=-1, keepdim=True)
        normed = (audio - mean) / torch.sqrt(var + 1e-7)
        out = self.backbone(input_values=normed, attention_mask=attention_mask)
        h = out.last_hidden_state.transpose(1, 2)
        logits = self.head(h).transpose(1, 2)
        return logits


class OnnxExportWrapper(nn.Module):
    def __init__(self, model: DistilHuBERTFillerDetector):
        super().__init__()
        self.model = model

    def forward(self, audio: torch.Tensor):
        return self.model(audio, attention_mask=None)


def decode_events(
    probs_filler: np.ndarray,
    class_ids: np.ndarray,
    threshold: float = 0.65,
    min_dur_ms: float = 80.0,
    merge_gap_ms: float = 60.0,
):
    active = probs_filler >= threshold
    raw_spans = []
    n = len(active)
    i = 0
    while i < n:
        if not active[i]:
            i += 1
            continue
        j = i
        while j < n and active[j]:
            j += 1
        raw_spans.append([i, j])
        i = j

    gap_frames = int(round(merge_gap_ms / 20.0))
    merged = []
    for s, e in raw_spans:
        if merged and (s - merged[-1][1]) <= gap_frames:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    min_frames = max(1, int(round(min_dur_ms / 20.0)))
    events = []
    for s, e in merged:
        if (e - s) < min_frames:
            continue
        seg_probs = probs_filler[s:e]
        seg_cls = class_ids[s:e]
        nz = seg_cls[seg_cls > 0]
        cls = int(np.bincount(nz).argmax()) if len(nz) > 0 else 1
        events.append((s / FRAME_RATE, e / FRAME_RATE, cls, float(seg_probs.mean())))
    return events


def evaluate_predictions(all_preds, all_golds, threshold: float, min_dur_ms: float = 80.0):
    tp = fp = fn = 0
    tp_strict = 0
    onset_errs = []
    offset_errs = []

    for (probs_f, cls_ids), gold_spans in zip(all_preds, all_golds):
        preds = decode_events(probs_f, cls_ids, threshold=threshold, min_dur_ms=min_dur_ms)
        matched_g = set()
        for ps, pe, _, _ in preds:
            best_g = -1
            best_iou = 0.0
            for gi, (gs, ge, _) in enumerate(gold_spans):
                if gi in matched_g:
                    continue
                inter = max(0.0, min(pe, ge) - max(ps, gs))
                if inter <= 0.0:
                    continue
                union = max(pe, ge) - min(ps, gs)
                iou = inter / max(union, 1e-6)
                if iou > best_iou:
                    best_iou = iou
                    best_g = gi
            if best_g >= 0:
                matched_g.add(best_g)
                tp += 1
                if best_iou >= 0.30:
                    tp_strict += 1
                gs, ge, _ = gold_spans[best_g]
                onset_errs.append(abs(ps - gs) * 1000.0)
                offset_errs.append(abs(pe - ge) * 1000.0)
            else:
                fp += 1
        fn += len(gold_spans) - len(matched_g)

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-8, prec + rec)
    prec_s = tp_strict / max(1, tp + fp)
    rec_s = tp_strict / max(1, tp + fn)
    f1_s = 2 * prec_s * rec_s / max(1e-8, prec_s + rec_s)
    onset_mae = float(np.mean(onset_errs)) if onset_errs else 0.0
    offset_mae = float(np.mean(offset_errs)) if offset_errs else 0.0
    all_b = onset_errs + offset_errs
    pct_50ms = float(np.mean([e <= 50.0 for e in all_b])) * 100.0 if all_b else 0.0

    return {
        "threshold": threshold,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "f1_iou30": round(f1_s, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "onset_mae_ms": round(onset_mae, 1),
        "offset_mae_ms": round(offset_mae, 1),
        "pct_bounds_le_50ms": round(pct_50ms, 1),
    }


@torch.no_grad()
def collect_split_predictions(model, loader, device):
    model.eval()
    all_preds = []
    all_golds = []
    for wavs, attn, spans_list in loader:
        wavs = wavs.to(device)
        attn = attn.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(wavs, attention_mask=attn)
        probs = F.softmax(logits.float(), dim=-1).cpu().numpy()
        for i, (spans, n_samples) in enumerate(spans_list):
            vf = min(probs.shape[1], max(1, (n_samples - 80) // FRAME_STRIDE))
            p = probs[i, :vf]
            p_filler = 1.0 - p[:, 0]
            cls_ids = np.argmax(p[:, 1:], axis=-1) + 1
            all_preds.append((p_filler, cls_ids))
            all_golds.append(spans)
    return all_preds, all_golds


def export_onnx_models(model: DistilHuBERTFillerDetector, out_dir: Path):
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model_cpu = model.to("cpu").eval()
    wrapper = OnnxExportWrapper(model_cpu).eval()
    dummy = torch.randn(1, SAMPLE_RATE * 3, dtype=torch.float32)

    fp32_path = out_dir / "filler_detector_fp32.onnx"
    print(f"[export] exporting FP32 ONNX -> {fp32_path}", flush=True)
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(fp32_path),
        input_names=["audio"],
        output_names=["logits"],
        dynamic_axes={"audio": {0: "batch", 1: "samples"}, "logits": {0: "batch", 1: "frames"}},
        opset_version=17,
        do_constant_folding=True,
    )
    onnx.checker.check_model(str(fp32_path))

    int8_path = out_dir / "filler_detector_int8.onnx"
    print(f"[export] quantizing INT8 ONNX -> {int8_path}", flush=True)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )

    fp16_path = out_dir / "filler_detector_fp16.onnx"
    try:
        from onnxconverter_common import float16

        m_fp32 = onnx.load(str(fp32_path))
        m_fp16 = float16.convert_float_to_float16(m_fp32, keep_io_types=True)
        onnx.save(m_fp16, str(fp16_path))
        print(f"[export] exported FP16 ONNX -> {fp16_path} ({fp16_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    except Exception as e:
        print(f"[export] FP16 conversion skipped ({e})", flush=True)
        fp16_path = None

    test_wav = torch.randn(1, SAMPLE_RATE * 10, dtype=torch.float32)
    with torch.no_grad():
        pt_out = wrapper(test_wav).numpy()

    verify_stats = {}
    for label, path in [("fp32", fp32_path), ("int8", int8_path), ("fp16", fp16_path)]:
        if path is None or not path.exists():
            continue
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        t0 = time.perf_counter()
        ort_out = sess.run(None, {"audio": test_wav.numpy()})[0]
        dt = time.perf_counter() - t0
        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        mean_diff = float(np.mean(np.abs(pt_out - ort_out)))
        rtf = 10.0 / max(dt, 1e-6)
        size_mb = path.stat().st_size / 1e6
        verify_stats[label] = {
            "path": path.name,
            "size_mb": round(size_mb, 2),
            "cpu_10s_sec": round(dt, 3),
            "cpu_x_realtime": round(rtf, 1),
            "max_abs_diff": round(max_diff, 5),
            "mean_abs_diff": round(mean_diff, 5),
        }
        print(f"[verify:{label}] {verify_stats[label]}", flush=True)
    return verify_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=str, default="/content/filler_work")
    parser.add_argument("--out-dir", type=str, default="/content/filler_out")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=0, help="0 = auto (48 on >=30GB GPU, 24 on 24GB GPU)")
    parser.add_argument("--grad-accum", type=int, default=0, help="0 = auto (1 on >=30GB GPU, 2 on 24GB GPU)")
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--lr-head", type=float, default=5e-4)
    parser.add_argument("--neg-ratio", type=float, default=2.0)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--use-icsi", action="store_true", default=True)
    parser.add_argument("--use-librispeech-negs", action="store_true", default=True)
    parser.add_argument("--libri-max", type=int, default=4000)
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if device.type == "cuda" else 0.0
    if args.batch_size <= 0:
        args.batch_size = 48 if vram_gb >= 30.0 else 24
    if args.grad_accum <= 0:
        args.grad_accum = 1 if vram_gb >= 30.0 else 2
    print(
        f"[env] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}, "
        f"{vram_gb:.1f} GB) | batch_size={args.batch_size} grad_accum={args.grad_accum}",
        flush=True,
    )

    # 1. Synthetic RIRs
    rirs = generate_synthetic_rirs(num_rirs=400)

    # 2. AMI gold XML + HF dataset (CC-BY-4.0)
    ami_zip = download_file(AMI_XML_URL, work_dir / "ami_public_manual_1.6.2.zip")
    by_speaker, by_channel = parse_ami_gold_fillers(ami_zip)

    from datasets import load_dataset

    print("[data] loading edinburghcstr/ami (ihm)...", flush=True)
    ami = load_dataset("edinburghcstr/ami", "ihm")
    print(f"[data] AMI sizes: train={len(ami['train'])} val={len(ami['validation'])} test={len(ami['test'])}", flush=True)

    def build_ami_span_map(split_ds, name: str):
        meta = split_ds.remove_columns(["audio"])
        span_map = {}
        pos_idx, hard_neg_idx, easy_neg_idx = [], [], []
        total_fillers = 0
        for idx, row in enumerate(meta):
            dur = float(row["end_time"]) - float(row["begin_time"])
            if dur < 0.15:
                continue
            spans = lookup_fillers_for_utterance(row, by_speaker, by_channel)
            if spans:
                span_map[idx] = spans
                pos_idx.append(idx)
                total_fillers += len(spans)
            else:
                txt = row.get("text", "") or ""
                if HARD_NEG_PATTERN.search(txt):
                    hard_neg_idx.append(idx)
                else:
                    easy_neg_idx.append(idx)
        print(
            f"[data:ami:{name}] pos_utts={len(pos_idx)} (fillers={total_fillers}) | "
            f"hard_neg={len(hard_neg_idx)} easy_neg={len(easy_neg_idx)}",
            flush=True,
        )
        return span_map, pos_idx, hard_neg_idx, easy_neg_idx

    tr_map, tr_pos, tr_hneg, tr_eneg = build_ami_span_map(ami["train"], "train")
    va_map, va_pos, va_hneg, va_eneg = build_ami_span_map(ami["validation"], "val")
    te_map, te_pos, te_hneg, te_eneg = build_ami_span_map(ami["test"], "test")

    rng = random.Random(42)
    target_neg = int(len(tr_pos) * args.neg_ratio)
    rng.shuffle(tr_hneg)
    rng.shuffle(tr_eneg)
    chosen_hneg = tr_hneg[: min(len(tr_hneg), int(target_neg * 0.65))]
    chosen_eneg = tr_eneg[: max(0, target_neg - len(chosen_hneg))]
    ami_train_indices = tr_pos + chosen_hneg + chosen_eneg
    rng.shuffle(ami_train_indices)

    train_datasets = [
        AmiFillerDataset(ami["train"], ami_train_indices, tr_map, max_sec=12.0, augment=True, rirs=rirs)
    ]

    # 3. ICSI Meeting Corpus (75 meetings, ~72h US English, CC-BY-4.0)
    icsi_val_loader = None
    if args.use_icsi:
        try:
            icsi_zip = download_file(ICSI_XML_URL, work_dir / "ICSI_core_NXT.zip")
            icsi_fillers, icsi_words = parse_icsi_gold_fillers(icsi_zip)
            meeting_ids = sorted(icsi_fillers.keys())
            wav_map = download_icsi_audio(work_dir, meeting_ids, max_workers=8)
            all_icsi_mids = sorted(wav_map.keys())
            # Hold out 5 ICSI meetings as a US-English eval check, train on the other 70!
            icsi_eval_mids = set(all_icsi_mids[-5:])
            icsi_train_map = {k: v for k, v in wav_map.items() if k not in icsi_eval_mids}
            icsi_eval_map = {k: v for k, v in wav_map.items() if k in icsi_eval_mids}

            icsi_train_wins = build_icsi_windows(icsi_train_map, icsi_fillers, icsi_words, win_sec=6.0)
            icsi_eval_wins = build_icsi_windows(icsi_eval_map, icsi_fillers, icsi_words, win_sec=6.0)
            if icsi_train_wins:
                train_datasets.append(IcsiWindowDataset(icsi_train_wins, augment=True, rirs=rirs))
            if icsi_eval_wins:
                icsi_val_loader = DataLoader(
                    IcsiWindowDataset(icsi_eval_wins, augment=False),
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=args.num_workers,
                    pin_memory=True,
                    collate_fn=collate_batch,
                )
        except Exception as e:
            print(f"[icsi] skipped due to error: {e}", flush=True)

    # 4. LibriSpeech train-clean-100 hard negatives (CC-BY-4.0)
    if args.use_librispeech_negs:
        try:
            print("[data] loading LibriSpeech train.100 hard negatives (CC-BY-4.0)...", flush=True)
            libri = load_dataset("openslr/librispeech_asr", "clean", split="train.100")
            meta = libri.remove_columns(["audio"])
            h_idx, o_idx = [], []
            for idx, row in enumerate(meta):
                if HARD_NEG_PATTERN.search(row.get("text", "") or ""):
                    h_idx.append(idx)
                else:
                    o_idx.append(idx)
            rng.shuffle(h_idx)
            rng.shuffle(o_idx)
            chosen_libri = h_idx[: min(len(h_idx), int(args.libri_max * 0.75))]
            chosen_libri += o_idx[: max(0, args.libri_max - len(chosen_libri))]
            print(f"[data:libri] added {len(chosen_libri)} clean narration hard negatives", flush=True)
            train_datasets.append(
                LibriHardNegDataset(libri, chosen_libri, max_sec=10.0, augment=True, rirs=rirs)
            )
        except Exception as e:
            print(f"[libri] skipped due to error: {e}", flush=True)

    combined_train = ConcatDataset(train_datasets)
    val_indices = sorted(va_pos + va_hneg + va_eneg)
    test_indices = sorted(te_pos + te_hneg + te_eneg)
    print(
        f"[data] TOTAL train={len(combined_train)} | AMI val={len(val_indices)} | AMI test={len(test_indices)}",
        flush=True,
    )

    train_loader = DataLoader(
        combined_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_batch,
    )
    val_loader = DataLoader(
        AmiFillerDataset(ami["validation"], val_indices, va_map, max_sec=20.0, augment=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_batch,
    )
    test_loader = DataLoader(
        AmiFillerDataset(ami["test"], test_indices, te_map, max_sec=20.0, augment=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_batch,
    )

    # 5. Model, optimizer, scheduler
    model = DistilHuBERTFillerDetector("ntu-spml/distilhubert", num_classes=4).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[model] DistilHuBERTFillerDetector ({n_params:.2f}M params)", flush=True)

    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": args.lr_backbone},
            {"params": model.head.parameters(), "lr": args.lr_head},
        ],
        weight_decay=0.01,
    )
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * 0.10))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    class_weights = torch.tensor([1.0, 3.5, 3.5, 2.5], device=device)

    best_val_f1 = -1.0
    best_ckpt = out_dir / "best_model.pt"
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        running_loss = 0.0
        steps = 0
        optimizer.zero_grad(set_to_none=True)
        for step_idx, (wavs, attn, spans_list) in enumerate(train_loader, 1):
            wavs = wavs.to(device, non_blocking=True)
            attn = attn.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(wavs, attention_mask=attn)
                targets, valid = spans_to_frame_labels(spans_list, logits.shape[1], device)
                loss = F.cross_entropy(
                    logits[valid],
                    targets[valid],
                    weight=class_weights,
                    label_smoothing=0.02,
                )
            (loss / args.grad_accum).backward()
            running_loss += float(loss.item())
            steps += 1
            if step_idx % args.grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if step_idx % (250 * args.grad_accum) == 0:
                print(
                    f"  [ep {epoch} step {step_idx}/{len(train_loader)}] "
                    f"loss={running_loss / steps:.4f} elapsed={time.perf_counter() - t0:.0f}s",
                    flush=True,
                )

        train_loss = running_loss / max(1, steps)
        val_preds, val_golds = collect_split_predictions(model, val_loader, device)
        val_m = evaluate_predictions(val_preds, val_golds, threshold=0.70)
        dt = time.perf_counter() - t0
        print(
            f"[epoch {epoch}/{args.epochs}] train_loss={train_loss:.4f} | "
            f"AMI val@0.70 P={val_m['precision']:.4f} R={val_m['recall']:.4f} F1={val_m['f1']:.4f} "
            f"(IoU30={val_m['f1_iou30']:.4f}) onset={val_m['onset_mae_ms']}ms offset={val_m['offset_mae_ms']}ms "
            f"<=50ms={val_m['pct_bounds_le_50ms']}% | {dt:.0f}s",
            flush=True,
        )
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "val": val_m})
        if val_m["f1"] > best_val_f1:
            best_val_f1 = val_m["f1"]
            torch.save(model.state_dict(), best_ckpt)
            print(f"  -> saved new best checkpoint (val F1={best_val_f1:.4f})", flush=True)

    # 6. Final evaluation on held-out AMI test split + held-out ICSI US-English split
    print("\n[eval] loading best checkpoint and evaluating on full AMI IHM test split...", flush=True)
    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    test_preds, test_golds = collect_split_predictions(model, test_loader, device)
    ami_sweep = []
    for thr in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]:
        m = evaluate_predictions(test_preds, test_golds, threshold=thr)
        ami_sweep.append(m)
        print(
            f"  [AMI test@{thr:.2f}] P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} "
            f"(IoU30={m['f1_iou30']:.4f}) TP={m['tp']} FP={m['fp']} FN={m['fn']} | "
            f"onset={m['onset_mae_ms']}ms offset={m['offset_mae_ms']}ms <=50ms={m['pct_bounds_le_50ms']}%",
            flush=True,
        )

    icsi_sweep = []
    if icsi_val_loader is not None:
        print("\n[eval] evaluating on held-out 5-meeting ICSI (US English) split...", flush=True)
        ip, ig = collect_split_predictions(model, icsi_val_loader, device)
        for thr in [0.55, 0.65, 0.70, 0.75, 0.80]:
            m = evaluate_predictions(ip, ig, threshold=thr)
            icsi_sweep.append(m)
            print(
                f"  [ICSI eval@{thr:.2f}] P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} "
                f"(IoU30={m['f1_iou30']:.4f}) TP={m['tp']} FP={m['fp']} FN={m['fn']} | "
                f"onset={m['onset_mae_ms']}ms offset={m['offset_mae_ms']}ms <=50ms={m['pct_bounds_le_50ms']}%",
                flush=True,
            )

    # 7. Export ONNX (FP32, FP16, INT8) & verify
    onnx_stats = export_onnx_models(model, out_dir)

    report = {
        "model": "ntu-spml/distilhubert + 2L Conv1d frame head (20 ms, 4 classes)",
        "license": "Apache-2.0 (model) + CC-BY-4.0 (AMI IHM + ICSI + LibriSpeech)",
        "best_val_f1": best_val_f1,
        "history": history,
        "ami_test_sweep": ami_sweep,
        "icsi_eval_sweep": icsi_sweep,
        "onnx": onnx_stats,
    }
    report_path = out_dir / "eval_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\n[done] saved report -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
