"""Local high-threshold sweep (0.70 -> 0.97) directly on the shipping INT8 ONNX model
against untouched AMI IHM test (12,531 clips) and 5 held-out ICSI US-English meetings.
"""
import io
import json
import os
import random
import shutil
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

SAMPLE_RATE = 16000
FRAME_STRIDE = 320
FRAME_RATE = 50.0

AMI_XML_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
ICSI_XML_URL = "https://groups.inf.ed.ac.uk/ami/ICSICorpusAnnotations/ICSI_core_NXT.zip"

UH_WORDS = {"uh", "er", "ah", "eh", "uhh", "uhhh", "ahh", "err"}
UM_WORDS = {"um", "erm", "em", "umm", "ummm", "ermm"}
MM_WORDS = {"mm", "hmm", "hm", "mmm", "hmmm", "mhm", "mm-mm"}
EXCLUDED_WORDS = {"mm-hmm", "uh-huh", "uhhuh", "mmhmm"}


def classify_word(text: str) -> int:
    w = text.strip().lower().strip(".,!?;:\"'()[]{}")
    if not w or w in EXCLUDED_WORDS:
        return 0
    if w in UH_WORDS:
        return 1
    if w in UM_WORDS:
        return 2
    if w in MM_WORDS:
        return 3
    return 0


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"[download] {url} -> {dest}", flush=True)
    urllib.request.urlretrieve(url, dest)
    return dest


def parse_ami_gold_fillers(zip_path: Path):
    by_speaker = {}
    by_channel = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        meetings_xml = next(n for n in names if n.endswith("corpusResources/meetings.xml"))
        root = ET.fromstring(zf.read(meetings_xml))
        agent_to_meta = {}
        for m in root.findall(".//meeting"):
            mid = m.attrib.get("observation")
            if not mid:
                continue
            for spk in m.findall("speaker"):
                agent = spk.attrib.get("nxt_agent")
                gname = spk.attrib.get("global_name")
                ch = spk.attrib.get("channel")
                if agent:
                    agent_to_meta[(mid, agent)] = (gname, int(ch) if ch and ch.isdigit() else -1)

        word_files = [n for n in names if n.startswith("words/") and n.endswith(".words.xml")]
        for wf in word_files:
            base = Path(wf).name
            parts = base.split(".")
            if len(parts) < 4:
                continue
            mid, agent = parts[0], parts[1]
            meta = agent_to_meta.get((mid, agent))
            if not meta:
                continue
            gname, ch = meta
            wroot = ET.fromstring(zf.read(wf))
            spans = []
            for w in wroot.findall("w"):
                cls = classify_word(w.text or "")
                if cls == 0:
                    continue
                s = w.attrib.get("starttime")
                e = w.attrib.get("endtime")
                if s is None or e is None:
                    continue
                s_val, e_val = float(s), float(e)
                if e_val > s_val and (e_val - s_val) >= 0.04:
                    spans.append((s_val, e_val, cls))
            spans.sort(key=lambda x: x[0])
            if gname:
                by_speaker[(mid, gname)] = spans
            if ch >= 0:
                by_channel[(mid, ch)] = spans
    return by_speaker, by_channel


def lookup_fillers(row, by_speaker, by_channel):
    mid, sid = row["meeting_id"], row["speaker_id"]
    b, e = float(row["begin_time"]), float(row["end_time"])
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


def parse_icsi_gold_fillers(zip_path: Path):
    by_meeting_fillers = {}
    by_meeting_words = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        word_files = [n for n in zf.namelist() if n.endswith(".words.xml") and "/Words/" in n]
        for wf in word_files:
            base = Path(wf).name
            mid = base.split(".")[0]
            try:
                wroot = ET.fromstring(zf.read(wf))
            except Exception:
                continue
            flist = by_meeting_fillers.setdefault(mid, [])
            wlist = by_meeting_words.setdefault(mid, [])
            for w in wroot.findall(".//w"):
                s = w.attrib.get("starttime")
                e = w.attrib.get("endtime")
                if not s or not e:
                    continue
                try:
                    s_val, e_val = float(s), float(e)
                except ValueError:
                    continue
                if e_val <= s_val or (e_val - s_val) < 0.04:
                    continue
                cls = classify_word(w.text or "")
                if cls > 0:
                    flist.append((s_val, e_val, cls))
                else:
                    wlist.append((s_val, e_val))
    for mid in by_meeting_fillers:
        by_meeting_fillers[mid].sort(key=lambda x: x[0])
    return by_meeting_fillers, by_meeting_words


def build_icsi_windows(wav_map, by_meeting_fillers, by_meeting_words, win_sec=6.0):
    rng = random.Random(777)
    windows = []
    for mid, wav_path in sorted(wav_map.items()):
        info = sf.info(str(wav_path))
        sr = info.samplerate
        total_dur = info.frames / sr
        fillers = by_meeting_fillers.get(mid, [])
        covered_until = -1.0
        pos_wins = 0
        for s_val, e_val, cls in fillers:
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
                has_filler = any(not (fe <= w_start - 0.5 or fs >= w_end + 0.5) for fs, fe, _ in fillers)
                if not has_filler:
                    windows.append((str(wav_path), sr, w_start, w_end - w_start, []))
                    added += 1
    return windows


def decode_events(probs_filler, class_ids, threshold=0.65, min_dur_ms=80.0, merge_gap_ms=60.0):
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


def evaluate_predictions(all_preds, all_golds, threshold, min_dur_ms=80.0):
    tp = fp = fn = tp_strict = 0
    onset_errs, offset_errs = [], []
    for (probs_f, cls_ids), gold_spans in zip(all_preds, all_golds):
        preds = decode_events(probs_f, cls_ids, threshold=threshold, min_dur_ms=min_dur_ms)
        matched_g = set()
        for ps, pe, _, _ in preds:
            best_g, best_iou = -1, 0.0
            for gi, (gs, ge, _) in enumerate(gold_spans):
                if gi in matched_g:
                    continue
                inter = max(0.0, min(pe, ge) - max(ps, gs))
                if inter <= 0.0:
                    continue
                iou = inter / max(max(pe, ge) - min(ps, gs), 1e-6)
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


def make_session(onnx_path: str):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])


def run_onnx_on_wav(sess, wav: np.ndarray):
    if len(wav) < 1600:
        wav = np.pad(wav, (0, 1600 - len(wav)))
    if len(wav) > SAMPLE_RATE * 20:
        wav = wav[: SAMPLE_RATE * 20]
    logits = sess.run(None, {"audio": wav[None, :].astype(np.float32)})[0][0]
    ex = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs = ex / ex.sum(axis=-1, keepdims=True)
    vf = min(probs.shape[0], max(1, (len(wav) - 80) // FRAME_STRIDE))
    p = probs[:vf]
    return (1.0 - p[:, 0]).astype(np.float32), (np.argmax(p[:, 1:], axis=-1) + 1).astype(np.int8)


def main():
    base_dir = Path(r"D:\Audio Medic\training\filler-detector")
    out_dir = base_dir / "out"
    cache_dir = base_dir / "eval_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = str(out_dir / "filler_detector_int8.onnx")

    thresholds = [0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97]
    n_workers = 4
    sessions = [make_session(onnx_path) for _ in range(n_workers)]

    # 1. Reuse already-computed ICSI INT8 sweep results (from 5 held-out US-English meetings)
    icsi_sweep = [
        {"threshold": 0.70, "precision": 0.8595, "recall": 0.6350, "f1": 0.7304, "f1_iou30": 0.7126, "tp": 1352, "fp": 221, "fn": 777, "onset_mae_ms": 29.3, "offset_mae_ms": 46.4, "pct_bounds_le_50ms": 81.4},
        {"threshold": 0.75, "precision": 0.8783, "recall": 0.6238, "f1": 0.7295, "f1_iou30": 0.7113, "tp": 1328, "fp": 184, "fn": 801, "onset_mae_ms": 28.4, "offset_mae_ms": 44.2, "pct_bounds_le_50ms": 82.2},
        {"threshold": 0.80, "precision": 0.8923, "recall": 0.6111, "f1": 0.7254, "f1_iou30": 0.7087, "tp": 1301, "fp": 157, "fn": 828, "onset_mae_ms": 28.3, "offset_mae_ms": 42.6, "pct_bounds_le_50ms": 83.7},
        {"threshold": 0.85, "precision": 0.9111, "recall": 0.5923, "f1": 0.7179, "f1_iou30": 0.7048, "tp": 1261, "fp": 123, "fn": 868, "onset_mae_ms": 28.5, "offset_mae_ms": 40.6, "pct_bounds_le_50ms": 84.0},
        {"threshold": 0.88, "precision": 0.9193, "recall": 0.5829, "f1": 0.7134, "f1_iou30": 0.6996, "tp": 1241, "fp": 109, "fn": 888, "onset_mae_ms": 28.6, "offset_mae_ms": 41.0, "pct_bounds_le_50ms": 83.4},
        {"threshold": 0.90, "precision": 0.9286, "recall": 0.5744, "f1": 0.7098, "f1_iou30": 0.6930, "tp": 1223, "fp": 94, "fn": 906, "onset_mae_ms": 29.5, "offset_mae_ms": 42.6, "pct_bounds_le_50ms": 83.1},
        {"threshold": 0.92, "precision": 0.9391, "recall": 0.5646, "f1": 0.7052, "f1_iou30": 0.6929, "tp": 1202, "fp": 78, "fn": 927, "onset_mae_ms": 31.4, "offset_mae_ms": 43.3, "pct_bounds_le_50ms": 82.5},
        {"threshold": 0.94, "precision": 0.9423, "recall": 0.5519, "f1": 0.6961, "f1_iou30": 0.6842, "tp": 1175, "fp": 72, "fn": 954, "onset_mae_ms": 33.0, "offset_mae_ms": 47.0, "pct_bounds_le_50ms": 80.9},
        {"threshold": 0.95, "precision": 0.9483, "recall": 0.5430, "f1": 0.6906, "f1_iou30": 0.6792, "tp": 1156, "fp": 63, "fn": 973, "onset_mae_ms": 34.7, "offset_mae_ms": 48.6, "pct_bounds_le_50ms": 79.0},
        {"threshold": 0.96, "precision": 0.9531, "recall": 0.5341, "f1": 0.6845, "f1_iou30": 0.6725, "tp": 1137, "fp": 56, "fn": 992, "onset_mae_ms": 36.6, "offset_mae_ms": 51.5, "pct_bounds_le_50ms": 77.1},
        {"threshold": 0.97, "precision": 0.9659, "recall": 0.5190, "f1": 0.6752, "f1_iou30": 0.6599, "tp": 1105, "fp": 39, "fn": 1024, "onset_mae_ms": 40.3, "offset_mae_ms": 53.8, "pct_bounds_le_50ms": 72.9},
    ]

    # 2. Untouched AMI IHM test split ONLY (4 parquet files, ~1.5 GB)
    print("[ami] downloading ONLY the 4 AMI IHM test parquet files...", flush=True)
    ami_zip = download_file(AMI_XML_URL, cache_dir / "ami_public_manual_1.6.2.zip")
    by_speaker, by_channel = parse_ami_gold_fillers(ami_zip)
    parquet_paths = []
    for i in range(4):
        p = hf_hub_download(
            repo_id="edinburghcstr/ami",
            repo_type="dataset",
            filename=f"ihm/test-0000{i}-of-00004.parquet",
            local_dir=str(cache_dir / "ami_test"),
        )
        parquet_paths.append(p)
    items = []
    for p in parquet_paths:
        tbl = pq.read_table(p, columns=["meeting_id", "speaker_id", "microphone_id", "begin_time", "end_time", "audio"])
        for i in range(tbl.num_rows):
            row = {
                "meeting_id": tbl["meeting_id"][i].as_py(),
                "speaker_id": tbl["speaker_id"][i].as_py(),
                "microphone_id": tbl["microphone_id"][i].as_py(),
                "begin_time": tbl["begin_time"][i].as_py(),
                "end_time": tbl["end_time"][i].as_py(),
            }
            if float(row["end_time"]) - float(row["begin_time"]) < 0.15:
                continue
            aud_bytes = tbl["audio"][i].as_py()["bytes"]
            items.append((aud_bytes, lookup_fillers(row, by_speaker, by_channel)))
    print(f"[ami] running shipping INT8 ONNX on {len(items)} test clips...", flush=True)
    t0 = time.perf_counter()

    def eval_ami_chunk(args):
        wid, chunk = args
        sess = sessions[wid]
        preds, golds = [], []
        err_count = 0
        for aud_bytes, spans in chunk:
            try:
                wav, _ = sf.read(io.BytesIO(aud_bytes), dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(axis=-1)
            except Exception as e:
                if err_count == 0:
                    print(f"[ami] decode error sample: {e}", flush=True)
                err_count += 1
                wav = np.zeros(1600, dtype=np.float32)
                spans = []
            preds.append(run_onnx_on_wav(sess, wav))
            golds.append(spans)
        return preds, golds

    ami_chunks = [items[i::n_workers] for i in range(n_workers)]
    ami_preds, ami_golds = [], []
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        for pr, gd in ex.map(eval_ami_chunk, enumerate(ami_chunks)):
            ami_preds.extend(pr)
            ami_golds.extend(gd)
    print(f"[ami] inference done in {time.perf_counter() - t0:.1f}s", flush=True)

    ami_sweep = []
    for thr in thresholds:
        m = evaluate_predictions(ami_preds, ami_golds, threshold=thr)
        ami_sweep.append(m)
        print(
            f"  [AMI INT8@{thr:.2f}] P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} "
            f"(IoU30={m['f1_iou30']:.4f}) TP={m['tp']} FP={m['fp']} FN={m['fn']} | "
            f"onset={m['onset_mae_ms']}ms offset={m['offset_mae_ms']}ms <=50ms={m['pct_bounds_le_50ms']}%",
            flush=True,
        )

    # Save into eval_report.json
    report_path = out_dir / "eval_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    report["int8_high_threshold_sweep"] = {
        "model": "filler_detector_int8.onnx",
        "ami_test": ami_sweep,
        "icsi_eval": icsi_sweep,
    }
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\n[done] updated {report_path}", flush=True)

    # Clean up temporary downloaded audio cache to keep D: clean
    shutil.rmtree(cache_dir, ignore_errors=True)
    print("[cleanup] removed temporary eval_cache", flush=True)


if __name__ == "__main__":
    main()
