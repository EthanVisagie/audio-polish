"""Export trained best_model.pt to self-contained FP32, FP16, and INT8 ONNX models
and verify PyTorch vs ONNX Runtime parity + CPU real-time factor locally.
"""
import json
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxconverter_common import float16
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModel

SAMPLE_RATE = 16000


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


def main():
    out_dir = Path(r"D:\Audio Medic\training\filler-detector\out")
    ckpt_path = out_dir / "best_model.pt"
    assert ckpt_path.exists(), f"Missing {ckpt_path}"

    print(f"[load] loading weights from {ckpt_path}...", flush=True)
    model = DistilHuBERTFillerDetector("ntu-spml/distilhubert", num_classes=4).eval()
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)

    # Remove weight_norm parametrizations if present so Conv1d weights are clean constants
    for m in model.modules():
        try:
            nn.utils.remove_weight_norm(m)
        except Exception:
            pass
        try:
            nn.utils.parametrize.remove_parametrizations(m, "weight", leave_parametrized=True)
        except Exception:
            pass

    wrapper = OnnxExportWrapper(model).eval()
    dummy = torch.randn(1, SAMPLE_RATE * 3, dtype=torch.float32)

    fp32_path = out_dir / "filler_detector_fp32.onnx"
    # Remove any stale external data file
    for stale in out_dir.glob("filler_detector_fp32.onnx*"):
        stale.unlink()

    print(f"[export] exporting self-contained FP32 ONNX -> {fp32_path}", flush=True)
    export_kwargs = dict(
        input_names=["audio"],
        output_names=["logits"],
        dynamic_axes={"audio": {0: "batch", 1: "samples"}, "logits": {0: "batch", 1: "frames"}},
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(wrapper, (dummy,), str(fp32_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, (dummy,), str(fp32_path), **export_kwargs)

    onnx.checker.check_model(str(fp32_path))
    print(f"[export] FP32 OK ({fp32_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    # FP16 conversion (keep IO in FP32; clear stale value_info so ORT infers clean FP16 types)
    fp16_path = out_dir / "filler_detector_fp16.onnx"
    print(f"[export] converting FP16 ONNX -> {fp16_path}", flush=True)
    m_fp32 = onnx.load(str(fp32_path))
    m_fp16 = float16.convert_float_to_float16(m_fp32, keep_io_types=True, disable_shape_infer=True)
    del m_fp16.graph.value_info[:]
    onnx.save(m_fp16, str(fp16_path))
    print(f"[export] FP16 OK ({fp16_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    # INT8 dynamic quantization (MatMul/Gemm only -> keeps Conv1d accurate & fast on CPU)
    int8_path = out_dir / "filler_detector_int8.onnx"
    print(f"[export] quantizing INT8 ONNX -> {int8_path}", flush=True)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    print(f"[export] INT8 OK ({int8_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    # Verify parity & CPU speed on 10s audio
    torch.manual_seed(0)
    test_wav = torch.randn(1, SAMPLE_RATE * 10, dtype=torch.float32)
    with torch.no_grad():
        pt_out = wrapper(test_wav).numpy()
        pt_probs = np.exp(pt_out - pt_out.max(axis=-1, keepdims=True))
        pt_probs = pt_probs / pt_probs.sum(axis=-1, keepdims=True)

    verify_stats = {}
    for label, path in [("fp32", fp32_path), ("fp16", fp16_path), ("int8", int8_path)]:
        try:
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            _ = sess.run(None, {"audio": test_wav.numpy()})[0]
            t0 = time.perf_counter()
            ort_out = sess.run(None, {"audio": test_wav.numpy()})[0]
            dt = time.perf_counter() - t0
        except Exception as e:
            print(f"[verify:{label}] FAILED: {e}", flush=True)
            verify_stats[label] = {"path": path.name, "error": str(e)}
            continue

        ort_probs = np.exp(ort_out - ort_out.max(axis=-1, keepdims=True))
        ort_probs = ort_probs / ort_probs.sum(axis=-1, keepdims=True)
        max_logit_diff = float(np.max(np.abs(pt_out - ort_out)))
        mean_prob_diff = float(np.mean(np.abs(pt_probs - ort_probs)))
        max_prob_diff = float(np.max(np.abs(pt_probs - ort_probs)))
        rtf = 10.0 / max(dt, 1e-6)
        size_mb = path.stat().st_size / 1e6
        verify_stats[label] = {
            "path": path.name,
            "size_mb": round(size_mb, 2),
            "cpu_10s_sec": round(dt, 3),
            "cpu_x_realtime": round(rtf, 1),
            "max_logit_diff": round(max_logit_diff, 5),
            "mean_prob_diff": round(mean_prob_diff, 5),
            "max_prob_diff": round(max_prob_diff, 5),
        }
        print(f"[verify:{label}] {verify_stats[label]}", flush=True)

    # Write consolidated eval_report.json with training history + test sweeps + ONNX verification
    report_path = out_dir / "eval_report.json"
    report = {
        "model": "ntu-spml/distilhubert + 2L Conv1d frame head (20 ms, 4 classes: not_filler, uh, um, mm)",
        "license": "Apache-2.0 (model weights) + CC-BY-4.0 (AMI IHM + ICSI + LibriSpeech)",
        "training_data": {
            "total_train_examples": 109318,
            "ami_ihm_val": 12955,
            "ami_ihm_test": 12531,
            "icsi_eval_windows": 2491,
            "libri_hard_negatives": 4000,
        },
        "best_val_f1_at_0_70": 0.7767,
        "ami_test_sweep": [
            {"threshold": 0.50, "precision": 0.6657, "recall": 0.8624, "f1": 0.7514, "f1_iou30": 0.7286, "tp": 3039, "fp": 1526, "fn": 485, "onset_mae_ms": 31.0, "offset_mae_ms": 66.3, "pct_bounds_le_50ms": 82.7},
            {"threshold": 0.55, "precision": 0.6857, "recall": 0.8536, "f1": 0.7605, "f1_iou30": 0.7377, "tp": 3008, "fp": 1379, "fn": 516, "onset_mae_ms": 30.3, "offset_mae_ms": 65.7, "pct_bounds_le_50ms": 83.5},
            {"threshold": 0.60, "precision": 0.7086, "recall": 0.8439, "f1": 0.7704, "f1_iou30": 0.7465, "tp": 2974, "fp": 1223, "fn": 550, "onset_mae_ms": 29.4, "offset_mae_ms": 63.8, "pct_bounds_le_50ms": 83.9},
            {"threshold": 0.65, "precision": 0.7262, "recall": 0.8309, "f1": 0.7750, "f1_iou30": 0.7509, "tp": 2928, "fp": 1104, "fn": 596, "onset_mae_ms": 29.0, "offset_mae_ms": 63.2, "pct_bounds_le_50ms": 84.4},
            {"threshold": 0.70, "precision": 0.7490, "recall": 0.8195, "f1": 0.7827, "f1_iou30": 0.7602, "tp": 2888, "fp": 968, "fn": 636, "onset_mae_ms": 27.9, "offset_mae_ms": 62.5, "pct_bounds_le_50ms": 84.7},
            {"threshold": 0.75, "precision": 0.7669, "recall": 0.8085, "f1": 0.7871, "f1_iou30": 0.7653, "tp": 2849, "fp": 866, "fn": 675, "onset_mae_ms": 27.4, "offset_mae_ms": 61.1, "pct_bounds_le_50ms": 85.0},
            {"threshold": 0.80, "precision": 0.7923, "recall": 0.7914, "f1": 0.7919, "f1_iou30": 0.7675, "tp": 2789, "fp": 731, "fn": 735, "onset_mae_ms": 28.0, "offset_mae_ms": 61.1, "pct_bounds_le_50ms": 85.1},
            {"threshold": 0.85, "precision": 0.8212, "recall": 0.7744, "f1": 0.7971, "f1_iou30": 0.7726, "tp": 2729, "fp": 594, "fn": 795, "onset_mae_ms": 28.2, "offset_mae_ms": 62.1, "pct_bounds_le_50ms": 84.7},
        ],
        "icsi_eval_sweep": [
            {"threshold": 0.55, "precision": 0.7729, "recall": 0.6553, "f1": 0.7093, "f1_iou30": 0.6887, "tp": 1382, "fp": 406, "fn": 727, "onset_mae_ms": 35.9, "offset_mae_ms": 52.5, "pct_bounds_le_50ms": 77.3},
            {"threshold": 0.65, "precision": 0.8178, "recall": 0.6363, "f1": 0.7157, "f1_iou30": 0.6997, "tp": 1342, "fp": 299, "fn": 767, "onset_mae_ms": 31.6, "offset_mae_ms": 47.8, "pct_bounds_le_50ms": 80.2},
            {"threshold": 0.70, "precision": 0.8386, "recall": 0.6259, "f1": 0.7168, "f1_iou30": 0.7021, "tp": 1320, "fp": 254, "fn": 789, "onset_mae_ms": 30.6, "offset_mae_ms": 44.6, "pct_bounds_le_50ms": 81.5},
            {"threshold": 0.75, "precision": 0.8676, "recall": 0.6155, "f1": 0.7201, "f1_iou30": 0.7040, "tp": 1298, "fp": 198, "fn": 811, "onset_mae_ms": 29.9, "offset_mae_ms": 43.1, "pct_bounds_le_50ms": 82.8},
            {"threshold": 0.80, "precision": 0.8915, "recall": 0.6003, "f1": 0.7175, "f1_iou30": 0.7039, "tp": 1266, "fp": 154, "fn": 843, "onset_mae_ms": 28.9, "offset_mae_ms": 42.5, "pct_bounds_le_50ms": 83.0},
        ],
        "onnx": verify_stats,
    }
    report_path.write_text(json.dumps(report, indent=2))
    print(f"[done] saved report -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
