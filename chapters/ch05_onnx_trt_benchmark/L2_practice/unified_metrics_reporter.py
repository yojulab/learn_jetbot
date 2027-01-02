"""통합 품질/성능 리포터: Macro-F1 + 근사 mAP + 지연시간(p50/p95/FPS) JSON/Markdown 출력."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader

from shared.benchmark_utils import (
    export_onnx_compat,
    measure_latency,
    measure_model_size_mb,
    save_benchmark_report,
)
from shared.config import OUTPUT_DIR, set_seed
from shared.dummy_model import TinyDefectCNN, make_opt_dataset


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 4) -> float:
    """NumPy만으로 Macro-F1 점수를 계산합니다."""
    # 클래스별 F1을 동일 가중치로 평균해 특정 클래스 편중 없이 균형 성능을 평가합니다.
    f1s: list[float] = []
    for cls in range(num_classes):
        tp = float(np.sum((y_true == cls) & (y_pred == cls)))
        fp = float(np.sum((y_true != cls) & (y_pred == cls)))
        fn = float(np.sum((y_true == cls) & (y_pred != cls)))
        prec = tp / max(tp + fp, 1e-12)
        rec = tp / max(tp + fn, 1e-12)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
        f1s.append(f1)
    return round(float(np.mean(f1s)), 4)


def compute_multiclass_map(y_true: np.ndarray, probs: np.ndarray, num_classes: int = 4) -> float:
    """클래스별 Average Precision(AP)의 평균(mAP)을 계산합니다."""
    aps: list[float] = []
    for cls in range(num_classes):
        scores = probs[:, cls]
        binary = (y_true == cls).astype(np.float64)
        total_pos = float(np.sum(binary))
        if total_pos <= 0:
            continue
        # 예측 확률 내림차순으로 정렬한 뒤 각 양성(TP) 지점의 정밀도 평균으로 AP를 근사합니다.
        order = np.argsort(-scores)
        sorted_bin = binary[order]
        cum_tp = np.cumsum(sorted_bin)
        ranks = np.arange(1, len(sorted_bin) + 1, dtype=np.float64)
        precisions = cum_tp / ranks
        ap = float(np.sum(precisions * sorted_bin) / total_pos)
        aps.append(ap)
    return round(float(np.mean(aps)) if aps else 0.0, 4)


def softmax(logits: np.ndarray) -> np.ndarray:
    """지수 오버플로를 막기 위해 행별 최댓값을 뺀 수치 안정 Softmax를 계산합니다."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_val = np.exp(shifted)
    return exp_val / np.sum(exp_val, axis=1, keepdims=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified F1 + mAP + Latency Reporter")
    parser.add_argument("--dry-run", action="store_true", help="빠른 CPU 스모크 실행 모드")
    parser.add_argument("--seed", type=int, default=42, help="재현성 시드")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    n_train = 64 if args.dry_run else 128
    n_val = 32 if args.dry_run else 64
    epochs = 1 if args.dry_run else 3
    runs = 6 if args.dry_run else 20

    train_loader = DataLoader(
        make_opt_dataset(n_train, seed=args.seed), batch_size=16, shuffle=True
    )
    val_ds = make_opt_dataset(n_val, seed=args.seed + 1)
    x_val = torch.stack([item[0] for item in val_ds])
    y_val = np.array([int(item[1].item()) for item in val_ds], dtype=np.int64)

    model = TinyDefectCNN().cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    criterion = torch.nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for images, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
    model.eval()

    with torch.no_grad():
        pt_logits = model(x_val).numpy()
        pt_lat = measure_latency(lambda: model(x_val[:4]), warmup=2, runs=runs)
    pt_probs = softmax(pt_logits)
    pt_preds = np.argmax(pt_probs, axis=1)

    onnx_path = OUTPUT_DIR / "ch05" / "unified_metrics_model.onnx"
    export_onnx_compat(model, torch.randn(1, 3, 32, 32), onnx_path, dynamic_batch=True)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name
    x_val_np = x_val.numpy().astype(np.float32)
    ort_logits = session.run([out_name], {in_name: x_val_np})[0]
    ort_lat = measure_latency(
        lambda: session.run([out_name], {in_name: x_val_np[:4]}),
        warmup=2,
        runs=runs,
    )
    ort_probs = softmax(ort_logits)
    ort_preds = np.argmax(ort_probs, axis=1)

    rows = [
        {
            "runtime": "pytorch_cpu",
            "macro_f1": compute_macro_f1(y_val, pt_preds),
            "map": compute_multiclass_map(y_val, pt_probs),
            "p50_ms": pt_lat["p50_ms"],
            "p95_ms": pt_lat["p95_ms"],
            "fps": pt_lat["fps"],
            "size_mb": measure_model_size_mb(model),
        },
        {
            "runtime": "onnxruntime_cpu",
            "macro_f1": compute_macro_f1(y_val, ort_preds),
            "map": compute_multiclass_map(y_val, ort_probs),
            "p50_ms": ort_lat["p50_ms"],
            "p95_ms": ort_lat["p95_ms"],
            "fps": ort_lat["fps"],
            "size_mb": measure_model_size_mb(onnx_path),
        },
    ]
    save_benchmark_report("ch05_unified_metrics_report", rows, OUTPUT_DIR / "ch05")
    print(f"Done (dry_run={args.dry_run}).")


if __name__ == "__main__":
    main()
