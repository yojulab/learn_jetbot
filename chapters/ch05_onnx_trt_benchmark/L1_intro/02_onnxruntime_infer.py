# %% [markdown]
# # 02. ONNX Runtime Inference (CPU / CUDA Execution Provider 파이프라인)
#
# ONNX Runtime의 가용 Execution Provider(CUDA/CPU)를 자동 탐색해 세션을 생성하고,
# 합성 배치에 대해 추론 지연시간 및 클래스 예측 분포를 측정합니다.

# %%
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import onnxruntime as ort
import torch

from shared.benchmark_utils import (
    export_onnx_compat,
    measure_latency,
    save_benchmark_report,
)
from shared.config import OUTPUT_DIR, set_seed
from shared.dummy_model import TinyDefectCNN

# %% [markdown]
# ## Execution Provider 선택 및 세션 생성


# %%
def select_providers(prefer_cuda: bool = True) -> list[str]:
    """가용 Execution Provider 목록에서 CUDA 우선(없으면 CPU 폴백)으로 선택합니다."""
    available = ort.get_available_providers()
    if prefer_cuda and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def ensure_onnx_model(onnx_path: Path) -> Path:
    """ONNX 모델 파일이 없으면 경량 TinyDefectCNN을 자동 추출합니다."""
    if not onnx_path.exists():
        model = TinyDefectCNN().eval().cpu()
        dummy = torch.randn(1, 3, 32, 32)
        export_onnx_compat(model, dummy, onnx_path, dynamic_batch=True)
    return onnx_path


def run_ort_inference(
    onnx_path: Path,
    batch_size: int = 8,
    runs: int = 20,
    prefer_cuda: bool = True,
) -> tuple[dict[str, object], np.ndarray]:
    """ONNX Runtime 세션을 구성해 추론 지연시간(p50/p95/p99/FPS)과 예측 클래스를 반환합니다."""
    providers = select_providers(prefer_cuda=prefer_cuda)
    sess_opts = ort.SessionOptions()
    # ORT_ENABLE_ALL: Conv+BN 융합·상수 폴딩·불필요 연산 제거 등 모든 그래프 최적화를 활성화
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    # ONNX 모델 입력 dtype(float32)과 형상 (batch_size, 3, 32, 32)을 정확히 일치시킵니다.
    sample = np.random.default_rng(42).standard_normal((batch_size, 3, 32, 32)).astype(np.float32)

    lat = measure_latency(
        lambda: session.run([output_name], {input_name: sample}),
        warmup=3,
        runs=runs,
    )
    logits = session.run([output_name], {input_name: sample})[0]
    preds = np.argmax(logits, axis=1)
    # session.get_providers()[0]로 실제 바인딩된 최우선 Execution Provider를 기록합니다.
    row = {
        "active_provider": session.get_providers()[0],
        "batch_size": batch_size,
        "p50_ms": lat["p50_ms"],
        "p95_ms": lat["p95_ms"],
        "p99_ms": lat["p99_ms"],
        "fps": lat["fps"],
    }
    return row, preds


# %% [markdown]
# ## 실행 진입점 (`--dry-run` 지원)


# %%
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ONNX Runtime CPU/CUDA EP Inference Pipeline")
    parser.add_argument("--dry-run", action="store_true", help="빠른 CPU 스모크 실행 모드")
    parser.add_argument("--batch-size", type=int, default=8, help="추론 배치 크기")
    parser.add_argument("--seed", type=int, default=42, help="재현성 시드")
    parser.add_argument(
        "--model",
        type=str,
        default=str(OUTPUT_DIR / "ch05" / "tiny_defect_cnn.onnx"),
        help="ONNX 모델 경로",
    )
    return parser.parse_known_args()[0]


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    onnx_path = ensure_onnx_model(Path(args.model))
    runs = 6 if args.dry_run else 25
    batch_size = 4 if args.dry_run else args.batch_size

    row, preds = run_ort_inference(
        onnx_path,
        batch_size=batch_size,
        runs=runs,
        prefer_cuda=not args.dry_run,
    )
    save_benchmark_report("ch05_onnxruntime_infer", [row], OUTPUT_DIR / "ch05")
    print(f"Available EPs: {ort.get_available_providers()}")
    print(f"Predicted classes (batch={batch_size}): {preds.tolist()}")


if __name__ == "__main__":
    main()
