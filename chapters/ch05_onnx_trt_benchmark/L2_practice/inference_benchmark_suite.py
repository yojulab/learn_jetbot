"""PyTorch vs ONNX Runtime 추론 벤치마크 스위트 (TensorRT/OpenVINO 가용성 점검 포함)."""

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

from shared.benchmark_utils import (
    export_onnx_compat,
    measure_latency,
    measure_memory_mb,
    measure_model_size_mb,
    save_benchmark_report,
)
from shared.config import OUTPUT_DIR, set_seed
from shared.dummy_model import TinyDefectCNN


def detect_optional_backends() -> dict[str, str]:
    """TensorRT 및 OpenVINO EP 가용성 여부를 문자열로 요약합니다."""
    providers = set(ort.get_available_providers())
    trt_status = (
        "available"
        if "TensorrtExecutionProvider" in providers
        else "unavailable (CPU fallback)"
    )
    ov_status = (
        "available"
        if "OpenVINOExecutionProvider" in providers
        else "unavailable (CPU fallback)"
    )
    return {
        "tensorrt_ep": trt_status,
        "openvino_ep": ov_status,
        "cuda_ep": "available" if "CUDAExecutionProvider" in providers else "unavailable",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PyTorch vs ONNX Runtime Benchmark Suite")
    parser.add_argument("--dry-run", action="store_true", help="빠른 CPU 스모크 실행 모드")
    parser.add_argument("--seed", type=int, default=42, help="재현성 시드")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    # 배치 크기별(1=단건 실시간, 4/16=배치 처리량) PyTorch vs ORT 속도를 비교합니다.
    batch_sizes = [1, 4] if args.dry_run else [1, 4, 16]
    runs = 6 if args.dry_run else 25

    model = TinyDefectCNN().eval().cpu()
    onnx_path = OUTPUT_DIR / "ch05" / "benchmark_tiny_defect_cnn.onnx"
    export_onnx_compat(model, torch.randn(1, 3, 32, 32), onnx_path, dynamic_batch=True)

    # 그래프 최적화를 모두 켠 ONNX Runtime CPU 세션 준비
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    in_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name

    # 모델 파일/직렬화 크기(MB) 비교 기준값
    pt_size = measure_model_size_mb(model)
    onnx_size = measure_model_size_mb(onnx_path)
    rows: list[dict[str, object]] = []

    for bs in batch_sizes:
        x_pt = torch.randn(bs, 3, 32, 32)
        # 동일 입력 데이터를 float32 NumPy 배열로 변환해 공정한 추론 비교 수행
        x_np = x_pt.numpy().astype(np.float32)

        with torch.no_grad():
            pt_lat = measure_latency(lambda: model(x_pt), warmup=2, runs=runs)
        rows.append(
            {
                "backend": "pytorch_cpu",
                "batch_size": bs,
                "size_mb": pt_size,
                "p50_ms": pt_lat["p50_ms"],
                "p95_ms": pt_lat["p95_ms"],
                "fps": pt_lat["fps"],
                "rss_mb": measure_memory_mb(),
            }
        )

        ort_lat = measure_latency(
            lambda: session.run([out_name], {in_name: x_np}),
            warmup=2,
            runs=runs,
        )
        rows.append(
            {
                "backend": "onnxruntime_cpu",
                "batch_size": bs,
                "size_mb": onnx_size,
                "p50_ms": ort_lat["p50_ms"],
                "p95_ms": ort_lat["p95_ms"],
                "fps": ort_lat["fps"],
                "rss_mb": measure_memory_mb(),
            }
        )

    backends = detect_optional_backends()
    print(f"Optional accelerator status: {backends}")
    save_benchmark_report("ch05_inference_benchmark_suite", rows, OUTPUT_DIR / "ch05")
    print(
        "Note: TensorRT / OpenVINO 미설치 환경에서는 ONNX Runtime CPU EP로 자동 폴백됩니다. "
        f"(dry_run={args.dry_run})"
    )


if __name__ == "__main__":
    main()
