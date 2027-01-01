# %% [markdown]
# # Ch01 - 01. CUDA·PyTorch 실행 환경 및 양자화 백엔드 점검
#
# CUDA 가용 여부, GPU 디바이스 정보, PyTorch/NumPy 버전, CPU 폴백 동작 및
# 아키텍처별 양자화 엔진(`qnnpack` / `fbgemm`)을 확인합니다.

# %%
from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
_REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch

from shared.benchmark_utils import measure_latency, save_benchmark_report
from shared.config import OUTPUT_DIR, get_device, get_quant_engine, set_seed

# %%
def collect_env_summary() -> dict[str, object]:
    """PyTorch/CUDA 실행 환경 요약 정보를 수집합니다."""
    cuda_ok = torch.cuda.is_available()
    device = get_device("auto")
    quant_engine = get_quant_engine()
    summary: dict[str, object] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "cuda_available": cuda_ok,
        "cuda_version": torch.version.cuda or "none",
        "device_count": torch.cuda.device_count() if cuda_ok else 0,
        "selected_device": str(device),
        "quant_engine": quant_engine,
        "cpu_threads": torch.get_num_threads(),
    }
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        summary["gpu_name"] = props.name
        summary["gpu_vram_gb"] = round(props.total_memory / (1024.0**3), 2)
    else:
        summary["gpu_name"] = "cpu-fallback"
        summary["gpu_vram_gb"] = 0.0
    return summary


# %%
def run_matmul_check(
    device: torch.device,
    size: int = 256,
    dry_run: bool = False,
) -> list[dict[str, object]]:
    """CPU vs 선택 디바이스 행렬 곱 지연시간을 비교합니다."""
    warmup = 1 if dry_run else 3
    runs = 5 if dry_run else 15
    rows: list[dict[str, object]] = []

    cpu_a = torch.randn(size, size, device="cpu")
    cpu_b = torch.randn(size, size, device="cpu")
    cpu_stats = measure_latency(lambda: cpu_a @ cpu_b, warmup=warmup, runs=runs)
    rows.append({"backend": "cpu (baseline)", "size": size, **cpu_stats})

    if device.type == "cuda":
        gpu_a = cpu_a.to(device)
        gpu_b = cpu_b.to(device)
        gpu_stats = measure_latency(lambda: gpu_a @ gpu_b, warmup=warmup, runs=runs)
        rows.append({"backend": "cuda (accelerated)", "size": size, **gpu_stats})
    else:
        rows.append({"backend": "auto->cpu (fallback)", "size": size, **cpu_stats})

    return rows


# %%
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CUDA/PyTorch 환경 점검 스크립트")
    parser.add_argument("--dry-run", action="store_true", help="경량 스모크 실행 모드")
    parser.add_argument("--size", type=int, default=256, help="행렬 곱 테스트 크기")
    return parser.parse_known_args()[0]


def main() -> None:
    args = parse_args()
    set_seed(42)
    summary = collect_env_summary()
    print("=== PyTorch / CUDA Environment Summary ===")
    for key, value in summary.items():
        print(f"  - {key}: {value}")

    size = 64 if args.dry_run else args.size
    device = get_device("auto")
    rows = run_matmul_check(device, size=size, dry_run=args.dry_run)
    save_benchmark_report(
        "ch01_01_env_matmul_check",
        rows,
        OUTPUT_DIR / "ch01",
    )


if __name__ == "__main__":
    main()
