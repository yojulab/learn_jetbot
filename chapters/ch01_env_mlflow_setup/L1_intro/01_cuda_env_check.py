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

# 노트북/스크립트 어느 방식으로 실행해도 저장소 루트의 shared/ 패키지를 찾을 수 있게 sys.path 등록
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
    # auto 모드: CUDA가 있으면 GPU(cuda), 없으면 CPU로 자동 폴백합니다.
    device = get_device("auto")
    # CPU 아키텍처(ARM64/x86_64)에 맞는 INT8 양자화 백엔드(qnnpack/fbgemm)를 자동 선택합니다.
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
        # PyTorch가 CPU 연산에 사용할 기본 스레드 수(컨테이너 vCPU 제한 확인에 유용)
        "cpu_threads": torch.get_num_threads(),
    }
    if cuda_ok:
        # 0번 GPU의 모델명과 총 VRAM(GB)을 조회합니다.
        props = torch.cuda.get_device_properties(0)
        summary["gpu_name"] = props.name
        summary["gpu_vram_gb"] = round(props.total_memory / (1024.0**3), 2)
    else:
        # GPU가 없는 환경에서도 동일한 스키마를 유지해 후속 리포트 파싱 오류를 방지합니다.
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
    # dry_run 모드에서는 반복 횟수를 줄여 CI/스모크 테스트 시간을 단축합니다.
    warmup = 1 if dry_run else 3
    runs = 5 if dry_run else 15
    rows: list[dict[str, object]] = []

    # 기준선(baseline): 정방행렬 (size, size) 두 개를 CPU에서 곱할 때의 지연시간 측정
    cpu_a = torch.randn(size, size, device="cpu")
    cpu_b = torch.randn(size, size, device="cpu")
    cpu_stats = measure_latency(lambda: cpu_a @ cpu_b, warmup=warmup, runs=runs)
    rows.append({"backend": "cpu (baseline)", "size": size, **cpu_stats})

    if device.type == "cuda":
        # 동일 텐서를 GPU VRAM으로 복사해 순수 연산 가속 효과를 공정하게 비교합니다.
        gpu_a = cpu_a.to(device)
        gpu_b = cpu_b.to(device)
        gpu_stats = measure_latency(lambda: gpu_a @ gpu_b, warmup=warmup, runs=runs)
        rows.append({"backend": "cuda (accelerated)", "size": size, **gpu_stats})
    else:
        # CUDA 미지원 환경에서는 auto->cpu 폴백이 동작했음을 결과 표에 명시합니다.
        rows.append({"backend": "auto->cpu (fallback)", "size": size, **cpu_stats})

    return rows


# %%
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CUDA/PyTorch 환경 점검 스크립트")
    parser.add_argument("--dry-run", action="store_true", help="경량 스모크 실행 모드")
    parser.add_argument("--size", type=int, default=256, help="행렬 곱 테스트 크기")
    # Jupyter 커널이 전달하는 알 수 없는 인자(-f ...)를 무시하도록 parse_known_args 사용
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
    # 행렬 곱 지연시간 비교 표를 output/ch01/ch01_01_env_matmul_check.{md,json}으로 저장합니다.
    save_benchmark_report(
        "ch01_01_env_matmul_check",
        rows,
        OUTPUT_DIR / "ch01",
    )


if __name__ == "__main__":
    main()
