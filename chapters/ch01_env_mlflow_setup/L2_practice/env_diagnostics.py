"""Ch01 L2: 실행 환경 진단 리포트 생성기 (JSON + Markdown 저장)."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

# L2_practice/<file>.py 위치에서 3단계 상위인 저장소 루트를 sys.path에 추가합니다.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch

from shared.benchmark_utils import measure_memory_mb, save_benchmark_report
from shared.config import OUTPUT_DIR, get_device, get_mlflow_sqlite_uri, get_quant_engine, set_seed

# 최적화·실험 추적·하이퍼파라미터 튜닝 실습에 필요한 핵심 라이브러리 목록
CORE_PACKAGES = ["torch", "numpy", "matplotlib", "mlflow", "optuna"]


def probe_packages(packages: list[str]) -> list[dict[str, str]]:
    """핵심 패키지 설치 여부와 버전을 점검합니다."""
    rows: list[dict[str, str]] = []
    for pkg in packages:
        try:
            # 동적 import로 패키지 설치 여부를 확인하고 __version__을 추출합니다.
            mod = importlib.import_module(pkg)
            version = str(getattr(mod, "__version__", "installed"))
            rows.append({"package": pkg, "status": "ok", "version": version})
        except ImportError:
            # 미설치 패키지가 있어도 진단 스크립트가 중단되지 않고 "missing"으로 기록합니다.
            rows.append({"package": pkg, "status": "missing", "version": "-"})
    return rows


def build_diagnostics_payload() -> dict[str, object]:
    """환경 진단 전체 JSON 페이로드를 생성합니다."""
    cuda_ok = torch.cuda.is_available()
    tracking_uri, artifact_uri = get_mlflow_sqlite_uri()
    device = get_device("auto")
    quant_engine = get_quant_engine()

    gpu_info: dict[str, object] = {"available": cuda_ok, "device_count": 0}
    if cuda_ok:
        # CUDA 가용 시 GPU 장치명·CUDA 버전·총 VRAM(GB)을 진단 JSON에 포함합니다.
        props = torch.cuda.get_device_properties(0)
        gpu_info = {
            "available": True,
            "device_count": torch.cuda.device_count(),
            "name": props.name,
            "cuda_version": torch.version.cuda,
            "total_memory_gb": round(props.total_memory / (1024.0**3), 2),
        }

    # 재현성과 장애 분석을 위해 타임스탬프(UTC)·OS·CPU·메모리·MLflow URI·패키지 버전을 집계
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "arch": platform.machine(),
        "cpu_count": os.cpu_count() or 1,
        "torch_threads": torch.get_num_threads(),
        "selected_device": str(device),
        "quant_engine": quant_engine,
        "memory_mb": measure_memory_mb(),
        "gpu": gpu_info,
        "mlflow": {"tracking_uri": tracking_uri, "artifact_uri": artifact_uri},
        "packages": probe_packages(CORE_PACKAGES),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ch01 환경 진단 JSON 리포트 생성")
    parser.add_argument("--dry-run", action="store_true", help="경량 스모크 실행 모드")
    parser.add_argument(
        "--out-file",
        type=str,
        default=str(OUTPUT_DIR / "ch01" / "env_diagnostics.json"),
        help="저장할 JSON 파일 경로",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(42)
    payload = build_diagnostics_payload()

    # 상세 환경 진단 JSON(output/ch01/env_diagnostics.json) 저장
    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved environment diagnostics JSON: {out_path}")

    # 콘솔과 Markdown에서 한눈에 보기 위한 핵심 요약 행 구성
    summary_rows = [
        {"check": "device", "value": payload["selected_device"]},
        {"check": "quant_engine", "value": payload["quant_engine"]},
        {"check": "cpu_count", "value": payload["cpu_count"]},
        {"check": "memory_mb", "value": payload["memory_mb"]},
        {"check": "cuda_available", "value": str(torch.cuda.is_available())},
    ]
    for pkg in payload["packages"]:  # type: ignore[union-attr]
        summary_rows.append(
            {"check": f"pkg:{pkg['package']}", "value": f"{pkg['status']} ({pkg['version']})"}
        )

    save_benchmark_report("ch01_env_diagnostics_summary", summary_rows, OUTPUT_DIR / "ch01")


if __name__ == "__main__":
    main()
