"""Book 4 (learn_optimization_mlops) 전역 설정 및 CPU/양자화 엔진 폴백."""

from __future__ import annotations

import os
import platform
import random
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("MPLBACKEND", "Agg")

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(REPO_ROOT / "output")))
MLFLOW_DIR = OUTPUT_DIR / "mlflow"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42) -> None:
    """random, NumPy, PyTorch 시드를 고정합니다."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer: str = "auto") -> torch.device:
    """CUDA 가용 시 GPU를 사용하고, 없으면 CPU로 자동 폴백합니다."""
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_quant_engine() -> str:
    """아키텍처(ARM64/x86_64)에 맞는 PyTorch 양자화 엔진을 자동 선택합니다."""
    supported = list(getattr(torch.backends.quantized, "supported_engines", []))
    arch = platform.machine().lower()
    if "arm" in arch or "aarch64" in arch:
        preferred = ["qnnpack", "fbgemm", "onednn"]
    else:
        preferred = ["fbgemm", "onednn", "qnnpack"]
    for eng in preferred:
        if eng in supported:
            torch.backends.quantized.engine = eng
            return eng
    return supported[0] if supported else "none"


def get_mlflow_sqlite_uri() -> tuple[str, str]:
    """MLflow 3.x 호환 SQLite tracking URI 및 artifact_location URI를 반환합니다."""
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    artifacts = MLFLOW_DIR / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    db_path = (MLFLOW_DIR / "mlflow.db").resolve().as_posix()
    return f"sqlite:///{db_path}", artifacts.resolve().as_uri()
