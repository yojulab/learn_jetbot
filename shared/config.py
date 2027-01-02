"""learn_optimization_mlops 전역 설정 및 CPU/양자화 엔진 폴백."""

from __future__ import annotations

import os
import platform
import random
from pathlib import Path

import numpy as np
import torch

# GUI 창이 없는 Docker/CI/헤드리스 서버에서도 Matplotlib 그래프 저장이 실패하지 않도록
# 비대화형(Agg) 백엔드를 기본값으로 지정합니다.
os.environ.setdefault("MPLBACKEND", "Agg")

# 현재 파일(shared/config.py) 기준으로 저장소 루트와 주요 디렉터리 경로를 절대 경로로 계산합니다.
# 실행 위치(CWD)가 달라져도 동일한 위치에서 데이터·출력·MLflow DB를 찾도록 보장합니다.
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
# OUTPUT_DIR 환경 변수가 있으면 우선 사용하고, 없으면 <repo>/output 아래에 산출물을 모읍니다.
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", str(REPO_ROOT / "output")))
MLFLOW_DIR = OUTPUT_DIR / "mlflow"
# 산출물 저장 시 FileNotFoundError가 발생하지 않도록 출력 폴더를 미리 생성합니다.
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42) -> None:
    """random, NumPy, PyTorch 시드를 고정합니다."""
    # Python 표준 난수, NumPy 난수, PyTorch CPU 난수를 동일 시드로 맞추어
    # 실험 재현성을 확보합니다(최적화 전/후 비교 시 공정한 기준선 유지).
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # GPU 환경에서는 모든 CUDA 디바이스의 난수 생성기 시드도 함께 고정합니다.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer: str = "auto") -> torch.device:
    """CUDA 가용 시 GPU를 사용하고, 없으면 CPU로 자동 폴백합니다."""
    # 사용자가 명시적으로 CPU를 지정하면 CUDA가 있어도 CPU를 반환합니다(디버깅/스모크 테스트용).
    if prefer == "cpu":
        return torch.device("cpu")
    # auto 또는 cuda 요청 시 GPU가 사용 가능하면 cuda, 아니면 cpu로 안전하게 폴백합니다.
    if prefer in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_quant_engine() -> str:
    """아키텍처(ARM64/x86_64)에 맞는 PyTorch 양자화 엔진을 자동 선택합니다."""
    # PyTorch 빌드에 포함된 INT8 양자화 커널 엔진 목록을 조회합니다.
    supported = list(getattr(torch.backends.quantized, "supported_engines", []))
    arch = platform.machine().lower()
    # ARM64(Apple Silicon, Jetson 등)는 모바일/임베디드용 qnnpack이 기본 최적이며,
    # x86_64 서버/데스크톱 CPU는 AVX2/VNNI를 활용하는 fbgemm/onednn이 유리합니다.
    if "arm" in arch or "aarch64" in arch:
        preferred = ["qnnpack", "fbgemm", "onednn"]
    else:
        preferred = ["fbgemm", "onednn", "qnnpack"]
    # 우선순위대로 현재 환경에서 지원하는 첫 번째 엔진을 PyTorch 전역 엔진으로 등록합니다.
    for eng in preferred:
        if eng in supported:
            torch.backends.quantized.engine = eng
            return eng
    # 지원 엔진이 전혀 없으면 "none"을 반환해 호출부에서 안전하게 스킵하도록 합니다.
    return supported[0] if supported else "none"


def get_mlflow_sqlite_uri() -> tuple[str, str]:
    """MLflow 3.x 호환 SQLite tracking URI 및 artifact_location URI를 반환합니다."""
    # MLflow 3.x에서는 file:// 백엔드보다 SQLite DB 백엔드가 메타데이터 안정성과
    # 실험 조회 호환성 측면에서 권장되므로 DB 파일과 아티팩트 폴더를 분리 생성합니다.
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    artifacts = MLFLOW_DIR / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    # Windows/POSIX 경로 차이를 피하기 위해 as_posix()와 as_uri()로 표준 URI를 생성합니다.
    db_path = (MLFLOW_DIR / "mlflow.db").resolve().as_posix()
    return f"sqlite:///{db_path}", artifacts.resolve().as_uri()
