"""learn_optimization_mlops 공통 모듈 패키지."""

# 전 챕터(ch01~ch06)에서 반복 사용하는 설정·모델·벤치마크 유틸리티를
# `from shared import ...` 형태로 한 곳에서 재사용할 수 있도록 노출합니다.
from shared.benchmark_utils import (
    export_onnx_compat,
    format_before_after_table,
    measure_latency,
    measure_memory_mb,
    measure_model_size_mb,
    save_benchmark_report,
)
from shared.config import (
    DATA_DIR,
    MLFLOW_DIR,
    OUTPUT_DIR,
    REPO_ROOT,
    get_device,
    get_mlflow_sqlite_uri,
    get_quant_engine,
    set_seed,
)
from shared.dummy_model import TinyDefectCNN, TinyResNetClassifier, make_opt_dataset

# 공개 API 목록을 명시해 와일드카드 import 시 의도치 않은 심볼 노출을 방지합니다.
__all__ = [
    "REPO_ROOT",
    "DATA_DIR",
    "OUTPUT_DIR",
    "MLFLOW_DIR",
    "set_seed",
    "get_device",
    "get_quant_engine",
    "get_mlflow_sqlite_uri",
    "TinyDefectCNN",
    "TinyResNetClassifier",
    "make_opt_dataset",
    "measure_latency",
    "measure_model_size_mb",
    "measure_memory_mb",
    "format_before_after_table",
    "save_benchmark_report",
    "export_onnx_compat",
]
