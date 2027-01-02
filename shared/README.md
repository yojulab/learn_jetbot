# 공통 모듈 허브 (`shared/`)

> 상위 허브: [루트 README.md](../README.md) | 실습 코드: [chapters/README.md](../chapters/README.md)

전 챕터에서 동일한 모델과 정량 측정 기준으로 Before vs. After 비교표를 산출하기 위한 공통 패키지입니다.

---

## 1. 모듈 의존 구조

```mermaid
flowchart LR
    CH["chapters/ch0X"] --> CFG["config.py"]
    CH --> MDL["dummy_model.py"]
    CH --> BM["benchmark_utils.py"]
```

---

## 2. 모듈 구성

| 모듈 | 주요 심볼 | 역할 |
| :--- | :--- | :--- |
| [config.py](config.py) | `get_device`, `get_quant_engine`, `get_mlflow_sqlite_uri`, `set_seed` | CPU/양자화 엔진(ARM64/x86_64) 자동 선택 |
| [dummy_model.py](dummy_model.py) | `TinyDefectCNN`, `TinyResNetClassifier`, `make_opt_dataset` | 전 챕터 공용 경량 CNN/ResNet 및 합성 데이터 |
| [benchmark_utils.py](benchmark_utils.py) | `measure_latency`, `measure_model_size_mb`, `save_benchmark_report`, `export_onnx_compat` | p50/p95/p99·FPS·MB 측정 및 Markdown/JSON 출력 |
