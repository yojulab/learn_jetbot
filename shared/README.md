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

### 왜 `shared/` 공통 모듈을 분리했는가?

- **사용 이유 & 실무 예시**: 전 챕터가 서로 다른 모델·타이머·저장 포맷을 쓰면 Before vs. After 비교가 무효화됩니다. 제조 외관 검사 표준 모델(`TinyDefectCNN`)과 동일 계측 유틸로 **공정한 A/B 벤치마크**를 보장합니다.
- **이전 한계 → 해결점**: 스크립트마다 중복되던 CUDA 하드코딩, ARM/x86 양자화 엔진 불일치, MLflow `file://` 호환 오류, ONNX opset 차이를 `config.py`·`benchmark_utils.py` 한 곳에서 일괄 해결했습니다.
- **남은 한계(주의)**: 경량 합성 모델 기준이므로 대형 ViT/LLM이나 실전 멀티 워커 GPU 클러스터에서는 `DataLoader` I/O 병목·메모리 대역폭·외부 S3/Postgres Tracking 서버를 별도 설계해야 합니다.

---

## 2. 모듈 구성

| 모듈 | 주요 심볼 | 역할 |
| :--- | :--- | :--- |
| [config.py](config.py) | `get_device`, `get_quant_engine`, `get_mlflow_sqlite_uri`, `set_seed` | CPU/양자화 엔진(ARM64/x86_64) 자동 선택 |
| [dummy_model.py](dummy_model.py) | `TinyDefectCNN`, `TinyResNetClassifier`, `make_opt_dataset` | 전 챕터 공용 경량 CNN/ResNet 및 합성 데이터 |
| [benchmark_utils.py](benchmark_utils.py) | `measure_latency`, `measure_model_size_mb`, `save_benchmark_report`, `export_onnx_compat` | p50/p95/p99·FPS·MB 측정 및 Markdown/JSON 출력 |
