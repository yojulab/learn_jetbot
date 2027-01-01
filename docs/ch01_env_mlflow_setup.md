# Ch01 이론 가이드: 환경 점검, CPU 폴백, MLflow 3.x SQLite 추적

딥러닝 최적화 실습의 첫 단계는 **동일한 코드가 GPU 서버와 CPU 개발 머신 모두에서 안전하게 동작**하고, 모든 실험 수치가 **재현 가능하게 기록**되도록 기반을 다지는 것입니다.

## 아키텍처 개요

```mermaid
flowchart LR
    A["shared/config.py"] --> B["get_device (CUDA 또는 CPU 폴백)"]
    A --> C["get_quant_engine (qnnpack 또는 fbgemm)"]
    A --> D["get_mlflow_sqlite_uri (SQLite 백엔드)"]
    D --> E["MLflow Tracking DB & Artifacts"]
```

## 핵심 개념 비교

| 항목 | 기존 방식의 한계 | Book 4 권장 패턴 |
| :--- | :--- | :--- |
| 디바이스 선택 | `device="cuda"` 하드코딩으로 CPU 실패 | `get_device("auto")` 자동 폴백 |
| 양자화 백엔드 | x86/ARM 불일치 오류 | `get_quant_engine()` 아키텍처 자동 매칭 |
| MLflow 저장소 | `file://` 백엔드의 MLflow 3.x 호환성 이슈 | `sqlite:///...` URI + 명시적 `artifact_location` |
| 실험 재현성 | 시드·코드 버전 누락으로 결과 불일치 | `set_seed()` + `git rev-parse --short HEAD` 태그 로깅 |

## 실습 연결

- 챕터 안내: [`../chapters/ch01_env_mlflow_setup/README.md`](../chapters/ch01_env_mlflow_setup/README.md)
