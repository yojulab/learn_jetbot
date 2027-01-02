# Ch01 이론 가이드: 환경 점검, CPU 폴백, MLflow 3.x SQLite 추적

딥러닝 최적화 실습의 첫 단계는 **동일한 코드가 GPU 서버와 CPU 개발 머신 모두에서 안전하게 동작**하고, 모든 실험 수치가 **재현 가능하게 기록**되도록 기반을 다지는 것입니다.

## 기술 사용 이유 · 실무 업무 예시 · 한계와 보완

| 기술/기능 | 사용 이유 & 실무 업무 예시 | 이전 한계 → 본 기술 해결점 | 부족한 점(한계) & 보완 방향 |
| :--- | :--- | :--- | :--- |
| 디바이스·엔진 자동 폴백 | 노트북(CPU/Mac)·CI·GPU 서버가 섞인 팀 개발 및 자동 검증 파이프라인 | `cuda` 고정·아키텍처 불일치 실행 실패 → `get_device("auto")`, `get_quant_engine()` 자동 선택 | CPU 폴백은 기능 검증용이므로 실제 처리량·VRAM 병목은 GPU에서 재측정 필요 |
| MLflow 3.x SQLite 추적 | 제조 비전·금융 ML 모델 실험 이력 관리, 고객/내부 재현성 감사 | `file://` 저장소 호환 이슈·수동 기록 누락 → `sqlite:///...` URI와 `artifact_location` 표준화 | 단일 SQLite는 대규모 병렬 쓰기 한계 → 운영 시 PostgreSQL+오브젝트 스토리지 전환 |
| 시드·Git SHA 태깅 | 장애 원인 분석·버전 롤백 시 동일 실험 수치 복원 | 시드·커밋 누락으로 수치 변동 → `set_seed()` + CuDNN 결정론 + Git short hash 기록 | 완전 결정론 옵션은 GPU 속도 소폭 저하 가능, 하드웨어 차이 미세 오차 잔존 |

## 아키텍처 개요

```mermaid
flowchart LR
    A["shared/config.py"] --> B["get_device (CUDA 또는 CPU 폴백)"]
    A --> C["get_quant_engine (qnnpack 또는 fbgemm)"]
    A --> D["get_mlflow_sqlite_uri (SQLite 백엔드)"]
    D --> E["MLflow Tracking DB & Artifacts"]
```

## 핵심 개념 비교

| 항목 | 기존 방식의 한계 | 권장 패턴 |
| :--- | :--- | :--- |
| 디바이스 선택 | `device="cuda"` 하드코딩으로 CPU 실패 | `get_device("auto")` 자동 폴백 |
| 양자화 백엔드 | x86/ARM 불일치 오류 | `get_quant_engine()` 아키텍처 자동 매칭 |
| MLflow 저장소 | `file://` 백엔드의 MLflow 3.x 호환성 이슈 | `sqlite:///...` URI + 명시적 `artifact_location` |
| 실험 재현성 | 시드·코드 버전 누락으로 결과 불일치 | `set_seed()` + `git rev-parse --short HEAD` 태그 로깅 |

## 실습 연결

- 챕터 안내: [`../chapters/ch01_env_mlflow_setup/README.md`](../chapters/ch01_env_mlflow_setup/README.md)
