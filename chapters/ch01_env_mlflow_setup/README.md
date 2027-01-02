# Ch01. 실행 환경 점검 및 MLflow SQLite 실험 추적

> 상위 허브: [chapters/README.md](../README.md) | 상세 교안: [docs/ch01_env_mlflow_setup.md](../../docs/ch01_env_mlflow_setup.md)

CUDA 가용성 점검, CPU 자동 폴백, 아키텍처별 양자화 백엔드 확인, 그리고 **MLflow 3.x 호환 SQLite 백엔드** 기반 실험 로깅과 재현성 보장 학습 템플릿을 다룹니다.

---

## 1. 학습 흐름도

```mermaid
flowchart LR
    A["L1_intro: CUDA 점검 & MLflow 기초"] --> B["L2_practice: 환경 진단 JSON 리포트"]
    B --> C["L3_advanced: 시드·Git 해시 재현성 템플릿"]
```

### 왜 배우는가 · 현업 적용 예시 · 이전 한계와 해결

| 기법/기능 | 사용 이유 & 업무 예시 | 이전 방식의 한계 → 해결점 | 부족한 점(주의/보완) |
| :--- | :--- | :--- | :--- |
| 디바이스·엔진 자동 폴백 | 노트북(CPU/Mac)·CI·GPU 서버가 섞인 팀 개발 및 자동 테스트 환경 | `cuda` 하드코딩·`fbgemm/qnnpack` 충돌로 실행 중단 → `get_device("auto")`, `get_quant_engine()` 자동 매칭 | CPU 폴백은 기능 검증용이며 실제 학습 속도·CUDA 메모리 병목은 GPU에서 재측정 필요 |
| MLflow 3.x SQLite 추적 | 제조 비전·금융 ML 모델 실험 이력 비교 및 감사(Audit) | `file://` 저장소 호환 이슈·수동 엑셀 기록 누락 → `sqlite:///...` URI와 `artifact_location` 표준화 | 단일 SQLite 파일은 대규모 다중 작업 동시 쓰기에 한계 → 운영 시 PostgreSQL + S3 권장 |
| 시드·Git SHA 재현 템플릿 | 장애 재현, 논문/고객사 검증 시 동일 성능 수치 복원 | 난수 시드·코드 버전 미기록으로 결과 불일치 → `set_seed()` + CuDNN 결정론 + Git short hash 자동 태깅 | 완전 결정론 옵션은 일부 CUDA 커널 속도를 저하시킬 수 있으며 하드웨어 차이로 미세 오차 잔존 |

---

## 2. 하위 디렉터리 및 실습 파일

| 레벨 | 디렉터리 | 핵심 파일 | 산출물 (`output/ch01/`) |
| :--- | :--- | :--- | :--- |
| L1 (입문) | [`L1_intro/README.md`](./L1_intro/README.md) | [`01_cuda_env_check.py`](./L1_intro/01_cuda_env_check.py), [`02_mlflow_basic_logging.py`](./L1_intro/02_mlflow_basic_logging.py) | `ch01_01_env_matmul_check.{md,json}`, `ch01_02_mlflow_basic_history.{md,json}` |
| L2 (실습) | [`L2_practice/README.md`](./L2_practice/README.md) | [`env_diagnostics.py`](./L2_practice/env_diagnostics.py) | `env_diagnostics.json`, `ch01_env_diagnostics_summary.{md,json}` |
| L3 (심화) | [`L3_advanced/README.md`](./L3_advanced/README.md) | [`reproducible_train_template.py`](./L3_advanced/reproducible_train_template.py) | `ch01_reproducible_train_report.{md,json}` |

---

## 3. 관련 문서

- 이론 정리: [`docs/ch01_env_mlflow_setup.md`](../../docs/ch01_env_mlflow_setup.md)
