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
