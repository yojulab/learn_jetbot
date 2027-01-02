# Ch01 L1_intro — CUDA 환경 점검 및 MLflow 기초

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch01_env_mlflow_setup.md](../../../docs/ch01_env_mlflow_setup.md)

입문 단계로 `# %%` 셀 형식의 파이썬 스크립트 2종을 통해 디바이스 자동 선택과 MLflow SQLite 실험 추적을 실습합니다.

```mermaid
flowchart TD
    A["01_cuda_env_check.py"] --> B["디바이스·양자화 엔진·행렬곱 지연 확인"]
    B --> C["02_mlflow_basic_logging.py"]
    C --> D["SQLite 백엔드에 파라미터·메트릭·아티팩트 기록"]
```

## 1. 스크립트 목록

> **L1 단계 필요 이유**: 본 실험 전에 하드웨어 자동 선택과 실험 기록 원리를 최소 단위로 검증해, 이후 챕터에서 환경 오류 없이 수치 비교에 집중할 수 있게 합니다.

| 파일 | 설명 (사용 이유 · 한계와 보완) | 실행 명령 |
| :--- | :--- | :--- |
| [`01_cuda_env_check.py`](./01_cuda_env_check.py) | PyTorch/CUDA/양자화 엔진 점검 및 행렬곱 벤치마크 — `cuda` 고정 실패를 CPU 폴백으로 방지(단, CPU 지연은 참고용) | `python3 chapters/ch01_env_mlflow_setup/L1_intro/01_cuda_env_check.py --dry-run` |
| [`02_mlflow_basic_logging.py`](./02_mlflow_basic_logging.py) | `get_mlflow_sqlite_uri()` 기반 TinyDefectCNN 기본 로깅 — `file://` 호환 오류 해결(단, 대규모 병렬 쓰기엔 원격 DB 필요) | `python3 chapters/ch01_env_mlflow_setup/L1_intro/02_mlflow_basic_logging.py --dry-run` |

상위 안내: [`../README.md`](../README.md)
