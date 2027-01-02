# Ch01 L2_practice — 환경 진단 JSON 리포트

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch01_env_mlflow_setup.md](../../../docs/ch01_env_mlflow_setup.md)

운영·CI 환경에서 재현 가능한 디버깅을 위해 OS, Python, CPU 스레드, GPU, MLflow URI, 핵심 패키지 설치 상태를 JSON과 Markdown 표로 내보냅니다.

```mermaid
flowchart LR
    A["환경 프로브"] --> B["env_diagnostics.json 저장"]
    B --> C["ch01_env_diagnostics_summary.md 생성"]
```

## 1. 스크립트 목록

| 파일 | 핵심 기능 | 실행 명령 |
| :--- | :--- | :--- |
| [`env_diagnostics.py`](./env_diagnostics.py) | 전체 환경 메타데이터 JSON 및 요약 표 저장 | `python3 chapters/ch01_env_mlflow_setup/L2_practice/env_diagnostics.py --dry-run` |

상위 안내: [`../README.md`](../README.md)
