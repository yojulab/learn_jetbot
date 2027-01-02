# Ch01 L2_practice — 환경 진단 JSON 리포트

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch01_env_mlflow_setup.md](../../../docs/ch01_env_mlflow_setup.md)

운영·CI 환경에서 재현 가능한 디버깅을 위해 OS, Python, CPU 스레드, GPU, MLflow URI, 핵심 패키지 설치 상태를 JSON과 Markdown 표로 내보냅니다.

```mermaid
flowchart LR
    A["환경 프로브"] --> B["env_diagnostics.json 저장"]
    B --> C["ch01_env_diagnostics_summary.md 생성"]
```

## 1. 스크립트 목록

> **L2 단계 필요 이유 (L1 대비)**: 콘솔 출력만 보는 L1 점검은 CI·협업 이슈 공유에 한계가 있으므로, 환경 메타데이터를 JSON/Markdown 아티팩트로 자동 저장해 재현성 진단을 모듈화합니다.

| 파일 | 핵심 기능 (사용 이유 · 한계와 보완) | 실행 명령 |
| :--- | :--- | :--- |
| [`env_diagnostics.py`](./env_diagnostics.py) | OS/CPU/GPU/MLflow/패키지 상태 JSON·요약 표 저장 — "내 PC만 안 됨" 원인 추적(단, 런타임 드라이버 충돌은 컨테이너 실측 필요) | `python3 chapters/ch01_env_mlflow_setup/L2_practice/env_diagnostics.py --dry-run` |

상위 안내: [`../README.md`](../README.md)
