# Ch01 L3_advanced — 재현성 보장 학습 템플릿

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch01_env_mlflow_setup.md](../../../docs/ch01_env_mlflow_setup.md)

난수 시드(`random`/`numpy`/`torch`), CuDNN 결정론 플래그, Git 커밋 해시(short)를 MLflow SQLite에 자동 기록하는 재현성 학습 템플릿입니다.

```mermaid
flowchart LR
    A["seed 및 CuDNN 결정론 설정"] --> B["Git short hash 자동 수집"]
    B --> C["Before/After 검증 지표 MLflow 로깅"]
```

## 1. 스크립트 목록

> **L3 단계 필요 이유 (L2 대비)**: 환경 진단만으로는 코드·난수 변경으로 인한 학습 결과 흔들림을 막을 수 없어, 시드·CuDNN 결정론·Git SHA를 학습 템플릿에 강제 통합합니다.

| 파일 | 핵심 기능 (사용 이유 · 한계와 보완) | 실행 명령 |
| :--- | :--- | :--- |
| [`reproducible_train_template.py`](./reproducible_train_template.py) | 시드 + Git 해시 자동 로깅 학습 템플릿 — 장애 재현·감사 신뢰성 확보(단, 결정론 옵션은 GPU 속도 소폭 저하 가능) | `python3 chapters/ch01_env_mlflow_setup/L3_advanced/reproducible_train_template.py --dry-run` |

상위 안내: [`../README.md`](../README.md)
