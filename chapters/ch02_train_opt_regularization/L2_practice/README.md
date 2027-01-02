# Ch02 L2_practice — Optuna HPO 및 일반화 갭 리포트

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch02_train_opt_regularization.md](../../../docs/ch02_train_opt_regularization.md)

자동 하이퍼파라미터 탐색과 정규화 전후 Train/Val 성능 격차(generalization gap)를 정량 리포트로 생성합니다.

```mermaid
flowchart LR
    A["Baseline 학습"] --> B["Optuna TPE 탐색 (MLflow 중첩 Run)"]
    B --> C["Before/After 비교 리포트 저장"]
```

## 1. 스크립트 목록

> **L2 단계 필요 이유 (L1 대비)**: L1의 단일 요소 비교만으로는 수동 조합 튜닝 비용이 크므로, Optuna 자동 탐색과 Train/Val 일반화 갭 정량 리포트로 실무 워크플로우를 구축합니다.

| 파일 | 핵심 기능 (사용 이유 · 한계와 보완) | 실행 명령 |
| :--- | :--- | :--- |
| [`optuna_hpo_runner.py`](./optuna_hpo_runner.py) | Optuna + MLflow SQLite HPO(기본 3 trials, `--dry-run` 2 trials) — 수동 탐색 대체(단, 실무에선 탐색 예산·Pruning 설정 필요) | `python3 chapters/ch02_train_opt_regularization/L2_practice/optuna_hpo_runner.py --dry-run` |
| [`generalization_report.py`](./generalization_report.py) | Baseline vs BN+Dropout+WD+LS 일반화 갭 보고서 — 과적합 정량 판정(단, 합성 데이터 외 실데이터 검증 필수) | `python3 chapters/ch02_train_opt_regularization/L2_practice/generalization_report.py --dry-run` |

상위 안내: [`../README.md`](../README.md)
