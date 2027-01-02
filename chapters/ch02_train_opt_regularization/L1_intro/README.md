# Ch02 L1_intro — 옵티마이저, 스케줄러, 초기화, 정규화 기초

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch02_train_opt_regularization.md](../../../docs/ch02_train_opt_regularization.md)

`# %%` 셀 기반으로 수렴 속도와 일반화 성능을 결정하는 4가지 핵심 요소를 실험적으로 비교합니다.

```mermaid
flowchart TD
    A["01_optimizers_compare.py (5종 비교)"] --> B["02_lr_schedulers.py (3종 궤적)"]
    B --> C["03_weight_init.py (분산 안정성)"]
    C --> D["04_regularization_bn.py (과적합 억제)"]
```

## 1. 스크립트 목록

> **L1 단계 필요 이유**: 자동 튜닝(Optuna) 전에 Optimizer·스케줄러·초기화·규제화가 손실 곡선과 활성화 분산에 미치는 영향을 개별 실험으로 직관 이해합니다.

| 파일 | 비교 대상 (사용 이유 · 한계와 보완) | 실행 명령 |
| :--- | :--- | :--- |
| [`01_optimizers_compare.py`](./01_optimizers_compare.py) | SGD+Momentum, AdaGrad, RMSProp, Adam, AdamW — 수렴 속도·WD 분리 효과 비교(단, AdamW는 상태 메모리 증가) | `python3 chapters/ch02_train_opt_regularization/L1_intro/01_optimizers_compare.py --dry-run` |
| [`02_lr_schedulers.py`](./02_lr_schedulers.py) | StepLR, CosineAnnealingLR, Warmup+Cosine — 초기 발산 완화·후반 안착(단, 에폭 변경 시 재조정 필요) | `python3 chapters/ch02_train_opt_regularization/L1_intro/02_lr_schedulers.py --dry-run` |
| [`03_weight_init.py`](./03_weight_init.py) | Naive(std=1), Xavier, Kaiming/He 활성화 통계 — 기울기 폭주·소실 방지(단, 활성화 함수 변경 시 매칭 확인) | `python3 chapters/ch02_train_opt_regularization/L1_intro/03_weight_init.py --dry-run` |
| [`04_regularization_bn.py`](./04_regularization_bn.py) | Baseline, L2, Dropout, BatchNorm+Dropout+L2 — 과적합 억제(단, 평가 시 `model.eval()` 필수) | `python3 chapters/ch02_train_opt_regularization/L1_intro/04_regularization_bn.py --dry-run` |

상위 안내: [`../README.md`](../README.md)
