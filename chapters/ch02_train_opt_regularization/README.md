# Ch02. 학습 최적화, 초기화, 정규화 및 Optuna HPO

> 상위 허브: [chapters/README.md](../README.md) | 상세 교안: [docs/ch02_train_opt_regularization.md](../../docs/ch02_train_opt_regularization.md)

옵티마이저 5종 비교, 학습률 스케줄러 궤적 시각화, Xavier vs Kaiming/He 초기화 분석, 과적합 억제 정규화(L2/Dropout/BatchNorm), 그리고 **Optuna + MLflow SQLite** 기반 자동 하이퍼파라미터 튜닝을 다룹니다.

---

## 1. 학습 흐름도

```mermaid
flowchart LR
    A["L1_intro: Optimizer / LR / Init / Reg"] --> B["L2_practice: Optuna HPO"]
    B --> C["L2_practice: Train/Val 일반화 갭 리포트"]
```

---

## 2. 하위 디렉터리 및 실습 파일

| 레벨 | 디렉터리 | 핵심 파일 | 산출물 (`output/ch02/`) |
| :--- | :--- | :--- | :--- |
| L1 (입문) | [`L1_intro/README.md`](./L1_intro/README.md) | [`01_optimizers_compare.py`](./L1_intro/01_optimizers_compare.py), [`02_lr_schedulers.py`](./L1_intro/02_lr_schedulers.py), [`03_weight_init.py`](./L1_intro/03_weight_init.py), [`04_regularization_bn.py`](./L1_intro/04_regularization_bn.py) | `ch02_01_optimizers_curve.png`, `ch02_02_lr_schedulers.png`, 각 `.{md,json}` |
| L2 (실습) | [`L2_practice/README.md`](./L2_practice/README.md) | [`optuna_hpo_runner.py`](./L2_practice/optuna_hpo_runner.py), [`generalization_report.py`](./L2_practice/generalization_report.py) | `ch02_optuna_hpo_report.{md,json}`, `ch02_generalization_gap_report.{md,json}` |

---

## 3. 관련 문서

- 이론 정리: [`docs/ch02_train_opt_regularization.md`](../../docs/ch02_train_opt_regularization.md)
