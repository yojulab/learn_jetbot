# Ch02 이론 가이드: 학습 최적화와 일반화 제어

빠른 수렴과 안정적인 일반화 성능을 동시에 달성하려면 **옵티마이저 선택 → 학습률 스케줄링 → 활성화 분산 보존 초기화 → 정규화 및 HPO**를 유기적으로 조합해야 합니다.

## 최적화 구성 요소 흐름

```mermaid
flowchart LR
    A["Weight Init (Xavier 또는 Kaiming)"] --> B["Optimizer (AdamW 또는 SGD+Momentum)"]
    B --> C["LR Scheduler (Warmup + Cosine)"]
    C --> D["Regularization (BN, Dropout, L2)"]
    D --> E["Optuna HPO + MLflow 추적"]
```

## 핵심 기법 요약

| 영역 | 주요 기법 | 기대 효과 |
| :--- | :--- | :--- |
| 옵티마이저 | SGD+Momentum, AdaGrad, RMSProp, Adam, AdamW | 가중치 감쇠 분리(AdamW) 및 손실 곡면 안정 수렴 |
| 스케줄러 | StepLR, CosineAnnealingLR, Linear Warmup+Cosine | 초기 불안정성 완화 및 수렴 구간 미세 조정 |
| 가중치 초기화 | Xavier(Glorot), Kaiming(He) | 깊은 계층의 활성화 분산 폭주/소실 방지 |
| 정규화 | L2 Weight Decay, Dropout, BatchNorm, Label Smoothing | Train/Val 손실·정확도 갭 축소 |
| HPO | Optuna TPE Sampler + MLflow Nested Runs | 수동 튜닝 대비 체계적 Before/After 비교 |

## 실습 연결

- 챕터 안내: [`../chapters/ch02_train_opt_regularization/README.md`](../chapters/ch02_train_opt_regularization/README.md)
