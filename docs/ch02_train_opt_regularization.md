# Ch02 이론 가이드: 학습 최적화와 일반화 제어

빠른 수렴과 안정적인 일반화 성능을 동시에 달성하려면 **옵티마이저 선택 → 학습률 스케줄링 → 활성화 분산 보존 초기화 → 정규화 및 HPO**를 유기적으로 조합해야 합니다.

## 기술 사용 이유 · 실무 업무 예시 · 한계와 보완

| 기술/기능 | 사용 이유 & 실무 업무 예시 | 이전 한계 → 본 기술 해결점 | 부족한 점(한계) & 보완 방향 |
| :--- | :--- | :--- | :--- |
| AdamW · Cosine LR | 제조 불량 분류·추천·NLP 학습 수렴 가속 및 발산 방지 | 수동 학습률 조정·L2 결합 왜곡 → 가중치 감쇠 분리(AdamW) 및 Warmup+Cosine 감속 | 모멘트 상태로 메모리 증가, 에폭 변경 시 스케줄 재조정 필요 |
| Xavier / Kaiming 초기화 | 깊은 CNN/ResNet 백본 학습 시 기울기 폭주·소실 차단 | 임의 초기화의 분산 붕괴 → 활성화 함수 맞춤형 분산 보존 초기화 | 구조·활성화 변경 시 분산 가정 재확인 필요 |
| BN · Dropout · WD · LS | 소규모 현장 데이터 과적합 억제 및 Train/Val 갭 축소 | 훈련 데이터 암기(Val 하락) → 정규화 조합으로 일반화 갭 정량 축소 | `model.eval()` 누락 시 오작동; 과도한 규제는 과소적합 유발 |
| Optuna TPE + MLflow | 하이퍼파라미터 자동 탐색 및 Before/After 비교 보고 | 감에 의존한 수동 튜닝·기록 유실 → Nested Runs 기반 체계적 자동 탐색 | 탐색 공간 확대 시 GPU 비용 급증 → Pruning·예산 상한 설정 필요 |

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
