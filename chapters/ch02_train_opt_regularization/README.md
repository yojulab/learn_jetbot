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

### 왜 배우는가 · 현업 적용 예시 · 이전 한계와 해결

| 기법/기능 | 사용 이유 & 업무 예시 | 이전 방식의 한계 → 해결점 | 부족한 점(주의/보완) |
| :--- | :--- | :--- | :--- |
| AdamW & Optimizer 비교 | 제조 불량 분류·추천·NLP 모델의 빠른 수렴과 안정적 가중치 감쇠 | 기본 SGD 진동·Adam L2 결합 왜곡 → Decoupled Weight Decay(AdamW) 및 5종 수렴 곡선 정량 비교 | AdamW는 1·2차 모멘트 상태로 메모리 사용량이 SGD보다 크며 일부 CV 과제에선 SGD+Momentum이 최종 일반화 우위 |
| Warmup + Cosine LR | 초기 학습 불안정 방지 및 후반 최적점 미세 안착(전이학습·대형 배치) | 고정 LR의 발산 또는 조기 정체 → StepLR·Cosine·Warmup+Cosine 궤적 비교로 구간별 보폭 제어 | 에폭 수·총 스텝이 바뀌면 스케줄 재조정 필요, 재학습 중단/재개 시 scheduler state 동기화 주의 |
| Xavier / Kaiming 초기화 | 깊은 신경망의 기울기 폭주·소실 방지(ResNet·CNN 백본 학습) | 임의 초기화(`std=1`)의 포화/분산 붕괴 → 활성화 함수에 맞는 분산 보존 초기화 적용 | 활성화 함수·잔차 연결 구조가 바뀌면 분산 가정이 달라지며 BN과 병행 시 효과 중첩 확인 필요 |
| 정규화(BN·Dropout·WD·LS) | 소규모 공장 이미지·의료 데이터 과적합 억제 | Train만 높고 Val이 떨어지는 갭 확대 → BN·Dropout·Weight Decay·Label Smoothing 조합으로 갭 축소 | `model.eval()` 미호출 시 BN/Dropout 오작동; 과도한 규제는 오히려 과소적합 유발 |
| Optuna TPE + MLflow HPO | 수동 하이퍼파라미터 튜닝 자동화 및 Before/After 보고 | 감에 의존한 반복 수정·기록 유실 → Optuna TPE 탐색과 MLflow Nested Runs 자동 비교 | 탐색 공간이 넓거나 trial 수가 적으면 국소 최적에 머물 수 있고 GPU 비용 급증(프루닝/예산 제어 필요) |

---

## 2. 하위 디렉터리 및 실습 파일

| 레벨 | 디렉터리 | 핵심 파일 | 산출물 (`output/ch02/`) |
| :--- | :--- | :--- | :--- |
| L1 (입문) | [`L1_intro/README.md`](./L1_intro/README.md) | [`01_optimizers_compare.py`](./L1_intro/01_optimizers_compare.py), [`02_lr_schedulers.py`](./L1_intro/02_lr_schedulers.py), [`03_weight_init.py`](./L1_intro/03_weight_init.py), [`04_regularization_bn.py`](./L1_intro/04_regularization_bn.py) | `ch02_01_optimizers_curve.png`, `ch02_02_lr_schedulers.png`, 각 `.{md,json}` |
| L2 (실습) | [`L2_practice/README.md`](./L2_practice/README.md) | [`optuna_hpo_runner.py`](./L2_practice/optuna_hpo_runner.py), [`generalization_report.py`](./L2_practice/generalization_report.py) | `ch02_optuna_hpo_report.{md,json}`, `ch02_generalization_gap_report.{md,json}` |

---

## 3. 관련 문서

- 이론 정리: [`docs/ch02_train_opt_regularization.md`](../../docs/ch02_train_opt_regularization.md)
