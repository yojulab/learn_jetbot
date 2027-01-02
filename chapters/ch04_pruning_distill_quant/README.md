# Ch 04. 프루닝 · 지식 증류 · 양자화 (Pruning, Distillation & Quantization)

> 상위 허브: [chapters/README.md](../README.md) | 상세 교안: [docs/ch04_pruning_distill_quant.md](../../docs/ch04_pruning_distill_quant.md)

`TinyDefectCNN`과 `TinyResNetClassifier`를 이용해 가중치 희소화(Pruning), Teacher→Student 지식 증류(KD),
FP32↔INT8 양자화 수학 시뮬레이션 및 PyTorch PTQ 평가를 CPU 환경에서도 재현 가능하도록 구성한 챕터입니다.

---

## 1. 학습 흐름 다이어그램

```mermaid
flowchart LR
    A["L1_intro: 핵심 원리\n(Pruning / KD / INT8 Math)"] --> B["L2_practice: PTQ 평가\n(FP32 vs Dynamic vs Static)"]
    B --> C["L3_advanced: 회복 학습\n(30% Prune + Recovery FT)"]
    C --> D["output/ch04/\n정량 Before/After 리포트"]
```

---

## 2. 하위 디렉터리 및 실습 구성

| 레벨 | 경로 | 핵심 주제 | 산출물 리포트 |
| :--- | :--- | :--- | :--- |
| 입문 | [`L1_intro/README.md`](./L1_intro/README.md) | L1 프루닝, 지식 증류(KL Loss), INT8 양자화 수식 | `ch04_magnitude_pruning`, `ch04_knowledge_distillation`, `ch04_quantization_math` |
| 실전 | [`L2_practice/README.md`](./L2_practice/README.md) | 아키텍처별 엔진 자동 선택(`get_quant_engine`) PTQ 평가 | `ch04_ptq_int8_evaluator` |
| 심화 | [`L3_advanced/README.md`](./L3_advanced/README.md) | 30% 전역 프루닝 후 회복 미세조정(Recovery FT) | `ch04_pruning_recovery` |

---

## 3. 참고 문서

- 이론 및 실습 가이드: [`../../docs/ch04_pruning_distill_quant.md`](../../docs/ch04_pruning_distill_quant.md)
