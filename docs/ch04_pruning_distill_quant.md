# Ch 04 가이드: 프루닝 · 지식 증류 · 양자화

이 문서는 **Book 4(`learn_optimization_mlops`) Chapter 4**의 모델 경량화 기법과 실습 코드를 안내합니다.

## 전체 경량화 전략 아키텍처

```mermaid
flowchart LR
    M["Baseline FP32 Model"] --> P["Pruning\n(L1 Unstructured / Structured)"]
    M --> K["Knowledge Distillation\n(Teacher -> Student KL Loss)"]
    M --> Q["Quantization\n(Symmetric / Affine / PTQ INT8)"]
    P --> R["Recovery Fine-tuning"]
    K --> E["save_benchmark_report"]
    Q --> E
    R --> E
```

## 기법별 핵심 비교

| 기법 | 주요 장점 | 유의 사항 | 대응 스크립트 |
| :--- | :--- | :--- | :--- |
| L1 Unstructured Pruning | 가중치 희소성 확보 용이 | 희소 커널 미지원 시 추론 가속 제한 | [`01_magnitude_pruning.py`](../chapters/ch04_pruning_distill_quant/L1_intro/01_magnitude_pruning.py) |
| L1 Structured Pruning | 채널/필터 단위 구조적 축소 | 급격한 비율 적용 시 정확도 하락 가능 | [`01_magnitude_pruning.py`](../chapters/ch04_pruning_distill_quant/L1_intro/01_magnitude_pruning.py) |
| Knowledge Distillation | 작은 Student의 일반화 성능 향상 | Temperature `T`, `alpha` 균형 튜닝 필요 | [`02_knowledge_distillation.py`](../chapters/ch04_pruning_distill_quant/L1_intro/02_knowledge_distillation.py) |
| Quantization Math | 스케일/영점/SQNR 오차 직관화 | ReLU 출력 등 비대칭 분포는 Affine 유리 | [`03_quantization_math.py`](../chapters/ch04_pruning_distill_quant/L1_intro/03_quantization_math.py) |
| PTQ INT8 | 추가 학습 없이 빠른 경량화 평가 | ARM64(`qnnpack`) 등 엔진 호환성 확인 필수 | [`ptq_int8_evaluator.py`](../chapters/ch04_pruning_distill_quant/L2_practice/ptq_int8_evaluator.py) |
| Pruning Recovery FT | 프루닝 직후 정확도 손실 복구 | `prune.remove`는 미세조정 이후 호출 | [`pruning_recovery_trainer.py`](../chapters/ch04_pruning_distill_quant/L3_advanced/pruning_recovery_trainer.py) |

## 재현 실행

```bash
python chapters/ch04_pruning_distill_quant/L1_intro/01_magnitude_pruning.py --dry-run
python chapters/ch04_pruning_distill_quant/L1_intro/02_knowledge_distillation.py --dry-run
python chapters/ch04_pruning_distill_quant/L1_intro/03_quantization_math.py --dry-run
python chapters/ch04_pruning_distill_quant/L2_practice/ptq_int8_evaluator.py --dry-run
python chapters/ch04_pruning_distill_quant/L3_advanced/pruning_recovery_trainer.py --dry-run
```
