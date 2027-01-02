# Ch 04 가이드: 프루닝 · 지식 증류 · 양자화

이 문서는 **`learn_optimization_mlops` Chapter 4**의 모델 경량화 기법과 실습 코드를 안내합니다.

## 기술 사용 이유 · 실무 업무 예시 · 한계와 보완

| 기술/기능 | 사용 이유 & 실무 업무 예시 | 이전 한계 → 본 기술 해결점 | 부족한 점(한계) & 보완 방향 |
| :--- | :--- | :--- | :--- |
| L1 프루닝(+Recovery FT) | 엣지 카메라·임베디드 장비의 불필요 가중치/채널 제거 | 모든 가중치 연산 비효율 → 희소성/구조 축소 후 회복 미세조정으로 정확도 복구 | 비정형 희소 커널 미지원 시 가속 제한; `prune.remove()` 호출 순서 엄수 |
| 지식 증류 (KD) | 큰 Teacher 성능을 작은 Student로 전이(모바일·실시간 검수) | 소형 모델 단독 학습의 표현력 부족 → Soft Target KL Loss로 일반화 성능 향상 | Teacher 추론 비용 및 `T`/`alpha` 하이퍼파라미터 튜닝 필요 |
| INT8 양자화 & PTQ | 저장 용량 ~1/4 축소 및 CPU/엣지 저지연 정수 연산(키오스크) | FP32 대형 모델의 용량·지연 초과 → Scale/Zero-Point 매핑과 Dynamic/Static PTQ | 이상치에 따른 정확도 하락 가능(QAT 보완), ARM/x86 엔진 호환 확인 |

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
