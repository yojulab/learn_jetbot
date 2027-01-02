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

### 왜 배우는가 · 현업 적용 예시 · 이전 한계와 해결

| 기법/기능 | 사용 이유 & 업무 예시 | 이전 방식의 한계 → 해결점 | 부족한 점(주의/보완) |
| :--- | :--- | :--- | :--- |
| L1 프루닝(비정형/정형) | 엣지 카메라·임베디드 장비의 불필요 가중치/채널 축소 | 모든 파라미터를 그대로 연산하는 비효율 → 크기 기반 제거로 희소성·구조적 축소 확보 | 비정형 프루닝은 희소 커널 미지원 시 실제 가속 미미; 과도한 제거 시 정확도 급락 → Recovery FT 필수 |
| 지식 증류(KD) | 큰 Teacher 성능을 작은 Student로 이전(모바일 분류·실시간 검수) | 소형 모델을 처음부터 학습하면 표현력 부족 → Soft Target KL Loss로 클래스 간 관계까지 전이 | Teacher 추론 비용 및 Temperature `T`·`alpha` 가중치 튜닝이 추가로 필요 |
| 양자화 수학 & INT8 PTQ | 저장 용량 ~1/4 축소 및 CPU/엣지 정수 연산 가속(키오스크·온디바이스 AI) | FP32 모델의 메모리·전력·지연 초과 → Scale/Zero-Point 매핑 및 Dynamic/Static PTQ 평가 | 활성화 이상치로 인한 정확도 하락 가능(QAT 보완), ARM64(`qnnpack`)/x86(`fbgemm`) 엔진 호환성 확인 필수 |
| 프루닝 Recovery FT | 경량화 직후 손실된 분류 정확도 복구(제조 불량 미검 방지) | 프루닝 직후 성능 저하로 운영 기준 미달 → 마스크 유지 미세조정 후 `prune.remove()` 영구 반영 | 미세조정 전 `prune.remove()`를 호출하면 제거된 가중치가 복구/고정되지 않으므로 순서 엄수 |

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
