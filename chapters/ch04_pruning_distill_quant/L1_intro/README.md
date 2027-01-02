# Ch 04 / L1_intro — 경량화 3대 핵심 원리

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch04_pruning_distill_quant.md](../../../docs/ch04_pruning_distill_quant.md)

L1 비정형/정형 프루닝, Soft Target KL 지식 증류, NumPy FP32↔INT8 대칭/비대칭 양자화 오차 시뮬레이션을 학습합니다.

## 1. 개념 흐름

```mermaid
flowchart TD
    S1["01_magnitude_pruning.py\n(L1 Unstructured / Structured)"] --> R["save_benchmark_report\n(Before/After 표 + JSON)"]
    S2["02_knowledge_distillation.py\n(TinyResNet -> TinyDefectCNN)"] --> R
    S3["03_quantization_math.py\n(Symmetric / Affine INT8 SQNR)"] --> R
```

## 2. 스크립트 목록

> **L1 단계 필요 이유**: 실전 양자화/복구 파이프라인에 앞서 프루닝·지식 증류·INT8 수식 오차(SQNR)를 개별 원리로 먼저 체득해야 정확도 하락 원인을 진단할 수 있습니다.

| 파일 | 핵심 기법 (사용 이유 · 한계와 보완) | 빠른 실행 명령 |
| :--- | :--- | :--- |
| [`01_magnitude_pruning.py`](./01_magnitude_pruning.py) | `torch.nn.utils.prune` 희소성/지연/정확도 비교 — 불필요 가중치 축소(단, 희소 커널 미지원 시 가속 제한) | `python chapters/ch04_pruning_distill_quant/L1_intro/01_magnitude_pruning.py --dry-run` |
| [`02_knowledge_distillation.py`](./02_knowledge_distillation.py) | Soft Target KL-Divergence + Hard CE 손실 — 작은 Student 성능 보존(단, `T`·`alpha` 튜닝·Teacher 비용 필요) | `python chapters/ch04_pruning_distill_quant/L1_intro/02_knowledge_distillation.py --dry-run` |
| [`03_quantization_math.py`](./03_quantization_math.py) | Symmetric vs Asymmetric INT8 복원 오차 및 SQNR — 비트 축소 손실 직관화(단, ReLU 비대칭 분포는 Affine 유리) | `python chapters/ch04_pruning_distill_quant/L1_intro/03_quantization_math.py --dry-run` |

상위 챕터로 돌아가기: [`../README.md`](../README.md)
