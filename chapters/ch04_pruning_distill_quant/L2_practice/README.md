# Ch 04 / L2_practice — PTQ INT8 평가 파이프라인

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch04_pruning_distill_quant.md](../../../docs/ch04_pruning_distill_quant.md)

`shared.config.get_quant_engine()`으로 CPU 아키텍처(ARM64 `qnnpack` / x86_64 `fbgemm`)를 자동 감지하고,
FP32, Dynamic INT8, Static INT8 모델의 크기·정확도·지연시간을 비교합니다.

## 1. 평가 파이프라인

```mermaid
flowchart LR
    A["FP32 Baseline\n(TinyDefectCNN)"] --> B["Dynamic INT8\n(Linear qint8)"]
    A --> C["Static INT8\n(QuantStub + Calibration)"]
    B --> D["Before/After Report\n(output/ch04/)"]
    C --> D
```

## 2. 스크립트 목록

| 파일 | 설명 | 실행 명령 |
| :--- | :--- | :--- |
| [`ptq_int8_evaluator.py`](./ptq_int8_evaluator.py) | ARM64 Static PTQ 실패 시 안전 폴백 포함 비교 평가 | `python chapters/ch04_pruning_distill_quant/L2_practice/ptq_int8_evaluator.py --dry-run` |

상위 챕터로 돌아가기: [`../README.md`](../README.md)
