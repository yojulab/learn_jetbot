# Ch 04 / L3_advanced — 프루닝 회복 미세조정(Recovery Fine-tuning)

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch04_pruning_distill_quant.md](../../../docs/ch04_pruning_distill_quant.md)

30% 전역 L1 비정형 프루닝 직후 발생하는 정확도 손실을, 마스크가 유지된 상태의 회복 미세조정(Recovery Fine-tuning)으로 복구합니다.

## 1. 3단계 실험 절차

```mermaid
flowchart LR
    A["1_baseline_before_prune"] --> B["2_after_30pct_prune\n(L1 Unstructured Mask)"]
    B --> C["3_after_recovery_ft\n(Fine-tuning + prune.remove)"]
```

## 2. 스크립트 목록

> **L3 단계 필요 이유 (L2 대비)**: 단순 프루닝이나 PTQ는 정확도 손실이 남아 운영 기준을 놓칠 수 있어, 마스크를 유지한 회복 미세조정(Recovery FT)으로 성능 복구 루프를 완성합니다.

| 파일 | 설명 (사용 이유 · 한계와 보완) | 실행 명령 |
| :--- | :--- | :--- |
| [`pruning_recovery_trainer.py`](./pruning_recovery_trainer.py) | 프루닝 전·직후·회복 후 3단계 정량 비교 — 손실 정확도 복구(단, `prune.remove`는 미세조정 이후 호출 필수) | `python chapters/ch04_pruning_distill_quant/L3_advanced/pruning_recovery_trainer.py --dry-run` |

상위 챕터로 돌아가기: [`../README.md`](../README.md)
