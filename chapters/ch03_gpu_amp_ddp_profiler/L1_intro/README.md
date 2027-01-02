# Ch03 L1_intro — AMP 혼합 정밀도 및 Gradient Accumulation

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch03_gpu_amp_ddp_profiler.md](../../../docs/ch03_gpu_amp_ddp_profiler.md)

`# %%` 셀 기반 입문 스크립트로 메모리·속도 절감과 대용량 유효 배치 구현의 수치 동등성을 검증합니다.

```mermaid
flowchart TD
    A["01_amp_mixed_precision.py"] --> B["FP32 vs FP16/BF16 지연·메모리 비교"]
    B --> C["02_grad_accumulation.py"]
    C --> D["Full Batch vs Micro-Batch 기울기 오차 검증"]
```

## 1. 스크립트 목록

| 파일 | 핵심 주제 | 실행 명령 |
| :--- | :--- | :--- |
| [`01_amp_mixed_precision.py`](./01_amp_mixed_precision.py) | `torch.amp.autocast` FP32 vs FP16(CUDA)/BF16(CPU) 비교 | `python3 chapters/ch03_gpu_amp_ddp_profiler/L1_intro/01_amp_mixed_precision.py --dry-run` |
| [`02_grad_accumulation.py`](./02_grad_accumulation.py) | 마이크로 배치 누적 기울기 동등성(`max_grad_diff`) 검증 | `python3 chapters/ch03_gpu_amp_ddp_profiler/L1_intro/02_grad_accumulation.py --dry-run` |

상위 안내: [`../README.md`](../README.md)
