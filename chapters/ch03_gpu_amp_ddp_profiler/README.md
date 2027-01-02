# Ch03. AMP 혼합 정밀도, Gradient Accumulation, 프로파일링 및 DDP/Compile

> 상위 허브: [chapters/README.md](../README.md) | 상세 교안: [docs/ch03_gpu_amp_ddp_profiler.md](../../docs/ch03_gpu_amp_ddp_profiler.md)

단일·다중 GPU 학습 효율을 극대화하는 핵심 기법(`torch.amp.autocast`, Gradient Accumulation, `torch.profiler`, DDP, `torch.compile`)을 **CPU 안전 폴백**과 함께 실습합니다.

---

## 1. 학습 흐름도

```mermaid
flowchart LR
    A["L1_intro: AMP & Grad Accumulation"] --> B["L2_practice: torch.profiler 병목 진단"]
    B --> C["L3_advanced: DDP & torch.compile"]
```

---

## 2. 하위 디렉터리 및 실습 파일

| 레벨 | 디렉터리 | 핵심 파일 | 산출물 (`output/ch03/`) |
| :--- | :--- | :--- | :--- |
| L1 (입문) | [`L1_intro/README.md`](./L1_intro/README.md) | [`01_amp_mixed_precision.py`](./L1_intro/01_amp_mixed_precision.py), [`02_grad_accumulation.py`](./L1_intro/02_grad_accumulation.py) | `ch03_01_amp_mixed_precision.{md,json}`, `ch03_02_grad_accumulation.{md,json}` |
| L2 (실습) | [`L2_practice/README.md`](./L2_practice/README.md) | [`torch_profiler_diagnose.py`](./L2_practice/torch_profiler_diagnose.py) | `ch03_profiler_table.txt`, `ch03_torch_profiler_top_ops.{md,json}` |
| L3 (심화) | [`L3_advanced/README.md`](./L3_advanced/README.md) | [`ddp_and_compile_demo.py`](./L3_advanced/ddp_and_compile_demo.py) | `ch03_ddp_and_compile_compare.{md,json}` |

---

## 3. 관련 문서

- 이론 정리: [`docs/ch03_gpu_amp_ddp_profiler.md`](../../docs/ch03_gpu_amp_ddp_profiler.md)
