# Ch03 L3_advanced — DDP 보일러플레이트 및 torch.compile

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch03_gpu_amp_ddp_profiler.md](../../../docs/ch03_gpu_amp_ddp_profiler.md)

멀티 GPU 분산 학습을 위한 표준 DDP(`nccl` / `gloo`) 초기화 구조와 `torch.compile` 그래프 최적화(미지원·드라이런 환경에서는 안전한 Eager 폴백)를 비교합니다.

```mermaid
flowchart LR
    A["환경 변수 RANK/WORLD_SIZE 감지"] --> B["DDP 초기화 또는 단일 프로세스 유지"]
    B --> C["Eager vs torch.compile 지연 비교"]
```

## 1. 스크립트 목록

| 파일 | 핵심 기능 | 실행 명령 |
| :--- | :--- | :--- |
| [`ddp_and_compile_demo.py`](./ddp_and_compile_demo.py) | DDP 표준 템플릿 및 `torch.compile` 안전 폴백 비교 | `python3 chapters/ch03_gpu_amp_ddp_profiler/L3_advanced/ddp_and_compile_demo.py --dry-run` |

상위 안내: [`../README.md`](../README.md)
