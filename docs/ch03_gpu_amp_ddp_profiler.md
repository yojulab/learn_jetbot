# Ch03 이론 가이드: GPU 가속 학습(AMP, Gradient Accumulation, Profiler, DDP, Compile)

대규모 모델 학습에서 연산 병목과 메모리 한계를 동시에 해결하기 위해 **정밀도 축소(AMP)**, **가상 배치 확장(Gradient Accumulation)**, **계측 기반 최적화(Profiler)**, **분산/컴파일 가속(DDP, `torch.compile`)**을 적용합니다.

## 가속 파이프라인 흐름

```mermaid
flowchart LR
    A["torch.profiler로 병목 식별"] --> B["AMP (FP16/BF16) 활성화"]
    B --> C["Gradient Accumulation 유효 배치 확보"]
    C --> D["DDP 분산 & torch.compile 적용"]
```

## 기법별 특징 및 CPU 폴백 전략

| 기법 | CUDA 환경 | CPU 환경 안전 폴백 | 검증 지표 |
| :--- | :--- | :--- | :--- |
| AMP (`torch.amp.autocast`) | FP16 + `GradScaler` | BF16 (미지원 시 FP32) | `p50_ms`, `fps`, `mem_mb`, `loss` |
| Gradient Accumulation | 마이크로 배치 누적 후 `step()` | 동일 알고리즘으로 수치 검증 | `loss_diff`, `max_grad_diff` |
| `torch.profiler` | `CPU + CUDA` 동시 수집 | `CPU` 활동 기준 테이블 출력 | `cpu_total_ms`, `self_cpu_mem_kb` |
| DDP (`DistributedDataParallel`) | `nccl` 백엔드 | `gloo` 또는 단일 프로세스 모드 | `rank/world_size` 초기화 상태 |
| `torch.compile` | Inductor 그래프 컴파일 | 예외/드라이런 시 Eager 폴백 | Eager 대비 `p50_ms`, `fps` |

## 실습 연결

- 챕터 안내: [`../chapters/ch03_gpu_amp_ddp_profiler/README.md`](../chapters/ch03_gpu_amp_ddp_profiler/README.md)
