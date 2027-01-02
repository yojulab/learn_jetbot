# Ch03 이론 가이드: GPU 가속 학습(AMP, Gradient Accumulation, Profiler, DDP, Compile)

대규모 모델 학습에서 연산 병목과 메모리 한계를 동시에 해결하기 위해 **정밀도 축소(AMP)**, **가상 배치 확장(Gradient Accumulation)**, **계측 기반 최적화(Profiler)**, **분산/컴파일 가속(DDP, `torch.compile`)**을 적용합니다.

## 기술 사용 이유 · 실무 업무 예시 · 한계와 보완

| 기술/기능 | 사용 이유 & 실무 업무 예시 | 이전 한계 → 본 기술 해결점 | 부족한 점(한계) & 보완 방향 |
| :--- | :--- | :--- | :--- |
| `torch.profiler` | 고해상도 영상·대형 백본 학습의 실제 연산/메모리 병목 식별 | 계측 없는 추측성 튜닝 → 연산자별 CPU/CUDA 시간·메모리 상위 표로 원인 규명 | 계측 오버헤드가 있으므로 워밍업 후 소수 스텝만 수집 권장 |
| AMP (FP16/BF16) | 제한 GPU에서 대용량 학습 가속 및 VRAM 절감 | FP32 메모리 낭비·느린 처리량 → Tensor Core 활용 혼합정밀도 + `GradScaler` | FP16 언더플로우 주의, 손실/정규화 연산은 FP32 유지 필요 |
| Gradient Accumulation | 저사양 GPU에서 OOM 없이 큰 유효 배치 학습 | 배치 확대 시 OOM 중단 → `loss / accum_steps` 누적 후 `step()` 수행 | 총 연산 시간은 동일하며 BN 통계는 마이크로 배치 기준인 한계 |
| DDP · `torch.compile` | 멀티 GPU 수평 확장 및 커널 융합으로 대규모 학습 가속 | 단일 GPU 처리량·파이썬 오버헤드 → `nccl`/`gloo` DDP와 Inductor 컴파일 | 통신 대역폭·배치별 LR 스케일링·첫 컴파일 지연 고려 필요 |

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
