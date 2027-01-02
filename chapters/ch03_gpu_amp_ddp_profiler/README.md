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

### 왜 배우는가 · 현업 적용 예시 · 이전 한계와 해결

| 기법/기능 | 사용 이유 & 업무 예시 | 이전 방식의 한계 → 해결점 | 부족한 점(주의/보완) |
| :--- | :--- | :--- | :--- |
| AMP (`autocast`+`GradScaler`) | 제한 GPU에서 고해상도 비전·대형 모델 학습 속도 향상 및 VRAM 절감 | FP32 연산의 느린 처리량·메모리 낭비 → FP16/BF16 혼합정밀도로 Tensor Core 가속 및 메모리 절감 | FP16은 언더플로우 위험(`GradScaler` 필수), 손실/정규화 연산은 FP32 유지 필요; CPU에선 체감 가속 제한 |
| Gradient Accumulation | 단일 저사양 GPU에서 큰 유효 배치 효과 확보(객체 탐지·파인튜닝) | 큰 배치 시 OOM 즉시 중단 → `loss / accum_steps` 누적 후 `step()`으로 기울기 동등성 유지 | 연산 시간 자체는 줄지 않으며 `BatchNorm` 통계는 마이크로 배치 크기 기준으로 계산되는 한계 |
| `torch.profiler` | 데이터 로딩·커널·메모리 중 실제 병목 연산 식별(학습 파이프라인 튜닝) | 계측 없는 추측성 최적화로 시간 낭비 → 연산자별 CPU/CUDA 시간·메모리 상위 표로 병목 가시화 | 프로파일링 자체 오버헤드가 있으므로 워밍업 후 소수 스텝만 수집해야 왜곡 방지 |
| DDP & `torch.compile` | 멀티 GPU 수평 확장 및 연산자 융합으로 대형 모델 학습 가속 | 단일 프로세스 처리량 한계·파이썬 실행 오버헤드 → `nccl`/`gloo` DDP 템플릿과 Inductor 그래프 컴파일 | DDP는 통신 대역폭·배치당 학습률 스케일링 주의; `torch.compile`은 첫 컴파일 지연·동적 shape 재컴파일 주의 |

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
