# Ch03 L2_practice — torch.profiler 병목 연산 진단

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch03_gpu_amp_ddp_profiler.md](../../../docs/ch03_gpu_amp_ddp_profiler.md)

`torch.profiler.profile`로 CPU/CUDA 연산 시간과 메모리 사용량을 수집하고 상위 병목 연산자 표를 파일로 내보냅니다.

```mermaid
flowchart LR
    A["TinyResNet 학습 스텝 프로파일링"] --> B["key_averages 집계"]
    B --> C["Raw Table TXT & Top Ops 리포트 저장"]
```

## 1. 스크립트 목록

> **L2 단계 필요 이유 (L1 대비)**: AMP 적용만으로는 데이터 로딩·커널·메모리 중 진짜 병목을 알 수 없으므로, `torch.profiler` 계측으로 최적화 우선순위를 데이터 기반으로 결정합니다.

| 파일 | 핵심 기능 (사용 이유 · 한계와 보완) | 실행 명령 |
| :--- | :--- | :--- |
| [`torch_profiler_diagnose.py`](./torch_profiler_diagnose.py) | 연산자별 CPU/CUDA 소요 시간 및 메모리 테이블 내보내기 — 추측성 튜닝 방지(단, 계측 오버헤드로 소수 스텝만 권장) | `python3 chapters/ch03_gpu_amp_ddp_profiler/L2_practice/torch_profiler_diagnose.py --dry-run` |

상위 안내: [`../README.md`](../README.md)
