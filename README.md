# learn_jetbot — Part 2-5. 딥러닝 최적화

Roofline 병목 프로파일링·프루닝·SVD에서 시작해 INT8 양자화·연산자 융합·동기 지연 분석, 지식 증류·PTQ/QAT·혼합 정밀도, ONNX/TensorRT 호환 동적 배치 엣지 벤치마크까지 **오프라인 환경에서 재현 가능하도록** 구성한 실습 저장소입니다.

## 커리큘럼 매핑 요약

| 단원 | 폴더 | 핵심 주제 | 알고리즘/지표 |
| :--- | :--- | :--- | :--- |
| Ch 01 | `chapters/ch01_classic_profiling_pruning_svd` | 프로파일링, 프루닝 & SVD | MACs/대역폭/Arithmetic Intensity(Roofline), 선형 LR 스케일링, 비구조적 L1/구조적 채널 프루닝, Truncated SVD |
| Ch 02 | `chapters/ch02_classic_quantization_fusion_sync` | 양자화, 융합 & 동기 지연 | FP32→INT8 Symmetric/Affine 양자화(SQNR), Conv/Linear+BN 융합 등가 검증, 동기 큐잉 지연 누적 |
| Ch 03 | `chapters/ch03_modern_distillation_ptq_qat` | 지식 증류 & PTQ/QAT | Temperature Softmax KL-Div 증류 + 중간 Feature 정렬, MinMax/Percentile/KL PTQ, STE QAT, 혼합 정밀도 할당 |
| Ch 04 | `chapters/ch04_modern_onnx_dynamic_batch_edge` | 동적 배치 & 엣지 벤치마크 | 동적 배치 축 런타임 어댑터(ONNX/TRT 호환), asyncio Dynamic Batching, p50/p95/p99·VRAM·처리량 |

## 전체 파이프라인 아키텍처

```mermaid
flowchart LR
    A["Ch01: Profiling & Compression\n(Roofline / Pruning / SVD)"] --> B["Ch02: Quantization & Fusion\n(INT8 SQNR / BN Fuse / Sync)"]
    B --> C["Ch03: KD, PTQ/QAT & Mixed\n(KL-Div / STE / Sensitivity)"]
    C --> D["Ch04: Edge Dynamic Batching\n(ONNX Adapter / Asyncio / p99)"]
```

## Docker 3단계 빠른 시작

```bash
cd dockers
./run.sh --profile app up -d --build
./run.sh exec app pytest -v
```

## 실습 파일 가이드 (`01_beginner.py` vs `02_expert.py` vs `lab_minimal.ipynb`)

- **`01_beginner.py`**: 핵심 원리를 최소 코드(40~70줄)로 확인하는 입문 스크립트 (`run_beginner() -> dict`)
- **`02_expert.py`**: Pydantic/dataclass 검증, 정량 평가 지표, 예외/폴백 처리를 포함한 실무형 코드 (`run_expert() -> dict`)
- **`lab_minimal.ipynb`**: Markdown 설명과 입문·전문가 실행 비교 셀로 구성된 경량 노트북
- **`test_chXX.py`**: 오프라인에서 핵심 수치 불변식을 자동 검증하는 pytest 테스트
