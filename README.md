# learn_jetbot — Part 2-5. 딥러닝 최적화

Roofline 병목 프로파일링·DP/DDP 통신 비용·연산자 융합 패스·프루닝·SVD에서 시작해 FP16/INT8 양자화·Conv/Linear+BN 융합·동기 지연 분석, 지식 증류·Pareto 백본 선택·PTQ/QAT·혼합 정밀도, ONNX 호환 동적 배치 IR 및 FastAPI+asyncio 동적 배치 엣지 벤치마크까지 **오프라인 실데이터 자산(`data/`) 기반**으로 재현 가능하도록 구성한 실습 저장소입니다.

## 커리큘럼 매핑 요약

| 단원 | 폴더 | 핵심 주제 | 알고리즘/지표 | 입력 자산 (`data/`) | 산출물 (`data/outputs/`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Ch 01 | `chapters/ch01_classic_profiling_pruning_svd` | 프로파일링, 프루닝 & SVD | MACs/Roofline, DP vs DDP(Ring-AllReduce), 그래프 융합 패스, L1/채널 프루닝, SVD | `models/conv_mlp_weights.npz` | `ch01_profiling.json` |
| Ch 02 | `chapters/ch02_classic_quantization_fusion_sync` | 양자화, 융합 & 동기 지연 | FP32→FP16/INT8(Symmetric/Affine) SQNR, Conv/Linear+BN 융합, 동기 큐잉 지연 | `models/conv_mlp_weights.npz`, `calib/activation_batches.npz`, `workloads/serving_arrivals.json` | `ch02_quant_fusion.json` |
| Ch 03 | `chapters/ch03_modern_distillation_ptq_qat` | 지식 증류 & PTQ/QAT | Temp KL+Feature KD, 백본 Pareto 선택기, MinMax/Percentile/KL PTQ, STE QAT, 혼합 정밀도 | `models/conv_mlp_weights.npz`, `calib/activation_batches.npz`, `workloads/serving_arrivals.json` | `ch03_quant_allocation.json` |
| Ch 04 | `chapters/ch04_modern_onnx_dynamic_batch_edge` | 동적 배치 & 엣지 벤치마크 | 동적 배치 축 IR 검증기, FastAPI+asyncio Dynamic Batching(`TestClient`), p50/p95/p99·VRAM·QPS | `models/conv_mlp_weights.npz`, `calib/activation_batches.npz`, `workloads/serving_arrivals.json` | `ch04_edge_benchmark.json` |

## 4가지 실행 모드 (4 Execution Modes)

1. **데이터셋 생성(선택, 기본 커밋 자산 포함)**
   ```bash
   python -m shared.lecture_data
   ```
2. **직접 스크립트 실행 (`PYTHONPATH` 불필요)**
   ```bash
   python chapters/ch01_classic_profiling_pruning_svd/01_beginner.py
   python chapters/ch01_classic_profiling_pruning_svd/02_expert.py
   ```
3. **자동 검증 테스트 (`pytest`)**
   ```bash
   pytest chapters -v
   ```
4. **Docker 컨테이너 실행**
   ```bash
   cd dockers && ./run.sh --profile app up -d --build
   ./run.sh exec app pytest chapters -v
   ```

## 전체 파이프라인 아키텍처

```mermaid
flowchart LR
    A["Ch01: Profiling & Compression\n(Roofline / DDP / Fusion / SVD)"] --> B["Ch02: Quantization & Fusion\n(FP16/INT8 / Conv+BN / Sync)"]
    B --> C["Ch03: KD, PTQ/QAT & Pareto\n(KL-Div / STE / Mixed Precision)"]
    C --> D["Ch04: Edge Dynamic Batching\n(ONNX IR / FastAPI+asyncio / p99)"]
```

## 실습 파일 가이드 (`01_beginner.py` vs `02_expert.py` vs `lab_minimal.ipynb`)

- **`01_beginner.py`**: 핵심 원리를 최소 코드로 확인하는 입문 스크립트 (`run_beginner() -> dict`)
- **`02_expert.py`**: Pydantic/dataclass 검증, 정량 평가 지표, 산출물(`data/outputs/`) 저장을 포함한 실무형 코드 (`run_expert() -> dict`)
- **`lab_minimal.ipynb`**: Markdown 설명과 입문·전문가 실행 비교 셀로 구성된 경량 노트북
- **`test_chXX.py`**: 오프라인에서 핵심 수치 불변식 및 `FastAPI` `TestClient`를 자동 검증하는 pytest 테스트

<!-- PART-DOCKER-GUIDE:START -->
> **파트 공통 Docker 안내 (`part2_dl_app`)**: 상세 가이드는 [`dockers/README.md`](./dockers/README.md)를 참고하세요.

```bash
# PART2 공통 컨테이너 (part2_dl_app)가 이미 실행 중이면 재빌드 없이 clone으로 추가
cd learn_computervision/dockers   # 또는 현재 저장소 dockers/
./run.sh clone learn_jetbot
./run.sh test learn_jetbot
```
<!-- PART-DOCKER-GUIDE:END -->
