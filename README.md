# 딥러닝 최적화·경량화 & MLOps 서빙 (`learn_optimization_mlops`)

> **AI 엔지니어 취업 준비생 대상 실전 강의 실습 저장소 & 교안 · GitHub Pages 웹 PPT**  
> 재현 환경·MLflow SQLite → 학습 최적화·Optuna → GPU 프로파일링·AMP·DDP → 프루닝·지식 증류·INT8 양자화 → ONNX Runtime 가속·벤치마크 → FastAPI·Docker 서빙·드리프트 로깅까지 **단일 저장소 완주 구조**로 구성했습니다.

- **웹 PPT (GitHub Pages)**: [홈 포털](https://yojulab.github.io/learn_optimization_mlops/) · [프롤로그 (4장)](https://yojulab.github.io/learn_optimization_mlops/prologue.html) · [메인 강의 (32장)](https://yojulab.github.io/learn_optimization_mlops/lecture.html) · [발표자 창](https://yojulab.github.io/learn_optimization_mlops/presenter.html)
- **도메인 컨텍스트**: 제조 외관 검사 경량 CNN/ResNet(`TinyDefectCNN`, `TinyResNetClassifier`) 기준 **CPU 자동 폴백** 및 **Before vs. After 정량 비교표(Markdown/JSON)** 출력
- **주요 기술 스택**: PyTorch · MLflow 3.x(SQLite) · Optuna · AMP/`torch.profiler`/DDP · Pruning/KD/INT8 PTQ · ONNX Runtime · FastAPI · Docker
- **이전 저장소 자산**: 기존 JetBot 실습과 재편 이전 챕터 코드는 [`etc/README.md`](./etc/README.md)에 안전하게 아카이브했습니다.

---

## 1. 전체 학습 아키텍처

```mermaid
flowchart LR
    C1["Ch.1 환경·MLflow"] --> C2["Ch.2 Optimizer·Optuna"]
    C2 --> C3["Ch.3 AMP·프로파일러·DDP"]
    C3 --> C4["Ch.4 프루닝·증류·양자화"]
    C4 --> C5["Ch.5 ONNX·벤치마크"]
    C5 --> C6["Ch.6 FastAPI·드리프트 서빙"]
```

```mermaid
flowchart TD
    L1["L1_intro: .py + .ipynb (원리·수치 검증)"] --> L2["L2_practice: .py 전용 (벤치마크·서빙)"]
    L2 --> L3["L3_advanced: .py 전용 (재현·복구·드리프트)"]
```

### 기술 도입 이유 · 실무 분야 및 단계별 한계 극복 흐름

| 챕터 | 사용 이유 및 적용 분야·업무 예시 | 이전 단계의 미해결 한계 | 본 챕터의 해결점 | 남은 한계 · 다음 연결 |
| :--- | :--- | :--- | :--- | :--- |
| **Ch.1** 환경·MLflow | GPU/CPU 혼재 개발 환경과 팀 단위 실험 이력 관리(제조 비전·금융 ML 모델 재현성 감사) | `cuda` 하드코딩 실패, `file://` MLflow 호환 오류, 시드·커밋 누락으로 수치 재현 불가 | `get_device("auto")`, `get_quant_engine()`, MLflow SQLite URI, `set_seed()`+Git SHA 태그 표준화 | 단일 SQLite는 대규모 팀 동시 쓰기에 한계 → Ch.2 학습 최적화·HPO 자동화로 연결 |
| **Ch.2** Optimizer·Optuna | 학습 수렴 가속 및 과적합 제어(제조 불량 분류·추천·CTR 예측 모델 자동 튜닝) | 수동 하이퍼파라미터 튜닝 비효율, 학습률 발산, 깊은 망 기울기 폭주·소실, Train/Val 갭 확대 | AdamW·Warmup+Cosine·Xavier/Kaiming·BN/Dropout·Optuna TPE+MLflow Nested Runs 정량 비교 | 수렴 품질은 확보해도 FP32 연산·VRAM 병목 지속 → Ch.3 GPU 가속·프로파일링으로 연결 |
| **Ch.3** AMP·프로파일러·DDP | 제한 GPU에서 대용량 배치 학습 및 병목 진단(고해상도 의료/공장 영상·대형 백본 학습) | FP32 메모리 폭주(OOM), 계측 없는 감 기반 튜닝, 단일 GPU 처리량 한계 | `torch.profiler` 병목 진단, AMP(FP16/BF16)+`GradScaler`, Grad Accumulation, DDP/`torch.compile` 템플릿 | 학습은 빨라져도 배포 모델 용량·지연 초과 → Ch.4 모델 경량화로 연결 |
| **Ch.4** 프루닝·증류·양자화 | 엣지·모바일·저지연 서버 배포용 모델 압축(스마트 팩토리 카메라·CCTV·키오스크 추론) | FP32 대형 체크포인트의 저장 용량·메모리·지연시간 초과로 저사양 장비 배포 불가 | L1 프루닝(+Recovery FT), Teacher→Student 지식 증류, 대칭/비대칭 INT8 PTQ 및 용량·정확도 비교 | 프루닝/양자화 시 정확도 손실·희소 커널 한계·프레임워크 종속 → Ch.5 ONNX Runtime 가속으로 연결 |
| **Ch.5** ONNX·벤치마크 | 프레임워크 독립 고속 추론 및 하드웨어 이식(제조 라인 PC·인텔 CPU/GPU·TensorRT 배포) | PyTorch 직접 추론 오버헤드, 변환 후 Silent Accuracy Drop, 평균 속도만 보는 착시 | `opset=17` 동적 배치 ONNX 변환, `onnx.checker`+`np.allclose`, ORT EP 폴백, F1+mAP+p50/p95 통합 리포트 | 파일 단위 벤치마크만으로는 동시 트래픽·운영 장애 대응 불가 → Ch.6 FastAPI·드리프트 서빙으로 연결 |
| **Ch.6** FastAPI·드리프트 서빙 | 실시간 추론 API 운영 및 분포 이상 감지(스마트 공장 실시간 판정·고객 서비스 SLA 관리) | 로컬 스크립트 실행으로는 동시 요청 제어, 스키마 방어, 응답 지연 계측, 데이터 드리프트 탐지 불가 | Pydantic 검증, lifespan ONNX 서빙, `X-Inference-Ms`, `httpx` 부하 테스트, 저신뢰도 JSONL 로깅 | 드리프트 적재 이후 자동 재학습·알림·오토스케일링 파이프라인 연계 필요 (프로덕션 확장 과제) |

---

## 2. 표준 디렉터리 구조 및 허브 문서

| 경로 | 허브 안내 | 역할 |
| :--- | :--- | :--- |
| `chapters/` | [chapters/README.md](./chapters/README.md) | `ch01`~`ch06` 및 하위 `L1_intro`/`L2_practice`/`L3_advanced` 전체 코드 |
| `docs/` | [docs/README.md](./docs/README.md) | `ch01`~`ch06` 상세 교안, 시각화 대시보드(`viz/`), GitHub Pages 웹 PPT |
| `shared/` | [shared/README.md](./shared/README.md) | 공통 설정(`config.py`), 경량 모델(`dummy_model.py`), 벤치마크 유틸(`benchmark_utils.py`) |
| `data/` | [data/README.md](./data/README.md) | 결정론적 합성 데이터 가이드 및 실행 산출물(`output/`) |
| `dockers/` | [dockers/README.md](./dockers/README.md) | Part 2 공통 Docker Compose 및 CPU/GPU 서빙 Dockerfile |
| `etc/` | [etc/README.md](./etc/README.md) | 이전 JetBot·챕터·공유 유틸·데이터 레거시 보관소 |
| `tests/` | `tests/test_dod.py` | Ruff/노트북 1:1/README 다이어그램/내부 링크/FastAPI/CPU 폴백/웹 PPT DoD 검증 |

---

## 3. 챕터별 교안 및 실습 코드 맵

| 챕터 | 챕터 안내 (`README.md`) | 교안 (`docs/`) | `L1_intro/` (`.py`+`.ipynb`) | `L2_practice/` (`.py`) | `L3_advanced/` (`.py`) |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **Ch.1** | [ch01_env_mlflow_setup](./chapters/ch01_env_mlflow_setup/README.md) | [교안](./docs/ch01_env_mlflow_setup.md) | [2쌍](./chapters/ch01_env_mlflow_setup/L1_intro/README.md) | [1개](./chapters/ch01_env_mlflow_setup/L2_practice/README.md) | [재현 템플릿](./chapters/ch01_env_mlflow_setup/L3_advanced/README.md) |
| **Ch.2** | [ch02_train_opt_regularization](./chapters/ch02_train_opt_regularization/README.md) | [교안](./docs/ch02_train_opt_regularization.md) | [4쌍](./chapters/ch02_train_opt_regularization/L1_intro/README.md) | [2개](./chapters/ch02_train_opt_regularization/L2_practice/README.md) | - |
| **Ch.3** | [ch03_gpu_amp_ddp_profiler](./chapters/ch03_gpu_amp_ddp_profiler/README.md) | [교안](./docs/ch03_gpu_amp_ddp_profiler.md) | [2쌍](./chapters/ch03_gpu_amp_ddp_profiler/L1_intro/README.md) | [프로파일러](./chapters/ch03_gpu_amp_ddp_profiler/L2_practice/README.md) | [DDP·compile](./chapters/ch03_gpu_amp_ddp_profiler/L3_advanced/README.md) |
| **Ch.4** | [ch04_pruning_distill_quant](./chapters/ch04_pruning_distill_quant/README.md) | [교안](./docs/ch04_pruning_distill_quant.md) | [3쌍](./chapters/ch04_pruning_distill_quant/L1_intro/README.md) | [INT8 PTQ](./chapters/ch04_pruning_distill_quant/L2_practice/README.md) | [회복 학습](./chapters/ch04_pruning_distill_quant/L3_advanced/README.md) |
| **Ch.5** | [ch05_onnx_trt_benchmark](./chapters/ch05_onnx_trt_benchmark/README.md) | [교안](./docs/ch05_onnx_trt_benchmark.md) | [2쌍](./chapters/ch05_onnx_trt_benchmark/L1_intro/README.md) | [2개](./chapters/ch05_onnx_trt_benchmark/L2_practice/README.md) | - |
| **Ch.6** | [ch06_fastapi_docker_serving](./chapters/ch06_fastapi_docker_serving/README.md) | [교안](./docs/ch06_fastapi_docker_serving.md) | [1쌍](./chapters/ch06_fastapi_docker_serving/L1_intro/README.md) | [2개](./chapters/ch06_fastapi_docker_serving/L2_practice/README.md) | [드리프트 로깅](./chapters/ch06_fastapi_docker_serving/L3_advanced/README.md) |

---

## 4. 설치 및 실행 가이드

### 의존성 설치 & 스모크 실행
```bash
pip install -r requirements.txt
python chapters/ch01_env_mlflow_setup/L1_intro/01_cuda_env_check.py --dry-run
python chapters/ch04_pruning_distill_quant/L2_practice/ptq_int8_evaluator.py --dry-run
python chapters/ch05_onnx_trt_benchmark/L2_practice/inference_benchmark_suite.py --dry-run
python chapters/ch06_fastapi_docker_serving/L2_practice/load_test_client.py --dry-run
```

### 서빙 Docker 단독 기동 & 자동 검증 (DoD)
```bash
docker compose -f dockers/docker-compose.serving.yml up --build
ruff check .
python -m compileall -q shared chapters tests
pytest -v
```
