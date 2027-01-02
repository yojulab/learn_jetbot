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
