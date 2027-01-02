# 딥러닝 최적화·경량화 & MLOps 서빙 (`learn_optimization_mlops`)

학습 최적화(Optimizer/LR/규제화/Optuna), GPU/AMP/분산학습·프로파일링, 모델 경량화(프루닝·증류·양자화), ONNX/TensorRT 추론 가속 및 FastAPI/Docker 서빙을 주제로 한 실습 코드와 교안을 제공합니다. 모든 스크립트는 **CPU 환경 자동 폴백**과 **Before vs. After 정량 비교표(Markdown/JSON)** 출력을 보장합니다.

> 🌐 **웹 PPT 강의 슬라이드 (GitHub Pages)**: [홈 포털](https://yojulab.github.io/learn_optimization_mlops/) · [프롤로그 (4장)](https://yojulab.github.io/learn_optimization_mlops/prologue.html) · [메인 강의 본편 (32장)](https://yojulab.github.io/learn_optimization_mlops/lecture.html)

```mermaid
flowchart LR
    A["Ch01 환경·MLflow"] --> B["Ch02 Optimizer·Optuna"]
    B --> C["Ch03 AMP·프로파일러·DDP"]
    C --> D["Ch04 프루닝·증류·양자화"]
    D --> E["Ch05 ONNX·벤치마크"]
    E --> F["Ch06 FastAPI·드리프트 서빙"]
```

## 챕터 구성

| 챕터 | 주제 | `L1_intro` (`.py`+`.ipynb`) | `L2_practice` | `L3_advanced` | 교안 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| [ch01_env_mlflow_setup](chapters/ch01_env_mlflow_setup/README.md) | 표준 실습 환경과 실험 관리 | 2 | 1 | 1 | [docs/ch01](docs/ch01_env_mlflow_setup.md) |
| [ch02_train_opt_regularization](chapters/ch02_train_opt_regularization/README.md) | 학습 최적화와 규제화 | 4 | 2 | - | [docs/ch02](docs/ch02_train_opt_regularization.md) |
| [ch03_gpu_amp_ddp_profiler](chapters/ch03_gpu_amp_ddp_profiler/README.md) | GPU 프로파일링·AMP·분산학습 | 2 | 1 | 1 | [docs/ch03](docs/ch03_gpu_amp_ddp_profiler.md) |
| [ch04_pruning_distill_quant](chapters/ch04_pruning_distill_quant/README.md) | 프루닝·증류·양자화 | 3 | 1 | 1 | [docs/ch04](docs/ch04_pruning_distill_quant.md) |
| [ch05_onnx_trt_benchmark](chapters/ch05_onnx_trt_benchmark/README.md) | ONNX 추론 가속·벤치마킹 | 2 | 2 | - | [docs/ch05](docs/ch05_onnx_trt_benchmark.md) |
| [ch06_fastapi_docker_serving](chapters/ch06_fastapi_docker_serving/README.md) | FastAPI·Docker 모델 서빙 | 1 | 2 | 1 | [docs/ch06](docs/ch06_fastapi_docker_serving.md) |

## 빠른 실행 가이드

| 단계 | 명령 | 설명 |
| :--- | :--- | :--- |
| 1. 린트 검사 | `ruff check .` | PEP 8 및 정적 오류 점검 |
| 2. 통합 검증 | `pytest -v` | FastAPI `TestClient` + CPU 폴백 전 챕터 스모크 검증 |
| 3. 서빙 Docker | `docker compose -f dockers/docker-compose.serving.yml up --build` | FastAPI ONNX 서빙 컨테이너 단독 기동 |

## 디렉터리 안내

| 경로 | 역할 |
| :--- | :--- |
| [chapters/](chapters/README.md) | 전체 6개 챕터 실습 코드 및 단계별 README |
| [docs/](docs/README.md) | Ch.1~Ch.6 상세 이론·평가 대비 교안 |
| [shared/](shared/README.md) | 공통 설정, 경량 모델, 지연시간/용량/VRAM 벤치마크 유틸 |
| [data/](data/README.md) | 데이터 폴더 안내 |
| [dockers/](dockers/README.md) | Part 2 공통 Docker 가이드 + CPU/GPU 서빙 Dockerfile |
| [etc/](etc/README.md) | 기존 JetBot·챕터·데이터 레거시 보관소 |
