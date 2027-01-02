# 실습 챕터 허브 (`chapters/`)

> 상위 허브: [루트 README.md](../README.md) | 상세 교안: [docs/README.md](../docs/README.md)

모든 `L1_intro/`는 `# %%` 셀 기반 `.py`와 `.ipynb` 1:1 쌍으로 제공되며, `L2_practice/`와 `L3_advanced/`는 `.py` 전용입니다.

---

## 1. 난이도 단계 구조

```mermaid
flowchart TD
    L1["L1_intro (원리·수치 검증)"] --> L2["L2_practice (벤치마크·서빙)"]
    L2 --> L3["L3_advanced (재현·복구·드리프트)"]
```

---

## 2. 챕터 디렉터리 맵

| 챕터 | 디렉터리 | 핵심 기술 |
| :---: | :--- | :--- |
| **Ch.1** | [ch01_env_mlflow_setup](ch01_env_mlflow_setup/README.md) | CUDA/CPU 점검, MLflow SQLite, 재현 템플릿 |
| **Ch.2** | [ch02_train_opt_regularization](ch02_train_opt_regularization/README.md) | Optimizer, LR Scheduler, Init, BN/Dropout, Optuna |
| **Ch.3** | [ch03_gpu_amp_ddp_profiler](ch03_gpu_amp_ddp_profiler/README.md) | AMP, Grad Accumulation, `torch.profiler`, DDP/`compile` |
| **Ch.4** | [ch04_pruning_distill_quant](ch04_pruning_distill_quant/README.md) | Pruning, Knowledge Distillation, INT8 PTQ |
| **Ch.5** | [ch05_onnx_trt_benchmark](ch05_onnx_trt_benchmark/README.md) | ONNX Export, ONNX Runtime, 종합 지표 리포트 |
| **Ch.6** | [ch06_fastapi_docker_serving](ch06_fastapi_docker_serving/README.md) | FastAPI lifespan, `httpx` 부하 테스트, 드리프트 로깅 |
