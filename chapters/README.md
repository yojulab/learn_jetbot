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

### 왜 `L1 → L2 → L3` 단계 분리가 필요한가?

| 단계 | 사용 이유 & 실무 연결 | 이전 단계의 한계 → 해결점 | 실전 운영 전환 시 남은 한계 |
| :--- | :--- | :--- | :--- |
| `L1_intro` | `.py`+`.ipynb` 1:1 쌍으로 원리·수치 동등성(예: 기울기 오차, SQNR, `np.allclose`)을 직관 검증 | 개념만 암기해 오작동 원인을 모르는 문제 → 최소 단위로 수치·시각 확인 | 소규모 합성 데이터 기준이라 병목·동시 부하·장기 운영 안정성 검증 불가 |
| `L2_practice` | Optuna HPO, `torch.profiler`, PTQ INT8, ORT 벤치마크, FastAPI/부하 테스트를 모듈화 실행 | 단편 실험을 실무 지표로 묶지 못하는 한계 → Before/After 리포트·API 계약 자동화 | 단일 머신·단기 테스트 기준이라 대규모 분산 GPU·실시간 장애 복구 한계 |
| `L3_advanced` | 시드/Git 해시 재현 템플릿, DDP/`torch.compile`, 프루닝 Recovery FT, 드리프트 로깅 확장 | 기본 적용 후 발생하는 정확도 손실·재현 실패·분포 변화 → 복구·감시 루프 내장 | 실제 프로덕션에서는 원격 Registry, Prometheus/Grafana, CI/CD 자동 재학습 연동 필요 |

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
