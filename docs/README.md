# Book 4 교안 허브 (`docs/`)

평가 핵심 항목(Optimizer, LR Scheduler, Regularization, BatchNorm, AMP, Quantization, ONNX)과 서빙 아키텍처를 정리한 교안입니다.

```mermaid
flowchart LR
    D1["Ch01-03 학습 최적화"] --> D2["Ch04-05 경량화·가속"]
    D2 --> D3["Ch06 운영 서빙"]
```

| 문서 | 대상 챕터 | 주요 내용 |
| :--- | :--- | :--- |
| [ch01_env_mlflow_setup.md](ch01_env_mlflow_setup.md) | Ch.1 | CUDA/CPU 점검, MLflow 실험 추적·재현성 |
| [ch02_train_opt_regularization.md](ch02_train_opt_regularization.md) | Ch.2 | Optimizer, Scheduler, 초기화, 규제화, Optuna |
| [ch03_gpu_amp_ddp_profiler.md](ch03_gpu_amp_ddp_profiler.md) | Ch.3 | AMP, Grad Accumulation, Profiler, DDP/`torch.compile` |
| [ch04_pruning_distill_quant.md](ch04_pruning_distill_quant.md) | Ch.4 | 프루닝, 지식 증류, 대칭/비대칭 양자화·PTQ |
| [ch05_onnx_trt_benchmark.md](ch05_onnx_trt_benchmark.md) | Ch.5 | ONNX Export, ORT/TRT/OpenVINO 벤치마크 |
| [ch06_fastapi_docker_serving.md](ch06_fastapi_docker_serving.md) | Ch.6 | FastAPI 서빙, 부하 테스트, 드리프트 수집 루프 |
