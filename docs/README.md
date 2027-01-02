# 딥러닝 최적화·경량화 & MLOps 서빙 교안 허브 (`docs/`)

> 상위 허브: [루트 README.md](../README.md) | 실습 코드: [chapters/README.md](../chapters/README.md)

평가 핵심 항목(Optimizer, LR Scheduler, Regularization, BatchNorm, AMP, Quantization, ONNX)과 서빙 아키텍처를 정리한 교안 및 **GitHub Pages 웹 PPT** 허브입니다.

- **웹 PPT 홈 포털**: [https://yojulab.github.io/learn_optimization_mlops/](https://yojulab.github.io/learn_optimization_mlops/) ([`index.html`](index.html))
- **프롤로그 (4장)**: [`prologue.html`](prologue.html) · **메인 강의 (32장)**: [`lecture.html`](lecture.html) · **발표자 창**: [`presenter.html`](presenter.html)

---

## 1. 교안 흐름도

```mermaid
flowchart LR
    D1["Ch01-03 학습 최적화"] --> D2["Ch04-05 경량화·가속"]
    D2 --> D3["Ch06 운영 서빙"]
```

### 교안·시각화·웹 PPT 허브 분리 이유

- **사용 이유 & 실무 예시**: 모델 개발자·MLOps 엔지니어·기획자가 코드 없이도 아키텍처, 정량 비교표, 의사결정 매트릭스를 빠르게 공유하기 위해 교안(`ch*.md`), 시각화(`viz/`), 웹 PPT(`slides/`)를 분리했습니다.
- **이전 한계 → 해결점**: 긴 주피터 노트북만으로는 전체 파이프라인과 기법 선택 근거가 가려지지만, 개념 문서 + 다크모드 SVG 대시보드 + 슬라이드 링크 허브로 **이해 → 검증 → 코드 실행** 동선을 단축했습니다.
- **남은 한계(주의)**: 정적 문서·합성 벤치마크 중심이므로 실제 운영 GPU·실데이터 분포에서는 반드시 `output/` 리포트를 재측정해야 합니다.

---

## 2. 챕터별 교안 목록

| 문서 | 대상 챕터 | 주요 내용 |
| :--- | :---: | :--- |
| [ch01_env_mlflow_setup.md](ch01_env_mlflow_setup.md) | **Ch.1** | CUDA/CPU 점검, MLflow 실험 추적·재현성 |
| [ch02_train_opt_regularization.md](ch02_train_opt_regularization.md) | **Ch.2** | Optimizer, Scheduler, 초기화, 규제화, Optuna |
| [ch03_gpu_amp_ddp_profiler.md](ch03_gpu_amp_ddp_profiler.md) | **Ch.3** | AMP, Grad Accumulation, Profiler, DDP/`torch.compile` |
| [ch04_pruning_distill_quant.md](ch04_pruning_distill_quant.md) | **Ch.4** | 프루닝, 지식 증류, 대칭/비대칭 양자화·PTQ |
| [ch05_onnx_trt_benchmark.md](ch05_onnx_trt_benchmark.md) | **Ch.5** | ONNX Export, ORT/TRT/OpenVINO 벤치마크 |
| [ch06_fastapi_docker_serving.md](ch06_fastapi_docker_serving.md) | **Ch.6** | FastAPI 서빙, 부하 테스트, 드리프트 수집 루프 |
