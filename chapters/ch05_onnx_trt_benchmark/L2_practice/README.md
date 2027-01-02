# Ch 05 / L2_practice — 추론 벤치마크 스위트 및 통합 지표 리포터

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch05_onnx_trt_benchmark.md](../../../docs/ch05_onnx_trt_benchmark.md)

PyTorch CPU와 ONNX Runtime CPU의 p50/p95/FPS/RSS를 비교하고,
TensorRT/OpenVINO 가용성 안내 및 Macro-F1 + mAP + 지연시간 통합 리포트를 생성합니다.

## 1. 벤치마크 파이프라인

```mermaid
flowchart LR
    M["Trained TinyDefectCNN"] --> B1["inference_benchmark_suite.py\n(PyTorch vs ORT Latency)"]
    M --> B2["unified_metrics_reporter.py\n(F1 + mAP + Latency)"]
    B1 --> R["output/ch05/ (*.md, *.json)"]
    B2 --> R
```

## 2. 스크립트 목록

> **L2 단계 필요 이유 (L1 대비)**: 단일 추론 성공(L1)만으로는 배포 승인 근거가 부족하므로, PyTorch vs ORT 정량 비교와 품질·지연 통합 리포트로 SLA 의사결정을 자동화합니다.

| 파일 | 핵심 내용 (사용 이유 · 한계와 보완) | 실행 명령 |
| :--- | :--- | :--- |
| [`inference_benchmark_suite.py`](./inference_benchmark_suite.py) | 배치 크기별 지연시간·FPS·메모리 비교 + TRT/OpenVINO 점검 — 평균 착시 방지(단, 오프라인 기준이라 HTTP 지연 제외) | `python chapters/ch05_onnx_trt_benchmark/L2_practice/inference_benchmark_suite.py --dry-run` |
| [`unified_metrics_reporter.py`](./unified_metrics_reporter.py) | Macro-F1 + mAP + p50/p95/FPS 통합 JSON/Markdown 리포트 — 속도·품질 동시 검증(단, 실데이터로 재측정 필요) | `python chapters/ch05_onnx_trt_benchmark/L2_practice/unified_metrics_reporter.py --dry-run` |

상위 챕터로 돌아가기: [`../README.md`](../README.md)
