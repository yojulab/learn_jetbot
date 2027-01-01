# Ch 05 가이드: ONNX · TensorRT · 추론 벤치마크

이 문서는 **Book 4(`learn_optimization_mlops`) Chapter 5**의 ONNX 변환, 수치 정합성 검증,
ONNX Runtime 실행 및 통합 벤치마크 리포팅 방법을 설명합니다.

## 변환 및 검증 아키텍처

```mermaid
flowchart LR
    PT["PyTorch Model"] --> EXP["export_onnx_compat\n(opset=17, dynamic batch)"]
    EXP --> CHK["onnx.checker + np.allclose"]
    CHK --> ORT["ONNX Runtime Session\n(CUDA / TRT / OpenVINO / CPU)"]
    ORT --> RPT["Unified Report\n(Macro-F1 / mAP / p50 / p95 / FPS)"]
```

## 구성 스크립트 및 지표 요약

| 스크립트 | 검증 항목 | 비고 |
| :--- | :--- | :--- |
| [`01_export_to_onnx.py`](../chapters/ch05_onnx_trt_benchmark/L1_intro/01_export_to_onnx.py) | `onnx.checker`, 배치별 `max_abs_diff`, `np.allclose` | `dynamo=False` 호환 추출 |
| [`02_onnxruntime_infer.py`](../chapters/ch05_onnx_trt_benchmark/L1_intro/02_onnxruntime_infer.py) | EP 자동 탐색(`CUDA`/`CPU`), `ORT_ENABLE_ALL` | 미존재 시 모델 자동 생성 |
| [`inference_benchmark_suite.py`](../chapters/ch05_onnx_trt_benchmark/L2_practice/inference_benchmark_suite.py) | PyTorch vs ORT p50/p95/FPS/RSS | TRT/OpenVINO 미설치 시 폴백 안내 |
| [`unified_metrics_reporter.py`](../chapters/ch05_onnx_trt_benchmark/L2_practice/unified_metrics_reporter.py) | Macro-F1, mAP, 지연시간, 모델 크기 | JSON + Markdown 동시 저장 |

## 재현 실행

```bash
python chapters/ch05_onnx_trt_benchmark/L1_intro/01_export_to_onnx.py --dry-run
python chapters/ch05_onnx_trt_benchmark/L1_intro/02_onnxruntime_infer.py --dry-run
python chapters/ch05_onnx_trt_benchmark/L2_practice/inference_benchmark_suite.py --dry-run
python chapters/ch05_onnx_trt_benchmark/L2_practice/unified_metrics_reporter.py --dry-run
```
