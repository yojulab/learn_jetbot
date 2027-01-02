# Ch 05. ONNX · TensorRT · 추론 벤치마크 (ONNX Runtime & Unified Benchmark)

> 상위 허브: [chapters/README.md](../README.md) | 상세 교안: [docs/ch05_onnx_trt_benchmark.md](../../docs/ch05_onnx_trt_benchmark.md)

PyTorch 모델을 동적 배치 ONNX 그래프로 추출하고 수치 정합성(`np.allclose`)을 검증한 뒤,
ONNX Runtime(CPU/CUDA EP) 추론 파이프라인과 통합 품질·성능 리포터(Macro-F1 + mAP + 지연시간)를 구축합니다.

---

## 1. 챕터 워크플로우

```mermaid
flowchart LR
    A["PyTorch Model\n(TinyDefectCNN)"] --> B["L1_intro: ONNX Export\n(dynamic_axes + allclose)"]
    B --> C["L1_intro: ORT Inference\n(CPU / CUDA EP)"]
    C --> D["L2_practice: Benchmark Suite\n(p50/p95/FPS + TRT/OV Note)"]
    C --> E["L2_practice: Unified Metrics\n(Macro-F1 + mAP + Latency)"]
```

---

## 2. 하위 디렉터리 구성

| 레벨 | 경로 | 핵심 주제 | 산출물 리포트 |
| :--- | :--- | :--- | :--- |
| 입문 | [`L1_intro/README.md`](./L1_intro/README.md) | 동적 배치 ONNX 추출, 정합성 검증, ORT EP 추론 | `ch05_export_to_onnx_parity`, `ch05_onnxruntime_infer` |
| 실전 | [`L2_practice/README.md`](./L2_practice/README.md) | PyTorch vs ORT 벤치마크, F1+mAP+지연 통합 리포트 | `ch05_inference_benchmark_suite`, `ch05_unified_metrics_report` |

---

## 3. 참고 문서

- 이론 및 실습 가이드: [`../../docs/ch05_onnx_trt_benchmark.md`](../../docs/ch05_onnx_trt_benchmark.md)
