# Ch 05 / L1_intro — ONNX 변환 및 ORT 추론 기초

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch05_onnx_trt_benchmark.md](../../../docs/ch05_onnx_trt_benchmark.md)

PyTorch `TinyDefectCNN`을 `export_onnx_compat`로 변환하고 수치 일치 여부와 Execution Provider별 추론 파이프라인을 확인합니다.

## 1. 실행 흐름

```mermaid
flowchart LR
    E["01_export_to_onnx.py\n(ONNX Export + Parity)"] --> O["tiny_defect_cnn.onnx"]
    O --> I["02_onnxruntime_infer.py\n(CUDA / CPU EP Session)"]
```

## 2. 스크립트 목록

| 파일 | 핵심 내용 | 실행 명령 |
| :--- | :--- | :--- |
| [`01_export_to_onnx.py`](./01_export_to_onnx.py) | 동적 배치 추출 + `onnx.checker` + `np.allclose` 검증 | `python chapters/ch05_onnx_trt_benchmark/L1_intro/01_export_to_onnx.py --dry-run` |
| [`02_onnxruntime_infer.py`](./02_onnxruntime_infer.py) | 가용 EP 자동 선택 및 배치 추론 지연시간 측정 | `python chapters/ch05_onnx_trt_benchmark/L1_intro/02_onnxruntime_infer.py --dry-run` |

상위 챕터로 돌아가기: [`../README.md`](../README.md)
