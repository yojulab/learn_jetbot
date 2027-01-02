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

> **L1 단계 필요 이유**: 경량화 모델을 실서비스 엔진으로 넘기기 전, 그래프 변환 오류와 출력 수치 왜곡(Silent Accuracy Drop)을 먼저 차단하는 기초 검증 단계입니다.

| 파일 | 핵심 내용 (사용 이유 · 한계와 보완) | 실행 명령 |
| :--- | :--- | :--- |
| [`01_export_to_onnx.py`](./01_export_to_onnx.py) | 동적 배치 추출 + `onnx.checker` + `np.allclose` 검증 — 변환 오차 조기 차단(단, 커스텀 연산자는 미지원 가능) | `python chapters/ch05_onnx_trt_benchmark/L1_intro/01_export_to_onnx.py --dry-run` |
| [`02_onnxruntime_infer.py`](./02_onnxruntime_infer.py) | 가용 EP 자동 선택 및 배치 추론 지연시간 측정 — 하드웨어 독립 추론(단, 세션은 1회 생성 후 재사용 필수) | `python chapters/ch05_onnx_trt_benchmark/L1_intro/02_onnxruntime_infer.py --dry-run` |

상위 챕터로 돌아가기: [`../README.md`](../README.md)
