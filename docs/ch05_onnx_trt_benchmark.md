# Ch 05 가이드: ONNX · TensorRT · 추론 벤치마크

이 문서는 **`learn_optimization_mlops` Chapter 5**의 ONNX 변환, 수치 정합성 검증,
ONNX Runtime 실행 및 통합 벤치마크 리포팅 방법을 설명합니다.

## 기술 사용 이유 · 실무 업무 예시 · 한계와 보완

| 기술/기능 | 사용 이유 & 실무 업무 예시 | 이전 한계 → 본 기술 해결점 | 부족한 점(한계) & 보완 방향 |
| :--- | :--- | :--- | :--- |
| ONNX Export & 검증 | 학습(PyTorch)과 배포 환경(제조 라인 PC·이종 하드웨어) 분리 | PyTorch 종속·배치 1 고정·Silent Accuracy Drop → `opset=17` 동적 배치 + `onnx.checker`·`np.allclose` | 커스텀 연산자·동적 제어문은 opset 변환 실패 가능 |
| ONNX Runtime (EP 탐색) | 단일 ONNX 모델로 NVIDIA(CUDA/TRT)·인텔(OpenVINO)·CPU 가속 | 프레임워크 오버헤드·장비별 재구현 부담 → `ORT_ENABLE_ALL` + 가용 EP 자동 폴백 | 세션 생성 비용 커서 요청마다 재생성 금지; TRT 빌드 시간 고려 |
| 통합 벤치마크 리포트 | 배포 승인 게이트에서 속도·품질·메모리 동시 의사결정 | 평균 지연 착시·정확도 하락 누락 → Macro-F1+mAP+p50/p95+FPS+RSS 단일 리포트 | 오프라인 벤치마크로 네트워크·동시 부하 제외 → Ch.06 부하 테스트 연결 |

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
