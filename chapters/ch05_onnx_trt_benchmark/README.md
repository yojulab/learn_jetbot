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

### 왜 배우는가 · 현업 적용 예시 · 이전 한계와 해결

| 기법/기능 | 사용 이유 & 업무 예시 | 이전 방식의 한계 → 해결점 | 부족한 점(주의/보완) |
| :--- | :--- | :--- | :--- |
| ONNX Export & 정합성 검증 | 학습(PyTorch)과 배포 환경(C++/GPU/엣지) 분리(제조 라인 PC·이종 장비) | PyTorch 종속·배치 1 고정·조용한 출력 왜곡 → `opset=17` 동적 배치 변환 + `onnx.checker`·`np.allclose` | 일부 커스텀 연산자·동적 제어문은 변환 실패 가능하며 opset 버전 충돌 점검 필요 |
| ONNX Runtime (EP 자동 탐색) | 단일 ONNX 파일로 NVIDIA GPU(CUDA/TRT)·인텔 CPU(OpenVINO)·범용 CPU 가속 | PyTorch 직접 추론 오버헤드 및 하드웨어별 재구현 부담 → `ORT_ENABLE_ALL` + 가용 EP 자동 폴백 | 세션 생성 비용이 커서 요청마다 재생성 금지; TensorRT 엔진 빌드 시간·드라이버 의존성 고려 필요 |
| 통합 벤치마크(F1+mAP+지연) | SLA 충족 여부와 품질 저하를 동시에 의사결정(배포 승인 게이트) | 평균 지연시간만 보고 꼬리 지연(p95)이나 정확도 붕괴를 놓치는 실수 → 품질+속도+RSS 단일 리포트 | 합성 입력·오프라인 벤치마크는 네트워크 직렬화·동시 트래픽 경합을 포함하지 않으므로 Ch.06 부하 테스트 필요 |

---

## 2. 하위 디렉터리 구성

| 레벨 | 경로 | 핵심 주제 | 산출물 리포트 |
| :--- | :--- | :--- | :--- |
| 입문 | [`L1_intro/README.md`](./L1_intro/README.md) | 동적 배치 ONNX 추출, 정합성 검증, ORT EP 추론 | `ch05_export_to_onnx_parity`, `ch05_onnxruntime_infer` |
| 실전 | [`L2_practice/README.md`](./L2_practice/README.md) | PyTorch vs ORT 벤치마크, F1+mAP+지연 통합 리포트 | `ch05_inference_benchmark_suite`, `ch05_unified_metrics_report` |

---

## 3. 참고 문서

- 이론 및 실습 가이드: [`../../docs/ch05_onnx_trt_benchmark.md`](../../docs/ch05_onnx_trt_benchmark.md)
