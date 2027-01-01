# Ch 06 가이드: FastAPI · Docker 서빙 및 모니터링

이 문서는 **Book 4(`learn_optimization_mlops`) Chapter 6**의 FastAPI 추론 API 설계,
ONNX Runtime 통합 서빙, 비동기 부하 테스트 및 드리프트 로깅 구현을 안내합니다.

## 엔드포인트 및 서빙 흐름

```mermaid
flowchart LR
    U["Client / Load Test"] --> API1["01_fastapi_hello_infer.py\n(values -> probabilities)"]
    U --> API2["onnx_fastapi_server.py\n(features -> X-Inference-Ms)"]
    U --> API3["drift_alert_middleware.py\n(features -> drift_flagged)"]
    API3 --> J["output/drift_samples.jsonl"]
```

## API 계약 요약

| 스크립트 | 엔드포인트 | 요청 JSON | 주요 응답 / 헤더 |
| :--- | :--- | :--- | :--- |
| [`01_fastapi_hello_infer.py`](../chapters/ch06_fastapi_docker_serving/L1_intro/01_fastapi_hello_infer.py) | `GET /health`, `POST /predict` | `{"values": [float, ...]}` | `predicted_class`, `probabilities` |
| [`onnx_fastapi_server.py`](../chapters/ch06_fastapi_docker_serving/L2_practice/onnx_fastapi_server.py) | `GET /health`, `POST /predict` | `{"features": [float, ...]}` (3072) | `predicted_class`, `X-Inference-Ms` |
| [`load_test_client.py`](../chapters/ch06_fastapi_docker_serving/L2_practice/load_test_client.py) | In-process ASGI / HTTP | `{"features": [float, ...]}` | `p50_ms`, `p95_ms`, `p99_ms`, `rps` |
| [`drift_alert_middleware.py`](../chapters/ch06_fastapi_docker_serving/L3_advanced/drift_alert_middleware.py) | `GET /health`, `POST /predict` | `{"features": [float, ...]}` (3072) | `predicted_class`, `confidence`, `drift_flagged` |

## 재현 실행

```bash
python chapters/ch06_fastapi_docker_serving/L1_intro/01_fastapi_hello_infer.py --dry-run
python chapters/ch06_fastapi_docker_serving/L2_practice/onnx_fastapi_server.py --dry-run
python chapters/ch06_fastapi_docker_serving/L2_practice/load_test_client.py --dry-run
python chapters/ch06_fastapi_docker_serving/L3_advanced/drift_alert_middleware.py --dry-run
```
