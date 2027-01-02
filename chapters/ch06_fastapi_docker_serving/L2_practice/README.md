# Ch 06 / L2_practice — ONNX FastAPI 서버 및 비동기 부하 테스트

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch06_fastapi_docker_serving.md](../../../docs/ch06_fastapi_docker_serving.md)

`lifespan` 훅에서 ONNX 모델이 없으면 자동 추출하고 추론 시간(`X-Inference-Ms`)을 응답 헤더로 반환하는 서버와,
`httpx.ASGITransport` 인프로세스 모드를 지원하는 비동기 부하 테스트 클라이언트를 제공합니다.

## 1. 테스트 흐름

```mermaid
flowchart LR
    LT["load_test_client.py\n(httpx + asyncio.Semaphore)"] --> SRV["onnx_fastapi_server.py\n(lifespan + ORT Session)"]
    SRV --> HDR["X-Inference-Ms Header"]
    LT --> RPT["output/ch06/\nch06_load_test_report"]
```

## 2. 스크립트 목록

| 파일 | 설명 | 실행 명령 |
| :--- | :--- | :--- |
| [`onnx_fastapi_server.py`](./onnx_fastapi_server.py) | `3*32*32` features 입력 ONNX 추론 서버 | `python chapters/ch06_fastapi_docker_serving/L2_practice/onnx_fastapi_server.py --dry-run` |
| [`load_test_client.py`](./load_test_client.py) | 동시성 제어 p50/p95/p99 및 RPS 측정 | `python chapters/ch06_fastapi_docker_serving/L2_practice/load_test_client.py --dry-run` |

상위 챕터로 돌아가기: [`../README.md`](../README.md)
