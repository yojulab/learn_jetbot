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

> **L2 단계 필요 이유 (L1 대비)**: 최소 API(L1)는 실제 ONNX 세션 수명 관리와 동시 트래픽 병목 검증이 빠져 있어, `lifespan` 1회 로드 서버와 비동기 부하 테스트를 분리 구축합니다.

| 파일 | 설명 (사용 이유 · 한계와 보완) | 실행 명령 |
| :--- | :--- | :--- |
| [`onnx_fastapi_server.py`](./onnx_fastapi_server.py) | `3*32*32` features 입력 ONNX 추론 서버 — 순수 추론시간 `X-Inference-Ms` 계측(단, 동적 배치·인증은 별도 추가) | `python chapters/ch06_fastapi_docker_serving/L2_practice/onnx_fastapi_server.py --dry-run` |
| [`load_test_client.py`](./load_test_client.py) | 동시성 제어 p50/p95/p99 및 RPS 측정 — 타임아웃 병목 사전 발견(단, 인프로세스 모드는 네트워크 지연 제외) | `python chapters/ch06_fastapi_docker_serving/L2_practice/load_test_client.py --dry-run` |

상위 챕터로 돌아가기: [`../README.md`](../README.md)
