# Ch 06 / L1_intro — FastAPI Hello Inference

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch06_fastapi_docker_serving.md](../../../docs/ch06_fastapi_docker_serving.md)

Pydantic 스키마 검증과 `GET /health`, `POST /predict` 엔드포인트를 갖춘 최소 추론 API 예제입니다.

## 1. 요청-응답 흐름

```mermaid
flowchart LR
    REQ["POST /predict\n(values: float[])"] --> SM["Softmax 계산"]
    SM --> RES["JSON Response\n(predicted_class, probabilities)"]
```

## 2. 스크립트 목록

> **L1 단계 필요 이유**: ONNX·부하·드리프트 미들웨어를 한꺼번에 다루기 전에 `/health`·`/predict` REST 계약과 입력 검증(Pydantic)의 최소 동작 원리를 먼저 익힙니다.

| 파일 | 설명 (사용 이유 · 한계와 보완) | 실행 명령 |
| :--- | :--- | :--- |
| [`01_fastapi_hello_infer.py`](./01_fastapi_hello_infer.py) | `TestClient` 스모크 및 `--serve` 기동 지원 최소 API — 500 대신 422 스키마 방어(단, 실모델 세션·지연 헤더 미포함) | `python chapters/ch06_fastapi_docker_serving/L1_intro/01_fastapi_hello_infer.py --dry-run` |

상위 챕터로 돌아가기: [`../README.md`](../README.md)
