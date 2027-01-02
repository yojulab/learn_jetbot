# Ch 06. FastAPI · Docker 서빙 및 드리프트 모니터링

> 상위 허브: [chapters/README.md](../README.md) | 상세 교안: [docs/ch06_fastapi_docker_serving.md](../../docs/ch06_fastapi_docker_serving.md)

최소 추론 API(`01_fastapi_hello_infer.py`)에서 시작해 lifespan 자동 모델 추출 ONNX 서빙 서버,
`httpx` 비동기 동시 부하 테스트 클라이언트, 저신뢰도 드리프트 샘플 JSONL 로깅 미들웨어까지 단계별로 구성합니다.

---

## 1. 서빙 아키텍처

```mermaid
flowchart LR
    C["Client / load_test_client.py\n(httpx Async)"] --> H["L1_intro: Hello API\n(/health, /predict)"]
    C --> S["L2_practice: ONNX FastAPI\n(lifespan + X-Inference-Ms)"]
    C --> D["L3_advanced: Drift Middleware\n(confidence < threshold)"]
    D --> L["output/drift_samples.jsonl"]
```

---

## 2. 하위 디렉터리 구성

| 레벨 | 경로 | 핵심 주제 | 주요 엔드포인트 / 기능 |
| :--- | :--- | :--- | :--- |
| 입문 | [`L1_intro/README.md`](./L1_intro/README.md) | 최소 FastAPI 추론 API | `GET /health`, `POST /predict` (`values`) |
| 실전 | [`L2_practice/README.md`](./L2_practice/README.md) | ONNX FastAPI 서버 및 부하 테스트 | `X-Inference-Ms` 헤더, `ASGITransport` 동시 부하 측정 |
| 심화 | [`L3_advanced/README.md`](./L3_advanced/README.md) | 드리프트 의심 저신뢰도 로깅 | `drift_flagged`, `output/drift_samples.jsonl` |

---

## 3. 참고 문서

- 이론 및 실습 가이드: [`../../docs/ch06_fastapi_docker_serving.md`](../../docs/ch06_fastapi_docker_serving.md)
