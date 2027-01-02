# Ch 06 가이드: FastAPI · Docker 서빙 및 모니터링

이 문서는 **`learn_optimization_mlops` Chapter 6**의 FastAPI 추론 API 설계,
ONNX Runtime 통합 서빙, 비동기 부하 테스트 및 드리프트 로깅 구현을 안내합니다.

## 기술 사용 이유 · 실무 업무 예시 · 한계와 보완

| 기술/기능 | 사용 이유 & 실무 업무 예시 | 이전 한계 → 본 기술 해결점 | 부족한 점(한계) & 보완 방향 |
| :--- | :--- | :--- | :--- |
| FastAPI 추론 API | MES·웹·모바일 시스템에서 실시간 호출 가능한 모델 서비스화 | 수동 스크립트 실행·비정형 입력 500 오류 → `/health`·`/predict` 계약과 Pydantic 422 검증 | 단일 동기 API만으론 인증·배치 처리·오토스케일링 부족 |
| `lifespan` ONNX 서빙 | 순수 모델 추론 지연과 네트워크 지연을 분리 계측(SLA 관리) | 요청마다 모델 로드·지연 원인 불명 → 세션 1회 로드 + `X-Inference-Ms` 응답 헤더 | 고트래픽 환경엔 멀티 워커·Dynamic Batching·Docker 경량 이미지 필요 |
| `httpx` 부하 테스트 | 운영 배포 전 동시 요청 처리량(RPS) 및 꼬리 지연(p95/p99) 검증 | 단건 테스트 통과 후 실트래픽 타임아웃 → 비동기 동시성 부하 리포트 자동 생성 | 인프로세스(ASGI)는 TCP·TLS 지연 제외 → 스테이징 HTTP 실부하 병행 |
| 드리프트 감지 미들웨어 | 조명 변화·신규 불량 등 입력 분포 이상 조기 포착(실시간 관제) | 라벨 없는 운영에서 조용한 성능 하락 방치 → 저신뢰도 예측 감지 및 JSONL 자동 적재 | 임계값 오탐/미탐 주의; 알림·라벨링·자동 재학습 파이프라인 추가 연계 필요 |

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
