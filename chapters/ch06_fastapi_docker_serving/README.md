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

### 왜 배우는가 · 현업 적용 예시 · 이전 한계와 해결

| 기법/기능 | 사용 이유 & 업무 예시 | 이전 방식의 한계 → 해결점 | 부족한 점(주의/보완) |
| :--- | :--- | :--- | :--- |
| FastAPI 최소 추론 API | 학습 모델을 타 서비스(MES/웹/앱)에서 호출 가능한 REST API로 노출 | 스크립트 수동 실행·비정형 입력 500 오류 → `/health`·`/predict` 계약과 Pydantic 자동 422 검증 | 단일 동기 추론 예제만으로는 대용량 모델 로딩·병목 계측·동시 트래픽 대응 불가 |
| lifespan ONNX 서버 & 헤더 계측 | 실서비스 지연시간과 순수 모델 추론 시간을 분리 측정(SLA 모니터링) | 요청마다 모델 로드·네트워크 지연 혼재 → `lifespan` 1회 세션 로드 + `X-Inference-Ms` 헤더 반환 | CPU 워커 수·배치 처리(Dynamic Batching)·인증/속도 제한(Rate Limit)은 프로덕션에서 별도 추가 필요 |
| `httpx` 비동기 부하 테스트 | 배포 전 동시 요청 처리량(RPS) 및 꼬리 지연(p95/p99) 검증 | 단건 테스트 통과 후 실제 트래픽에서 타임아웃 발생 → `ASGITransport`/HTTP 동시성 제어 리포트 | 인프로세스 모드는 실제 TCP·TLS·로드밸런서 오버헤드가 제외되므로 스테이징 HTTP 실부하 병행 권장 |
| 드리프트 감지 미들웨어 | 현장 조명·제품 변형 등 입력 분포 변화 조기 감지(실시간 외관 검사) | 정답 라벨 없는 운영 환경에서 조용한 성능 하락 방치 → 저신뢰도 예측 감지 및 JSONL 자동 적재 | 신뢰도 임계값(예: 0.65)은 오탐/미탐 위험이 있으며, 적재 이후 알림·라벨링·자동 재학습 연결은 추가 구축 필요 |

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
