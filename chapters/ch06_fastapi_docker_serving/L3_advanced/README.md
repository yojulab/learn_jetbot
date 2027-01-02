# Ch 06 / L3_advanced — 드리프트 감지 및 저신뢰도 샘플 로깅

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch06_fastapi_docker_serving.md](../../../docs/ch06_fastapi_docker_serving.md)

예측 최대 확률(`confidence`)이 임계값 미만인 요청을 감지해 `drift_flagged: true`를 반환하고,
재학습/모니터링 분석을 위해 `OUTPUT_DIR/drift_samples.jsonl`에 자동 기록합니다.

## 1. 드리프트 로깅 흐름

```mermaid
flowchart LR
    REQ["POST /predict\n(features: 3072 floats)"] --> INF["TinyDefectCNN 추론"]
    INF --> CHK{"confidence < 0.65?"}
    CHK -- "Yes" --> LOG["drift_samples.jsonl Append"]
    CHK -- "No" --> RESP["JSON Response"]
    LOG --> RESP
```

## 2. 스크립트 목록

> **L3 단계 필요 이유 (L2 대비)**: 서버가 빠르고 안정적이어도(L2) 현장 입력 분포가 바뀌면 조용히 오판이 누적되므로, 저신뢰도 샘플을 자동 감지·적재하는 운영 감시 루프를 추가합니다.

| 파일 | 설명 (사용 이유 · 한계와 보완) | 실행 명령 |
| :--- | :--- | :--- |
| [`drift_alert_middleware.py`](./drift_alert_middleware.py) | 저신뢰도 샘플 JSONL 로깅 포함 서빙 API — 분포 변화 조기 탐지(단, 알림·라벨링·자동 재학습 파이프라인은 추가 연계 필요) | `python chapters/ch06_fastapi_docker_serving/L3_advanced/drift_alert_middleware.py --dry-run` |

상위 챕터로 돌아가기: [`../README.md`](../README.md)
