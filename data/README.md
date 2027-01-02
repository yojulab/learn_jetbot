# 데이터 가이드 (`data/`)

> 상위 허브: [루트 README.md](../README.md) | 공통 모듈: [shared/README.md](../shared/README.md)

모든 최적화·경량화·ONNX·서빙 실습은 `shared/dummy_model.py`의 `make_opt_dataset()`으로 결정론적 합성 데이터를 즉시 생성해 외부 다운로드 없이 실행됩니다.

---

## 1. 데이터 흐름

```mermaid
flowchart LR
    M["shared/dummy_model.py"] --> T["Ch01-05 학습·벤치마크"]
    M --> S["Ch06 FastAPI 추론 요청"]
```

### 왜 결정론적 합성 데이터를 사용하는가?

- **사용 이유 & 실무 예시**: 외부 대용량 데이터셋 다운로드·라이선스·네트워크 장애 없이 CI/CD, 강의실, 개인 노트북 어디서나 동일한 입력 텐서로 최적화 전후 지연시간·오차·API 응답을 즉시 재현합니다.
- **이전 한계 → 해결점**: 데이터 전처리 편차나 다운로드 실패 때문에 최적화 실습이 시작조차 못 하는 문제를 `make_opt_dataset()` 결정론적 생성으로 해결했습니다.
- **남은 한계(주의)**: 합성 데이터는 실제 제조 현장의 조명 변화·노이즈·클래스 불균형·장기 드리프트를 완전히 모사하지 못하므로, 실무 배포 전에는 실제 검증셋으로 정확도/F1/Calibration과 드리프트 임계값을 재보정해야 합니다.

---

## 2. 데이터 및 산출물 위치

| 항목 | 위치 | 설명 |
| :--- | :--- | :--- |
| 합성 학습 데이터 | `shared.dummy_model.make_opt_dataset` | 4클래스 `3x32x32` 제조 이미지 텐서 |
| 벤치마크/서빙 산출물 | `output/` (`.gitignore` 제외) | Markdown/JSON 리포트, ONNX, MLflow DB, 드리프트 JSONL |
