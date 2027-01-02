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

---

## 2. 데이터 및 산출물 위치

| 항목 | 위치 | 설명 |
| :--- | :--- | :--- |
| 합성 학습 데이터 | `shared.dummy_model.make_opt_dataset` | 4클래스 `3x32x32` 제조 이미지 텐서 |
| 벤치마크/서빙 산출물 | `output/` (`.gitignore` 제외) | Markdown/JSON 리포트, ONNX, MLflow DB, 드리프트 JSONL |
