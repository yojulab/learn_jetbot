"""저신뢰도(Drift 의심) 샘플 자동 JSONL 로깅 미들웨어 포함 FastAPI 서빙 예제."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from shared.benchmark_utils import save_benchmark_report
from shared.config import OUTPUT_DIR, set_seed
from shared.dummy_model import TinyDefectCNN

EXPECTED_FEATURES = 3 * 32 * 32
DRIFT_LOG_PATH = OUTPUT_DIR / "drift_samples.jsonl"
CONFIDENCE_THRESHOLD = 0.65


class DriftPredictRequest(BaseModel):
    features: list[float] = Field(..., description="3x32x32(3072) flatten 입력 특성 벡터")


class DriftPredictResponse(BaseModel):
    predicted_class: int
    confidence: float
    drift_flagged: bool


def _init_model() -> TinyDefectCNN:
    set_seed(42)
    return TinyDefectCNN().eval().cpu()


_MODEL = _init_model()


def log_drift_sample(
    pred_class: int,
    confidence: float,
    features_summary: dict[str, float],
    log_path: Path = DRIFT_LOG_PATH,
) -> None:
    """저신뢰도 예측 샘플 메타데이터를 JSONL 파일에 append 합니다."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "predicted_class": pred_class,
        "confidence": confidence,
        "threshold": CONFIDENCE_THRESHOLD,
        "features_summary": features_summary,
    }
    with log_path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(record, ensure_ascii=False) + "\n")


app = FastAPI(title="Book 4 Drift Alert Serving API", version="1.0.0")


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "drift_log_path": str(DRIFT_LOG_PATH),
    }


@app.post("/predict", response_model=DriftPredictResponse)
def predict(payload: DriftPredictRequest) -> DriftPredictResponse:
    """예측 신뢰도가 임계값 미만이면 drift_samples.jsonl에 기록합니다."""
    if len(payload.features) != EXPECTED_FEATURES:
        raise HTTPException(
            status_code=422,
            detail=f"Expected {EXPECTED_FEATURES} features, got {len(payload.features)}",
        )
    arr = np.asarray(payload.features, dtype=np.float32)
    tensor = torch.from_numpy(arr.reshape(1, 3, 32, 32))
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = _MODEL(tensor)
        probs = torch.softmax(logits, dim=1)[0].numpy()
    _elapsed_ms = (time.perf_counter() - t0) * 1000.0

    pred_cls = int(np.argmax(probs))
    confidence = round(float(probs[pred_cls]), 6)
    drift_flagged = bool(confidence < CONFIDENCE_THRESHOLD)
    if drift_flagged:
        log_drift_sample(
            pred_class=pred_cls,
            confidence=confidence,
            features_summary={
                "mean": round(float(np.mean(arr)), 6),
                "std": round(float(np.std(arr)), 6),
                "min": round(float(np.min(arr)), 6),
                "max": round(float(np.max(arr)), 6),
            },
        )
    return DriftPredictResponse(
        predicted_class=pred_cls,
        confidence=confidence,
        drift_flagged=drift_flagged,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Drift Alert Middleware FastAPI Server")
    parser.add_argument("--dry-run", action="store_true", help="TestClient 기반 스모크 검증")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="바인드 호스트")
    parser.add_argument("--port", type=int, default=8001, help="바인드 포트")
    parser.add_argument("--serve", action="store_true", help="실제 uvicorn 서버 기동")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.serve and not args.dry_run:
        import uvicorn

        uvicorn.run(app, host=args.host, port=args.port)
        return

    with TestClient(app) as client:
        h = client.get("/health")
        r = client.post("/predict", json={"features": [0.0] * EXPECTED_FEATURES})
    body = r.json()
    rows = [
        {
            "endpoint": "/health",
            "status_code": h.status_code,
            "confidence": "-",
            "drift_flagged": "-",
        },
        {
            "endpoint": "/predict",
            "status_code": r.status_code,
            "confidence": body.get("confidence"),
            "drift_flagged": body.get("drift_flagged"),
        },
    ]
    save_benchmark_report("ch06_drift_alert_smoke", rows, OUTPUT_DIR / "ch06")
    print(f"Drift response: {body}, log_path={DRIFT_LOG_PATH}")


if __name__ == "__main__":
    main()
