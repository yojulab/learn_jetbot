"""ONNX Runtime 기반 FastAPI 추론 서버 (lifespan 자동 모델 추출 + X-Inference-Ms 헤더)."""

from __future__ import annotations

import argparse
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import onnxruntime as ort
import torch
from fastapi import FastAPI, HTTPException, Response
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from shared.benchmark_utils import export_onnx_compat, save_benchmark_report
from shared.config import OUTPUT_DIR, set_seed
from shared.dummy_model import TinyDefectCNN

# TinyDefectCNN의 입력 형상 (C=3, H=32, W=32)을 1차원으로 펼친 기대 특성 수
EXPECTED_FEATURES = 3 * 32 * 32
MODEL_PATH = OUTPUT_DIR / "ch06" / "serving_tiny_defect_cnn.onnx"


class ONNXPredictRequest(BaseModel):
    """ONNX 추론 요청 스키마: flatten된 3x32x32(3072) float 리스트."""

    features: list[float] = Field(..., description="3x32x32(3072) flatten 입력 특성 벡터")


class ONNXPredictResponse(BaseModel):
    """ONNX 추론 응답 스키마: 예측 클래스, 확률 분포, 순수 추론 시간(ms)."""

    predicted_class: int
    probabilities: list[float]
    inference_ms: float


# 서버 수명 동안 ONNX 세션을 1회만 생성해 모든 요청이 재사용하도록 모듈 전역에 캐시합니다.
_STATE: dict[str, object] = {"session": None, "input_name": None, "output_name": None}


def ensure_session(model_path: Path = MODEL_PATH) -> ort.InferenceSession:
    """ONNX 모델이 없으면 자동 추출한 뒤 ONNX Runtime CPU/CUDA 세션을 초기화합니다."""
    if _STATE["session"] is not None:
        return _STATE["session"]  # type: ignore[return-value]

    set_seed(42)
    # 사전 추출된 ONNX 파일이 없을 때도 바로 기동할 수 있도록 TinyDefectCNN을 자동 내보냅니다.
    if not model_path.exists():
        model = TinyDefectCNN().eval().cpu()
        dummy = torch.randn(1, 3, 32, 32)
        export_onnx_compat(model, dummy, model_path, dynamic_batch=True)

    available = ort.get_available_providers()
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in available
        else ["CPUExecutionProvider"]
    )
    # 모든 그래프 최적화(ORT_ENABLE_ALL)를 적용해 서빙 추론 지연을 최소화합니다.
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=providers)
    _STATE["session"] = session
    _STATE["input_name"] = session.get_inputs()[0].name
    _STATE["output_name"] = session.get_outputs()[0].name
    return session


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """FastAPI 기동 시점에 ONNX 세션을 미리 워밍업(lazy load 지연 제거)합니다."""
    ensure_session(MODEL_PATH)
    yield


app = FastAPI(title="ONNX FastAPI Server", version="1.0.0", lifespan=lifespan)


def softmax(logits: np.ndarray) -> np.ndarray:
    """수치 안정 Softmax로 로짓을 확률 분포로 변환합니다."""
    shifted = logits - np.max(logits)
    exp_val = np.exp(shifted)
    return exp_val / np.sum(exp_val)


@app.get("/health")
def health() -> dict[str, object]:
    """헬스 체크 및 활성 ONNX 모델 상태를 반환합니다."""
    return {
        "status": "ok",
        "model_loaded": _STATE["session"] is not None,
        "model_path": str(MODEL_PATH),
    }


@app.post("/predict", response_model=ONNXPredictResponse)
def predict(payload: ONNXPredictRequest, response: Response) -> ONNXPredictResponse:
    """3x32x32 입력 벡터로 ONNX 추론을 수행하고 X-Inference-Ms 헤더를 추가합니다."""
    # 모델 입력 형상 불일치를 422 Unprocessable Entity로 명확하게 차단합니다.
    if len(payload.features) != EXPECTED_FEATURES:
        raise HTTPException(
            status_code=422,
            detail=f"Expected {EXPECTED_FEATURES} features, got {len(payload.features)}",
        )
    session = ensure_session(MODEL_PATH)
    in_name = str(_STATE["input_name"])
    out_name = str(_STATE["output_name"])

    # (3072,) -> (batch=1, C=3, H=32, W=32) float32 텐서로 복원
    x = np.asarray(payload.features, dtype=np.float32).reshape(1, 3, 32, 32)
    t0 = time.perf_counter()
    logits = session.run([out_name], {in_name: x})[0][0]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    probs = softmax(logits)
    pred_cls = int(np.argmax(probs))
    # 네트워크/직렬화 시간을 제외한 순수 모델 추론 지연시간을 응답 헤더에 노출합니다.
    response.headers["X-Inference-Ms"] = f"{elapsed_ms:.3f}"
    return ONNXPredictResponse(
        predicted_class=pred_cls,
        probabilities=[round(float(p), 6) for p in probs],
        inference_ms=elapsed_ms,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ONNX FastAPI Inference Server")
    parser.add_argument("--dry-run", action="store_true", help="TestClient 기반 스모크 검증")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="바인드 호스트")
    parser.add_argument("--port", type=int, default=8000, help="바인드 포트")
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
        r = client.post("/predict", json={"features": [0.1] * EXPECTED_FEATURES})
    body = r.json()
    rows = [
        {
            "endpoint": "/health",
            "status_code": h.status_code,
            "inference_ms": "-",
            "detail": f"model_loaded={h.json().get('model_loaded')}",
        },
        {
            "endpoint": "/predict",
            "status_code": r.status_code,
            "inference_ms": r.headers.get("x-inference-ms", "-"),
            "detail": f"predicted_class={body.get('predicted_class')}",
        },
    ]
    save_benchmark_report("ch06_onnx_fastapi_smoke", rows, OUTPUT_DIR / "ch06")
    print(f"Predict header X-Inference-Ms={r.headers.get('x-inference-ms')}, body={body}")


if __name__ == "__main__":
    main()
