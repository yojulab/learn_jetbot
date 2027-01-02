# %% [markdown]
# # 01. FastAPI Hello Inference (최소 추론 API 서버)
#
# `GET /health` 헬스 체크와 `POST /predict` 엔드포인트를 제공하는
# 최소 FastAPI 추론 서버 예제입니다.

# %%
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from shared.benchmark_utils import save_benchmark_report
from shared.config import OUTPUT_DIR

# %% [markdown]
# ## Pydantic 스키마 및 FastAPI 앱 정의


# %%
class PredictRequest(BaseModel):
    """추론 요청 스키마: 최소 1개 이상의 실수 값을 담은 리스트를 검증합니다."""

    values: list[float] = Field(..., min_length=1, description="입력 실수 벡터")


class PredictResponse(BaseModel):
    """추론 응답 스키마: 최대 확률 클래스 인덱스와 정규화된 확률 분포를 반환합니다."""

    predicted_class: int
    probabilities: list[float]


def softmax(x: np.ndarray) -> np.ndarray:
    """오버플로 방지를 위해 최댓값을 뺀 뒤 수치 안정 Softmax 확률을 계산합니다."""
    shifted = x - np.max(x)
    exp_val = np.exp(shifted)
    return exp_val / np.sum(exp_val)


app = FastAPI(title="Hello Inference API", version="1.0.0")


@app.get("/health")
def health() -> dict[str, str]:
    """서비스 생존 상태를 반환합니다."""
    # 컨테이너 오케스트레이션(Docker/K8s)의 liveness/readiness 프로브용 엔드포인트
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    """입력 벡터를 Softmax 확률 분포로 변환해 최대 확률 클래스를 반환합니다."""
    arr = np.asarray(payload.values, dtype=np.float32)
    probs = softmax(arr)
    pred_cls = int(np.argmax(probs))
    return PredictResponse(
        predicted_class=pred_cls,
        probabilities=[round(float(p), 6) for p in probs],
    )


# %% [markdown]
# ## 실행 진입점 (`--dry-run` 및 로컬 스모크 검증 지원)


# %%
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FastAPI Hello Inference Server")
    parser.add_argument("--dry-run", action="store_true", help="TestClient 기반 스모크 검증 실행")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="바인드 호스트")
    parser.add_argument("--port", type=int, default=8000, help="바인드 포트")
    parser.add_argument("--serve", action="store_true", help="실제 uvicorn 서버 기동")
    return parser.parse_known_args()[0]


def main() -> None:
    args = parse_args()
    if args.serve and not args.dry_run:
        import uvicorn

        uvicorn.run(app, host=args.host, port=args.port)
        return

    with TestClient(app) as client:
        h_resp = client.get("/health")
        p_resp = client.post("/predict", json={"values": [0.1, 0.2, 0.3, 0.4]})
    body = p_resp.json()
    rows = [
        {
            "endpoint": "/health",
            "status_code": h_resp.status_code,
            "result": h_resp.json().get("status", ""),
        },
        {
            "endpoint": "/predict",
            "status_code": p_resp.status_code,
            "result": f"class={body['predicted_class']}",
        },
    ]
    save_benchmark_report("ch06_hello_infer_smoke", rows, OUTPUT_DIR / "ch06")
    print(f"Predict response: {body}")


if __name__ == "__main__":
    main()
