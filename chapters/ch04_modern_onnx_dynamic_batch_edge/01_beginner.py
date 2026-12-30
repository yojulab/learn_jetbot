"""Ch04 Beginner: 오프라인 가중치 기반 동적 배치 축 검증 및 마이크로 배치 처리 데모."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from shared.env_config import print_report, seed_everything
from shared.lecture_data import load_calibration_batches, load_model_weights


def validate_dynamic_batch(x: np.ndarray, expected_dim: int, max_batch: int = 8) -> None:
    if x.ndim != 2 or x.shape[1] != expected_dim or not (1 <= x.shape[0] <= max_batch):
        raise ValueError(f"Invalid shape {x.shape}; expected (1..{max_batch}, {expected_dim})")


def run_beginner() -> dict:
    seed_everything(42)
    weights = load_model_weights()
    calib = load_calibration_batches()
    w = weights["edge_w"][:16, :].T  # (64, 16)
    single_x = calib["edge_inputs"][:1]
    batch_x = calib["edge_inputs"][:6]

    validate_dynamic_batch(single_x, expected_dim=64, max_batch=8)
    validate_dynamic_batch(batch_x, expected_dim=64, max_batch=8)

    y1 = single_x @ w
    yb = batch_x @ w

    return {
        "mode": "beginner",
        "data_source": "data/models/conv_mlp_weights.npz",
        "single_output_shape": list(y1.shape),
        "batch_output_shape": list(yb.shape),
        "dynamic_axis_valid": True,
    }


if __name__ == "__main__":
    print_report("Ch04 Beginner Report", run_beginner())
