"""Ch04 Beginner: 동적 배치 축 검증 및 마이크로 배치 처리 데모."""

from __future__ import annotations

import numpy as np

from shared.env_config import print_report, seed_everything


def validate_dynamic_batch(x: np.ndarray, expected_dim: int, max_batch: int = 8) -> None:
    if x.ndim != 2 or x.shape[1] != expected_dim or not (1 <= x.shape[0] <= max_batch):
        raise ValueError(f"Invalid shape {x.shape}; expected (1..{max_batch}, {expected_dim})")


def run_beginner() -> dict:
    seed_everything(42)
    w = np.random.randn(64, 16).astype(np.float32)
    single_x = np.random.randn(1, 64).astype(np.float32)
    batch_x = np.random.randn(6, 64).astype(np.float32)

    validate_dynamic_batch(single_x, expected_dim=64, max_batch=8)
    validate_dynamic_batch(batch_x, expected_dim=64, max_batch=8)

    y1 = single_x @ w
    yb = batch_x @ w

    return {
        "mode": "beginner",
        "single_output_shape": list(y1.shape),
        "batch_output_shape": list(yb.shape),
        "dynamic_axis_valid": True,
    }


if __name__ == "__main__":
    print_report("Ch04 Beginner Report", run_beginner())
