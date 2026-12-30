"""Ch02 Beginner: 오프라인 활성값 FP32 -> INT8 Symmetric 양자화/역양자화 & SQNR 측정."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from shared.env_config import print_report, seed_everything
from shared.lecture_data import load_calibration_batches


def sqnr_db(orig: np.ndarray, recon: np.ndarray) -> float:
    signal_power = float(np.sum(orig.astype(np.float64) ** 2))
    noise_power = float(np.sum((orig.astype(np.float64) - recon.astype(np.float64)) ** 2))
    if noise_power < 1e-18:
        return 99.0
    return float(10.0 * np.log10(signal_power / noise_power))


def run_beginner() -> dict:
    seed_everything(42)
    calib = load_calibration_batches()
    x = calib["act_normal"].astype(np.float32)
    scale = max(float(np.max(np.abs(x))) / 127.0, 1e-8)
    q = np.clip(np.round(x / scale), -127, 127).astype(np.int8)
    x_deq = q.astype(np.float32) * scale

    return {
        "mode": "beginner",
        "data_source": "data/calib/activation_batches.npz",
        "scale": round(scale, 6),
        "sqnr_db": round(sqnr_db(x, x_deq), 2),
        "max_abs_err": round(float(np.max(np.abs(x - x_deq))), 6),
    }


if __name__ == "__main__":
    print_report("Ch02 Beginner Report", run_beginner())
