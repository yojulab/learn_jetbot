"""Ch02 Expert: Symmetric/Affine INT8 양자화, Linear+BN 융합 등가 검증 및 동기 큐잉 지연."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from shared.env_config import measure_latency, print_report, seed_everything


class QuantFusionConfig(BaseModel):
    num_samples: int = Field(default=2048, ge=128)
    num_requests: int = Field(default=12, ge=3, le=100)
    inter_arrival_ms: float = Field(default=10.0, gt=0.0)
    service_time_ms: float = Field(default=25.0, gt=0.0)
    seed: int = Field(default=42)


def sqnr_db(orig: np.ndarray, recon: np.ndarray) -> float:
    sig = float(np.sum(orig.astype(np.float64) ** 2))
    noi = float(np.sum((orig.astype(np.float64) - recon.astype(np.float64)) ** 2))
    return float(10.0 * np.log10(sig / max(noi, 1e-18)))


def quant_symmetric_int8(x: np.ndarray) -> tuple[np.ndarray, float]:
    scale = max(float(np.max(np.abs(x))) / 127.0, 1e-8)
    q = np.clip(np.round(x / scale), -127, 127).astype(np.int8)
    return q.astype(np.float32) * scale, scale


def quant_affine_int8(x: np.ndarray) -> tuple[np.ndarray, float, int]:
    x_min, x_max = float(np.min(x)), float(np.max(x))
    scale = max((x_max - x_min) / 255.0, 1e-8)
    zp = int(np.clip(np.round(-128.0 - x_min / scale), -128, 127))
    q = np.clip(np.round(x / scale) + zp, -128, 127).astype(np.int8)
    return (q.astype(np.float32) - zp) * scale, scale, zp


def fuse_linear_bn(
    weight: np.ndarray,
    bias: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Linear(Wx + b) + BatchNorm을 단일 가중치·편향으로 융합합니다."""
    inv_std = 1.0 / np.sqrt(var + eps)
    factor = gamma * inv_std
    w_fused = weight * factor[:, None]
    b_fused = (bias - mean) * factor + beta
    return w_fused, b_fused


def simulate_sync_queue(num_requests: int, inter_arrival_ms: float, service_time_ms: float) -> dict[str, float]:
    """단일 동기 워커의 대기열 지연 누적을 시뮬레이션합니다."""
    latencies: list[float] = []
    finish_time = 0.0
    for i in range(num_requests):
        arrival = i * inter_arrival_ms
        start = max(arrival, finish_time)
        finish_time = start + service_time_ms
        latencies.append(finish_time - arrival)
    return {
        "first_latency_ms": round(latencies[0], 2),
        "last_latency_ms": round(latencies[-1], 2),
        "mean_latency_ms": round(float(np.mean(latencies)), 2),
        "buildup_ratio": round(latencies[-1] / max(1e-6, latencies[0]), 2),
    }


def run_expert(config: QuantFusionConfig | None = None) -> dict:
    cfg = config or QuantFusionConfig()
    seed_everything(cfg.seed)

    with measure_latency("ch02_quant_fusion_sync") as timer:
        # 1) ReLU 이후 비대칭 분포에서 Symmetric vs Affine SQNR 비교
        x_relu = np.maximum(0.0, np.random.normal(0.5, 1.2, size=(cfg.num_samples,))).astype(np.float32)
        x_sym, sym_scale = quant_symmetric_int8(x_relu)
        x_aff, aff_scale, aff_zp = quant_affine_int8(x_relu)

        # 2) Linear + BN 융합 수학적 등가 검증
        x_in = np.random.randn(8, 32).astype(np.float64)
        w = np.random.randn(16, 32).astype(np.float64)
        b = np.random.randn(16).astype(np.float64)
        gamma = np.random.uniform(0.5, 2.0, size=(16,))
        beta = np.random.randn(16)
        mean = np.random.randn(16)
        var = np.random.uniform(0.2, 2.0, size=(16,))

        y_lin = x_in @ w.T + b
        y_separate = gamma * (y_lin - mean) / np.sqrt(var + 1e-5) + beta
        w_fused, b_fused = fuse_linear_bn(w, b, gamma, beta, mean, var, eps=1e-5)
        y_fused = x_in @ w_fused.T + b_fused
        fusion_max_err = float(np.max(np.abs(y_separate - y_fused)))

        # 3) 동기 단일 요청 큐잉 지연 누적
        queue_stats = simulate_sync_queue(cfg.num_requests, cfg.inter_arrival_ms, cfg.service_time_ms)

    return {
        "mode": "expert",
        "symmetric_sqnr_db": round(sqnr_db(x_relu, x_sym), 2),
        "affine_sqnr_db": round(sqnr_db(x_relu, x_aff), 2),
        "affine_zero_point": aff_zp,
        "fusion_max_abs_error": fusion_max_err,
        "sync_queue": queue_stats,
        "elapsed_ms": timer["elapsed_ms"],
    }


if __name__ == "__main__":
    print_report("Ch02 Expert Report", run_expert())
