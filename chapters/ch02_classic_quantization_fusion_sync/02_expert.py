"""Ch02 Expert: FP16/INT8 양자화(SQNR), Conv/Linear+BN 융합 등가 검증 및 동기 큐잉 지연."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
from pydantic import BaseModel, Field

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import OUTPUT_DIR, load_calibration_batches, load_model_weights, load_serving_arrivals


class QuantFusionConfig(BaseModel):
    eps: float = Field(default=1e-5, gt=0.0)
    seed: int = Field(default=42)


def sqnr_db(orig: np.ndarray, recon: np.ndarray) -> float:
    sig = float(np.sum(orig.astype(np.float64) ** 2))
    noi = float(np.sum((orig.astype(np.float64) - recon.astype(np.float64)) ** 2))
    return float(10.0 * np.log10(sig / max(noi, 1e-18)))


def quant_fp16(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float16).astype(np.float32)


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


def fuse_conv_bn(
    weight: np.ndarray,
    bias: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Conv2d(O, I, Kh, Kw) + BatchNorm을 단일 커널/편향으로 융합합니다."""
    inv_std = 1.0 / np.sqrt(var + eps)
    factor = gamma * inv_std
    w_fused = weight * factor[:, None, None, None]
    b_fused = (bias - mean) * factor + beta
    return w_fused, b_fused


def _conv2d_valid(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    n, _, h, wi = x.shape
    oc, _, kh, kw = w.shape
    oh, ow = h - kh + 1, wi - kw + 1
    out = np.zeros((n, oc, oh, ow), dtype=np.float64)
    for r in range(oh):
        for c in range(ow):
            patch = x[:, :, r : r + kh, c : c + kw]
            out[:, :, r, c] = np.tensordot(patch, w, axes=([1, 2, 3], [1, 2, 3])) + b
    return out


def simulate_sync_queue(arrivals_ms: list[float], service_time_ms: float) -> dict[str, float]:
    """단일 동기 워커의 대기열 지연 누적을 실제 도착 타임스탬프 기반으로 시뮬레이션합니다."""
    latencies: list[float] = []
    finish_time = 0.0
    for arrival in arrivals_ms:
        start = max(arrival, finish_time)
        finish_time = start + service_time_ms
        latencies.append(finish_time - arrival)
    return {
        "num_requests": len(arrivals_ms),
        "first_latency_ms": round(latencies[0], 2),
        "last_latency_ms": round(latencies[-1], 2),
        "mean_latency_ms": round(float(np.mean(latencies)), 2),
        "buildup_ratio": round(latencies[-1] / max(1e-6, latencies[0]), 2),
    }


def run_expert(config: QuantFusionConfig | None = None) -> dict:
    cfg = config or QuantFusionConfig()
    seed_everything(cfg.seed)

    weights = load_model_weights()
    calib = load_calibration_batches()
    workload = load_serving_arrivals()

    with measure_latency("ch02_quant_fusion_sync") as timer:
        # 1) FP32 -> FP16 / INT8 Symmetric / INT8 Affine SQNR 비교
        x_relu = calib["act_relu"].astype(np.float32)
        x_fp16 = quant_fp16(x_relu)
        x_sym, sym_scale = quant_symmetric_int8(x_relu)
        x_aff, aff_scale, aff_zp = quant_affine_int8(x_relu)

        # 2) Linear + BN 융합 수학적 등가 검증
        x_lin = weights["sample_lin_x"] if "sample_lin_x" in weights else calib["sample_lin_x"]
        w_l, b_l = weights["lin_w"], weights["lin_b"]
        gl, bl, ml, vl = (
            weights["lin_bn_gamma"],
            weights["lin_bn_beta"],
            weights["lin_bn_mean"],
            weights["lin_bn_var"],
        )
        y_lin = x_lin @ w_l.T + b_l
        y_lin_sep = gl * (y_lin - ml) / np.sqrt(vl + cfg.eps) + bl
        w_lf, b_lf = fuse_linear_bn(w_l, b_l, gl, bl, ml, vl, eps=cfg.eps)
        y_lin_fused = x_lin @ w_lf.T + b_lf
        lin_fusion_err = float(np.max(np.abs(y_lin_sep - y_lin_fused)))

        # 3) Conv2d + BN 융합 수학적 등가 검증
        x_conv = calib["sample_conv_x"]
        w_c, b_c = weights["conv_w"], weights["conv_b"]
        gc, bc, mc, vc = (
            weights["conv_bn_gamma"],
            weights["conv_bn_beta"],
            weights["conv_bn_mean"],
            weights["conv_bn_var"],
        )
        y_conv = _conv2d_valid(x_conv, w_c, b_c)
        y_conv_sep = gc[None, :, None, None] * (y_conv - mc[None, :, None, None]) / np.sqrt(
            vc[None, :, None, None] + cfg.eps
        ) + bc[None, :, None, None]
        w_cf, b_cf = fuse_conv_bn(w_c, b_c, gc, bc, mc, vc, eps=cfg.eps)
        y_conv_fused = _conv2d_valid(x_conv, w_cf, b_cf)
        conv_fusion_err = float(np.max(np.abs(y_conv_sep - y_conv_fused)))

        # 4) 동기 단일 요청 큐잉 지연 누적 (serving_arrivals.json)
        arrivals_ms = [float(r["arrival_ms"]) for r in workload["requests"]]
        queue_stats = simulate_sync_queue(arrivals_ms, float(workload["service_time_ms"]))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "ch02_quant_fusion.json"
    result = {
        "mode": "expert",
        "data_sources": [
            "data/models/conv_mlp_weights.npz",
            "data/calib/activation_batches.npz",
            "data/workloads/serving_arrivals.json",
        ],
        "fp16_sqnr_db": round(sqnr_db(x_relu, x_fp16), 2),
        "symmetric_sqnr_db": round(sqnr_db(x_relu, x_sym), 2),
        "affine_sqnr_db": round(sqnr_db(x_relu, x_aff), 2),
        "symmetric_scale": round(sym_scale, 6),
        "affine_scale": round(aff_scale, 6),
        "affine_zero_point": aff_zp,
        "fusion_max_abs_error": lin_fusion_err,
        "conv_bn_fusion_max_abs_error": conv_fusion_err,
        "sync_queue": queue_stats,
        "output_path": str(out_path.relative_to(_REPO_ROOT)),
        "elapsed_ms": timer["elapsed_ms"],
    }
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print_report("Ch02 Expert Report", run_expert())
