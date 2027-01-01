"""learn_jetbot 강의 실습용 결정론적(seed=42) 오프라인 최적화 자산 생성 및 로더.

실행:
    python -m shared.lecture_data
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = DATA_DIR / "outputs"
MODELS_DIR = DATA_DIR / "models"
CALIB_DIR = DATA_DIR / "calib"
WORKLOADS_DIR = DATA_DIR / "workloads"

MODEL_WEIGHTS_PATH = MODELS_DIR / "conv_mlp_weights.npz"
CALIB_BATCHES_PATH = CALIB_DIR / "activation_batches.npz"
SERVING_ARRIVALS_PATH = WORKLOADS_DIR / "serving_arrivals.json"


def _generate_model_weights(seed: int = 42) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    # Low-rank FC weight for pruning / SVD experiments
    m, n, true_rank = 64, 64, 10
    u_true = rng.normal(0.0, 1.0, (m, true_rank)).astype(np.float32)
    v_true = rng.normal(0.0, 1.0, (true_rank, n)).astype(np.float32)
    fc_lowrank_w = u_true @ v_true + 0.08 * rng.normal(0.0, 1.0, (m, n)).astype(np.float32)

    # Conv (16, 8, 3, 3) + BN (16) + Linear (16, 32) + BN (16)
    conv_w = rng.normal(0.0, 0.25, (16, 8, 3, 3)).astype(np.float64)
    conv_b = rng.normal(0.0, 0.05, (16,)).astype(np.float64)
    conv_bn_gamma = rng.uniform(0.6, 1.8, (16,)).astype(np.float64)
    conv_bn_beta = rng.normal(0.0, 0.1, (16,)).astype(np.float64)
    conv_bn_mean = rng.normal(0.0, 0.2, (16,)).astype(np.float64)
    conv_bn_var = rng.uniform(0.3, 1.8, (16,)).astype(np.float64)

    lin_w = rng.normal(0.0, 0.2, (16, 32)).astype(np.float64)
    lin_b = rng.normal(0.0, 0.05, (16,)).astype(np.float64)
    lin_bn_gamma = rng.uniform(0.5, 2.0, (16,)).astype(np.float64)
    lin_bn_beta = rng.normal(0.0, 0.1, (16,)).astype(np.float64)
    lin_bn_mean = rng.normal(0.0, 0.2, (16,)).astype(np.float64)
    lin_bn_var = rng.uniform(0.2, 2.0, (16,)).astype(np.float64)

    # Edge serving projection weights (out=32, in=64)
    edge_w = rng.normal(0.0, 0.15, (32, 64)).astype(np.float32)
    edge_b = rng.normal(0.0, 0.05, (32,)).astype(np.float32)

    # Teacher / Student logits and intermediate features for KD
    teacher_logits = rng.normal(0.0, 2.5, (16, 6)).astype(np.float64)
    student_init_logits = teacher_logits * 0.25 + rng.normal(0.0, 1.0, (16, 6)).astype(np.float64)
    student_aligned_logits = teacher_logits * 0.92 + 0.04
    teacher_features = rng.normal(0.0, 1.0, (16, 12)).astype(np.float64)
    student_features = teacher_features + rng.normal(0.0, 0.45, (16, 12)).astype(np.float64)

    # Sample weight vector for STE QAT
    qat_w = rng.normal(0.0, 1.0, (64,)).astype(np.float64)
    qat_target = qat_w + rng.normal(0.0, 0.3, (64,)).astype(np.float64)

    return {
        "fc_lowrank_w": fc_lowrank_w,
        "conv_w": conv_w,
        "conv_b": conv_b,
        "conv_bn_gamma": conv_bn_gamma,
        "conv_bn_beta": conv_bn_beta,
        "conv_bn_mean": conv_bn_mean,
        "conv_bn_var": conv_bn_var,
        "lin_w": lin_w,
        "lin_b": lin_b,
        "lin_bn_gamma": lin_bn_gamma,
        "lin_bn_beta": lin_bn_beta,
        "lin_bn_mean": lin_bn_mean,
        "lin_bn_var": lin_bn_var,
        "edge_w": edge_w,
        "edge_b": edge_b,
        "teacher_logits": teacher_logits,
        "student_init_logits": student_init_logits,
        "student_aligned_logits": student_aligned_logits,
        "teacher_features": teacher_features,
        "student_features": student_features,
        "qat_w": qat_w,
        "qat_target": qat_target,
        "seed": np.array([seed], dtype=np.int32),
    }


def _generate_calibration_batches(seed: int = 42) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed + 10)
    # Normal symmetric activations for FP32->INT8 beginner demo
    act_normal = rng.normal(0.0, 1.5, (1024,)).astype(np.float32)
    # ReLU asymmetric activations
    act_relu = np.maximum(0.0, rng.normal(0.5, 1.2, (2048,))).astype(np.float32)
    # Calibration tensor with outlier channels (64 x 64 = 4096)
    act_outliers = rng.normal(0.0, 1.0, (64, 64)).astype(np.float32)
    act_outliers[:, 3] = act_outliers[:, 3] * 1.5
    act_outliers[:10, 7] = 28.0  # extreme positive outlier channel
    act_outliers[10:14, 15] = -24.0  # extreme negative outlier channel

    # Sample inputs for Conv/Linear fusion verification
    sample_conv_x = rng.normal(0.0, 1.0, (4, 8, 12, 12)).astype(np.float64)
    sample_lin_x = rng.normal(0.0, 1.0, (8, 32)).astype(np.float64)
    # Sample edge requests (24 x 64)
    edge_inputs = rng.normal(0.0, 1.0, (24, 64)).astype(np.float32)

    return {
        "act_normal": act_normal,
        "act_relu": act_relu,
        "act_outliers": act_outliers,
        "sample_conv_x": sample_conv_x,
        "sample_lin_x": sample_lin_x,
        "edge_inputs": edge_inputs,
        "seed": np.array([seed], dtype=np.int32),
    }


def _generate_serving_workload(seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed + 20)
    num_requests = 20
    # Poisson inter-arrival times (mean 6 ms -> bursty arrival)
    inter_arrivals = rng.exponential(scale=6.0, size=num_requests)
    timestamps = np.cumsum(inter_arrivals)
    requests = [
        {
            "request_id": f"req-{i:03d}",
            "arrival_ms": round(float(timestamps[i]), 3),
            "input_dim": 64,
            "priority": "high" if i % 5 == 0 else "normal",
        }
        for i in range(num_requests)
    ]

    layer_sensitivities = {
        "stem_conv": 0.28,
        "block1_dw": 0.06,
        "block2_pw": 0.09,
        "block3_res": 0.12,
        "head_fc": 0.31,
    }

    backbone_candidates = [
        {"name": "resnet50_fp32", "latency_ms": 28.5, "accuracy": 0.768, "params_m": 25.6},
        {"name": "resnet18_fp16", "latency_ms": 9.4, "accuracy": 0.712, "params_m": 11.7},
        {"name": "mobilenet_v3_small", "latency_ms": 4.2, "accuracy": 0.678, "params_m": 2.5},
        {"name": "efficientnet_b0_int8", "latency_ms": 6.1, "accuracy": 0.742, "params_m": 5.3},
        {"name": "shufflenet_v2_x1", "latency_ms": 4.8, "accuracy": 0.672, "params_m": 2.3},
        {"name": "convnext_tiny_fp16", "latency_ms": 14.2, "accuracy": 0.781, "params_m": 28.6},
    ]

    return {
        "seed": seed,
        "service_time_ms": 22.0,
        "sync_inter_arrival_ms": 10.0,
        "requests": requests,
        "layer_sensitivities": layer_sensitivities,
        "backbone_candidates": backbone_candidates,
    }


def ensure_lecture_data(force: bool = False, seed: int = 42) -> dict[str, Path]:
    """data/ 디렉터리에 결정론적 강의 실습 자산을 생성(또는 확인)합니다."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    WORKLOADS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if force or not MODEL_WEIGHTS_PATH.exists():
        np.savez_compressed(MODEL_WEIGHTS_PATH, **_generate_model_weights(seed=seed))

    if force or not CALIB_BATCHES_PATH.exists():
        np.savez_compressed(CALIB_BATCHES_PATH, **_generate_calibration_batches(seed=seed))

    if force or not SERVING_ARRIVALS_PATH.exists():
        SERVING_ARRIVALS_PATH.write_text(
            json.dumps(_generate_serving_workload(seed=seed), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return {
        "conv_mlp_weights": MODEL_WEIGHTS_PATH,
        "activation_batches": CALIB_BATCHES_PATH,
        "serving_arrivals": SERVING_ARRIVALS_PATH,
    }


def load_model_weights() -> dict[str, np.ndarray]:
    """conv_mlp_weights.npz 데이터를 로드합니다."""
    ensure_lecture_data()
    with np.load(MODEL_WEIGHTS_PATH) as data:
        return {k: data[k] for k in data.files}


def load_calibration_batches() -> dict[str, np.ndarray]:
    """activation_batches.npz 데이터를 로드합니다."""
    ensure_lecture_data()
    with np.load(CALIB_BATCHES_PATH) as data:
        return {k: data[k] for k in data.files}


def load_serving_arrivals() -> dict[str, Any]:
    """serving_arrivals.json 데이터를 로드합니다."""
    ensure_lecture_data()
    return json.loads(SERVING_ARRIVALS_PATH.read_text(encoding="utf-8"))


def main() -> None:
    paths = ensure_lecture_data(force=True, seed=42)
    summary = {k: {"path": str(v.relative_to(REPO_ROOT)), "bytes": v.stat().st_size} for k, v in paths.items()}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
