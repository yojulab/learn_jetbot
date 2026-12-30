"""Ch01 Expert: Roofline 병목 프로파일러, 선형 LR 스케일링, 프루닝 & Truncated SVD 비교."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, Field

from shared.env_config import measure_latency, print_report, seed_everything


class CompressionConfig(BaseModel):
    base_batch: int = Field(default=32, ge=1)
    scaled_batch: int = Field(default=128, ge=1)
    base_lr: float = Field(default=1e-3, gt=0.0)
    ridge_point_flops_per_byte: float = Field(default=50.0, gt=0.0)
    unstructured_ratio: float = Field(default=0.5, gt=0.0, lt=1.0)
    structured_keep_ratio: float = Field(default=0.5, gt=0.0, lt=1.0)
    svd_rank: int = Field(default=12, ge=1)
    seed: int = Field(default=42)


@dataclass
class LayerProfile:
    name: str
    macs: int
    bytes_moved: int
    arithmetic_intensity: float
    bottleneck: str


def profile_linear_layer(
    name: str,
    batch: int,
    in_dim: int,
    out_dim: int,
    dtype_bytes: int,
    ridge_point: float,
) -> LayerProfile:
    macs = batch * in_dim * out_dim
    flops = 2 * macs
    bytes_moved = (batch * in_dim + in_dim * out_dim + batch * out_dim) * dtype_bytes
    ai = flops / max(1, bytes_moved)
    bottleneck = "compute_bound" if ai >= ridge_point else "memory_bound"
    return LayerProfile(name, macs, bytes_moved, round(ai, 2), bottleneck)


def run_expert(config: CompressionConfig | None = None) -> dict:
    cfg = config or CompressionConfig()
    seed_everything(cfg.seed)

    with measure_latency("ch01_profiling_pruning_svd") as timer:
        # 1) Roofline 병목 프로파일링
        layers = [
            profile_linear_layer("mem_bound_fc_b1", 1, 512, 512, 4, cfg.ridge_point_flops_per_byte),
            profile_linear_layer("compute_bound_fc_b256", 256, 512, 512, 4, cfg.ridge_point_flops_per_byte),
        ]

        # 2) 선형 LR 스케일링 규칙
        scaled_lr = cfg.base_lr * (cfg.scaled_batch / cfg.base_batch)

        # 3) 저랭크 성분을 가진 가중치 행렬 압축 비교
        m, n, true_rank = 64, 64, 10
        w = np.random.randn(m, true_rank) @ np.random.randn(true_rank, n) + 0.08 * np.random.randn(m, n)
        w_norm = float(np.linalg.norm(w))

        # 비구조적 L1 프루닝
        l1_thresh = np.quantile(np.abs(w), cfg.unstructured_ratio)
        w_l1 = np.where(np.abs(w) >= l1_thresh, w, 0.0)
        l1_err = float(np.linalg.norm(w - w_l1) / w_norm)
        l1_sparsity = float(np.mean(w_l1 == 0.0))

        # 구조적 채널(행) L2 노름 프루닝
        row_norms = np.linalg.norm(w, axis=1)
        keep_k = max(1, int(m * cfg.structured_keep_ratio))
        keep_idx = np.argsort(row_norms)[-keep_k:]
        w_struct = np.zeros_like(w)
        w_struct[keep_idx, :] = w[keep_idx, :]
        struct_err = float(np.linalg.norm(w - w_struct) / w_norm)
        struct_param_saving = 1.0 - keep_k / m

        # Truncated SVD
        u, s, vt = np.linalg.svd(w, full_matrices=False)
        k = min(cfg.svd_rank, len(s))
        w_svd = (u[:, :k] * s[:k]) @ vt[:k, :]
        svd_err = float(np.linalg.norm(w - w_svd) / w_norm)
        svd_param_saving = 1.0 - (k * (m + n)) / (m * n)

    return {
        "mode": "expert",
        "profiles": [p.__dict__ for p in layers],
        "linear_scaled_lr": round(scaled_lr, 6),
        "unstructured_l1": {"sparsity": round(l1_sparsity, 4), "rel_error": round(l1_err, 4)},
        "structured_channel": {"param_saving": round(struct_param_saving, 4), "rel_error": round(struct_err, 4)},
        "truncated_svd": {"rank": k, "param_saving": round(svd_param_saving, 4), "rel_error": round(svd_err, 4)},
        "elapsed_ms": timer["elapsed_ms"],
    }


if __name__ == "__main__":
    print_report("Ch01 Expert Report", run_expert())
