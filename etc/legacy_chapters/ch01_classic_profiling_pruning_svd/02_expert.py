"""Ch01 Expert: Roofline 프로파일러, DP vs DDP 통신 비용, 연산자 융합 패스, 프루닝 & Truncated SVD."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
from pydantic import BaseModel, Field

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import OUTPUT_DIR, load_model_weights


class CompressionConfig(BaseModel):
    base_batch: int = Field(default=32, ge=1)
    scaled_batch: int = Field(default=128, ge=1)
    base_lr: float = Field(default=1e-3, gt=0.0)
    ridge_point_flops_per_byte: float = Field(default=50.0, gt=0.0)
    num_gpus: int = Field(default=4, ge=2, le=64)
    model_params_m: float = Field(default=25.6, gt=0.1)
    link_bw_gbps: float = Field(default=25.0, gt=0.1)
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


def compare_dp_vs_ddp(params_m: float, num_gpus: int, dtype_bytes: int = 4, bw_gbps: float = 25.0) -> dict:
    """DataParallel(Master Gather/Scatter) vs DDP(Ring-AllReduce) 스텝당 통신 비용 비교."""
    grad_mb = (params_m * 1e6 * dtype_bytes) / (1024 ** 2)
    # DP: GPU0 gathers (N-1) grads + broadcasts (N-1) updated weights = 2*(N-1)*M on single bottleneck link
    dp_root_mb = 2.0 * (num_gpus - 1) * grad_mb
    # DDP Ring-AllReduce: per-GPU traffic = 2*((N-1)/N)*M regardless of N scaling
    ddp_per_gpu_mb = 2.0 * ((num_gpus - 1) / num_gpus) * grad_mb
    bw_mb_per_ms = (bw_gbps * 1000.0) / (8.0 * 1024.0)  # Gbps -> MB/ms
    dp_comm_ms = dp_root_mb / max(1e-6, bw_mb_per_ms)
    ddp_comm_ms = ddp_per_gpu_mb / max(1e-6, bw_mb_per_ms)
    return {
        "num_gpus": num_gpus,
        "grad_size_mb": round(grad_mb, 2),
        "dp_root_traffic_mb": round(dp_root_mb, 2),
        "ddp_per_gpu_traffic_mb": round(ddp_per_gpu_mb, 2),
        "dp_comm_ms": round(dp_comm_ms, 3),
        "ddp_comm_ms": round(ddp_comm_ms, 3),
        "ddp_speedup_x": round(dp_comm_ms / max(1e-6, ddp_comm_ms), 2),
    }


def fuse_operator_graph(ops: list[str]) -> dict:
    """그래프 컴파일 패스 시뮬레이션: (Conv/Linear -> BN -> ReLU) 패턴을 단일 융합 노드로 축약."""
    fused: list[str] = []
    i = 0
    fusions = 0
    while i < len(ops):
        if i + 2 < len(ops) and ops[i] in {"Conv2d", "Linear"} and ops[i + 1] == "BatchNorm" and ops[i + 2] == "ReLU":
            fused.append(f"Fused_{ops[i]}_BN_ReLU")
            i += 3
            fusions += 1
        elif i + 1 < len(ops) and ops[i] in {"Conv2d", "Linear"} and ops[i + 1] == "BatchNorm":
            fused.append(f"Fused_{ops[i]}_BN")
            i += 2
            fusions += 1
        else:
            fused.append(ops[i])
            i += 1
    return {
        "ops_before": len(ops),
        "ops_after": len(fused),
        "fusions_applied": fusions,
        "kernel_launch_reduction_pct": round((1.0 - len(fused) / max(1, len(ops))) * 100.0, 2),
        "fused_graph": fused,
    }


def run_expert(config: CompressionConfig | None = None) -> dict:
    cfg = config or CompressionConfig()
    seed_everything(cfg.seed)
    weights = load_model_weights()
    w = weights["fc_lowrank_w"].astype(np.float64)
    m, n = w.shape
    w_norm = float(np.linalg.norm(w))

    with measure_latency("ch01_profiling_pruning_svd") as timer:
        # 1) Roofline 병목 프로파일링
        layers = [
            profile_linear_layer("mem_bound_fc_b1", 1, 512, 512, 4, cfg.ridge_point_flops_per_byte),
            profile_linear_layer("compute_bound_fc_b256", 256, 512, 512, 4, cfg.ridge_point_flops_per_byte),
        ]

        # 2) DP vs DDP 통신 비용 비교
        comm = compare_dp_vs_ddp(cfg.model_params_m, cfg.num_gpus, dtype_bytes=4, bw_gbps=cfg.link_bw_gbps)

        # 3) 그래프 연산자 융합 컴파일 패스
        graph_ops = ["Conv2d", "BatchNorm", "ReLU", "Conv2d", "BatchNorm", "ReLU", "MaxPool", "Linear", "BatchNorm"]
        fusion_pass = fuse_operator_graph(graph_ops)

        # 4) 선형 LR 스케일링 규칙
        scaled_lr = cfg.base_lr * (cfg.scaled_batch / cfg.base_batch)

        # 5) 비구조적 L1 프루닝
        l1_thresh = np.quantile(np.abs(w), cfg.unstructured_ratio)
        w_l1 = np.where(np.abs(w) >= l1_thresh, w, 0.0)
        l1_err = float(np.linalg.norm(w - w_l1) / w_norm)
        l1_sparsity = float(np.mean(w_l1 == 0.0))

        # 6) 구조적 채널(행) L2 노름 프루닝
        row_norms = np.linalg.norm(w, axis=1)
        keep_k = max(1, int(m * cfg.structured_keep_ratio))
        keep_idx = np.argsort(row_norms)[-keep_k:]
        w_struct = np.zeros_like(w)
        w_struct[keep_idx, :] = w[keep_idx, :]
        struct_err = float(np.linalg.norm(w - w_struct) / w_norm)
        struct_param_saving = 1.0 - keep_k / m

        # 7) Truncated SVD
        u, s, vt = np.linalg.svd(w, full_matrices=False)
        k = min(cfg.svd_rank, len(s))
        w_svd = (u[:, :k] * s[:k]) @ vt[:k, :]
        svd_err = float(np.linalg.norm(w - w_svd) / w_norm)
        svd_param_saving = 1.0 - (k * (m + n)) / (m * n)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "ch01_profiling.json"
    result = {
        "mode": "expert",
        "data_source": "data/models/conv_mlp_weights.npz",
        "profiles": [p.__dict__ for p in layers],
        "distributed_comm": comm,
        "operator_fusion_pass": fusion_pass,
        "linear_scaled_lr": round(scaled_lr, 6),
        "unstructured_l1": {"sparsity": round(l1_sparsity, 4), "rel_error": round(l1_err, 4)},
        "structured_channel": {"param_saving": round(struct_param_saving, 4), "rel_error": round(struct_err, 4)},
        "truncated_svd": {"rank": k, "param_saving": round(svd_param_saving, 4), "rel_error": round(svd_err, 4)},
        "output_path": str(out_path.relative_to(_REPO_ROOT)),
        "elapsed_ms": timer["elapsed_ms"],
    }
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print_report("Ch01 Expert Report", run_expert())
