"""Ch01 Beginner: 비구조적 L1 프루닝과 Truncated SVD 압축 기초."""

from __future__ import annotations

import numpy as np

from shared.env_config import print_report, seed_everything


def run_beginner() -> dict:
    seed_everything(42)
    m, n, rank = 32, 32, 8
    u_true = np.random.randn(m, rank)
    v_true = np.random.randn(rank, n)
    w = u_true @ v_true + 0.05 * np.random.randn(m, n)

    # 1) 비구조적 L1 프루닝 (하위 50% 제거)
    thresh = np.quantile(np.abs(w), 0.5)
    w_pruned = np.where(np.abs(w) >= thresh, w, 0.0)
    sparsity = float(np.mean(w_pruned == 0.0))
    prune_err = float(np.linalg.norm(w - w_pruned) / np.linalg.norm(w))

    # 2) Truncated SVD
    u, s, vt = np.linalg.svd(w, full_matrices=False)
    w_svd = (u[:, :rank] * s[:rank]) @ vt[:rank, :]
    svd_params = rank * (m + n)
    svd_compression = 1.0 - svd_params / (m * n)
    svd_err = float(np.linalg.norm(w - w_svd) / np.linalg.norm(w))

    return {
        "mode": "beginner",
        "l1_sparsity": round(sparsity, 4),
        "l1_rel_error": round(prune_err, 4),
        "svd_compression_ratio": round(svd_compression, 4),
        "svd_rel_error": round(svd_err, 4),
    }


if __name__ == "__main__":
    print_report("Ch01 Beginner Report", run_beginner())
