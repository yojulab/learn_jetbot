"""Ch01 pytest 검증."""

import importlib

from shared.lecture_data import OUTPUT_DIR


def test_ch01_beginner_and_expert() -> None:
    beginner = importlib.import_module("chapters.ch01_classic_profiling_pruning_svd.01_beginner")
    expert = importlib.import_module("chapters.ch01_classic_profiling_pruning_svd.02_expert")

    b_res = beginner.run_beginner()
    assert isinstance(b_res, dict)
    assert 0.45 <= b_res["l1_sparsity"] <= 0.55
    assert b_res["svd_rel_error"] < b_res["l1_rel_error"]

    e_res = expert.run_expert()
    assert isinstance(e_res, dict)
    assert e_res["profiles"][0]["bottleneck"] == "memory_bound"
    assert e_res["profiles"][1]["bottleneck"] == "compute_bound"
    assert e_res["distributed_comm"]["ddp_comm_ms"] < e_res["distributed_comm"]["dp_comm_ms"]
    assert e_res["operator_fusion_pass"]["ops_after"] < e_res["operator_fusion_pass"]["ops_before"]
    assert e_res["linear_scaled_lr"] == 0.004
    assert e_res["truncated_svd"]["param_saving"] > 0.5
    assert e_res["truncated_svd"]["rel_error"] < e_res["structured_channel"]["rel_error"]
    assert (OUTPUT_DIR / "ch01_profiling.json").exists()
