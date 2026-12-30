"""Ch03 pytest 검증."""

import importlib

from shared.lecture_data import OUTPUT_DIR


def test_ch03_beginner_and_expert() -> None:
    beginner = importlib.import_module("chapters.ch03_modern_distillation_ptq_qat.01_beginner")
    expert = importlib.import_module("chapters.ch03_modern_distillation_ptq_qat.02_expert")

    b_res = beginner.run_beginner()
    assert isinstance(b_res, dict)
    assert b_res["improved"] is True

    e_res = expert.run_expert()
    assert isinstance(e_res, dict)
    assert e_res["kd"]["total_loss"] > 0.0
    assert e_res["pareto_backbone"]["recommended"]["latency_ms"] <= 10.0
    assert len(e_res["pareto_backbone"]["frontier_names"]) >= 2
    assert e_res["qat_ste"]["loss_end"] < e_res["qat_ste"]["loss_start"]
    assert e_res["mixed_precision"]["plan"]["stem_conv"] == "FP16"
    assert e_res["mixed_precision"]["plan"]["block1_dw"] == "INT8"
    assert 8.0 < e_res["mixed_precision"]["avg_bitwidth"] < 16.0
    assert (OUTPUT_DIR / "ch03_quant_allocation.json").exists()
