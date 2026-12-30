"""Ch02 pytest 검증."""

import importlib

from shared.lecture_data import OUTPUT_DIR


def test_ch02_beginner_and_expert() -> None:
    beginner = importlib.import_module("chapters.ch02_classic_quantization_fusion_sync.01_beginner")
    expert = importlib.import_module("chapters.ch02_classic_quantization_fusion_sync.02_expert")

    b_res = beginner.run_beginner()
    assert isinstance(b_res, dict)
    assert b_res["sqnr_db"] >= 30.0

    e_res = expert.run_expert()
    assert isinstance(e_res, dict)
    assert e_res["fp16_sqnr_db"] > e_res["affine_sqnr_db"] > e_res["symmetric_sqnr_db"]
    assert e_res["fusion_max_abs_error"] < 1e-10
    assert e_res["conv_bn_fusion_max_abs_error"] < 1e-10
    assert e_res["sync_queue"]["last_latency_ms"] > e_res["sync_queue"]["first_latency_ms"]
    assert (OUTPUT_DIR / "ch02_quant_fusion.json").exists()
