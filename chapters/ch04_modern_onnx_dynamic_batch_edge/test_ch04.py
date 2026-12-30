"""Ch04 pytest 검증."""

import importlib


def test_ch04_beginner_and_expert() -> None:
    beginner = importlib.import_module("chapters.ch04_modern_onnx_dynamic_batch_edge.01_beginner")
    expert = importlib.import_module("chapters.ch04_modern_onnx_dynamic_batch_edge.02_expert")

    b_res = beginner.run_beginner()
    assert isinstance(b_res, dict)
    assert b_res["dynamic_axis_valid"] is True
    assert b_res["batch_output_shape"] == [6, 16]

    e_res = expert.run_expert()
    assert isinstance(e_res, dict)
    assert e_res["invalid_batch_blocked"] is True
    assert e_res["within_vram_budget"] is True
    assert e_res["completed_requests"] == 20
    assert e_res["avg_batch_size"] > 1.0
    lat = e_res["latency_ms"]
    assert lat["p50"] <= lat["p95"] <= lat["p99"]
