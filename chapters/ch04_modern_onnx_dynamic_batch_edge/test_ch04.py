"""Ch04 pytest 검증 (FastAPI + asyncio Dynamic Batching TestClient 검증 포함)."""

import importlib

from fastapi.testclient import TestClient

from shared.lecture_data import OUTPUT_DIR, load_calibration_batches, load_model_weights


def test_ch04_beginner_and_expert() -> None:
    beginner = importlib.import_module("chapters.ch04_modern_onnx_dynamic_batch_edge.01_beginner")
    expert = importlib.import_module("chapters.ch04_modern_onnx_dynamic_batch_edge.02_expert")

    b_res = beginner.run_beginner()
    assert isinstance(b_res, dict)
    assert b_res["dynamic_axis_valid"] is True
    assert b_res["batch_output_shape"] == [6, 16]

    e_res = expert.run_expert()
    assert isinstance(e_res, dict)
    assert e_res["ir_dynamic_axis_valid"] is True
    assert e_res["invalid_batch_blocked"] is True
    assert e_res["within_vram_budget"] is True
    assert e_res["completed_requests"] == 20
    assert e_res["avg_batch_size"] > 1.0
    lat = e_res["latency_ms"]
    assert lat["p50"] <= lat["p95"] <= lat["p99"]
    assert (OUTPUT_DIR / "ch04_edge_benchmark.json").exists()

    # FastAPI + asyncio Dynamic Batching TestClient 검증
    weights = load_model_weights()
    calib = load_calibration_batches()
    cfg = expert.EdgeServingConfig(max_batch_size=4, max_latency_ms=10.0)
    adapter = expert.DynamicBatchRuntimeAdapter(weights["edge_w"], weights["edge_b"], max_batch_size=4)
    app = expert.create_dynamic_batch_app(adapter, cfg)
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        r = client.post("/infer", json={"features": calib["edge_inputs"][0].tolist()})
        assert r.status_code == 200
        assert r.json()["dim"] == 32

        bad = client.post("/infer", json={"features": [1.0, 2.0]})
        assert bad.status_code == 422
