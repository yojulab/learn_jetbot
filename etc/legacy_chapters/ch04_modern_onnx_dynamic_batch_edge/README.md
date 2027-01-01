# Ch04. ONNX 동적 배치 IR, FastAPI+asyncio 동적 배칭 & 엣지 벤치마크

- **입력 자산**: `data/models/conv_mlp_weights.npz`, `data/calib/activation_batches.npz`, `data/workloads/serving_arrivals.json`
- **핵심 구현**: 동적 배치 축 IR 검증기, `FastAPI` + `asyncio` Dynamic Batching(`max_batch_size`, `max_latency_ms`) 엔드포인트(`TestClient` 검증), p50/p95/p99 지연·VRAM·QPS 리포트
- **산출물**: `data/outputs/ch04_edge_benchmark.json`

## 4가지 실행 모드

```bash
python -m shared.lecture_data
python chapters/ch04_modern_onnx_dynamic_batch_edge/01_beginner.py
python chapters/ch04_modern_onnx_dynamic_batch_edge/02_expert.py
pytest chapters/ch04_modern_onnx_dynamic_batch_edge -v
```
