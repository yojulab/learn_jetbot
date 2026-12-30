"""Ch04 Expert: ONNX/TRT 호환 동적 배치 어댑터, asyncio Dynamic Batching & 엣지 벤치마크."""

from __future__ import annotations

import asyncio
import time

import numpy as np
from pydantic import BaseModel, Field

from shared.env_config import print_report, seed_everything


class EdgeServingConfig(BaseModel):
    in_dim: int = Field(default=64, ge=8)
    out_dim: int = Field(default=32, ge=4)
    max_batch_size: int = Field(default=4, ge=1, le=32)
    max_latency_ms: float = Field(default=15.0, gt=0.0)
    num_requests: int = Field(default=20, ge=4, le=200)
    vram_budget_mb: float = Field(default=256.0, gt=1.0)
    dtype_bytes: int = Field(default=2, ge=1, le=4)  # FP16=2
    seed: int = Field(default=42)


class DynamicBatchRuntimeAdapter:
    """ONNXRuntime / TensorRT 호환 동적 배치 축 검증 런타임 어댑터."""

    def __init__(self, weights: np.ndarray, bias: np.ndarray, max_batch_size: int) -> None:
        self.weights = weights
        self.bias = bias
        self.in_dim = weights.shape[1]
        self.max_batch_size = max_batch_size

    def validate_input(self, x: np.ndarray) -> None:
        if x.ndim != 2:
            raise ValueError(f"Expected 2D tensor [B, D], got ndim={x.ndim}")
        if x.shape[1] != self.in_dim:
            raise ValueError(f"Feature dim mismatch: got {x.shape[1]}, expected {self.in_dim}")
        if x.shape[0] < 1 or x.shape[0] > self.max_batch_size:
            raise ValueError(f"Batch size {x.shape[0]} outside [1, {self.max_batch_size}]")

    def run(self, x: np.ndarray) -> np.ndarray:
        self.validate_input(x)
        return x @ self.weights.T + self.bias


async def run_dynamic_batching(adapter: DynamicBatchRuntimeAdapter, cfg: EdgeServingConfig) -> dict:
    """asyncio 큐 기반 Dynamic Batching 엔진을 실행하고 p50/p95/p99/RPS를 계측합니다."""
    queue: asyncio.Queue[tuple[np.ndarray, asyncio.Future[np.ndarray], float]] = asyncio.Queue()
    batch_sizes: list[int] = []
    latencies_ms: list[float] = []
    stop_event = asyncio.Event()

    async def batch_worker() -> None:
        while not (stop_event.is_set() and queue.empty()):
            try:
                first_item = await asyncio.wait_for(queue.get(), timeout=cfg.max_latency_ms / 1000.0)
            except asyncio.TimeoutError:
                continue

            batch = [first_item]
            deadline = time.perf_counter() + (cfg.max_latency_ms / 1000.0)
            while len(batch) < cfg.max_batch_size:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(queue.get(), timeout=remaining))
                except asyncio.TimeoutError:
                    break

            xs = np.vstack([b[0] for b in batch])
            batch_sizes.append(len(batch))
            await asyncio.sleep(0.002)  # simulated device execution overhead
            ys = adapter.run(xs)
            now = time.perf_counter()
            for idx, (_, fut, t_start) in enumerate(batch):
                latencies_ms.append((now - t_start) * 1000.0)
                if not fut.done():
                    fut.set_result(ys[idx : idx + 1])

    worker_task = asyncio.create_task(batch_worker())
    loop = asyncio.get_running_loop()
    t0 = time.perf_counter()

    async def send_request(i: int) -> np.ndarray:
        await asyncio.sleep((i % 3) * 0.001)
        fut: asyncio.Future[np.ndarray] = loop.create_future()
        sample = np.random.randn(1, cfg.in_dim).astype(np.float32)
        await queue.put((sample, fut, time.perf_counter()))
        return await fut

    results = await asyncio.gather(*(send_request(i) for i in range(cfg.num_requests)))
    total_sec = max(1e-6, time.perf_counter() - t0)
    stop_event.set()
    await worker_task

    lat_arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "completed_requests": len(results),
        "num_batches": len(batch_sizes),
        "avg_batch_size": round(float(np.mean(batch_sizes)), 2),
        "throughput_rps": round(cfg.num_requests / total_sec, 2),
        "latency_ms": {
            "p50": round(float(np.percentile(lat_arr, 50)), 2),
            "p95": round(float(np.percentile(lat_arr, 95)), 2),
            "p99": round(float(np.percentile(lat_arr, 99)), 2),
        },
    }


def estimate_vram_mb(cfg: EdgeServingConfig) -> float:
    weight_bytes = (cfg.out_dim * cfg.in_dim + cfg.out_dim) * cfg.dtype_bytes
    act_bytes = cfg.max_batch_size * (cfg.in_dim + cfg.out_dim) * cfg.dtype_bytes * 4
    runtime_overhead_mb = 12.0
    return round(runtime_overhead_mb + (weight_bytes + act_bytes) / (1024 ** 2), 4)


def run_expert(config: EdgeServingConfig | None = None) -> dict:
    cfg = config or EdgeServingConfig()
    seed_everything(cfg.seed)

    weights = np.random.randn(cfg.out_dim, cfg.in_dim).astype(np.float32)
    bias = np.random.randn(cfg.out_dim).astype(np.float32)
    adapter = DynamicBatchRuntimeAdapter(weights, bias, max_batch_size=cfg.max_batch_size)

    # 잘못된 배치 크기 차단 테스트 (에러 핸들링 검증)
    invalid_blocked = False
    try:
        adapter.run(np.zeros((cfg.max_batch_size + 1, cfg.in_dim), dtype=np.float32))
    except ValueError:
        invalid_blocked = True

    bench = asyncio.run(run_dynamic_batching(adapter, cfg))
    est_vram = estimate_vram_mb(cfg)

    return {
        "mode": "expert",
        "invalid_batch_blocked": invalid_blocked,
        "estimated_vram_mb": est_vram,
        "within_vram_budget": bool(est_vram <= cfg.vram_budget_mb),
        **bench,
    }


if __name__ == "__main__":
    print_report("Ch04 Expert Report", run_expert())
