"""httpx 비동기 동시 부하 테스트 클라이언트 (p50/p95/p99 지연시간 및 RPS 측정)."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import httpx
import numpy as np

from shared.benchmark_utils import save_benchmark_report
from shared.config import OUTPUT_DIR

SERVER_SCRIPT = Path(__file__).resolve().parent / "onnx_fastapi_server.py"
EXPECTED_FEATURES = 3 * 32 * 32


def _load_server_module():
    spec = importlib.util.spec_from_file_location("onnx_fastapi_server_local", SERVER_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load server module: {SERVER_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["onnx_fastapi_server_local"] = mod
    spec.loader.exec_module(mod)
    return mod


async def _send_one(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    endpoint: str,
    payload: dict[str, object],
) -> tuple[bool, float]:
    async with semaphore:
        t0 = time.perf_counter()
        resp = await client.post(endpoint, json=payload)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return resp.status_code == 200, elapsed_ms


async def run_load_test(
    url: str | None,
    total_requests: int,
    concurrency: int,
    in_process: bool,
) -> dict[str, object]:
    payload = {"features": [0.1] * EXPECTED_FEATURES}
    semaphore = asyncio.Semaphore(max(1, concurrency))

    if in_process or not url:
        srv_mod = _load_server_module()
        srv_mod.ensure_session()
        transport = httpx.ASGITransport(app=srv_mod.app)
        base_url = "http://inprocess"
        mode = "asgi_inprocess"
    else:
        transport = None
        base_url = url.rstrip("/")
        mode = f"http({base_url})"

    t_start = time.perf_counter()
    async with httpx.AsyncClient(
        transport=transport,
        base_url=base_url,
        timeout=30.0,
    ) as client:
        tasks = [
            _send_one(client, semaphore, "/predict", payload)
            for _ in range(total_requests)
        ]
        results = await asyncio.gather(*tasks)
    wall_sec = max(time.perf_counter() - t_start, 1e-6)

    ok_count = sum(1 for ok, _ in results if ok)
    latencies = np.asarray([ms for _, ms in results], dtype=np.float64)
    return {
        "mode": mode,
        "requests": total_requests,
        "concurrency": concurrency,
        "success_rate_pct": round(100.0 * ok_count / max(total_requests, 1), 2),
        "p50_ms": round(float(np.percentile(latencies, 50)), 3),
        "p95_ms": round(float(np.percentile(latencies, 95)), 3),
        "p99_ms": round(float(np.percentile(latencies, 99)), 3),
        "rps": round(ok_count / wall_sec, 2),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Async httpx load test client for ONNX FastAPI")
    parser.add_argument("--dry-run", action="store_true", help="ASGITransport 인프로세스 부하 테스트")
    parser.add_argument("--url", type=str, default=None, help="대상 서버 URL (생략 시 인프로세스)")
    parser.add_argument("--requests", type=int, default=20, help="총 요청 수")
    parser.add_argument("--concurrency", type=int, default=4, help="동시성 수준")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    in_process = args.dry_run or args.url is None
    n_req = 12 if args.dry_run else args.requests
    conc = 4 if args.dry_run else args.concurrency

    row = asyncio.run(
        run_load_test(
            url=args.url,
            total_requests=n_req,
            concurrency=conc,
            in_process=in_process,
        )
    )
    save_benchmark_report("ch06_load_test_report", [row], OUTPUT_DIR / "ch06")
    print(f"Load test completed: {row}")


if __name__ == "__main__":
    main()
