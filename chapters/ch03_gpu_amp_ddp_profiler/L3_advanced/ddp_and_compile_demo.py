"""Ch03 L3: DDP 표준 보일러플레이트 및 torch.compile 안전 폴백 성능 비교."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from shared.benchmark_utils import measure_latency, save_benchmark_report
from shared.config import OUTPUT_DIR, get_device, set_seed
from shared.dummy_model import TinyResNetClassifier


def ddp_setup_boilerplate() -> tuple[int, int, int, bool]:
    """`torchrun` 환경 변수가 있을 때만 DDP 프로세스 그룹을 초기화합니다."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, init_method="env://")
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank, True
    return 0, 1, 0, False


def wrap_with_ddp_if_active(model: nn.Module, ddp_active: bool, local_rank: int) -> nn.Module:
    if not ddp_active:
        return model
    if torch.cuda.is_available():
        return DDP(model, device_ids=[local_rank])
    return DDP(model)


def benchmark_eager_vs_compile(
    device: torch.device,
    batch_size: int,
    dry_run: bool,
) -> list[dict[str, object]]:
    set_seed(42)
    eager_model = TinyResNetClassifier(in_channels=3, num_classes=4, channels=32).to(device).eval()
    x = torch.randn(batch_size, 3, 64, 64, device=device)

    warmup = 1 if dry_run else 3
    runs = 3 if dry_run else 12
    rows: list[dict[str, object]] = []

    with torch.no_grad():
        eager_stats = measure_latency(lambda: eager_model(x), warmup=warmup, runs=runs)
    rows.append({"mode": "Eager (Baseline)", "status": "ok", "device": device.type, **eager_stats})

    if dry_run:
        rows.append(
            {
                "mode": "torch.compile (skipped dry-run)",
                "status": "fallback-eager",
                "device": device.type,
                **eager_stats,
            }
        )
        return rows

    try:
        if not hasattr(torch, "compile"):
            raise RuntimeError("torch.compile is not available in this PyTorch version")
        compiled_model = torch.compile(eager_model)
        with torch.no_grad():
            compile_stats = measure_latency(lambda: compiled_model(x), warmup=1, runs=runs)
        rows.append(
            {
                "mode": "torch.compile (default)",
                "status": "ok",
                "device": device.type,
                **compile_stats,
            }
        )
    except Exception as exc:
        print(f"[INFO] torch.compile fallback to eager: {exc}")
        rows.append(
            {
                "mode": "torch.compile (fallback)",
                "status": f"fallback:{type(exc).__name__}",
                "device": device.type,
                **eager_stats,
            }
        )

    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DDP 보일러플레이트 및 torch.compile 비교")
    parser.add_argument("--dry-run", action="store_true", help="컴파일 생략 경량 스모크 실행")
    parser.add_argument("--batch-size", type=int, default=4, help="추론 배치 크기")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device("auto")
    rank, world_size, local_rank, ddp_active = ddp_setup_boilerplate()
    print(f"DDP status: active={ddp_active}, rank={rank}/{world_size}, local_rank={local_rank}")

    try:
        # DDP 래핑 시그니처 검증용 인스턴스(활성화 시에만 통신)
        _ = wrap_with_ddp_if_active(
            TinyResNetClassifier(in_channels=3, num_classes=4, channels=16).to(device),
            ddp_active=ddp_active,
            local_rank=local_rank,
        )
        rows = benchmark_eager_vs_compile(device=device, batch_size=args.batch_size, dry_run=args.dry_run)
        if rank == 0:
            save_benchmark_report("ch03_ddp_and_compile_compare", rows, OUTPUT_DIR / "ch03")
    finally:
        if ddp_active and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
