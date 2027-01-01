"""Ch03 L2: torch.profiler.profile 기반 CPU/GPU 병목 연산 진단 및 테이블 내보내기."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile

from shared.benchmark_utils import save_benchmark_report
from shared.config import OUTPUT_DIR, get_device, set_seed
from shared.dummy_model import TinyResNetClassifier


def run_profiler_diagnosis(device: torch.device, steps: int, batch_size: int) -> tuple[str, list[dict]]:
    set_seed(42)
    model = TinyResNetClassifier(in_channels=3, num_classes=4, channels=32).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(batch_size, 3, 64, 64, device=device)
    y = torch.randint(0, 4, (batch_size,), device=device)

    activities = [ProfilerActivity.CPU]
    sort_key = "cpu_time_total"
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
        sort_key = "cuda_time_total"

    with profile(activities=activities, record_shapes=True, profile_memory=True) as prof:
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            prof.step()

    table_txt = prof.key_averages().table(sort_by=sort_key, row_limit=12)
    top_events = sorted(
        prof.key_averages(),
        key=lambda e: getattr(e, "device_time_total", 0.0) if device.type == "cuda" else e.cpu_time_total,
        reverse=True,
    )[:8]

    rows: list[dict[str, object]] = []
    for evt in top_events:
        rows.append(
            {
                "operator": evt.key[:48],
                "calls": evt.count,
                "cpu_total_ms": round(evt.cpu_time_total / 1000.0, 3),
                "self_cpu_ms": round(evt.self_cpu_time_total / 1000.0, 3),
                "self_cpu_mem_kb": round(evt.self_cpu_memory_usage / 1024.0, 1),
            }
        )
    return table_txt, rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="torch.profiler 병목 연산 진단")
    parser.add_argument("--dry-run", action="store_true", help="경량 스모크 실행")
    parser.add_argument("--steps", type=int, default=4, help="프로파일링 스텝 수")
    parser.add_argument("--batch-size", type=int, default=8, help="배치 크기")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device("auto")
    steps = 2 if args.dry_run else args.steps
    batch_size = 4 if args.dry_run else args.batch_size

    table_txt, rows = run_profiler_diagnosis(device=device, steps=steps, batch_size=batch_size)
    out_dir = OUTPUT_DIR / "ch03"
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_path = out_dir / "ch03_profiler_table.txt"
    txt_path.write_text(table_txt + "\n", encoding="utf-8")
    print(table_txt)
    print(f"Saved profiler raw table: {txt_path}")
    save_benchmark_report("ch03_torch_profiler_top_ops", rows, out_dir)


if __name__ == "__main__":
    main()
