# %% [markdown]
# # Ch03 - 01. 자동 혼합 정밀도(AMP) 벤치마크 (FP32 vs FP16/BF16)
#
# `torch.amp.autocast`를 사용해 CUDA 환경에서는 FP16(GradScaler 포함), CPU 환경에서는
# 안전하게 BF16(또는 FP32 폴백)으로 지연시간·메모리·손실을 정량 비교합니다.

# %%
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
_REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.nn as nn

from shared.benchmark_utils import measure_latency, measure_memory_mb, save_benchmark_report
from shared.config import OUTPUT_DIR, get_device, set_seed
from shared.dummy_model import TinyResNetClassifier

# %%
def benchmark_precision(
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype | None,
    batch_size: int,
    dry_run: bool,
) -> dict[str, object]:
    set_seed(42)
    model = TinyResNetClassifier(in_channels=3, num_classes=4, channels=32).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(batch_size, 3, 64, 64, device=device)
    y = torch.randint(0, 4, (batch_size,), device=device)

    use_scaler = use_amp and device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None
    last_loss = 0.0

    def step() -> None:
        nonlocal last_loss
        optimizer.zero_grad(set_to_none=True)
        if use_amp and amp_dtype is not None:
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
                logits = model(x)
                loss = criterion(logits, y)
        else:
            logits = model(x)
            loss = criterion(logits, y)

        if scaler is not None and use_scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        last_loss = float(loss.item())

    warmup = 1 if dry_run else 2
    runs = 3 if dry_run else 10
    stats = measure_latency(step, warmup=warmup, runs=runs)
    mode_label = "FP32 (Baseline)" if not use_amp else f"AMP ({str(amp_dtype).replace('torch.', '')})"
    return {
        "mode": mode_label,
        "device": device.type,
        "loss": round(last_loss, 4),
        "p50_ms": stats["p50_ms"],
        "p95_ms": stats["p95_ms"],
        "fps": stats["fps"],
        "mem_mb": measure_memory_mb(),
    }


# %%
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AMP 혼합 정밀도 벤치마크")
    parser.add_argument("--dry-run", action="store_true", help="경량 스모크 실행")
    parser.add_argument("--batch-size", type=int, default=8, help="배치 크기")
    return parser.parse_known_args()[0]


def main() -> None:
    args = parse_args()
    device = get_device("auto")
    batch_size = 4 if args.dry_run else args.batch_size
    rows: list[dict[str, object]] = []

    rows.append(
        benchmark_precision(
            device,
            use_amp=False,
            amp_dtype=None,
            batch_size=batch_size,
            dry_run=args.dry_run,
        )
    )

    if device.type == "cuda":
        amp_dtype = torch.float16
        rows.append(
            benchmark_precision(
                device, use_amp=True, amp_dtype=amp_dtype, batch_size=batch_size, dry_run=args.dry_run
            )
        )
    else:
        try:
            rows.append(
                benchmark_precision(
                    device,
                    use_amp=True,
                    amp_dtype=torch.bfloat16,
                    batch_size=batch_size,
                    dry_run=args.dry_run,
                )
            )
        except RuntimeError as exc:
            print(f"[INFO] CPU BF16 autocast unavailable, keeping FP32 fallback: {exc}")
            rows.append(
                benchmark_precision(
                    device, use_amp=False, amp_dtype=None, batch_size=batch_size, dry_run=args.dry_run
                )
            )

    save_benchmark_report("ch03_01_amp_mixed_precision", rows, OUTPUT_DIR / "ch03")


if __name__ == "__main__":
    main()
