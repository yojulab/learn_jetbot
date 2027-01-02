# %% [markdown]
# # Ch02 - 02. 학습률 스케줄러 (StepLR, CosineAnnealingLR, Linear Warmup + Cosine)
#
# 대표 학습률 스케줄러 3종의 에포크별 학습률(LR) 변화 곡선을 생성하여 시각화하고
# 정량 요약 리포트를 저장합니다.

# %%
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
_REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib.pyplot as plt
import torch

from shared.benchmark_utils import save_benchmark_report
from shared.config import OUTPUT_DIR, set_seed

# %%
def simulate_schedules(total_epochs: int, base_lr: float) -> dict[str, list[float]]:
    """StepLR, CosineAnnealingLR, Warmup+Cosine의 에포크별 LR 궤적을 계산합니다."""
    schedules: dict[str, list[float]] = {}

    # 1. StepLR: step_size 에포크마다 현재 LR에 gamma(0.5)를 곱해 계단식으로 감쇠합니다.
    p1 = torch.nn.Parameter(torch.zeros(1))
    opt1 = torch.optim.SGD([p1], lr=base_lr)
    sch1 = torch.optim.lr_scheduler.StepLR(opt1, step_size=max(1, total_epochs // 3), gamma=0.5)
    lrs1: list[float] = []
    for _ in range(total_epochs):
        lrs1.append(round(opt1.param_groups[0]["lr"], 6))
        # PyTorch 권장 순서: optimizer.step() 이후 scheduler.step() 호출
        opt1.step()
        sch1.step()
    schedules["StepLR"] = lrs1

    # 2. CosineAnnealingLR: 코사인 반주기 곡선을 따라 base_lr에서 eta_min까지 부드럽게 감쇠
    p2 = torch.nn.Parameter(torch.zeros(1))
    opt2 = torch.optim.SGD([p2], lr=base_lr)
    sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt2, T_max=total_epochs, eta_min=base_lr * 0.05
    )
    lrs2: list[float] = []
    for _ in range(total_epochs):
        lrs2.append(round(opt2.param_groups[0]["lr"], 6))
        opt2.step()
        sch2.step()
    schedules["CosineAnnealingLR"] = lrs2

    # 3. Linear Warmup + CosineAnnealingLR: 초반 불안정성을 줄이기 위해 0.1*lr -> 1.0*lr 선형 증가 후
    #    남은 구간(milestones=[warmup_epochs])부터 코사인 감쇠로 전환합니다.
    p3 = torch.nn.Parameter(torch.zeros(1))
    opt3 = torch.optim.SGD([p3], lr=base_lr)
    warmup_epochs = max(1, total_epochs // 5)
    cosine_epochs = max(1, total_epochs - warmup_epochs)
    warmup_sch = torch.optim.lr_scheduler.LinearLR(
        opt3, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
    )
    cosine_sch = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt3, T_max=cosine_epochs, eta_min=base_lr * 0.05
    )
    sch3 = torch.optim.lr_scheduler.SequentialLR(
        opt3, schedulers=[warmup_sch, cosine_sch], milestones=[warmup_epochs]
    )
    lrs3: list[float] = []
    for _ in range(total_epochs):
        lrs3.append(round(opt3.param_groups[0]["lr"], 6))
        opt3.step()
        sch3.step()
    schedules["Warmup+Cosine"] = lrs3

    return schedules


# %%
def plot_schedules(schedules: dict[str, list[float]], out_path: Path) -> Path:
    """3종 스케줄러의 에포크별 학습률 궤적 그래프를 PNG로 저장합니다."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for name, lrs in schedules.items():
        ax.plot(range(1, len(lrs) + 1), lrs, marker="o", markersize=3, label=name)
    ax.set_title("Learning Rate Scheduler Trajectories")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


# %%
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="학습률 스케줄러 3종 비교")
    parser.add_argument("--dry-run", action="store_true", help="짧은 에포크 스모크 실행")
    parser.add_argument("--epochs", type=int, default=20, help="총 에포크 수")
    parser.add_argument("--base-lr", type=float, default=1e-2, help="기준 학습률")
    return parser.parse_known_args()[0]


def main() -> None:
    args = parse_args()
    set_seed(42)
    total_epochs = 5 if args.dry_run else args.epochs
    schedules = simulate_schedules(total_epochs=total_epochs, base_lr=args.base_lr)

    out_dir = OUTPUT_DIR / "ch02"
    plot_path = plot_schedules(schedules, out_dir / "ch02_02_lr_schedulers.png")
    print(f"Saved LR scheduler plot: {plot_path}")

    rows = [
        {
            "scheduler": name,
            "start_lr": lrs[0],
            "peak_lr": max(lrs),
            "end_lr": lrs[-1],
            "mean_lr": round(sum(lrs) / len(lrs), 6),
        }
        for name, lrs in schedules.items()
    ]
    save_benchmark_report("ch02_02_lr_schedulers", rows, out_dir)


if __name__ == "__main__":
    main()
