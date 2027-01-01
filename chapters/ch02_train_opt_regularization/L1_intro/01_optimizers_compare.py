# %% [markdown]
# # Ch02 - 01. 옵티마이저 수렴 속도 비교 (SGD+Momentum, AdaGrad, RMSProp, Adam, AdamW)
#
# 동일한 합성 데이터셋과 초기 가중치에서 5종 옵티마이저의 학습 손실 곡선을 비교하고
# Matplotlib 그래프 및 Before/After 벤치마크 표를 저장합니다.

# %%
from __future__ import annotations

import argparse
import copy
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
import torch.nn as nn
from torch.utils.data import DataLoader

from shared.benchmark_utils import save_benchmark_report
from shared.config import OUTPUT_DIR, get_device, set_seed
from shared.dummy_model import TinyDefectCNN, make_opt_dataset

# %%
def build_optimizer(name: str, params) -> torch.optim.Optimizer:
    if name == "SGD+Momentum":
        return torch.optim.SGD(params, lr=2e-2, momentum=0.9)
    if name == "AdaGrad":
        return torch.optim.Adagrad(params, lr=2e-2)
    if name == "RMSProp":
        return torch.optim.RMSprop(params, lr=2e-3)
    if name == "Adam":
        return torch.optim.Adam(params, lr=2e-3)
    if name == "AdamW":
        return torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-2)
    raise ValueError(f"Unknown optimizer: {name}")


# %%
def run_comparison(
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, list[float]], list]:
    set_seed(42)
    n_samples = 64 if epochs <= 2 else 128
    dataset = make_opt_dataset(n_samples=n_samples, image_size=32, num_classes=4, seed=42)
    base_model = TinyDefectCNN(in_channels=3, num_classes=4)
    criterion = nn.CrossEntropyLoss()

    opt_names = ["SGD+Momentum", "AdaGrad", "RMSProp", "Adam", "AdamW"]
    curves: dict[str, list[float]] = {}
    rows: list[dict[str, object]] = []

    for name in opt_names:
        set_seed(42)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        model = copy.deepcopy(base_model).to(device)
        optimizer = build_optimizer(name, model.parameters())
        losses: list[float] = []
        final_acc = 0.0

        for _ in range(epochs):
            model.train()
            total_loss = 0.0
            correct = 0
            total = 0
            for images, labels in loader:
                images = images.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * images.size(0)
                correct += int((logits.argmax(dim=1) == labels).sum().item())
                total += int(labels.size(0))
            losses.append(round(total_loss / max(total, 1), 4))
            final_acc = round(correct / max(total, 1), 4)

        curves[name] = losses
        rows.append(
            {
                "optimizer": name,
                "initial_loss": losses[0],
                "final_loss": losses[-1],
                "loss_delta": round(losses[-1] - losses[0], 4),
                "final_acc": final_acc,
            }
        )

    return curves, rows


# %%
def plot_curves(curves: dict[str, list[float]], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, values in curves.items():
        ax.plot(range(1, len(values) + 1), values, marker="o", label=name)
    ax.set_title("Optimizer Training Loss Comparison")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


# %%
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="5종 옵티마이저 수렴 속도 비교")
    parser.add_argument("--dry-run", action="store_true", help="2 에포크 경량 실행")
    parser.add_argument("--epochs", type=int, default=6, help="비교 에포크 수")
    parser.add_argument("--batch-size", type=int, default=16, help="배치 크기")
    return parser.parse_known_args()[0]


def main() -> None:
    args = parse_args()
    device = get_device("auto")
    epochs = 2 if args.dry_run else args.epochs
    curves, rows = run_comparison(epochs=epochs, batch_size=args.batch_size, device=device)

    out_dir = OUTPUT_DIR / "ch02"
    plot_path = plot_curves(curves, out_dir / "ch02_01_optimizers_curve.png")
    print(f"Saved optimizer plot: {plot_path}")
    save_benchmark_report("ch02_01_optimizers_compare", rows, out_dir)


if __name__ == "__main__":
    main()
