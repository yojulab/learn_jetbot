# %% [markdown]
# # Ch02 - 04. 정규화 기법 비교 (L2 Weight Decay, Dropout, BatchNorm)
#
# 소규모 학습셋에서 과적합을 유발한 뒤 Baseline, L2 Weight Decay, Dropout,
# BatchNorm+Dropout+WeightDecay 조합의 Train/Val 손실·정확도 갭을 비교합니다.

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
from torch.utils.data import DataLoader, random_split

from shared.benchmark_utils import save_benchmark_report
from shared.config import OUTPUT_DIR, get_device, set_seed
from shared.dummy_model import make_opt_dataset

# %%
class ConfigurableCNN(nn.Module):
    def __init__(self, use_bn: bool = False, dropout_p: float = 0.0, num_classes: int = 4) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=not use_bn)]
        if use_bn:
            layers.append(nn.BatchNorm2d(16))
        layers.extend([nn.ReLU(inplace=False), nn.MaxPool2d(2)])

        layers.append(nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=not use_bn))
        if use_bn:
            layers.append(nn.BatchNorm2d(32))
        layers.extend([nn.ReLU(inplace=False), nn.AdaptiveAvgPool2d((1, 1))])

        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_p),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


# %%
def eval_metrics(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss_sum += float(criterion(logits, labels).item()) * images.size(0)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += int(labels.size(0))
    return round(loss_sum / max(total, 1), 4), round(correct / max(total, 1), 4)


def run_variant(
    name: str,
    use_bn: bool,
    dropout_p: float,
    weight_decay: float,
    epochs: int,
    device: torch.device,
) -> dict[str, object]:
    set_seed(42)
    dataset = make_opt_dataset(n_samples=96, image_size=32, num_classes=4, seed=42)
    gen = torch.Generator().manual_seed(42)
    train_ds, val_ds = random_split(dataset, [64, 32], generator=gen)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)

    model = ConfigurableCNN(use_bn=use_bn, dropout_p=dropout_p).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=weight_decay)

    for _ in range(epochs):
        model.train()
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

    tr_loss, tr_acc = eval_metrics(model, train_loader, criterion, device)
    va_loss, va_acc = eval_metrics(model, val_loader, criterion, device)
    return {
        "variant": name,
        "train_loss": tr_loss,
        "val_loss": va_loss,
        "loss_gap": round(va_loss - tr_loss, 4),
        "train_acc": tr_acc,
        "val_acc": va_acc,
    }


# %%
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="L2/Dropout/BatchNorm 정규화 비교")
    parser.add_argument("--dry-run", action="store_true", help="경량 스모크 실행")
    parser.add_argument("--epochs", type=int, default=8, help="학습 에포크 수")
    return parser.parse_known_args()[0]


def main() -> None:
    args = parse_args()
    device = get_device("auto")
    epochs = 2 if args.dry_run else args.epochs

    configs = [
        ("Baseline (no reg)", False, 0.0, 0.0),
        ("L2 Weight Decay", False, 0.0, 1e-2),
        ("Dropout (p=0.3)", False, 0.3, 0.0),
        ("BatchNorm + Dropout + L2", True, 0.2, 1e-2),
    ]
    rows = [
        run_variant(name, use_bn=bn, dropout_p=dp, weight_decay=wd, epochs=epochs, device=device)
        for name, bn, dp, wd in configs
    ]
    save_benchmark_report("ch02_04_regularization_bn", rows, OUTPUT_DIR / "ch02")


if __name__ == "__main__":
    main()
