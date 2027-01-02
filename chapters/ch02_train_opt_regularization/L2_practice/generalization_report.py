"""Ch02 L2: Baseline vs Regularized 모델 일반화(Train/Val Gap) 리포트."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 저장소 루트를 경로에 추가해 shared/ 모듈을 참조합니다.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from shared.benchmark_utils import measure_model_size_mb, save_benchmark_report
from shared.config import OUTPUT_DIR, get_device, set_seed
from shared.dummy_model import make_opt_dataset


class CompactCNN(nn.Module):
    """정규화 적용 전(Before)과 후(After: BN+Dropout)를 동일 구조로 비교하는 CNN."""

    def __init__(self, regularized: bool) -> None:
        super().__init__()
        # regularized=False일 때 nn.Identity()를 두어 계층 수와 구조를 깔끔하게 유지합니다.
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=not regularized),
            nn.BatchNorm2d(16) if regularized else nn.Identity(),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=not regularized),
            nn.BatchNorm2d(32) if regularized else nn.Identity(),
            nn.ReLU(inplace=False),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.25 if regularized else 0.0),
            nn.Linear(32, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def eval_split(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    """주어진 분할(Train 또는 Val)의 평균 손실과 정확도를 측정합니다."""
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


def run_experiment(
    name: str,
    regularized: bool,
    epochs: int,
    device: torch.device,
) -> dict[str, object]:
    """동일 데이터 분할에서 정규화 전/후 모델의 일반화 갭을 산출합니다."""
    set_seed(42)
    dataset = make_opt_dataset(n_samples=96, image_size=32, num_classes=4, seed=42)
    gen = torch.Generator().manual_seed(42)
    train_ds, val_ds = random_split(dataset, [64, 32], generator=gen)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)

    model = CompactCNN(regularized=regularized).to(device)
    # label_smoothing=0.05는 원-핫 정답을 살짝 완화해 과신(overconfidence)을 방지합니다.
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05 if regularized else 0.0)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=2e-3,
        weight_decay=2e-2 if regularized else 0.0,
    )

    for _ in range(epochs):
        model.train()
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

    tr_loss, tr_acc = eval_split(model, train_loader, criterion, device)
    va_loss, va_acc = eval_split(model, val_loader, criterion, device)
    # loss_gap·acc_gap이 0에 가까울수록 학습 데이터와 미지 데이터 성능 차이가 적습니다.
    return {
        "stage": name,
        "train_loss": tr_loss,
        "val_loss": va_loss,
        "loss_gap": round(va_loss - tr_loss, 4),
        "train_acc": tr_acc,
        "val_acc": va_acc,
        "acc_gap": round(tr_acc - va_acc, 4),
        "size_mb": measure_model_size_mb(model),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="일반화 Train/Val 갭 리포트 생성기")
    parser.add_argument("--dry-run", action="store_true", help="2 에포크 스모크 실행")
    parser.add_argument("--epochs", type=int, default=8, help="학습 에포크")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device("auto")
    epochs = 2 if args.dry_run else args.epochs

    rows = [
        run_experiment("Before (Baseline)", regularized=False, epochs=epochs, device=device),
        run_experiment("After (BN+Dropout+WD+LS)", regularized=True, epochs=epochs, device=device),
    ]
    # output/ch02/ch02_generalization_gap_report.{md,json}으로 비교 표를 저장합니다.
    save_benchmark_report("ch02_generalization_gap_report", rows, OUTPUT_DIR / "ch02")


if __name__ == "__main__":
    main()
