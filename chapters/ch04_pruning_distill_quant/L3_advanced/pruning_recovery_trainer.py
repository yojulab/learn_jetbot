"""30% 프루닝 후 회복 미세조정(Recovery Fine-tuning) 파이프라인 및 Before/After 리포트."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader

from shared.benchmark_utils import (
    measure_latency,
    measure_model_size_mb,
    save_benchmark_report,
)
from shared.config import OUTPUT_DIR, get_device, set_seed
from shared.dummy_model import TinyDefectCNN, make_opt_dataset


def compute_sparsity(model: nn.Module) -> float:
    zeros = 0
    total = 0
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            w = module.weight.detach()
            zeros += int((w == 0).sum().item())
            total += int(w.numel())
    return round(100.0 * zeros / max(total, 1), 2)


def train_epochs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += int(labels.size(0))
    return round(100.0 * correct / max(total, 1), 2)


def snapshot(
    stage: str,
    model: nn.Module,
    val_loader: DataLoader,
    sample: torch.Tensor,
    device: torch.device,
    runs: int = 12,
) -> dict[str, object]:
    model.eval()
    with torch.no_grad():
        lat = measure_latency(lambda: model(sample.to(device)), warmup=2, runs=runs)
    return {
        "stage": stage,
        "sparsity_pct": compute_sparsity(model),
        "size_mb": measure_model_size_mb(model),
        "acc_pct": evaluate_accuracy(model, val_loader, device),
        "p50_ms": lat["p50_ms"],
        "fps": lat["fps"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="30% Pruning + Recovery Fine-tuning Trainer")
    parser.add_argument("--dry-run", action="store_true", help="빠른 CPU 스모크 실행 모드")
    parser.add_argument("--prune-amount", type=float, default=0.3, help="프루닝 비율 (기본 0.3)")
    parser.add_argument("--seed", type=int, default=42, help="재현성 시드")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device("cpu" if args.dry_run else "auto")
    n_train = 64 if args.dry_run else 128
    n_val = 32 if args.dry_run else 64
    base_epochs = 1 if args.dry_run else 3
    recovery_epochs = 1 if args.dry_run else 3
    runs = 8 if args.dry_run else 20

    train_loader = DataLoader(
        make_opt_dataset(n_train, seed=args.seed), batch_size=16, shuffle=True
    )
    val_loader = DataLoader(
        make_opt_dataset(n_val, seed=args.seed + 1), batch_size=16, shuffle=False
    )
    sample = torch.randn(4, 3, 32, 32)

    model = TinyDefectCNN().to(device)
    train_epochs(model, train_loader, device, epochs=base_epochs, lr=1e-2)
    rows = [snapshot("1_baseline_before_prune", model, val_loader, sample, device, runs=runs)]

    # 전역 L1 비정형 30% 프루닝 적용 (마스크 유지 상태로 미세조정하여 0 가중치 보호)
    params_to_prune = [
        (m, "weight") for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))
    ]
    prune.global_unstructured(
        params_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=args.prune_amount,
    )
    rows.append(snapshot("2_after_30pct_prune", model, val_loader, sample, device, runs=runs))

    # Recovery Fine-tuning:
    # 프루닝 직후 떨어진 정확도를 남은 가중치만으로 회복하기 위해 더 낮은 학습률(3e-3)로 재학습
    train_epochs(model, train_loader, device, epochs=recovery_epochs, lr=3e-3)
    # 미세조정이 끝난 뒤 prune.remove()로 마스크를 영구 반영해 배포 가능한 일반 텐서로 정리
    for m, name in params_to_prune:
        prune.remove(m, name)
    rows.append(snapshot("3_after_recovery_ft", model, val_loader, sample, device, runs=runs))

    # 3단계(베이스라인 -> 프루닝 직후 -> 회복 미세조정 후) 비교 표를 output/ch04/에 저장
    save_benchmark_report("ch04_pruning_recovery", rows, OUTPUT_DIR / "ch04")
    print(f"Done (device={device}, prune_amount={args.prune_amount:.2f}, dry_run={args.dry_run}).")


if __name__ == "__main__":
    main()
