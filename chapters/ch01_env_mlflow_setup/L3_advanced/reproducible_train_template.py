"""Ch01 L3: 시드 및 Git 해시 자동 로깅 재현성 학습 템플릿 (MLflow SQLite)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import mlflow
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from shared.benchmark_utils import measure_model_size_mb, save_benchmark_report
from shared.config import OUTPUT_DIR, get_device, get_mlflow_sqlite_uri, set_seed
from shared.dummy_model import TinyDefectCNN, make_opt_dataset


def get_git_commit_hash() -> str:
    """현재 Git 커밋 해시(short)를 안전하게 조회합니다."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except OSError:
        pass
    return "unknown"


def configure_determinism(seed: int) -> None:
    """난수 시드와 CuDNN 결정론 모드를 설정합니다."""
    set_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> dict:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * images.size(0)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += int(labels.size(0))
    return {
        "loss": round(total_loss / max(total, 1), 4),
        "acc": round(correct / max(total, 1), 4),
    }


def run_reproducible_training(seed: int, epochs: int, lr: float, batch_size: int) -> dict[str, object]:
    configure_determinism(seed)
    device = get_device("auto")
    n_samples = 96 if epochs <= 2 else 160
    dataset = make_opt_dataset(n_samples=n_samples, image_size=32, num_classes=4, seed=seed)
    n_train = int(len(dataset) * 0.75)
    n_val = len(dataset) - n_train
    split_gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(dataset, [n_train, n_val], generator=split_gen)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = TinyDefectCNN(in_channels=3, num_classes=4).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    init_val = evaluate(model, val_loader, criterion, device)
    for epoch in range(1, epochs + 1):
        model.train()
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
        val_metrics = evaluate(model, val_loader, criterion, device)
        mlflow.log_metrics({"val_loss": val_metrics["loss"], "val_acc": val_metrics["acc"]}, step=epoch)

    final_val = evaluate(model, val_loader, criterion, device)
    return {
        "seed": seed,
        "device": str(device),
        "model_size_mb": measure_model_size_mb(model),
        "init_val_loss": init_val["loss"],
        "init_val_acc": init_val["acc"],
        "final_val_loss": final_val["loss"],
        "final_val_acc": final_val["acc"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="재현성 보장 학습 템플릿 (MLflow SQLite)")
    parser.add_argument("--dry-run", action="store_true", help="1 에포크 스모크 테스트")
    parser.add_argument("--seed", type=int, default=42, help="고정 난수 시드")
    parser.add_argument("--epochs", type=int, default=3, help="학습 에포크")
    parser.add_argument("--lr", type=float, default=1e-3, help="학습률")
    parser.add_argument("--batch-size", type=int, default=16, help="배치 크기")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    epochs = 1 if args.dry_run else args.epochs
    git_hash = get_git_commit_hash()

    tracking_uri, artifact_uri = get_mlflow_sqlite_uri()
    mlflow.set_tracking_uri(tracking_uri)
    exp_name = "book4_ch01_reproducible_template"
    if mlflow.get_experiment_by_name(exp_name) is None:
        mlflow.create_experiment(exp_name, artifact_location=artifact_uri)
    mlflow.set_experiment(exp_name)

    with mlflow.start_run(run_name=f"repro_seed{args.seed}_{git_hash}") as run:
        mlflow.set_tags({"git_commit": git_hash, "chapter": "ch01", "reproducible": "true"})
        mlflow.log_params(
            {
                "seed": args.seed,
                "epochs": epochs,
                "lr": args.lr,
                "batch_size": args.batch_size,
                "git_hash": git_hash,
                "deterministic_cudnn": True,
            }
        )
        res = run_reproducible_training(args.seed, epochs, args.lr, args.batch_size)
        rows = [
            {
                "stage": "Before (Untrained)",
                "seed": res["seed"],
                "git_hash": git_hash,
                "val_loss": res["init_val_loss"],
                "val_acc": res["init_val_acc"],
                "size_mb": res["model_size_mb"],
            },
            {
                "stage": f"After ({epochs} epochs)",
                "seed": res["seed"],
                "git_hash": git_hash,
                "val_loss": res["final_val_loss"],
                "val_acc": res["final_val_acc"],
                "size_mb": res["model_size_mb"],
            },
        ]
        md_path, json_path = save_benchmark_report(
            "ch01_reproducible_train_report",
            rows,
            OUTPUT_DIR / "ch01",
        )
        mlflow.log_artifact(str(md_path), artifact_path="reports")
        mlflow.log_artifact(str(json_path), artifact_path="reports")
        print(f"Completed run_id={run.info.run_id} (git={git_hash}, seed={args.seed})")


if __name__ == "__main__":
    main()
