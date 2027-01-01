# %% [markdown]
# # Ch01 - 02. MLflow 3.x 호환 SQLite 기본 로깅
#
# 파일 기반 `file://` 백엔드 대신 `get_mlflow_sqlite_uri()`로 SQLite tracking URI와
# 아티팩트 디렉터리를 구성하여 파라미터, 메트릭, 태그, JSON 리포트를 기록합니다.

# %%
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
_REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import mlflow
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from shared.benchmark_utils import save_benchmark_report
from shared.config import OUTPUT_DIR, get_device, get_mlflow_sqlite_uri, set_seed
from shared.dummy_model import TinyDefectCNN, make_opt_dataset

# %%
def ensure_experiment(experiment_name: str) -> tuple[str, str]:
    """MLflow 3.x 안전한 SQLite tracking URI 및 실험을 준비합니다."""
    tracking_uri, artifact_uri = get_mlflow_sqlite_uri()
    mlflow.set_tracking_uri(tracking_uri)
    existing = mlflow.get_experiment_by_name(experiment_name)
    if existing is None:
        mlflow.create_experiment(experiment_name, artifact_location=artifact_uri)
    mlflow.set_experiment(experiment_name)
    return tracking_uri, artifact_uri


# %%
def train_quick_cnn(
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> list[dict[str, float]]:
    """합성 제조 결함 데이터셋으로 TinyDefectCNN을 짧게 학습하고 에포크 지표를 반환합니다."""
    n_samples = 64 if epochs <= 2 else 128
    dataset = make_opt_dataset(n_samples=n_samples, image_size=32, num_classes=4, seed=42)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = TinyDefectCNN(in_channels=3, num_classes=4).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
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
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": round(total_loss / max(total, 1), 4),
                "train_acc": round(correct / max(total, 1), 4),
            }
        )
    return history


# %%
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MLflow SQLite 기본 로깅 실습")
    parser.add_argument("--dry-run", action="store_true", help="1 에포크 경량 실행")
    parser.add_argument("--epochs", type=int, default=3, help="학습 에포크 수")
    parser.add_argument("--lr", type=float, default=1e-3, help="학습률")
    parser.add_argument("--batch-size", type=int, default=16, help="배치 크기")
    return parser.parse_known_args()[0]


def main() -> None:
    args = parse_args()
    set_seed(42)
    device = get_device("auto")
    epochs = 1 if args.dry_run else args.epochs

    tracking_uri, _ = ensure_experiment("book4_ch01_mlflow_basic")
    print(f"MLflow tracking URI: {tracking_uri}")

    with mlflow.start_run(run_name="tiny_cnn_baseline" + ("_dry" if args.dry_run else "")) as run:
        mlflow.set_tags({"chapter": "ch01", "device": str(device), "mlflow_compat": "3.x-sqlite"})
        mlflow.log_params(
            {
                "epochs": epochs,
                "lr": args.lr,
                "batch_size": args.batch_size,
                "model": "TinyDefectCNN",
                "optimizer": "AdamW",
            }
        )
        history = train_quick_cnn(epochs=epochs, batch_size=args.batch_size, lr=args.lr, device=device)
        for row in history:
            step = int(row["epoch"])
            mlflow.log_metrics({"train_loss": row["train_loss"], "train_acc": row["train_acc"]}, step=step)

        md_path, json_path = save_benchmark_report(
            "ch01_02_mlflow_basic_history",
            history,
            OUTPUT_DIR / "ch01",
        )
        mlflow.log_artifact(str(md_path), artifact_path="reports")
        mlflow.log_artifact(str(json_path), artifact_path="reports")
        print(f"Logged MLflow run_id={run.info.run_id}")


if __name__ == "__main__":
    main()
