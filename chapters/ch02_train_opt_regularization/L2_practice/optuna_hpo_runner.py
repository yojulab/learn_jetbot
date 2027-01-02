"""Ch02 L2: Optuna + MLflow SQLite 하이퍼파라미터 튜닝(HPO) 러너."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 저장소 루트를 경로에 추가해 shared/ 모듈을 import합니다.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import mlflow
import optuna
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from shared.benchmark_utils import save_benchmark_report
from shared.config import OUTPUT_DIR, get_device, get_mlflow_sqlite_uri, set_seed
from shared.dummy_model import TinyDefectCNN, make_opt_dataset


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
):
    """검증 데이터셋의 평균 손실과 정확도를 계산합니다."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            total_loss += float(criterion(logits, labels).item()) * images.size(0)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += int(labels.size(0))
    return round(total_loss / max(total, 1), 4), round(correct / max(total, 1), 4)


def train_and_eval(
    lr: float,
    weight_decay: float,
    batch_size: int,
    epochs: int,
    device: torch.device,
) -> tuple[float, float]:
    """단일 하이퍼파라미터 조합(trial)으로 학습·평가하여 (val_loss, val_acc)를 반환합니다."""
    # 모든 trial을 동일 초기 가중치·분할에서 평가해 순수 하이퍼파라미터 효과만 비교합니다.
    set_seed(42)
    n_samples = 96 if epochs <= 2 else 128
    dataset = make_opt_dataset(n_samples=n_samples, image_size=32, num_classes=4, seed=42)
    n_train = int(len(dataset) * 0.75)
    n_val = len(dataset) - n_train
    gen = torch.Generator().manual_seed(42)
    train_ds, val_ds = random_split(dataset, [n_train, n_val], generator=gen)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = TinyDefectCNN(in_channels=3, num_classes=4).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    for _ in range(epochs):
        model.train()
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

    return evaluate_model(model, val_loader, criterion, device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optuna + MLflow SQLite HPO 러너")
    parser.add_argument("--dry-run", action="store_true", help="2 trials 경량 실행")
    parser.add_argument("--n-trials", type=int, default=3, help="Optuna 탐색 횟수")
    parser.add_argument("--epochs", type=int, default=2, help="trial별 학습 에포크")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device("auto")
    n_trials = 2 if args.dry_run else args.n_trials
    epochs = 1 if args.dry_run else args.epochs

    # MLflow SQLite 트래킹 URI 및 실험 준비
    tracking_uri, artifact_uri = get_mlflow_sqlite_uri()
    mlflow.set_tracking_uri(tracking_uri)
    exp_name = "opt_ch02_optuna_hpo"
    if mlflow.get_experiment_by_name(exp_name) is None:
        mlflow.create_experiment(exp_name, artifact_location=artifact_uri)
    mlflow.set_experiment(exp_name)

    # 튜닝 전 기준선(Before) 성능 측정
    baseline_loss, baseline_acc = train_and_eval(
        lr=1e-3, weight_decay=0.0, batch_size=16, epochs=epochs, device=device
    )

    # 과도한 로그 출력을 줄이고 재현 가능한 베이지안 탐색(TPESampler, seed=42)을 사용합니다.
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    def objective(trial: optuna.Trial) -> float:
        # lr, weight_decay는 자릿수 스케일이 크므로 log=True로 로그 균일 탐색합니다.
        lr = trial.suggest_float("lr", 5e-4, 5e-3, log=True)
        wd = trial.suggest_float("weight_decay", 1e-4, 5e-2, log=True)
        batch_size = trial.suggest_categorical("batch_size", [16, 32])
        # nested=True로 각 trial을 부모 Run 하위의 자식 Run으로 계층 기록합니다.
        with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
            val_loss, val_acc = train_and_eval(
                lr=lr, weight_decay=wd, batch_size=batch_size, epochs=epochs, device=device
            )
            mlflow.log_params({"lr": lr, "weight_decay": wd, "batch_size": batch_size})
            mlflow.log_metrics({"val_loss": val_loss, "val_acc": val_acc})
            trial.set_user_attr("val_acc", val_acc)
        return val_loss

    with mlflow.start_run(run_name="optuna_study_parent") as parent_run:
        study.optimize(objective, n_trials=n_trials)
        best = study.best_trial
        best_acc = float(best.user_attrs.get("val_acc", 0.0))
        # 부모 Run에는 최적 하이퍼파라미터와 최종 성능만 요약 기록해 UI 비교를 쉽게 합니다.
        mlflow.log_params({f"best_{k}": v for k, v in best.params.items()})
        mlflow.log_metrics({"best_val_loss": best.value, "best_val_acc": best_acc})

        rows = [
            {
                "stage": "Before (Baseline default)",
                "lr": 1e-3,
                "weight_decay": 0.0,
                "batch_size": 16,
                "val_loss": baseline_loss,
                "val_acc": baseline_acc,
            },
            {
                "stage": f"After (Optuna best #{best.number})",
                "lr": round(float(best.params["lr"]), 6),
                "weight_decay": round(float(best.params["weight_decay"]), 6),
                "batch_size": int(best.params["batch_size"]),
                "val_loss": round(float(best.value), 4),
                "val_acc": best_acc,
            },
        ]
        md_path, json_path = save_benchmark_report(
            "ch02_optuna_hpo_report", rows, OUTPUT_DIR / "ch02"
        )
        mlflow.log_artifact(str(md_path), artifact_path="reports")
        mlflow.log_artifact(str(json_path), artifact_path="reports")
        print(
            f"Optuna study logged: parent_run_id={parent_run.info.run_id}, "
            f"best_loss={best.value:.4f}"
        )


if __name__ == "__main__":
    main()
