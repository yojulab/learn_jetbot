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

# 노트북/스크립트 어디서 실행해도 shared/ 모듈을 import할 수 있도록 저장소 루트를 경로에 추가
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
    # SQLite DB URI(메타데이터)와 아티팩트 저장소 URI(모델·리포트 파일)를 분리 구성합니다.
    tracking_uri, artifact_uri = get_mlflow_sqlite_uri()
    mlflow.set_tracking_uri(tracking_uri)
    existing = mlflow.get_experiment_by_name(experiment_name)
    # 동일 이름 실험이 없을 때만 artifact_location을 지정해 새로 생성합니다.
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
    # 입력 이미지 형상: (N, 3, 32, 32), 레이블: 4개 결함 클래스 정수 인덱스
    dataset = make_opt_dataset(n_samples=n_samples, image_size=32, num_classes=4, seed=42)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = TinyDefectCNN(in_channels=3, num_classes=4).to(device)
    criterion = nn.CrossEntropyLoss()
    # weight_decay가 가중치 업데이트에서 분리된 AdamW를 기본 옵티마이저로 사용합니다.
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
            # 마지막 배치 크기가 작을 수 있으므로 loss * 배치 크기를 누적한 뒤 전체 개수로 나눕니다.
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

    tracking_uri, _ = ensure_experiment("opt_ch01_mlflow_basic")
    print(f"MLflow tracking URI: {tracking_uri}")

    # with 블록을 벗어나면 Run이 자동으로 FINISHED 상태로 마감됩니다.
    with mlflow.start_run(run_name="tiny_cnn_baseline" + ("_dry" if args.dry_run else "")) as run:
        # 태그: 실험 필터링·검색에 유용한 메타데이터
        mlflow.set_tags({"chapter": "ch01", "device": str(device), "mlflow_compat": "3.x-sqlite"})
        # 파라미터: 실험 실행 시 고정된 하이퍼파라미터/설정값
        mlflow.log_params(
            {
                "epochs": epochs,
                "lr": args.lr,
                "batch_size": args.batch_size,
                "model": "TinyDefectCNN",
                "optimizer": "AdamW",
            }
        )
        history = train_quick_cnn(
            epochs=epochs, batch_size=args.batch_size, lr=args.lr, device=device
        )
        # step(epoch) 단위로 메트릭을 기록하면 MLflow UI에서 에포크별 추이 곡선을 볼 수 있습니다.
        for row in history:
            step = int(row["epoch"])
            mlflow.log_metrics(
                {"train_loss": row["train_loss"], "train_acc": row["train_acc"]},
                step=step,
            )

        # 학습 이력을 Markdown/JSON 리포트로 저장하고 MLflow 아티팩트(reports/)에 함께 첨부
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
