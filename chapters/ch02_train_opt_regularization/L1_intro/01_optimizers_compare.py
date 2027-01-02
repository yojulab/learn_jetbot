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

# 헤드리스 환경(Docker/CI)에서 GUI 창 없이 그래프를 파일로 저장하기 위해 Agg 백엔드 지정
os.environ.setdefault("MPLBACKEND", "Agg")

# 노트북/스크립트 실행 위치에 무관하게 shared/ 모듈을 찾을 수 있도록 저장소 루트를 경로에 추가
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
    """옵티마이저 이름에 따라 각 계열의 대표 학습률·관성 설정으로 인스턴스를 생성합니다."""
    if name == "SGD+Momentum":
        # 이전 기울기 이동평균(momentum=0.9)을 더해 진동을 줄이고 골짜기 방향 수렴을 가속합니다.
        return torch.optim.SGD(params, lr=2e-2, momentum=0.9)
    if name == "AdaGrad":
        # 파라미터별 기울기 제곱합을 누적해 자주 갱신되는 가중치의 학습률을 자동으로 줄입니다.
        return torch.optim.Adagrad(params, lr=2e-2)
    if name == "RMSProp":
        # AdaGrad의 학습률 과도 감소 문제를 지수이동평균(EMA)으로 완화합니다.
        return torch.optim.RMSprop(params, lr=2e-3)
    if name == "Adam":
        # Momentum(1차 모멘트)과 RMSProp(2차 모멘트)을 결합한 대표적 적응형 옵티마이저입니다.
        return torch.optim.Adam(params, lr=2e-3)
    if name == "AdamW":
        # L2 페널티를 기울기 계산과 분리(decoupled weight decay)해 일반화 성능을 개선합니다.
        return torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-2)
    raise ValueError(f"Unknown optimizer: {name}")


# %%
def run_comparison(
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> tuple[dict[str, list[float]], list]:
    """동일 초기 가중치·데이터 순서로 5종 옵티마이저의 손실 곡선을 공정하게 비교합니다."""
    set_seed(42)
    n_samples = 64 if epochs <= 2 else 128
    dataset = make_opt_dataset(n_samples=n_samples, image_size=32, num_classes=4, seed=42)
    # 모든 옵티마이저가 완전히 동일한 초기 가중치에서 출발하도록 deepcopy 원본을 보관합니다.
    base_model = TinyDefectCNN(in_channels=3, num_classes=4)
    criterion = nn.CrossEntropyLoss()

    opt_names = ["SGD+Momentum", "AdaGrad", "RMSProp", "Adam", "AdamW"]
    curves: dict[str, list[float]] = {}
    rows: list[dict[str, object]] = []

    for name in opt_names:
        # DataLoader shuffle 순서까지 동일하게 맞추기 위해 루프마다 시드를 초기화합니다.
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
        # loss_delta가 음수로 클수록 제한된 에포크 안에 손실이 빠르게 감소했음을 의미합니다.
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
    """옵티마이저별 에포크 손실 곡선을 PNG 파일로 저장합니다."""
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
    # 메모리 누수를 방지하기 위해 저장 직후 Figure 객체를 명시적으로 닫습니다.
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
    # 손실 곡선 그래프(PNG)와 정량 비교 표(MD/JSON)를 output/ch02/에 저장합니다.
    plot_path = plot_curves(curves, out_dir / "ch02_01_optimizers_curve.png")
    print(f"Saved optimizer plot: {plot_path}")
    save_benchmark_report("ch02_01_optimizers_compare", rows, out_dir)


if __name__ == "__main__":
    main()
