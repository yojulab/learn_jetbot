# %% [markdown]
# # 02. Knowledge Distillation (Teacher → Student Soft Target KL Loss)
#
# 큰 Teacher 모델(`TinyResNetClassifier`)의 소프트 확률 분포를 이용해
# 경량 Student 모델(`TinyDefectCNN`)을 증류 학습하고, Before/After 성능을 비교합니다.

# %%
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from shared.benchmark_utils import (
    measure_latency,
    measure_model_size_mb,
    save_benchmark_report,
)
from shared.config import OUTPUT_DIR, get_device, set_seed
from shared.dummy_model import TinyDefectCNN, TinyResNetClassifier, make_opt_dataset

# %% [markdown]
# ## 지식 증류 손실 함수 및 학습/평가 헬퍼


# %%
def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 4.0,
    alpha: float = 0.7,
) -> torch.Tensor:
    """Hard CrossEntropy와 Soft Target KL-Divergence를 결합한 증류 손실입니다."""
    # Hard 손실: 실제 정답 레이블(one-hot)과의 교차 엔트로피
    hard_loss = F.cross_entropy(student_logits, targets)
    # Temperature(T > 1)로 로짓을 나누면 클래스 간 상대 확률(dark knowledge)이 부드럽게 드러납니다.
    soft_student = F.log_softmax(student_logits / temperature, dim=1)
    soft_teacher = F.softmax(teacher_logits / temperature, dim=1)
    # T^2 스케일링: temperature로 인해 1/T^2 만큼 줄어든 기울기 크기를 보정합니다.
    soft_loss = F.kl_div(soft_student, soft_teacher, reduction="batchmean") * (temperature**2)
    # alpha 비중만큼 Teacher의 소프트 확률 분포를 모방하고, (1-alpha)는 실제 정답을 따릅니다.
    return (1.0 - alpha) * hard_loss + alpha * soft_loss


def count_parameters(model: nn.Module) -> int:
    """모델의 전체 학습/비학습 파라미터 개수를 합산합니다."""
    return sum(p.numel() for p in model.parameters())


def train_teacher(
    teacher: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epochs: int = 3,
) -> None:
    """큰 Teacher(TinyResNetClassifier)를 실제 정답 레이블로 먼저 학습합니다."""
    optimizer = torch.optim.Adam(teacher.parameters(), lr=5e-3)
    criterion = nn.CrossEntropyLoss()
    teacher.train()
    for _ in range(epochs):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(teacher(images), labels)
            loss.backward()
            optimizer.step()


def train_student_baseline(
    student: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epochs: int = 3,
) -> None:
    """비교 기준선: Teacher 없이 Student를 정답 레이블만으로 단독 학습합니다."""
    optimizer = torch.optim.Adam(student.parameters(), lr=8e-3)
    criterion = nn.CrossEntropyLoss()
    student.train()
    for _ in range(epochs):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(student(images), labels)
            loss.backward()
            optimizer.step()


def train_student_distilled(
    student: nn.Module,
    teacher: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epochs: int = 3,
    temperature: float = 4.0,
    alpha: float = 0.7,
) -> None:
    """동결된 Teacher의 소프트 로짓을 가이드로 Student를 지식 증류 학습합니다."""
    optimizer = torch.optim.Adam(student.parameters(), lr=8e-3)
    # Teacher는 추론 전용(eval + no_grad)으로 고정해 가중치가 갱신되지 않게 합니다.
    teacher.eval()
    student.train()
    for _ in range(epochs):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            with torch.no_grad():
                teacher_logits = teacher(images)
            optimizer.zero_grad()
            student_logits = student(images)
            loss = distillation_loss(
                student_logits,
                teacher_logits,
                labels,
                temperature=temperature,
                alpha=alpha,
            )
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


def summarize_model(
    name: str,
    model: nn.Module,
    val_loader: DataLoader,
    sample_input: torch.Tensor,
    device: torch.device,
    runs: int = 12,
) -> dict[str, object]:
    model.eval()
    sample = sample_input.to(device)
    with torch.no_grad():
        lat = measure_latency(lambda: model(sample), warmup=2, runs=runs)
    return {
        "model": name,
        "params": count_parameters(model),
        "size_mb": measure_model_size_mb(model),
        "acc_pct": evaluate_accuracy(model, val_loader, device),
        "p50_ms": lat["p50_ms"],
        "fps": lat["fps"],
    }


# %% [markdown]
# ## 실행 진입점 (`--dry-run` 지원)


# %%
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Knowledge Distillation (Teacher -> Student)")
    parser.add_argument("--dry-run", action="store_true", help="빠른 CPU 스모크 실행 모드")
    parser.add_argument("--temperature", type=float, default=4.0, help="Softmax temperature T")
    parser.add_argument("--alpha", type=float, default=0.7, help="Soft target 가중치")
    parser.add_argument("--seed", type=int, default=42, help="재현성 시드")
    return parser.parse_known_args()[0]


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device("cpu" if args.dry_run else "auto")
    n_train = 64 if args.dry_run else 128
    n_val = 32 if args.dry_run else 64
    epochs = 1 if args.dry_run else 3
    runs = 8 if args.dry_run else 20

    train_loader = DataLoader(
        make_opt_dataset(n_train, seed=args.seed), batch_size=16, shuffle=True
    )
    val_loader = DataLoader(
        make_opt_dataset(n_val, seed=args.seed + 1), batch_size=16, shuffle=False
    )
    sample_input = torch.randn(4, 3, 32, 32)

    teacher = TinyResNetClassifier().to(device)
    train_teacher(teacher, train_loader, device, epochs=epochs)

    set_seed(args.seed)
    student_base = TinyDefectCNN().to(device)
    train_student_baseline(student_base, train_loader, device, epochs=epochs)

    set_seed(args.seed)
    student_kd = TinyDefectCNN().to(device)
    train_student_distilled(
        student_kd,
        teacher,
        train_loader,
        device,
        epochs=epochs,
        temperature=args.temperature,
        alpha=args.alpha,
    )

    rows = [
        summarize_model("teacher_resnet", teacher, val_loader, sample_input, device, runs=runs),
        summarize_model(
            "student_baseline", student_base, val_loader, sample_input, device, runs=runs
        ),
        summarize_model(
            "student_distilled", student_kd, val_loader, sample_input, device, runs=runs
        ),
    ]
    save_benchmark_report("ch04_knowledge_distillation", rows, OUTPUT_DIR / "ch04")
    print(
        f"Done (device={device}, T={args.temperature}, "
        f"alpha={args.alpha}, dry_run={args.dry_run})."
    )


if __name__ == "__main__":
    main()
