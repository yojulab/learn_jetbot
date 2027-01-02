# %% [markdown]
# # 01. Magnitude Pruning (L1 비정형 · L1 정형 프루닝)
#
# `torch.nn.utils.prune`를 이용해 `TinyDefectCNN`의 Conv2d/Linear 가중치에
# L1 비정형(Unstructured) 및 L1 정형(Structured) 프루닝을 적용하고,
# 희소성(Sparsity), 모델 크기, 지연시간(p50/p95/FPS), 정확도 변화를 정량 비교합니다.

# %%
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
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

# %% [markdown]
# ## 희소성(Sparsity) 및 평가 헬퍼 정의


# %%
def compute_sparsity(model: nn.Module) -> float:
    """Conv2d/Linear 가중치 중 0인 원소 비율(%)을 계산합니다."""
    total_zeros = 0
    total_elems = 0
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            w = module.weight.detach()
            total_zeros += int((w == 0).sum().item())
            total_elems += int(w.numel())
    return round(100.0 * total_zeros / max(total_elems, 1), 2)


def train_quick(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epochs: int = 2,
    lr: float = 1e-2,
) -> None:
    """프루닝 전 베이스라인 학습을 빠르게 수행합니다."""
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
    """검증 데이터셋 정확도(%)를 반환합니다."""
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += int(labels.size(0))
    return round(100.0 * correct / max(total, 1), 2)


# %% [markdown]
# ## L1 비정형(Unstructured) 및 정형(Structured) 프루닝 적용 함수


# %%
def apply_unstructured_l1_pruning(model: nn.Module, amount: float = 0.3) -> nn.Module:
    """Conv2d/Linear 가중치에 L1 비정형 프루닝을 적용하고 마스크를 영구 반영합니다."""
    # 원본 베이스라인을 보존하기 위해 deepcopy로 사본을 만들어 프루닝합니다.
    pruned = copy.deepcopy(model)
    parameters_to_prune: list[tuple[nn.Module, str]] = []
    for module in pruned.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            parameters_to_prune.append((module, "weight"))
    # 전역(global) 기준으로 절대값(|w|)이 가장 작은 하위 amount 비율 가중치를 0으로 마스킹
    # (비정형 프루닝은 희소성을 높이지만 일반 밀집 텐서 연산에서는 속도 향상이 제한적입니다.)
    prune.global_unstructured(
        parameters_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=amount,
    )
    # weight_orig + weight_mask 버퍼를 제거하고 0이 적용된 단일 weight 파라미터로 확정합니다.
    for module, name in parameters_to_prune:
        prune.remove(module, name)
    return pruned


def apply_structured_l1_pruning(model: nn.Module, amount: float = 0.3) -> nn.Module:
    """Conv2d 출력 채널 기준으로 L1 정형 프루닝을 적용하고 마스크를 영구 반영합니다."""
    pruned = copy.deepcopy(model)
    for module in pruned.modules():
        if isinstance(module, nn.Conv2d):
            # dim=0(출력 채널 필터 단위)의 L1 노름(n=1)이 작은 채널을 통째로 0으로 만듭니다.
            # 실제 필터 제거(slim rebuild)와 결합하면 연산량·메모리·지연시간이 함께 감소합니다.
            prune.ln_structured(module, name="weight", amount=amount, n=1, dim=0)
            prune.remove(module, "weight")
    return pruned


def benchmark_model(
    label: str,
    model: nn.Module,
    val_loader: DataLoader,
    sample_input: torch.Tensor,
    device: torch.device,
    runs: int = 15,
) -> dict[str, object]:
    """모델의 희소성, 크기, 정확도, 지연시간 지표를 측정합니다."""
    model = model.to(device).eval()
    sample = sample_input.to(device)
    acc = evaluate_accuracy(model, val_loader, device)
    # state_dict는 0으로 마스킹된 원소도 여전히 FP32로 저장하므로 파일 크기는 거의 동일합니다.
    size_mb = measure_model_size_mb(model)
    sparsity = compute_sparsity(model)
    with torch.no_grad():
        lat = measure_latency(lambda: model(sample), warmup=2, runs=runs)
    return {
        "variant": label,
        "sparsity_pct": sparsity,
        "size_mb": size_mb,
        "acc_pct": acc,
        "p50_ms": lat["p50_ms"],
        "p95_ms": lat["p95_ms"],
        "fps": lat["fps"],
    }


# %% [markdown]
# ## 실행 진입점 (`--dry-run` 지원)


# %%
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="L1 Unstructured & Structured Pruning benchmark")
    parser.add_argument("--dry-run", action="store_true", help="빠른 CPU 스모크 실행 모드")
    parser.add_argument("--amount", type=float, default=0.3, help="프루닝 비율 (0.0~0.9)")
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

    train_ds = make_opt_dataset(n_samples=n_train, seed=args.seed)
    val_ds = make_opt_dataset(n_samples=n_val, seed=args.seed + 1)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
    sample_input = torch.randn(4, 3, 32, 32)

    base_model = TinyDefectCNN().to(device)
    train_quick(base_model, train_loader, device, epochs=epochs)

    unstruct_model = apply_unstructured_l1_pruning(base_model, amount=args.amount)
    struct_model = apply_structured_l1_pruning(base_model, amount=args.amount)

    rows = [
        benchmark_model("baseline_fp32", base_model, val_loader, sample_input, device, runs=runs),
        benchmark_model(
            f"l1_unstructured_{int(args.amount * 100)}pct",
            unstruct_model,
            val_loader,
            sample_input,
            device,
            runs=runs,
        ),
        benchmark_model(
            f"l1_structured_{int(args.amount * 100)}pct",
            struct_model,
            val_loader,
            sample_input,
            device,
            runs=runs,
        ),
    ]
    save_benchmark_report("ch04_magnitude_pruning", rows, OUTPUT_DIR / "ch04")
    print(f"Done (device={device}, amount={args.amount:.2f}, dry_run={args.dry_run}).")


if __name__ == "__main__":
    main()
