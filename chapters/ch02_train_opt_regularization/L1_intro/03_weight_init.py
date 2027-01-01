# %% [markdown]
# # Ch02 - 03. 가중치 초기화 비교 (Naive vs Xavier vs Kaiming/He)
#
# 깊은 ReLU MLP에서 Naive(고정 표준편차), Xavier(Glorot), Kaiming(He) 초기화에 따른
# 계층별 활성화 값 평균/표준편차와 기울기 소실·폭발 여부를 정량 비교합니다.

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

from shared.benchmark_utils import save_benchmark_report
from shared.config import OUTPUT_DIR, set_seed

# %%
def build_deep_mlp(depth: int = 8, width: int = 128) -> nn.Sequential:
    layers: list[nn.Module] = []
    for _ in range(depth):
        layers.append(nn.Linear(width, width, bias=False))
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def apply_init(model: nn.Sequential, scheme: str) -> None:
    for m in model.modules():
        if isinstance(m, nn.Linear):
            if scheme == "naive_std1":
                nn.init.normal_(m.weight, mean=0.0, std=1.0)
            elif scheme == "xavier_normal":
                nn.init.xavier_normal_(m.weight)
            elif scheme == "kaiming_normal":
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            else:
                raise ValueError(f"Unknown init scheme: {scheme}")


# %%
def measure_activation_stats(scheme: str, depth: int, width: int) -> list[dict[str, object]]:
    set_seed(42)
    model = build_deep_mlp(depth=depth, width=width)
    apply_init(model, scheme)
    x = torch.randn(32, width)
    rows: list[dict[str, object]] = []
    layer_idx = 0
    with torch.no_grad():
        for layer in model:
            x = layer(x)
            if isinstance(layer, nn.ReLU):
                layer_idx += 1
                rows.append(
                    {
                        "scheme": scheme,
                        "layer": layer_idx,
                        "mean": round(float(x.mean().item()), 4),
                        "std": round(float(x.std().item()), 4),
                        "zero_frac": round(float((x == 0).float().mean().item()), 4),
                    }
                )
    return rows


# %%
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Xavier vs Kaiming 초기화 활성화 통계 비교")
    parser.add_argument("--dry-run", action="store_true", help="얕은 네트워크 스모크 실행")
    parser.add_argument("--depth", type=int, default=8, help="MLP 은닉층 깊이")
    parser.add_argument("--width", type=int, default=128, help="MLP 은닉층 너비")
    return parser.parse_known_args()[0]


def main() -> None:
    args = parse_args()
    depth = 4 if args.dry_run else args.depth
    width = 64 if args.dry_run else args.width

    all_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    for scheme in ("naive_std1", "xavier_normal", "kaiming_normal"):
        layer_rows = measure_activation_stats(scheme, depth=depth, width=width)
        all_rows.extend(layer_rows)
        first, last = layer_rows[0], layer_rows[-1]
        summary_rows.append(
            {
                "init_scheme": scheme,
                "layer1_std": first["std"],
                f"layer{depth}_std": last["std"],
                "final_mean": last["mean"],
                "final_zero_frac": last["zero_frac"],
            }
        )

    save_benchmark_report("ch02_03_weight_init_summary", summary_rows, OUTPUT_DIR / "ch02")
    save_benchmark_report("ch02_03_weight_init_layers", all_rows, OUTPUT_DIR / "ch02", print_table=False)


if __name__ == "__main__":
    main()
