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
    """초기화 전략의 차이를 뚜렷하게 보기 위해 depth개 Linear+ReLU 블록을 쌓은 MLP입니다."""
    layers: list[nn.Module] = []
    for _ in range(depth):
        # 편향(bias) 효과를 배제하고 가중치 분산 전파만 관찰하도록 bias=False로 둡니다.
        layers.append(nn.Linear(width, width, bias=False))
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def apply_init(model: nn.Sequential, scheme: str) -> None:
    """지정된 초기화 스킴을 모든 Linear 가중치에 적용합니다."""
    for m in model.modules():
        if isinstance(m, nn.Linear):
            if scheme == "naive_std1":
                # 고정 std=1.0 초기화는 층이 깊어질수록 분산이 기하급수적으로 폭발하기 쉽습니다.
                nn.init.normal_(m.weight, mean=0.0, std=1.0)
            elif scheme == "xavier_normal":
                # 입출력 차원 평균으로 분산을 맞춰 tanh/sigmoid 같은 대칭 활성화에 적합합니다.
                nn.init.xavier_normal_(m.weight)
            elif scheme == "kaiming_normal":
                # ReLU가 음수 영역을 0으로 자르는(분산 절반 감소) 특성을 보정(sqrt(2/fan_in))합니다.
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            else:
                raise ValueError(f"Unknown init scheme: {scheme}")


# %%
def measure_activation_stats(scheme: str, depth: int, width: int) -> list[dict[str, object]]:
    """각 ReLU 출력층의 평균·표준편차·0 비율(죽은 뉴런 비중)을 측정합니다."""
    set_seed(42)
    model = build_deep_mlp(depth=depth, width=width)
    apply_init(model, scheme)
    # 표준정규 입력 배치 (32, width)로 순전파 신호 분산을 추적합니다.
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
                        # zero_frac이 1.0에 가까우면 기울기가 흐르지 못하는 dying ReLU 상태입니다.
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

    # 요약 표는 콘솔 출력 및 파일 저장, 계층별 전체 통계는 조용히 파일로만 저장합니다.
    save_benchmark_report("ch02_03_weight_init_summary", summary_rows, OUTPUT_DIR / "ch02")
    save_benchmark_report(
        "ch02_03_weight_init_layers", all_rows, OUTPUT_DIR / "ch02", print_table=False
    )


if __name__ == "__main__":
    main()
