# %% [markdown]
# # Ch03 - 02. Gradient Accumulation 수치 동등성 검증
#
# 큰 배치(예: 16) 1회 업데이트와 작은 마이크로 배치(예: 4) × 4회 누적 업데이트가
# 동일한 평균 기울기(max abs diff)를 생성하는지 검증하고 리포트를 저장합니다.

# %%
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
_REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.nn as nn

from shared.benchmark_utils import measure_memory_mb, save_benchmark_report
from shared.config import OUTPUT_DIR, get_device, set_seed
from shared.dummy_model import TinyDefectCNN

# %%
def test_grad_accumulation_equivalence(
    device: torch.device,
    micro_batch: int = 4,
    accum_steps: int = 4,
) -> list[dict[str, object]]:
    """큰 배치 1회 역전파와 마이크로 배치 누적 역전파의 기울기 동등성을 검증합니다."""
    set_seed(42)
    # 유효 배치 크기(effective batch) = micro_batch * accum_steps
    full_batch = micro_batch * accum_steps
    x = torch.randn(full_batch, 3, 32, 32, device=device)
    y = torch.randint(0, 4, (full_batch,), device=device)

    base_model = TinyDefectCNN(in_channels=3, num_classes=4).to(device)
    # BatchNorm의 running stats 차이를 배제하기 위해 eval 모드로 순수 기울기 동등성을 비교
    base_model.eval()
    criterion = nn.CrossEntropyLoss(reduction="mean")

    # 1. Full batch single backward: 기준선 기울기를 딕셔너리에 저장합니다.
    model_full = copy.deepcopy(base_model)
    model_full.zero_grad(set_to_none=True)
    loss_full = criterion(model_full(x), y)
    loss_full.backward()
    grads_full = {
        name: p.grad.detach().clone()
        for name, p in model_full.named_parameters()
        if p.grad is not None
    }

    # 2. Micro-batch gradient accumulation:
    #    손실을 accum_steps로 나눠 backward()하면 평균 기울기가 .grad 버퍼에 누적됩니다.
    model_acc = copy.deepcopy(base_model)
    model_acc.zero_grad(set_to_none=True)
    loss_acc_total = 0.0
    for i in range(accum_steps):
        start = i * micro_batch
        end = start + micro_batch
        loss_micro = criterion(model_acc(x[start:end]), y[start:end]) / accum_steps
        loss_micro.backward()
        loss_acc_total += float(loss_micro.item())

    # 모든 파라미터에 대한 최대 절대 기울기 차이(max_grad_diff)를 계산합니다.
    # 부동소수점 반올림 오차 수준(약 1e-6 이하)이면 수학적으로 동등합니다.
    diffs = [
        float((grads_full[name] - p.grad.detach()).abs().max().item())
        for name, p in model_acc.named_parameters()
        if p.grad is not None
    ]
    max_diff = max(diffs) if diffs else 0.0
    loss_diff = abs(float(loss_full.item()) - loss_acc_total)

    return [
        {
            "method": f"Full Batch (bs={full_batch})",
            "effective_batch": full_batch,
            "loss": round(float(loss_full.item()), 6),
            "loss_diff": 0.0,
            "max_grad_diff": 0.0,
            "mem_mb": measure_memory_mb(),
        },
        {
            "method": f"Grad Accum (micro={micro_batch} x {accum_steps})",
            "effective_batch": full_batch,
            "loss": round(loss_acc_total, 6),
            "loss_diff": round(loss_diff, 8),
            "max_grad_diff": round(max_diff, 8),
            "mem_mb": measure_memory_mb(),
        },
    ]


# %%
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gradient Accumulation 동등성 테스트")
    parser.add_argument("--dry-run", action="store_true", help="경량 스모크 실행")
    parser.add_argument("--micro-batch", type=int, default=4, help="마이크로 배치 크기")
    parser.add_argument("--accum-steps", type=int, default=4, help="누적 스텝 수")
    return parser.parse_known_args()[0]


def main() -> None:
    args = parse_args()
    device = get_device("auto")
    micro = 2 if args.dry_run else args.micro_batch
    steps = 2 if args.dry_run else args.accum_steps

    rows = test_grad_accumulation_equivalence(device=device, micro_batch=micro, accum_steps=steps)
    save_benchmark_report("ch03_02_grad_accumulation", rows, OUTPUT_DIR / "ch03")


if __name__ == "__main__":
    main()
