# %% [markdown]
# # 03. Quantization Math (FP32 ↔ INT8 대칭 · 비대칭 양자화 오차 시뮬레이션)
#
# NumPy만으로 FP32 텐서를 INT8로 대칭(Symmetric) 및 비대칭(Asymmetric) 양자화·역양자화하고
# MSE, MAE, Max Error, SQNR(dB) 지표와 압축률을 비교합니다.

# %%
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from shared.benchmark_utils import save_benchmark_report
from shared.config import OUTPUT_DIR, set_seed

# %% [markdown]
# ## 대칭(Symmetric) 및 비대칭(Asymmetric) INT8 양자화 수식 구현


# %%
def quantize_symmetric_int8(x: np.ndarray) -> tuple[np.ndarray, float]:
    """zero_point = 0 고정 대칭 양자화: q = clip(round(x / scale), -127, 127)."""
    # 0을 중심으로 대칭인 가중치 분포에 유리하며, zp=0이라 연산 오버헤드가 적습니다.
    max_abs = float(np.max(np.abs(x)))
    scale = max_abs / 127.0 if max_abs > 0.0 else 1.0
    q = np.clip(np.round(x / scale), -127, 127).astype(np.int8)
    return q, scale


def dequantize_symmetric_int8(q: np.ndarray, scale: float) -> np.ndarray:
    """대칭 역양자화: x_hat = q * scale."""
    return q.astype(np.float32) * np.float32(scale)


def quantize_asymmetric_int8(x: np.ndarray) -> tuple[np.ndarray, float, int]:
    """비대칭(Affine) 양자화: q = clip(round(x / scale) + zp, -128, 127)."""
    # ReLU 출력처럼 한쪽(0 이상)으로 치우친 분포에서 INT8 전체 256단계(-128~127)를 알차게 씁니다.
    x_min = float(np.min(x))
    x_max = float(np.max(x))
    if x_max == x_min:
        return np.zeros_like(x, dtype=np.int8), 1.0, 0
    scale = (x_max - x_min) / 255.0
    # 실수 x_min이 정수 -128에 정확히 매핑되도록 영점(zero_point) 오프셋을 계산합니다.
    zero_point = int(np.clip(np.round(-128.0 - x_min / scale), -128, 127))
    q = np.clip(np.round(x / scale) + zero_point, -128, 127).astype(np.int8)
    return q, scale, zero_point


def dequantize_asymmetric_int8(q: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    """비대칭 역양자화: x_hat = (q - zp) * scale."""
    return (q.astype(np.float32) - np.float32(zero_point)) * np.float32(scale)


def compute_error_metrics(
    name: str,
    x: np.ndarray,
    x_hat: np.ndarray,
    bits: int,
    scale: float,
    zero_point: int,
) -> dict[str, object]:
    """양자화 복원 오차 및 SQNR(Signal-to-Quantization-Noise Ratio, dB)을 계산합니다."""
    err = x - x_hat
    mse = float(np.mean(err**2))
    mae = float(np.mean(np.abs(err)))
    max_err = float(np.max(np.abs(err)))
    # SQNR(dB)이 높을수록 원본 신호 대비 양자화 잡음이 작다는 의미입니다.
    signal_power = float(np.mean(x**2))
    sqnr_db = 10.0 * np.log10(signal_power / max(mse, 1e-12)) if mse > 0 else float("inf")
    return {
        "scheme": name,
        "bits": bits,
        # FP32(32비트) 대비 이론적 압축 배수 (INT8은 4.0배)
        "compression_x": round(32.0 / bits, 2),
        "scale": round(scale, 6),
        "zero_point": zero_point,
        "mse": f"{mse:.6e}",
        "mae": f"{mae:.6e}",
        "max_err": f"{max_err:.6e}",
        "sqnr_db": round(float(sqnr_db), 2) if np.isfinite(sqnr_db) else "inf",
    }


# %% [markdown]
# ## 분포별 양자화 시뮬레이션 실행 (`--dry-run` 지원)


# %%
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FP32 <-> INT8 Quantization Math Simulation")
    parser.add_argument("--dry-run", action="store_true", help="작은 샘플 크기로 빠른 실행")
    parser.add_argument("--seed", type=int, default=42, help="재현성 시드")
    return parser.parse_known_args()[0]


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    n_elems = 4096 if args.dry_run else 65536

    # 1) 평균 0 대칭 가중치 분포, 2) ReLU 통과 후 비대칭 활성화 분포
    weights = rng.normal(loc=0.0, scale=0.35, size=n_elems).astype(np.float32)
    activations = np.maximum(0.0, rng.normal(loc=0.5, scale=0.8, size=n_elems)).astype(np.float32)

    rows: list[dict[str, object]] = []
    for dist_name, arr in [("weights_centered", weights), ("activations_relu", activations)]:
        rows.append(compute_error_metrics(f"{dist_name}_fp32", arr, arr, 32, 1.0, 0))

        q_sym, s_sym = quantize_symmetric_int8(arr)
        rec_sym = dequantize_symmetric_int8(q_sym, s_sym)
        rows.append(compute_error_metrics(f"{dist_name}_int8_sym", arr, rec_sym, 8, s_sym, 0))

        q_asym, s_asym, zp_asym = quantize_asymmetric_int8(arr)
        rec_asym = dequantize_asymmetric_int8(q_asym, s_asym, zp_asym)
        rows.append(
            compute_error_metrics(f"{dist_name}_int8_asym", arr, rec_asym, 8, s_asym, zp_asym)
        )

    save_benchmark_report("ch04_quantization_math", rows, OUTPUT_DIR / "ch04")
    print(f"Done (n_elems={n_elems}, dry_run={args.dry_run}).")


if __name__ == "__main__":
    main()
