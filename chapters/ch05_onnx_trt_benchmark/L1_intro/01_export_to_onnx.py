# %% [markdown]
# # 01. Export to ONNX (동적 배치 추출 및 PyTorch 수치 정합성 검증)
#
# `export_onnx_compat`를 사용해 `TinyDefectCNN`을 동적 배치(`dynamic_axes`) ONNX 모델로 변환하고,
# PyTorch 추론 출력과 ONNX Runtime 추론 출력이 `np.allclose` 기준으로 일치하는지 검증합니다.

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
import onnx
import onnxruntime as ort
import torch

from shared.benchmark_utils import (
    export_onnx_compat,
    measure_model_size_mb,
    save_benchmark_report,
)
from shared.config import OUTPUT_DIR, set_seed
from shared.dummy_model import TinyDefectCNN

# %% [markdown]
# ## ONNX 추출 및 정합성(Numerical Parity) 검증 함수


# %%
def verify_onnx_parity(
    model: torch.nn.Module,
    onnx_path: Path,
    batch_sizes: list[int],
    atol: float = 1e-4,
    rtol: float = 1e-3,
) -> list[dict[str, object]]:
    """여러 배치 크기에 대해 PyTorch vs ONNX Runtime 출력 오차를 검증합니다."""
    model.eval().cpu()
    # 추출된 ONNX 그래프의 연산자·타입·연결 무결성을 표준 체커로 먼저 검증합니다.
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    # CPUExecutionProvider로 세션을 열어 입출력 텐서 이름을 그래프 메타데이터에서 조회
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    rows: list[dict[str, object]] = []
    for bs in batch_sizes:
        # 동적 배치(dynamic_axes)가 정상 동작하는지 여러 배치 크기(1, 4, 8, 16)로 검증합니다.
        x = torch.randn(bs, 3, 32, 32)
        with torch.no_grad():
            pt_out = model(x).numpy()
        # ONNX Runtime은 NumPy 배열 딕셔너리 입력을 받아 출력 배열 리스트를 반환합니다.
        ort_out = session.run([output_name], {input_name: x.numpy()})[0]
        max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
        # 부동소수점 연산 순서 차이를 고려해 절대(atol)·상대(rtol) 오차 허용치로 동등성 판정
        passed = bool(np.allclose(pt_out, ort_out, atol=atol, rtol=rtol))
        rows.append(
            {
                "batch_size": bs,
                "onnx_size_mb": measure_model_size_mb(onnx_path),
                "max_abs_diff": f"{max_abs_diff:.6e}",
                "allclose_passed": passed,
            }
        )
    return rows


# %% [markdown]
# ## 실행 진입점 (`--dry-run` 지원)


# %%
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export TinyDefectCNN to ONNX & parity check")
    parser.add_argument("--dry-run", action="store_true", help="빠른 CPU 스모크 실행 모드")
    parser.add_argument("--seed", type=int, default=42, help="재현성 시드")
    parser.add_argument(
        "--output",
        type=str,
        default=str(OUTPUT_DIR / "ch05" / "tiny_defect_cnn.onnx"),
        help="출력 ONNX 파일 경로",
    )
    return parser.parse_known_args()[0]


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    onnx_path = Path(args.output)

    model = TinyDefectCNN().eval().cpu()
    dummy_input = torch.randn(1, 3, 32, 32)
    export_onnx_compat(model, dummy_input, onnx_path, dynamic_batch=True)

    batch_sizes = [1, 4] if args.dry_run else [1, 4, 8, 16]
    rows = verify_onnx_parity(model, onnx_path, batch_sizes=batch_sizes)
    save_benchmark_report("ch05_export_to_onnx_parity", rows, OUTPUT_DIR / "ch05")

    all_ok = all(bool(r["allclose_passed"]) for r in rows)
    print(f"ONNX export path={onnx_path}, all_parity_passed={all_ok}, dry_run={args.dry_run}")
    if not all_ok:
        raise RuntimeError("ONNX numerical parity check failed!")


if __name__ == "__main__":
    main()
