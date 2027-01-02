"""PTQ INT8 평가기: FP32 vs Dynamic INT8 vs Static INT8 비교 (ARM64/CPU 안전 폴백)."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from shared.benchmark_utils import (
    measure_latency,
    measure_model_size_mb,
    save_benchmark_report,
)
from shared.config import OUTPUT_DIR, get_quant_engine, set_seed
from shared.dummy_model import TinyDefectCNN, make_opt_dataset


class QuantizableTinyDefectCNN(nn.Module):
    """Static PTQ(QuantStub/DeQuantStub) 호환 래퍼 모델."""

    def __init__(self, base: TinyDefectCNN) -> None:
        super().__init__()
        # QuantStub: 입력 FP32 텐서를 INT8 도메인으로 양자화하는 진입 지점
        self.quant = torch.ao.quantization.QuantStub()
        self.model = copy.deepcopy(base)
        # DeQuantStub: 최종 로짓을 다시 FP32로 되돌려 후속 softmax/평가와 호환
        self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.quant(x)
        x = self.model(x)
        return self.dequant(x)


def train_baseline(model: nn.Module, loader: DataLoader, epochs: int = 2) -> None:
    """양자화 비교의 기준이 될 FP32 모델을 학습합니다."""
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for images, labels in loader:
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, loader: DataLoader) -> float:
    """평가 데이터셋 기준 분류 정확도(%)를 계산합니다."""
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        preds = model(images).argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += int(labels.size(0))
    return round(100.0 * correct / max(total, 1), 2)


def benchmark_variant(
    name: str,
    model: nn.Module,
    val_loader: DataLoader,
    sample: torch.Tensor,
    engine: str,
    runs: int = 12,
    note: str = "ok",
) -> dict[str, object]:
    """각 정밀도 변형(FP32/Dynamic/Static)의 크기·정확도·지연시간·FPS를 측정합니다."""
    model.eval()
    with torch.no_grad():
        lat = measure_latency(lambda: model(sample), warmup=2, runs=runs)
    return {
        "variant": name,
        "engine": engine,
        "size_mb": measure_model_size_mb(model),
        "acc_pct": evaluate_accuracy(model, val_loader),
        "p50_ms": lat["p50_ms"],
        "p95_ms": lat["p95_ms"],
        "fps": lat["fps"],
        "status": note,
    }


def try_dynamic_int8(base_model: nn.Module) -> tuple[nn.Module | None, str]:
    """캘리브레이션 없이 가중치만 INT8로 변환하는 Dynamic PTQ를 시도합니다."""
    try:
        # Dynamic PTQ는 주로 Linear 계층 가중치를 양자화하고 활성화는 추론 시 동적 양자화합니다.
        q_model = torch.ao.quantization.quantize_dynamic(
            copy.deepcopy(base_model).cpu().eval(),
            {nn.Linear},
            dtype=torch.qint8,
        )
        return q_model, "ok"
    except Exception as exc:
        return None, f"fallback({type(exc).__name__})"


def try_static_int8(
    base_model: nn.Module,
    calib_loader: DataLoader,
    engine: str,
) -> tuple[nn.Module | None, str]:
    """대표 데이터로 활성화 분포를 관측(Calibration)한 뒤 Static INT8로 변환합니다."""
    if engine == "none":
        return None, "skipped(no_engine)"
    try:
        wrapped = QuantizableTinyDefectCNN(base_model).cpu().eval()
        # 아키텍처에 맞는 qnnpack/fbgemm 기본 양자화 설정을 부착합니다.
        wrapped.qconfig = torch.ao.quantization.get_default_qconfig(engine)
        # 1) prepare: 계층 입출력에 Observer를 삽입해 min/max 통계를 수집할 준비
        prepared = torch.ao.quantization.prepare(wrapped, inplace=False)
        # 2) calibration: 소량의 입력 배치를 흘려보내 활성화 스케일/영점 추정
        with torch.no_grad():
            for images, _ in calib_loader:
                prepared(images.cpu())
        # 3) convert: 수집된 통계를 바탕으로 실제 INT8 양자화 모듈로 치환
        converted = torch.ao.quantization.convert(prepared, inplace=False)
        return converted, "ok"
    except Exception as exc:
        # 지원되지 않는 연산/백엔드 조합일 경우 예외를 잡아 fallback 상태로 안전하게 기록
        return None, f"fallback({type(exc).__name__})"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PTQ INT8 Evaluator (FP32 vs Dynamic vs Static)")
    parser.add_argument("--dry-run", action="store_true", help="빠른 CPU 스모크 실행 모드")
    parser.add_argument("--seed", type=int, default=42, help="재현성 시드")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    engine = get_quant_engine()
    print(f"Selected quantization engine: {engine}")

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
    sample = torch.randn(4, 3, 32, 32)

    fp32_model = TinyDefectCNN().cpu()
    train_baseline(fp32_model, train_loader, epochs=epochs)

    rows = [
        benchmark_variant("fp32_baseline", fp32_model, val_loader, sample, engine, runs=runs),
    ]

    dyn_model, dyn_status = try_dynamic_int8(fp32_model)
    if dyn_model is not None:
        rows.append(
            benchmark_variant("int8_dynamic", dyn_model, val_loader, sample, engine, runs=runs)
        )
    else:
        rows.append(
            {
                "variant": "int8_dynamic",
                "engine": engine,
                "size_mb": "n/a",
                "acc_pct": "n/a",
                "p50_ms": "n/a",
                "p95_ms": "n/a",
                "fps": "n/a",
                "status": dyn_status,
            }
        )

    static_model, static_status = try_static_int8(fp32_model, val_loader, engine)
    if static_model is not None:
        rows.append(
            benchmark_variant("int8_static", static_model, val_loader, sample, engine, runs=runs)
        )
    else:
        rows.append(
            {
                "variant": "int8_static",
                "engine": engine,
                "size_mb": "n/a",
                "acc_pct": "n/a",
                "p50_ms": "n/a",
                "p95_ms": "n/a",
                "fps": "n/a",
                "status": static_status,
            }
        )

    save_benchmark_report("ch04_ptq_int8_evaluator", rows, OUTPUT_DIR / "ch04")
    print(f"Done (engine={engine}, static_status={static_status}, dry_run={args.dry_run}).")


if __name__ == "__main__":
    main()
