"""learn_optimization_mlops 지연시간(p50/p95/p99)·FPS·용량·VRAM 측정 및 리포터."""

from __future__ import annotations

import io
import json
import resource
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn


def measure_latency(fn: Callable[[], Any], warmup: int = 3, runs: int = 20) -> dict[str, float]:
    """워밍업 후 p50/p95/p99 지연시간(ms)과 평균 FPS를 측정합니다."""
    # 초기 실행 시 발생하는 커널 컴파일·캐시 적재·메모리 할당 비용을 제거하기 위한 워밍업
    for _ in range(max(0, warmup)):
        fn()
    # CUDA 연산은 비동기(async)이므로 타이머 시작/종료 전 GPU 작업 완료를 동기화합니다.
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    timings_ms: list[float] = []
    for _ in range(max(1, runs)):
        # 단조 증가(monotonic) 고정밀 타이머인 perf_counter()로 밀리초(ms) 단위 측정
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(timings_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    # 평균값보다 이상치에 강건한 백분위수(p50=중앙값, p95/p99=꼬리 지연시간)를 함께 반환합니다.
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "mean_ms": round(mean_ms, 3),
        # 1초(1000ms) / 평균 지연시간(ms)으로 초당 호출 수(FPS) 환산 (0 나눗셈 방지)
        "fps": round(1000.0 / max(mean_ms, 1e-6), 2),
    }


def measure_model_size_mb(model_or_path: nn.Module | Path | str) -> float:
    """모델 state_dict 직렬화 크기 또는 파일 크기(MB)를 반환합니다."""
    # ONNX 등 디스크 파일 경로가 전달되면 실제 파일 바이트 크기를 MB로 환산합니다.
    if isinstance(model_or_path, (str, Path)):
        p = Path(model_or_path)
        return round(p.stat().st_size / (1024.0 * 1024.0), 4) if p.exists() else 0.0
    # PyTorch 모듈은 메모리 버퍼(BytesIO)에 state_dict를 직렬화해 정확한 저장 용량을 측정합니다.
    buf = io.BytesIO()
    torch.save(model_or_path.state_dict(), buf)
    return round(len(buf.getvalue()) / (1024.0 * 1024.0), 4)


def measure_memory_mb() -> float:
    """CUDA 가용 시 max_memory_allocated(MB), CPU 환경에서는 프로세스 RSS(MB)를 반환합니다."""
    if torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
    # CPU 환경에서는 OS가 기록한 프로세스 최대 상주 메모리(Peak RSS)를 사용합니다.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux는 KB, macOS는 bytes 단위이므로 크기 임계치로 단위를 판별해 MB로 통일합니다.
    if rss > 10_000_000:
        return round(rss / (1024.0 * 1024.0), 2)
    return round(rss / 1024.0, 2)


def format_before_after_table(rows: Sequence[dict[str, Any]]) -> str:
    """정량 비교 딕셔너리 리스트를 Markdown Before/After 표 문자열로 변환합니다."""
    if not rows:
        return "(no benchmark rows)"
    # 첫 번째 행의 키 순서를 표 컬럼 헤더로 사용합니다.
    cols = list(rows[0].keys())
    header = "| " + " | ".join(cols) + " |"
    # 첫 컬럼은 좌측 정렬, 나머지 수치/상태 컬럼은 가운데 정렬로 가독성을 높입니다.
    sep = "| " + " | ".join([":---"] + [":---:"] * (len(cols) - 1)) + " |"
    lines = [header, sep]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines)


def save_benchmark_report(
    name: str,
    rows: Sequence[dict[str, Any]],
    output_dir: Path | str,
    print_table: bool = True,
) -> tuple[Path, Path]:
    """Before vs. After 벤치마크 표를 콘솔 출력하고 Markdown + JSON 파일로 저장합니다."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    md = format_before_after_table(rows)
    if print_table:
        print(f"\n=== Benchmark Report: {name} ===\n{md}\n")
    # 사람이 읽기 쉬운 Markdown(.md)과 자동화/후처리용 구조화 JSON(.json)을 동시에 저장합니다.
    md_path = out / f"{name}.md"
    json_path = out / f"{name}.json"
    md_path.write_text(f"# {name}\n\n{md}\n", encoding="utf-8")
    json_path.write_text(json.dumps(list(rows), indent=2, ensure_ascii=False), encoding="utf-8")
    return md_path, json_path


def export_onnx_compat(
    model: nn.Module,
    dummy_input: torch.Tensor,
    onnx_path: Path | str,
    input_name: str = "input",
    output_name: str = "logits",
    dynamic_batch: bool = True,
) -> Path:
    """PyTorch 2.x 환경에서 동적 배치 지원 ONNX 모델을 안전하게 추출합니다."""
    path = Path(onnx_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Dropout/BatchNorm이 추론 동작으로 고정되도록 eval() 및 CPU 텐서로 맞춘 뒤 trace 합니다.
    model_eval = model.eval().cpu()
    inp = dummy_input.detach().cpu()
    # dynamic_axes의 0번 축을 'batch'로 지정해 추론 시 임의 배치 크기(1, 4, 8 등)를 허용합니다.
    dynamic_axes = {input_name: {0: "batch"}, output_name: {0: "batch"}} if dynamic_batch else None
    try:
        # PyTorch 2.x 최신 버전에서는 레거시 exporter를 명시(dynamo=False)해 호환성을 확보합니다.
        torch.onnx.export(
            model_eval,
            inp,
            str(path),
            input_names=[input_name],
            output_names=[output_name],
            dynamic_axes=dynamic_axes,
            opset_version=17,
            dynamo=False,
        )
    except TypeError:
        # dynamo 인자가 없는 구버전 PyTorch에서는 해당 옵션을 제외하고 동일하게 추출합니다.
        torch.onnx.export(
            model_eval,
            inp,
            str(path),
            input_names=[input_name],
            output_names=[output_name],
            dynamic_axes=dynamic_axes,
            opset_version=17,
        )
    return path
