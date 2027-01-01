"""Ch03 Expert: KD(로짓+Feature 정렬), 백본 Pareto 선택기, PTQ(MinMax/Percentile/KL), STE QAT & 혼합 정밀도."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
from pydantic import BaseModel, Field

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import OUTPUT_DIR, load_calibration_batches, load_model_weights, load_serving_arrivals


class OptimizationConfig(BaseModel):
    temperature: float = Field(default=3.0, ge=1.0, le=10.0)
    feature_weight: float = Field(default=0.5, ge=0.0, le=5.0)
    calibration_percentile: float = Field(default=99.5, gt=90.0, lt=100.0)
    sensitivity_threshold: float = Field(default=0.15, gt=0.0)
    latency_budget_ms: float = Field(default=10.0, gt=0.0)
    seed: int = Field(default=42)


def softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    scaled = logits / temp
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=-1, keepdims=True)


def sqnr_db(orig: np.ndarray, recon: np.ndarray) -> float:
    sig = float(np.sum(orig.astype(np.float64) ** 2))
    noi = float(np.sum((orig.astype(np.float64) - recon.astype(np.float64)) ** 2))
    return float(10.0 * np.log10(sig / max(noi, 1e-18)))


def fake_quant_symmetric(x: np.ndarray, clip_max: float) -> np.ndarray:
    scale = max(clip_max / 127.0, 1e-8)
    clipped = np.clip(x, -clip_max, clip_max)
    q = np.round(clipped / scale)
    return q * scale


def kl_calibrate_clip(x: np.ndarray, num_candidates: int = 12) -> float:
    """엔트로피(KL-Divergence) 최소화를 통해 최적 대칭 클리핑 임계값을 탐색합니다."""
    abs_x = np.abs(x)
    max_val = float(np.max(abs_x))
    hist_ref, edges = np.histogram(abs_x, bins=64, range=(0.0, max_val + 1e-6))
    p = hist_ref.astype(np.float64) + 1e-9
    p /= p.sum()
    centers = 0.5 * (edges[:-1] + edges[1:])

    best_clip, best_kl = max_val, float("inf")
    for frac in np.linspace(0.2, 1.0, num_candidates):
        cand = max_val * float(frac)
        x_q = fake_quant_symmetric(abs_x, cand)
        hist_q, _ = np.histogram(x_q, bins=64, range=(0.0, max_val + 1e-6))
        q = hist_q.astype(np.float64) + 1e-9
        q /= q.sum()
        kl = float(np.sum(p * np.log(p / q)))
        if kl < best_kl:
            best_kl, best_clip = kl, cand
    if best_clip <= 0.0:
        return float(np.max(centers))
    return best_clip


def ste_qat_step(w: np.ndarray, target: np.ndarray, lr: float = 0.2) -> tuple[np.ndarray, float, float]:
    """Straight-Through Estimator(STE) 기반 가중치 업데이트."""
    clip_max = float(np.percentile(np.abs(w), 99.5))
    w_fq = fake_quant_symmetric(w, max(clip_max, 1e-6))
    loss_before = float(np.mean((w_fq - target) ** 2))
    grad_ste = 2.0 * (w_fq - target) / w.size
    w_next = w - lr * grad_ste
    w_fq_next = fake_quant_symmetric(w_next, max(float(np.percentile(np.abs(w_next), 99.5)), 1e-6))
    loss_after = float(np.mean((w_fq_next - target) ** 2))
    return w_next, loss_before, loss_after


def select_pareto_backbones(candidates: list[dict], latency_budget_ms: float) -> dict:
    """(지연시간 최소화, 정확도 최대화) 기준 Pareto Frontier 및 예산 내 최적 백본 선택."""
    frontier: list[dict] = []
    for c in candidates:
        dominated = any(
            (o["latency_ms"] <= c["latency_ms"] and o["accuracy"] >= c["accuracy"])
            and (o["latency_ms"] < c["latency_ms"] or o["accuracy"] > c["accuracy"])
            for o in candidates
        )
        if not dominated:
            frontier.append(c)
    frontier.sort(key=lambda x: x["latency_ms"])
    within_budget = [c for c in frontier if c["latency_ms"] <= latency_budget_ms]
    recommended = max(within_budget, key=lambda x: x["accuracy"]) if within_budget else frontier[0]
    return {
        "latency_budget_ms": latency_budget_ms,
        "frontier_names": [c["name"] for c in frontier],
        "recommended": recommended,
    }


def allocate_mixed_precision(sensitivities: dict[str, float], threshold: float) -> dict:
    """민감도가 임계값 이상인 레이어를 FP16, 나머지를 INT8로 할당합니다."""
    plan = {name: ("FP16" if sens >= threshold else "INT8") for name, sens in sensitivities.items()}
    bits = [16 if dtype == "FP16" else 8 for dtype in plan.values()]
    avg_bits = float(np.mean(bits)) if bits else 8.0
    return {"plan": plan, "avg_bitwidth": round(avg_bits, 2)}


def run_expert(config: OptimizationConfig | None = None) -> dict:
    cfg = config or OptimizationConfig()
    seed_everything(cfg.seed)

    weights = load_model_weights()
    calib = load_calibration_batches()
    workload = load_serving_arrivals()

    with measure_latency("ch03_kd_ptq_qat") as timer:
        # 1) KD: Temperature Softmax KL-Div + 중간 Feature MSE 정렬
        teacher_logits = weights["teacher_logits"]
        student_logits = weights["student_init_logits"]
        t_feat = weights["teacher_features"]
        s_feat = weights["student_features"]

        p_t = np.clip(softmax(teacher_logits, cfg.temperature), 1e-12, 1.0)
        p_s = np.clip(softmax(student_logits, cfg.temperature), 1e-12, 1.0)
        kl_loss = float(np.mean(np.sum(p_t * (np.log(p_t) - np.log(p_s)), axis=-1)) * (cfg.temperature ** 2))
        feat_mse = float(np.mean((t_feat - s_feat) ** 2))
        total_kd_loss = kl_loss + cfg.feature_weight * feat_mse

        # 2) 경량 백본 Pareto 선택기
        pareto = select_pareto_backbones(workload["backbone_candidates"], cfg.latency_budget_ms)

        # 3) 이상치 채널이 포함된 활성값 보정 텐서에서 PTQ 비교 (MinMax vs Percentile vs KL)
        x = calib["act_outliers"].astype(np.float64).ravel()
        clip_minmax = float(np.max(np.abs(x)))
        clip_pct = float(np.percentile(np.abs(x), cfg.calibration_percentile))
        clip_kl = kl_calibrate_clip(x)

        sqnr_minmax = sqnr_db(x, fake_quant_symmetric(x, clip_minmax))
        sqnr_pct = sqnr_db(x, fake_quant_symmetric(x, clip_pct))
        sqnr_kl = sqnr_db(x, fake_quant_symmetric(x, clip_kl))

        # 4) STE QAT 10-step 최적화
        w = weights["qat_w"].copy()
        target = weights["qat_target"]
        loss_start = None
        loss_end = 0.0
        for step in range(10):
            w, lb, la = ste_qat_step(w, target, lr=10.0)
            if step == 0:
                loss_start = lb
            loss_end = la

        # 5) 민감도 기반 혼합 정밀도 할당
        mp = allocate_mixed_precision(workload["layer_sensitivities"], cfg.sensitivity_threshold)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "ch03_quant_allocation.json"
    result = {
        "mode": "expert",
        "data_sources": [
            "data/models/conv_mlp_weights.npz",
            "data/calib/activation_batches.npz",
            "data/workloads/serving_arrivals.json",
        ],
        "kd": {"kl_loss": round(kl_loss, 4), "feat_mse": round(feat_mse, 4), "total_loss": round(total_kd_loss, 4)},
        "pareto_backbone": pareto,
        "ptq_sqnr_db": {
            "minmax": round(sqnr_minmax, 2),
            "percentile": round(sqnr_pct, 2),
            "kl": round(sqnr_kl, 2),
        },
        "qat_ste": {"loss_start": round(float(loss_start or 0.0), 5), "loss_end": round(float(loss_end), 5)},
        "mixed_precision": mp,
        "output_path": str(out_path.relative_to(_REPO_ROOT)),
        "elapsed_ms": timer["elapsed_ms"],
    }
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print_report("Ch03 Expert Report", run_expert())
