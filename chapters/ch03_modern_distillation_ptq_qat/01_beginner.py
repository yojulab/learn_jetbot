"""Ch03 Beginner: 오프라인 Teacher/Student 로짓 기반 Temperature Softmax KL-Divergence 지식 증류 손실."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from shared.env_config import print_report
from shared.lecture_data import load_model_weights


def softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    scaled = logits / temp
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def kd_kl_loss(student_logits: np.ndarray, teacher_logits: np.ndarray, temp: float = 3.0) -> float:
    p_t = np.clip(softmax(teacher_logits, temp), 1e-12, 1.0)
    p_s = np.clip(softmax(student_logits, temp), 1e-12, 1.0)
    kl = np.sum(p_t * (np.log(p_t) - np.log(p_s)), axis=-1)
    return float(np.mean(kl) * (temp ** 2))


def run_beginner() -> dict:
    weights = load_model_weights()
    teacher = weights["teacher_logits"]
    student_init = weights["student_init_logits"]
    student_aligned = weights["student_aligned_logits"]

    loss_before = kd_kl_loss(student_init, teacher, temp=3.0)
    loss_after = kd_kl_loss(student_aligned, teacher, temp=3.0)

    return {
        "mode": "beginner",
        "data_source": "data/models/conv_mlp_weights.npz",
        "kd_loss_before": round(loss_before, 4),
        "kd_loss_after": round(loss_after, 4),
        "improved": bool(loss_after < loss_before),
    }


if __name__ == "__main__":
    print_report("Ch03 Beginner Report", run_beginner())
