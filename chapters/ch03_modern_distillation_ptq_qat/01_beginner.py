"""Ch03 Beginner: Temperature Softmax KL-Divergence 지식 증류 손실."""

from __future__ import annotations

import numpy as np

from shared.env_config import print_report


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
    teacher = np.array([[4.0, 2.0, 0.5, -1.0], [1.0, 3.5, 1.2, -0.5]], dtype=np.float64)
    student_init = np.array([[0.5, 0.4, 0.3, 0.2], [0.2, 0.1, 0.5, 0.4]], dtype=np.float64)
    student_aligned = teacher * 0.9 + 0.05

    loss_before = kd_kl_loss(student_init, teacher, temp=3.0)
    loss_after = kd_kl_loss(student_aligned, teacher, temp=3.0)

    return {
        "mode": "beginner",
        "kd_loss_before": round(loss_before, 4),
        "kd_loss_after": round(loss_after, 4),
        "improved": bool(loss_after < loss_before),
    }


if __name__ == "__main__":
    print_report("Ch03 Beginner Report", run_beginner())
