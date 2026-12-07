"""OOD score transforms from the Uniform Notes (§2).

Distinguish:
  - signed τ̂(x)
  - magnitude s(x) = min{1, τ̂(x)² / c²}
  - attribution shares h_k = b_k / Σ b_j
  - residual second moment for PAI: r²
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def magnitude_score(tau_hat: np.ndarray, c: float = 1.0) -> np.ndarray:
    """s(x) = min{1, τ̂(x)² / c²} ∈ [0, 1]."""
    t = np.asarray(tau_hat, dtype=float).ravel()
    c2 = max(float(c) ** 2, 1e-12)
    return np.minimum(1.0, (t ** 2) / c2)


def attribution_shares(raw: np.ndarray) -> np.ndarray:
    """h_k = b_k / Σ b_j for nonnegative scores; flat 1/K if sum=0."""
    b = np.maximum(np.asarray(raw, dtype=float).ravel(), 0.0)
    total = float(b.sum())
    if total <= 1e-12:
        return np.ones(len(b)) / max(len(b), 1)
    return b / total


def residual_second_moment(
    y: np.ndarray,
    f: np.ndarray,
) -> np.ndarray:
    """r_i² = (Y_i - f_i)² — PAI / PPI residual object."""
    return (np.asarray(y, dtype=float).ravel() - np.asarray(f, dtype=float).ravel()) ** 2


def pai_draw_probs(
    residual_var_hat: np.ndarray,
    *,
    uniform_floor: float = 0.05,
    already: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Equal-cost PAI criterion: q ∝ √E[r²|X] with uniform floor (notes §7.1).

    π = (1-ε) · normalize(√v) + ε · Uniform(eligible).
    """
    v = np.maximum(np.asarray(residual_var_hat, dtype=float).ravel(), 0.0)
    n = len(v)
    eligible = np.ones(n, dtype=bool)
    if already is not None and len(already):
        eligible[np.asarray(already, dtype=int)] = False
    if not eligible.any():
        return np.zeros(n)

    root = np.sqrt(v)
    root[~eligible] = 0.0
    s = root.sum()
    if s <= 1e-12:
        acq = eligible.astype(float) / eligible.sum()
    else:
        acq = root / s
    eps = float(np.clip(uniform_floor, 0.0, 1.0))
    uni = eligible.astype(float) / eligible.sum()
    pi = (1.0 - eps) * acq + eps * uni
    pi[~eligible] = 0.0
    pi /= pi.sum()
    return pi


def exponential_tilt(
    base: np.ndarray,
    s: np.ndarray,
    lam: float,
) -> np.ndarray:
    """q_λ(i) ∝ q0(i) exp(-λ s_i), s∈[0,1]. Max relative tilt e^{|λ|} (notes §3)."""
    q0 = np.asarray(base, dtype=float).ravel()
    s = np.asarray(s, dtype=float).ravel()
    q0 = np.maximum(q0, 0.0)
    if q0.sum() <= 0:
        q0 = np.ones_like(q0)
    w = q0 * np.exp(-float(lam) * np.clip(s, 0.0, 1.0))
    return w / w.sum()


def raw_gap_score(
    y_pre: np.ndarray,
    y_cur: np.ndarray,
    X_pre: np.ndarray,
    X_cur: np.ndarray,
) -> float:
    """Crude mean-gap proxy (not conditional). For ablation only."""
    return float(np.abs(np.mean(y_cur) - np.mean(y_pre)))
