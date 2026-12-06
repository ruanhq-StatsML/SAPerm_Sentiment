"""Active gold routing for continuous evaluation under shift.

score ∝ a·shift_stress + b·silver_disagreement + c·|ψ| + d·mass_on_high_w_blocks
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def silver_disagreement(Z: np.ndarray, A: Optional[np.ndarray] = None) -> np.ndarray:
    """Per-row disagreement among silver labelers (variance of available votes)."""
    Z = np.asarray(Z, dtype=float)
    if A is None:
        return np.var(Z, axis=1)
    A = np.asarray(A, dtype=float)
    out = np.zeros(len(Z))
    for i in range(len(Z)):
        mask = A[i] > 0.5
        if mask.sum() <= 1:
            out[i] = 0.0
        else:
            out[i] = float(np.var(Z[i, mask]))
    return out


def block_local_sensitivity(
    X: np.ndarray,
    shares: np.ndarray,
    block_indices: Sequence[Sequence[int]],
) -> np.ndarray:
    """Row score: feature energy on high-shift blocks (share-weighted |x|)."""
    X = np.asarray(X, dtype=float)
    shares = np.asarray(shares, dtype=float)
    p = X.shape[1]
    col_w = np.zeros(p)
    for b, cols in enumerate(block_indices):
        for c in np.asarray(cols).ravel():
            col_w[int(c)] = shares[b]
    return np.abs(X) @ col_w


def _rank01(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    order = np.argsort(np.argsort(v))
    if len(v) <= 1:
        return np.zeros_like(v)
    return order.astype(float) / (len(v) - 1)


def active_gold_scores(
    *,
    shift_stress: np.ndarray,
    Z: np.ndarray,
    psi: Optional[np.ndarray] = None,
    X: Optional[np.ndarray] = None,
    shares: Optional[np.ndarray] = None,
    block_indices: Optional[Sequence[Sequence[int]]] = None,
    A: Optional[np.ndarray] = None,
    weights: tuple = (0.35, 0.30, 0.20, 0.15),
) -> np.ndarray:
    """Combine signals into a [0,1]-ish acquisition score."""
    a, b, c, d = weights
    s1 = _rank01(shift_stress)
    s2 = _rank01(silver_disagreement(Z, A=A))
    s3 = _rank01(np.abs(psi) if psi is not None else np.zeros(len(Z)))
    if X is not None and shares is not None and block_indices is not None:
        s4 = _rank01(block_local_sensitivity(X, shares, block_indices))
    else:
        s4 = np.zeros(len(Z))
    return a * s1 + b * s2 + c * s3 + d * s4


def route_gold(
    scores: np.ndarray,
    budget: int,
    already: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return indices to send to gold (size ≤ budget)."""
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    budget = int(max(0, min(budget, n)))
    mask = np.ones(n, dtype=bool)
    if already is not None:
        mask[np.asarray(already, dtype=int)] = False
    eligible = np.where(mask)[0]
    if budget == 0 or len(eligible) == 0:
        return np.array([], dtype=int)
    order = eligible[np.argsort(-scores[eligible])]
    return order[:budget]
