"""Synthetic continuous-eval world: gold Y*, heterogeneous silver judges, shift."""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def make_blocks(p: int = 12, n_blocks: int = 3) -> List[List[int]]:
    sizes = [p // n_blocks] * n_blocks
    for i in range(p - sum(sizes)):
        sizes[i] += 1
    blocks, start = [], 0
    for s in sizes:
        blocks.append(list(range(start, start + s)))
        start += s
    return blocks


def generate_stream(
    n_hist: int = 2000,
    n_cur: int = 800,
    p: int = 12,
    shift_at: int | None = None,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Feature stream with concept/covariate mix after ``shift_at``."""
    rng = np.random.default_rng(seed)
    if shift_at is None:
        shift_at = n_hist
    n = n_hist + n_cur
    X = rng.normal(size=(n, p))
    # scale structure in first block (ratio-like)
    scale = np.exp(0.35 * rng.normal(size=n))
    X[:, 0] = rng.normal(size=n)
    X[:, 1] = scale * X[:, 0] + 0.05 * rng.normal(size=n)

    def score(Xrow: np.ndarray, regime: str) -> np.ndarray:
        r01 = Xrow[:, 0] / (np.abs(Xrow[:, 1]) + 1e-6)
        inter = Xrow[:, 2] * Xrow[:, 3]
        if regime == "pre":
            return 2.2 * (r01 - np.median(r01)) + 1.4 * inter + 0.3 * Xrow[:, 4]
        # post: concept flip on FE score + covariate bump on last block
        return -2.0 * (r01 - np.median(r01)) - 1.2 * inter + 0.2 * Xrow[:, 5]

    s = np.zeros(n)
    s[:shift_at] = score(X[:shift_at], "pre")
    s[shift_at:] = score(X[shift_at:], "post")
    X[shift_at:, 8:] = X[shift_at:, 8:] + 1.4  # covariate bump on last block
    prob = 1.0 / (1.0 + np.exp(-np.clip(s, -20, 20)))
    Y = (rng.uniform(size=n) < prob).astype(int)
    return {
        "X": X,
        "Y": Y,
        "shift_at": np.array([shift_at]),
        "n_hist": np.array([n_hist]),
        "n_cur": np.array([n_cur]),
    }


def silver_from_gold(
    Y: np.ndarray,
    m: int = 5,
    alpha: np.ndarray | None = None,
    beta: np.ndarray | None = None,
    seed: int = 1,
    drop_prob: float = 0.1,
) -> Dict[str, np.ndarray]:
    """Simulate m silver labelers with heterogeneous (α, β)."""
    rng = np.random.default_rng(seed)
    Y = np.asarray(Y, dtype=int).ravel()
    n = len(Y)
    if alpha is None:
        # mixed quality pool (HERO Fig.1 style spread)
        alpha = np.array([0.92, 0.80, 0.65, 0.55, 0.70][:m], dtype=float)
    if beta is None:
        beta = np.array([0.90, 0.75, 0.60, 0.85, 0.50][:m], dtype=float)
    alpha = np.asarray(alpha, dtype=float)[:m]
    beta = np.asarray(beta, dtype=float)[:m]
    Z = np.zeros((n, m), dtype=int)
    A = (rng.uniform(size=(n, m)) > drop_prob).astype(int)
    for j in range(m):
        for i in range(n):
            if A[i, j] == 0:
                continue
            if Y[i] == 1:
                Z[i, j] = int(rng.uniform() < alpha[j])
            else:
                Z[i, j] = int(rng.uniform() > beta[j])  # FP rate = 1-β
    return {"Z": Z, "A": A, "alpha_true": alpha, "beta_true": beta}
