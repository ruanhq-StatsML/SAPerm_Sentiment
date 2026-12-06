"""Conventional tabular feature engineering (no fine-tuning).

Raw columns are noisy measurements. Engineered columns (ratios, interactions,
bins) carry the label / shift signal.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


FEATURE_BLOCKS = ("raw", "engineered", "both")


def engineer_matrix(X_raw: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """Build conventional FE block from raw numeric matrix (n, p>=4)."""
    X = np.asarray(X_raw, dtype=float)
    if X.ndim != 2 or X.shape[1] < 4:
        raise ValueError("need raw matrix with >= 4 columns")
    n, p = X.shape
    cols: List[np.ndarray] = []
    names: List[str] = []
    eps = 1e-6

    r01 = X[:, 0] / (np.abs(X[:, 1]) + eps)
    r23 = X[:, 2] / (np.abs(X[:, 3]) + eps)
    cols += [r01, r23, np.log1p(np.abs(X[:, 0])), np.log1p(np.abs(X[:, 2]))]
    names += ["ratio_0_1", "ratio_2_3", "log1p_abs_0", "log1p_abs_2"]

    for i, j in ((0, 1), (0, 2), (1, 3), (2, 3)):
        cols.append(X[:, i] * X[:, j])
        names.append(f"inter_{i}_{j}")

    for j in range(min(4, p)):
        ranks = X[:, j].argsort().argsort().astype(float) / max(n - 1, 1)
        cols.append(ranks)
        names.append(f"rankpct_{j}")
        cols.append((ranks > 0.75).astype(float))
        names.append(f"hi_bin_{j}")

    cols.append(X[:, :4].mean(axis=1))
    cols.append(X[:, :4].std(axis=1))
    cols.append(np.abs(X[:, :4]).max(axis=1))
    names += ["row_mean_4", "row_std_4", "row_maxabs_4"]

    return np.column_stack(cols), names


def engineer_matrix_mild(X_raw: np.ndarray, k: int = 6) -> Tuple[np.ndarray, List[str]]:
    """Mild FE for already-informative tables: z-scores + pairwise products on top-k."""
    X = np.asarray(X_raw, dtype=float)
    k = int(min(k, X.shape[1]))
    Z = X[:, :k]
    mu, sd = Z.mean(0), Z.std(0) + 1e-6
    Zs = (Z - mu) / sd
    cols = [Zs[:, j] for j in range(k)]
    names = [f"z_{j}" for j in range(k)]
    for i in range(k):
        for j in range(i + 1, k):
            cols.append(Zs[:, i] * Zs[:, j])
            names.append(f"zinter_{i}_{j}")
    # a few ratios on first pairs
    for i, j in ((0, 1), (2, 3)):
        if j < k:
            cols.append(Zs[:, i] / (np.abs(Zs[:, j]) + 1e-6))
            names.append(f"zratio_{i}_{j}")
    return np.column_stack(cols), names


def select_block(
    X_raw: np.ndarray,
    block: str,
    recipe: str = "structural",
) -> Tuple[np.ndarray, List[str]]:
    """recipe: structural (ratio-heavy) | mild (for already-strong raw tables)."""
    X_raw = np.asarray(X_raw, dtype=float)
    raw_names = [f"raw_{j}" for j in range(X_raw.shape[1])]
    if block == "raw":
        return X_raw, raw_names
    if recipe == "mild":
        eng, eng_names = engineer_matrix_mild(X_raw)
    else:
        eng, eng_names = engineer_matrix(X_raw)
    if block == "engineered":
        return eng, eng_names
    if block == "both":
        return np.hstack([X_raw, eng]), raw_names + eng_names
    raise KeyError(f"unknown block {block}; choose from {FEATURE_BLOCKS}")


def _labels_from_score(score: np.ndarray, rs: np.random.Generator) -> np.ndarray:
    z = np.clip(score, -20.0, 20.0)
    prob = 1.0 / (1.0 + np.exp(-z))
    return (rs.uniform(size=len(score)) < prob).astype(int)


def make_shift_dgp(
    n: int = 400,
    p_noise: int = 8,
    seed: int = 0,
    kind: str = "concept",
) -> Dict[str, np.ndarray]:
    """Two environments. Label / concept signal = nonlinear FE geometry.

    kind:
      null      — identical laws (Type-I for joint C2ST)
      covariate — only noise-dim means shift; label rule fixed
      concept   — P(Y|X) flips the FE score; P(X) unchanged
    """
    rng = np.random.default_rng(seed)
    p = 4 + p_noise

    def draw_X(rs: np.random.Generator) -> np.ndarray:
        X = rs.normal(size=(n, p))
        # make ratio hard from linear views: col1 ≈ scale * col0 + small noise
        scale = np.exp(0.4 * rs.normal(size=n))
        X[:, 0] = rs.normal(size=n)
        X[:, 1] = scale * X[:, 0] + 0.05 * rs.normal(size=n)
        X[:, 2] = rs.normal(size=n)
        X[:, 3] = rs.normal(size=n)
        return X

    X0 = draw_X(rng)
    X1 = draw_X(rng)

    def fe_score(X: np.ndarray, flip: bool = False) -> np.ndarray:
        r01 = X[:, 0] / (np.abs(X[:, 1]) + 1e-6)  # ~ 1/scale
        inter = X[:, 2] * X[:, 3]
        s = 3.5 * (r01 - np.median(r01)) + 2.0 * inter
        return -s if flip else s

    if kind == "null":
        Y0 = _labels_from_score(fe_score(X0, False), rng)
        Y1 = _labels_from_score(fe_score(X1, False), rng)
    elif kind == "covariate":
        X1[:, 4:] = X1[:, 4:] + 1.6
        Y0 = _labels_from_score(fe_score(X0, False), rng)
        Y1 = _labels_from_score(fe_score(X1, False), rng)
    elif kind == "concept":
        Y0 = _labels_from_score(fe_score(X0, False), rng)
        Y1 = _labels_from_score(fe_score(X1, True), rng)
    else:
        raise KeyError(kind)

    return {"X0": X0, "X1": X1, "Y0": Y0, "Y1": Y1, "kind": np.array([kind])}
