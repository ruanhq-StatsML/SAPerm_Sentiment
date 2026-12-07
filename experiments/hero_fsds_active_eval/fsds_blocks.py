"""Lightweight FSDS block shares for continuous eval (fast surrogate).

Full PermuCATE LOGO is available via ``experiments.deep_active_sampling.ood_vimp``;
for the HERO loop we use a cheap domain-classifier + residual block score that
preserves the same interface as ``penalty_FSDS`` / ``blockwise_po_risk``.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _as_share(raw: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw, dtype=float)
    raw = np.maximum(raw, 0.0)
    total = float(raw.sum())
    if total <= 1e-12:
        return np.ones(len(raw)) / max(len(raw), 1)
    return raw / total


def blockwise_shift_share(
    X_pre: np.ndarray,
    Y_pre: np.ndarray,
    X_cur: np.ndarray,
    Y_cur: np.ndarray,
    block_indices: Sequence[Sequence[int]],
    seed: int = 0,
) -> np.ndarray:
    """Block share of distribution-shift mass (domain RF importance + risk gap).

    Stacks pre/cur with domain T, fits a domain classifier, sums importances
    inside each block, and blends with leave-block-out risk increase on a
    quick outcome model fit on pre only.
    """
    X_pre = np.asarray(X_pre, dtype=float)
    X_cur = np.asarray(X_cur, dtype=float)
    Y_pre = np.asarray(Y_pre, dtype=float).ravel()
    Y_cur = np.asarray(Y_cur, dtype=float).ravel()
    X = np.vstack([X_pre, X_cur])
    T = np.concatenate([np.zeros(len(X_pre)), np.ones(len(X_cur))]).astype(int)

    clf = RandomForestClassifier(
        n_estimators=80, max_depth=6, random_state=seed, n_jobs=1
    )
    clf.fit(X, T)
    vimp = np.asarray(clf.feature_importances_, dtype=float)

    # outcome risk gap leave-one-block-out (regression on numeric Y; else class codes)
    y_all = np.concatenate([Y_pre, Y_cur])
    reg = RandomForestRegressor(
        n_estimators=60, max_depth=5, random_state=seed + 1, n_jobs=1
    )
    reg.fit(X_pre, Y_pre)
    base = float(np.mean((Y_cur - reg.predict(X_cur)) ** 2))

    raw = np.zeros(len(block_indices))
    for i, cols in enumerate(block_indices):
        cols = list(np.asarray(cols).ravel())
        raw[i] = float(np.sum(vimp[cols]))
        keep = [j for j in range(X.shape[1]) if j not in cols]
        if not keep:
            continue
        reg_b = RandomForestRegressor(
            n_estimators=40, max_depth=5, random_state=seed + 2 + i, n_jobs=1
        )
        reg_b.fit(X_pre[:, keep], Y_pre)
        risk_b = float(np.mean((Y_cur - reg_b.predict(X_cur[:, keep])) ** 2))
        raw[i] = 0.5 * raw[i] + 0.5 * max(risk_b - base, 0.0)
    return _as_share(raw)


def stable_columns(
    block_indices: Sequence[Sequence[int]],
    shares: np.ndarray,
    keep_frac: float = 0.5,
) -> List[int]:
    """Columns belonging to the lowest-share (most stable) blocks."""
    shares = np.asarray(shares, dtype=float)
    order = np.argsort(shares)  # ascending: stable first
    n_keep = max(1, int(np.ceil(len(order) * keep_frac)))
    keep_blocks = order[:n_keep]
    cols: List[int] = []
    for b in keep_blocks:
        cols.extend(list(np.asarray(block_indices[int(b)]).ravel()))
    return sorted(set(cols))


def po_row_residuals(
    X_pre: np.ndarray,
    Y_pre: np.ndarray,
    X_pool: np.ndarray,
    seed: int = 0,
) -> np.ndarray:
    """Cheap per-row shift stress: domain posterior × outcome residual rank."""
    X_pre = np.asarray(X_pre, dtype=float)
    X_pool = np.asarray(X_pool, dtype=float)
    Y_pre = np.asarray(Y_pre, dtype=float).ravel()
    n0, n1 = len(X_pre), len(X_pool)
    X = np.vstack([X_pre, X_pool])
    T = np.concatenate([np.zeros(n0), np.ones(n1)]).astype(int)
    dom = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=seed),
    )
    dom.fit(X, T)
    p_cur = dom.predict_proba(X_pool)[:, 1]
    reg = RandomForestRegressor(
        n_estimators=60, max_depth=5, random_state=seed, n_jobs=1
    )
    reg.fit(X_pre, Y_pre)
    resid = (Y_pre.mean() - reg.predict(X_pool)) ** 2  # no Y on pool → use mean target proxy
    # Prefer domain novelty; blend residual structure from features
    score = 0.7 * p_cur + 0.3 * (resid / (resid.max() + 1e-8))
    return np.asarray(score, dtype=float)


class GaussianTS:
    """Thompson arm over blocks with FSDS penalty (from uploaded fsds_thompson)."""

    def __init__(self, k: int):
        self.k = int(k)
        self.mu = np.zeros(k)
        self.n = np.zeros(k)
        self.m2 = np.zeros(k)

    def draw(self, w: np.ndarray, lam: float, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        w = np.asarray(w, dtype=float)
        out = np.empty(self.k)
        for j in range(self.k):
            count = float(self.n[j])
            var = self.m2[j] / (count - 1.0) if count >= 2 else 1.0
            se = np.sqrt(max(var, 1e-8) / max(count, 1.0))
            out[j] = rng.normal(self.mu[j], se) - lam * float(w[j])
        return out

    def update(self, arm: int, reward: float) -> None:
        r = float(reward)
        self.n[arm] += 1.0
        delta = r - self.mu[arm]
        self.mu[arm] += delta / self.n[arm]
        self.m2[arm] += delta * (r - self.mu[arm])

    def reset(self) -> None:
        self.__init__(self.k)
