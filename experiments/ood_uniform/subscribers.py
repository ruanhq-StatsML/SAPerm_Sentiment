"""Decision subscribers on the OOD weight bus (notes §§4–7).

Interfaces differ in units — do not transfer numeric λ across them.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from experiments.ood_uniform.scores import (
    exponential_tilt,
    magnitude_score,
    pai_draw_probs,
    residual_second_moment,
)


def sampler_tilt_weights(
    s: np.ndarray,
    lam: float,
    base: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Posttraining / SFT sampler: q_λ ∝ q0 exp(-λ s)."""
    n = len(s)
    if base is None:
        base = np.ones(n) / n
    return exponential_tilt(base, s, lam)


def doe_precision_weights(s: np.ndarray, lam: float) -> np.ndarray:
    """Mixture DoE: dimensionless factor (1 + λ s), renormalized as recipe prior mass."""
    s = np.clip(np.asarray(s, dtype=float).ravel(), 0.0, 1.0)
    w = 1.0 + float(lam) * s
    return w / w.sum()


def bandit_taxed_utility(u: np.ndarray, h: np.ndarray, lam: float) -> np.ndarray:
    """Taxed utility ũ = u - λ h (notes §8.1)."""
    return np.asarray(u, dtype=float) - float(lam) * np.asarray(h, dtype=float)


def pai_select(
    X_pool: np.ndarray,
    y_labeled: np.ndarray,
    X_labeled: np.ndarray,
    *,
    budget: int,
    uniform_floor: float = 0.05,
    use_po_features: bool = False,
    tau_hat_pool: Optional[np.ndarray] = None,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Pro-active inference style draw: q ∝ √Ê[r²|X] (+ optional PO covariates)."""
    X_pool = np.asarray(X_pool, dtype=float)
    X_labeled = np.asarray(X_labeled, dtype=float)
    y_labeled = np.asarray(y_labeled, dtype=float).ravel()

    f = RandomForestRegressor(
        n_estimators=80, max_depth=6, random_state=seed, n_jobs=1
    )
    f.fit(X_labeled, y_labeled)
    pred_lab = f.predict(X_labeled)
    r2 = residual_second_moment(y_labeled, pred_lab)

    # model residual second moment on labeled; predict on pool
    feat_lab = X_labeled
    feat_pool = X_pool
    if use_po_features and tau_hat_pool is not None:
        # use |τ̂|, τ̂² as extra covariates on pool; on labeled approximate with 0 if unknown
        tau_lab = np.zeros(len(X_labeled))
        feat_lab = np.column_stack([X_labeled, np.abs(tau_lab), tau_lab ** 2])
        tau_pool = np.asarray(tau_hat_pool, dtype=float).ravel()
        feat_pool = np.column_stack([X_pool, np.abs(tau_pool), tau_pool ** 2])

    g = RandomForestRegressor(
        n_estimators=60, max_depth=5, random_state=seed + 1, n_jobs=1
    )
    g.fit(feat_lab, r2)
    v_hat = np.maximum(g.predict(feat_pool), 0.0)
    pi = pai_draw_probs(v_hat, uniform_floor=uniform_floor)

    rng = np.random.default_rng(seed)
    budget = int(min(max(budget, 0), len(X_pool)))
    picks: list[int] = []
    pi_work = pi.copy()
    for _ in range(budget):
        if pi_work.sum() <= 0:
            break
        pi_work = pi_work / pi_work.sum()
        j = int(rng.choice(len(X_pool), p=pi_work))
        picks.append(j)
        pi_work[j] = 0.0
    return np.asarray(picks, dtype=int), pi, {"mean_v_hat": float(np.mean(v_hat))}


def hajek_mu(y: np.ndarray, picked: np.ndarray, pi: np.ndarray, clip: float = 1e-3) -> float:
    if len(picked) == 0:
        return float("nan")
    w = 1.0 / np.clip(pi[picked], clip, 1.0)
    return float(np.sum(w * y[picked]) / np.sum(w))
