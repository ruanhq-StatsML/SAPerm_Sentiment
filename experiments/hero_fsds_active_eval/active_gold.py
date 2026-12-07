"""Active / explore-traffic gold routing for continuous evaluation under shift.

Production framing
------------------
- **Exploit lane**: HERO-2* μ̂ from silver + historical (α,β), CV on FSDS-stable blocks.
- **Explore lane**: a known-propensity gold budget (mixture of acquisition + uniform)
  that (i) refreshes labeler calibration and (ii) yields an IPW audit of μ.

score ∝ a·shift_stress + b·silver_disagreement + c·|ψ| + d·mass_on_high_w_blocks
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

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
    """Combine signals into a ranked acquisition score."""
    a, b, c, d = weights
    s1 = _rank01(shift_stress)
    s2 = _rank01(silver_disagreement(Z, A=A))
    s3 = _rank01(np.abs(psi) if psi is not None else np.zeros(len(Z)))
    if X is not None and shares is not None and block_indices is not None:
        s4 = _rank01(block_local_sensitivity(X, shares, block_indices))
    else:
        s4 = np.zeros(len(Z))
    return a * s1 + b * s2 + c * s3 + d * s4


def acquisition_to_propensity(
    scores: np.ndarray,
    *,
    temperature: float = 0.35,
    explore_eps: float = 0.15,
    already: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Known selection propensity for explore traffic (OOD-Uniform PAI floor).

    π = (1-ε) · softmax(score / T) + ε · Uniform(eligible).
    The ε-floor keeps Horvitz–Thompson / Hájek weights bounded (≤ m/ε).
    Masks already-labeled rows to probability 0 and renorms.
    """
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    eligible = np.ones(n, dtype=bool)
    if already is not None and len(already):
        eligible[np.asarray(already, dtype=int)] = False
    if not eligible.any():
        return np.zeros(n)

    s = scores.copy()
    s[~eligible] = -np.inf
    # numerical softmax
    finite = np.isfinite(s)
    if not finite.any():
        pi = eligible.astype(float) / eligible.sum()
        return pi
    s_fin = s[finite]
    t = max(float(temperature), 1e-3)
    z = (s_fin - np.max(s_fin)) / t
    soft = np.zeros(n)
    soft[finite] = np.exp(z)
    soft_sum = soft.sum()
    if soft_sum <= 0:
        soft[eligible] = 1.0
        soft_sum = soft[eligible].sum()
    soft /= soft_sum
    uni = eligible.astype(float) / eligible.sum()
    eps = float(np.clip(explore_eps, 0.0, 1.0))
    pi = (1.0 - eps) * soft + eps * uni
    pi[~eligible] = 0.0
    pi /= pi.sum()
    return pi


def route_gold(
    scores: np.ndarray,
    budget: int,
    already: Optional[np.ndarray] = None,
    *,
    mode: str = "active",
    propensity: Optional[np.ndarray] = None,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (indices, propensity_used).

    Modes
    -----
    active   : top-B by score (deterministic exploit of acquisition)
    random   : uniform among eligible (classic HERO routing)
    mixture  : sample B without replacement from known π (explore traffic)
    """
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    budget = int(max(0, min(budget, n)))
    mask = np.ones(n, dtype=bool)
    if already is not None and len(already):
        mask[np.asarray(already, dtype=int)] = False
    eligible = np.where(mask)[0]
    if budget == 0 or len(eligible) == 0:
        return np.array([], dtype=int), np.zeros(n)

    rng = np.random.default_rng(seed)
    if mode == "random":
        pi = mask.astype(float)
        pi /= pi.sum()
        pick = rng.choice(eligible, size=min(budget, len(eligible)), replace=False)
        return np.asarray(pick, dtype=int), pi

    if mode == "mixture":
        if propensity is None:
            propensity = acquisition_to_propensity(scores, already=already)
        pi = np.asarray(propensity, dtype=float).copy()
        pi[~mask] = 0.0
        if pi.sum() <= 0:
            pi[mask] = 1.0
        pi /= pi.sum()
        # sequential without-replacement draw with renormalization
        picks = []
        pi_work = pi.copy()
        for _ in range(min(budget, int(mask.sum()))):
            if pi_work.sum() <= 0:
                break
            pi_work = pi_work / pi_work.sum()
            j = int(rng.choice(n, p=pi_work))
            picks.append(j)
            pi_work[j] = 0.0
        return np.asarray(picks, dtype=int), pi

    # active top-B
    order = eligible[np.argsort(-scores[eligible])]
    pick = order[:budget]
    # propensity for audit: rank-based soft mass on eligible
    pi = acquisition_to_propensity(scores, already=already, explore_eps=0.0)
    return np.asarray(pick, dtype=int), pi


def ipw_mean(
    y: np.ndarray,
    picked: np.ndarray,
    pi: np.ndarray,
    clip: float = 1e-3,
) -> Dict[str, float]:
    """Horvitz–Thompson / Hájek estimate of E[Y] from explore traffic."""
    if len(picked) == 0:
        return {"mu": float("nan"), "ess": 0.0}
    y = np.asarray(y, dtype=float).ravel()
    pi = np.asarray(pi, dtype=float).ravel()
    pi_s = np.clip(pi[picked], clip, 1.0)
    w = 1.0 / pi_s
    mu = float(np.sum(w * y[picked]) / np.sum(w))  # Hájek
    ess = float((np.sum(w) ** 2) / np.sum(w ** 2))
    return {"mu": mu, "ess": ess}
