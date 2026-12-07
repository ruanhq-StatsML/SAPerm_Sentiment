"""HERO-lite: bias reduction via silver reliability + score-level control variates.

Faithful to the binary-label skeleton in arXiv:2606.29784 (HERO), without the
full EM over unlabeled historical gold. We calibrate (α_j, β_j) on the
historical gold-routed subset (Laplace-smoothed), then solve HERO-1 / HERO-2
on the current silver matrix.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq


def calibrate_labelers_from_gold(
    Z: np.ndarray,
    Y: np.ndarray,
    A: Optional[np.ndarray] = None,
    eps: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Estimate sensitivity α_j and specificity β_j from gold-labeled rows.

    Z: (n, m) silver labels in {0,1}
    Y: (n,) gold labels in {0,1} (only gold-routed rows should be passed)
    A: optional availability mask (n, m)
    """
    Z = np.asarray(Z, dtype=float)
    Y = np.asarray(Y, dtype=float).ravel()
    n, m = Z.shape
    if A is None:
        A = np.ones_like(Z)
    else:
        A = np.asarray(A, dtype=float)
    alpha = np.zeros(m)
    beta = np.zeros(m)
    for j in range(m):
        pos = (Y == 1) & (A[:, j] == 1)
        neg = (Y == 0) & (A[:, j] == 1)
        # Laplace / additive smoothing (HERO hist sample-proportion style)
        alpha[j] = (eps + np.sum(Z[pos, j])) / (2 * eps + np.sum(pos))
        beta[j] = (eps + np.sum(1.0 - Z[neg, j])) / (2 * eps + np.sum(neg))
        alpha[j] = float(np.clip(alpha[j], 1e-3, 1 - 1e-3))
        beta[j] = float(np.clip(beta[j], 1e-3, 1 - 1e-3))
    return {"alpha": alpha, "beta": beta}


def _ell_ratio_terms(
    Z_row: np.ndarray,
    A_row: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
) -> Tuple[float, float]:
    """Return (ℓ(1), ℓ(0)) for one instance."""
    ell1 = 1.0
    ell0 = 1.0
    for j, a in enumerate(A_row):
        if a < 0.5:
            continue
        z = Z_row[j]
        ell1 *= (alpha[j] ** z) * ((1 - alpha[j]) ** (1 - z))
        ell0 *= ((1 - beta[j]) ** z) * (beta[j] ** (1 - z))
    return float(ell1), float(ell0)


def instance_likelihoods(
    Z: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    A: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    Z = np.asarray(Z, dtype=float)
    if A is None:
        A = np.ones_like(Z)
    n = Z.shape[0]
    ell1 = np.zeros(n)
    ell0 = np.zeros(n)
    for i in range(n):
        ell1[i], ell0[i] = _ell_ratio_terms(Z[i], A[i], alpha, beta)
    return ell1, ell0


def score_psi(mu: float, ell1: np.ndarray, ell0: np.ndarray) -> np.ndarray:
    """Per-instance score ψ_i(μ) from HERO eq. (5)."""
    denom = mu * ell1 + (1.0 - mu) * ell0
    denom = np.maximum(denom, 1e-12)
    return (ell1 - ell0) / denom


def hero1_mu(
    Z: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    A: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Maximize current-data calibrated likelihood over μ ∈ (0,1)."""
    ell1, ell0 = instance_likelihoods(Z, alpha, beta, A=A)

    def f(mu: float) -> float:
        return float(np.sum(score_psi(mu, ell1, ell0)))

    # bracket root; fall back to mid if flat
    try:
        lo, hi = 1e-4, 1.0 - 1e-4
        flo, fhi = f(lo), f(hi)
        if flo * fhi > 0:
            mu = 0.5
        else:
            mu = float(brentq(f, lo, hi))
    except Exception:  # noqa: BLE001
        mu = 0.5
    psi = score_psi(mu, ell1, ell0)
    return {
        "mu": np.array([mu]),
        "psi": psi,
        "ell1": ell1,
        "ell0": ell0,
    }


def hero2_mu(
    Z: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    X: np.ndarray,
    m_X_hist: np.ndarray,
    A: Optional[np.ndarray] = None,
    stable_cols: Optional[Sequence[int]] = None,
) -> Dict[str, np.ndarray]:
    """HERO-2: score-anchored control variates (optionally on stable columns only)."""
    step1 = hero1_mu(Z, alpha, beta, A=A)
    mu1 = float(step1["mu"][0])
    psi = step1["psi"]
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if stable_cols is not None:
        cols = list(stable_cols)
        if not cols:
            return {**step1, "mu": np.array([mu1]), "mu_hero1": np.array([mu1]), "gamma": np.zeros(0)}
        Xc = X[:, cols]
        m_hist = np.asarray(m_X_hist, dtype=float).reshape(-1)[cols]
    else:
        Xc = X
        m_hist = np.asarray(m_X_hist, dtype=float).reshape(-1)
        if m_hist.size != Xc.shape[1]:
            m_hist = Xc.mean(axis=0)

    # γ̂ = Var(X)^{-1} Cov(X, ψ)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    # add ridge for stability
    gram = (Xc.T @ Xc) / max(len(Xc), 1) + 1e-6 * np.eye(Xc.shape[1])
    cov = (Xc.T @ psi) / max(len(Xc), 1)
    try:
        gamma = np.linalg.solve(gram, cov)
    except np.linalg.LinAlgError:
        gamma = np.zeros(Xc.shape[1])

    xbar = X[:, cols].mean(axis=0) if stable_cols is not None else X.mean(axis=0)
    # if stable_cols path, xbar already from full X slice
    if stable_cols is not None:
        xbar = np.asarray(X[:, list(stable_cols)], dtype=float).mean(axis=0)
    else:
        xbar = X.mean(axis=0)
    adjust = float(gamma @ (xbar - m_hist))

    ell1, ell0 = step1["ell1"], step1["ell0"]

    def f(mu: float) -> float:
        return float(np.mean(score_psi(mu, ell1, ell0)) - adjust)

    try:
        lo, hi = 1e-4, 1.0 - 1e-4
        if f(lo) * f(hi) > 0:
            mu2 = mu1
        else:
            mu2 = float(brentq(f, lo, hi))
    except Exception:  # noqa: BLE001
        mu2 = mu1

    return {
        "mu": np.array([mu2]),
        "mu_hero1": np.array([mu1]),
        "psi": psi,
        "gamma": gamma,
        "cv_adjust": np.array([adjust]),
        "ell1": ell1,
        "ell0": ell0,
    }


def majority_vote_mu(Z: np.ndarray, A: Optional[np.ndarray] = None) -> float:
    Z = np.asarray(Z, dtype=float)
    if A is None:
        votes = Z.mean(axis=1)
    else:
        A = np.asarray(A, dtype=float)
        votes = np.sum(Z * A, axis=1) / np.maximum(A.sum(axis=1), 1.0)
    return float(np.mean(votes >= 0.5))
