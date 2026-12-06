"""HERO-style gold/silver evaluation with OOD-regularized nonlinear priors.

Ladder of estimators (gradual extrapolation):

1. ``gold_only`` — mean of available gold labels (oracle / high variance).
2. ``majority`` — unweighted silver majority vote.
3. ``hero1_constant`` — HERO Step 1 with constant (α_j, β_j).
4. ``hero1_covariate`` — same likelihood, but α_j(x), β_j(x) from a
   nonlinear prior fit on historical gold (no OOD shrink).
5. ``hero_ood`` — covariate prior + OOD-as-regularization (this package).
6. ``hero_ood_cv`` — hero_ood + score-level control variates (HERO Step 2).

Reference: HERO, arXiv:2606.29784.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
from scipy.optimize import brentq

from .aggregation import pool_quality_estimates, quality_strata
from .benchmark_config import DEFAULT_EVAL_CONFIG, EvalConfig
from .ood_regularization import (
    regularize_prior,
    regularized_reliability_matrices,
)
from .reliability_prior import (
    em_constant_reliability,
    fit_covariate_reliability,
    instance_likelihoods,
    reliability_matrices,
)


def _as_2d(X) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    return arr


def majority_vote_mu(Z: np.ndarray, A: np.ndarray) -> float:
    Z = np.asarray(Z, dtype=float)
    A = np.asarray(A, dtype=int)
    votes = []
    for i in range(len(Z)):
        avail = A[i] == 1
        if not np.any(avail):
            continue
        votes.append(float(np.mean(Z[i, avail])))
    if not votes:
        return float("nan")
    return float(np.mean(np.asarray(votes) >= 0.5))


def solve_mu_from_likelihood(
    ell1: np.ndarray,
    ell0: np.ndarray,
    *,
    offset: float = 0.0,
) -> float:
    """Solve Σ ψ_i(μ) = offset for μ ∈ (0,1)."""
    ell1 = np.asarray(ell1, dtype=float)
    ell0 = np.asarray(ell0, dtype=float)

    def score(mu: float) -> float:
        den = mu * ell1 + (1.0 - mu) * ell0
        psi = (ell1 - ell0) / np.maximum(den, 1e-300)
        return float(np.mean(psi) - offset)

    # Bracket; fall back to grid if needed.
    lo, hi = 1e-4, 1.0 - 1e-4
    s_lo, s_hi = score(lo), score(hi)
    if s_lo == 0:
        return lo
    if s_hi == 0:
        return hi
    if s_lo * s_hi > 0:
        grid = np.linspace(lo, hi, 41)
        vals = np.asarray([abs(score(m)) for m in grid])
        return float(grid[int(np.argmin(vals))])
    return float(brentq(score, lo, hi))


def score_contributions(ell1: np.ndarray, ell0: np.ndarray, mu: float) -> np.ndarray:
    den = mu * ell1 + (1.0 - mu) * ell0
    return (ell1 - ell0) / np.maximum(den, 1e-300)


def control_variate_offset(
    psi: np.ndarray,
    X_curr: np.ndarray,
    X_hist: np.ndarray,
    *,
    ridge_eps: float = 1e-6,
) -> float:
    """γ̂ᵀ (X̄_curr − m̂_hist) as in HERO Step 2."""
    X_curr = _as_2d(X_curr)
    X_hist = _as_2d(X_hist)
    psi = np.asarray(psi, dtype=float).reshape(-1)
    xbar = X_curr.mean(axis=0)
    mhat = X_hist.mean(axis=0)
    xc = X_curr - xbar
    cov = (xc.T @ psi) / max(len(psi), 1)
    var = (xc.T @ xc) / max(len(psi), 1)
    var = var + ridge_eps * np.eye(var.shape[0])
    try:
        gamma = np.linalg.solve(var, cov)
    except np.linalg.LinAlgError:
        gamma = np.linalg.pinv(var) @ cov
    return float(gamma @ (xbar - mhat))


def posterior_quality(
    ell1: np.ndarray,
    ell0: np.ndarray,
    mu: float,
) -> np.ndarray:
    """Instance-level posterior certainty used for quality strata."""
    p1 = mu * ell1
    p0 = (1.0 - mu) * ell0
    post = p1 / np.maximum(p1 + p0, 1e-300)
    # Certainty = distance from 0.5 (agreement / decisiveness).
    return np.abs(post - 0.5) * 2.0


@dataclass
class HeroOODResult:
    estimates: Dict[str, float]
    quality_blocks: Dict[str, Any]
    ood_lambda_mean: float
    ood_lambda_p90: float
    labeler_alpha_const: np.ndarray
    labeler_beta_const: np.ndarray
    meta: Dict[str, Any]


def fit_hero_ood(
    *,
    X_hist: np.ndarray,
    Y_hist: np.ndarray,
    Z_hist: np.ndarray,
    A_hist: np.ndarray,
    R_hist: np.ndarray,
    X_curr: np.ndarray,
    Z_curr: np.ndarray,
    A_curr: np.ndarray,
    Y_curr_gold: Optional[np.ndarray] = None,
    config: Optional[EvalConfig] = None,
    seed: int = 2026,
) -> HeroOODResult:
    """Fit the full estimator ladder on one historical/current split."""
    cfg = config or DEFAULT_EVAL_CONFIG
    X_hist = _as_2d(X_hist)
    X_curr = _as_2d(X_curr)
    Z_hist = np.asarray(Z_hist)
    Z_curr = np.asarray(Z_curr)
    A_hist = np.asarray(A_hist).astype(int)
    A_curr = np.asarray(A_curr).astype(int)
    R_hist = np.asarray(R_hist).reshape(-1).astype(int)
    Y_hist = np.asarray(Y_hist).reshape(-1)
    m = Z_curr.shape[1]

    # --- Stage A: constant HERO reliability ---
    const = em_constant_reliability(
        Y_hist,
        Z_hist,
        A_hist,
        R_hist,
        clip=cfg.prior.clip,
        max_iter=cfg.em_max_iter,
        tol=cfg.em_tol,
    )

    # --- Complex prior on gold ---
    complex_prior = fit_covariate_reliability(
        X_hist,
        Y_hist,
        Z_hist,
        A_hist,
        R_hist,
        config=cfg.prior,
        seed=seed,
        constant_fallback=const,
    )

    # --- OOD regularization (local kNN gold anchor + capped λ) ---
    reg = regularize_prior(
        complex_prior,
        X_hist,
        X_curr,
        config=cfg.ood,
        constant_prior=const,
        Y_hist=Y_hist,
        Z_hist=Z_hist,
        A_hist=A_hist,
        R_hist=R_hist,
    )

    # Likelihoods under each prior
    a_c, b_c = reliability_matrices(const, X_curr, m)
    ell1_c, ell0_c = instance_likelihoods(Z_curr, A_curr, a_c, b_c)

    a_x, b_x = reliability_matrices(complex_prior, X_curr, m)
    ell1_x, ell0_x = instance_likelihoods(Z_curr, A_curr, a_x, b_x)

    a_r, b_r = regularized_reliability_matrices(reg, X_curr, m)
    ell1_r, ell0_r = instance_likelihoods(Z_curr, A_curr, a_r, b_r)

    mu_majority = majority_vote_mu(Z_curr, A_curr)
    mu_hero1 = solve_mu_from_likelihood(ell1_c, ell0_c)
    mu_cov = solve_mu_from_likelihood(ell1_x, ell0_x)
    mu_ood = solve_mu_from_likelihood(ell1_r, ell0_r)

    estimates = {
        "majority": mu_majority,
        "hero1_constant": mu_hero1,
        "hero1_covariate": mu_cov,
        "hero_ood": mu_ood,
    }

    if Y_curr_gold is not None:
        ycg = np.asarray(Y_curr_gold).reshape(-1)
        mask = ~np.isnan(ycg.astype(float))
        estimates["gold_only"] = float(np.mean(ycg[mask])) if np.any(mask) else float("nan")

    if cfg.control_variate:
        psi = score_contributions(ell1_r, ell0_r, mu_ood)
        offset = control_variate_offset(
            psi, X_curr, X_hist, ridge_eps=cfg.ridge_eps
        )
        estimates["hero_ood_cv"] = solve_mu_from_likelihood(
            ell1_r, ell0_r, offset=offset
        )

    # Quality strata on the OOD-regularized posterior
    quality = posterior_quality(ell1_r, ell0_r, mu_ood)
    strata = quality_strata(quality, quantiles=cfg.quality_quantiles)
    block_estimates = {}
    for name, idx in strata.items():
        if len(idx) == 0:
            block_estimates[name] = float("nan")
            continue
        block_estimates[name] = solve_mu_from_likelihood(ell1_r[idx], ell0_r[idx])
    quality_blocks = {
        "strata_sizes": {k: int(len(v)) for k, v in strata.items()},
        "block_mu": block_estimates,
        "pooled": pool_quality_estimates(block_estimates, strata),
    }

    return HeroOODResult(
        estimates=estimates,
        quality_blocks=quality_blocks,
        ood_lambda_mean=float(np.mean(reg.lambda_curr)),
        ood_lambda_p90=float(np.quantile(reg.lambda_curr, 0.9)),
        labeler_alpha_const=const.alpha.copy(),
        labeler_beta_const=const.beta.copy(),
        meta={
            "prior_kind": cfg.prior.kind,
            "ood_method": cfg.ood.method,
            "n_hist": int(len(X_hist)),
            "n_curr": int(len(X_curr)),
            "n_labelers": int(m),
            "gold_rate_hist": float(np.mean(R_hist)),
        },
    )
