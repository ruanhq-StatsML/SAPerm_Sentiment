"""Labeler reliability priors: constant HERO vs covariate-dependent.

HERO (arxiv:2606.29784) treats each silver labeler j via constants
    α_j = P(Z=1 | Y=1),  β_j = P(Z=0 | Y=0).
In practice those rates vary with the prompt / item features X (difficulty,
domain, length, toxicity cues, …). This module fits richer priors
    α_j(x), β_j(x)
on gold-routed historical rows and exposes a common predict API.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .benchmark_config import PriorConfig


def _clip_prob(p: np.ndarray, clip: float) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float).reshape(-1), clip, 1.0 - clip)


def _as_2d(X) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    return arr


def _binary_classifier(kind: str, cfg: PriorConfig, seed: int):
    if kind == "logistic":
        return LogisticRegression(
            C=float(cfg.logistic_C),
            solver="lbfgs",
            max_iter=400,
            random_state=seed,
        )
    if kind == "rf":
        return RandomForestClassifier(
            n_estimators=int(cfg.n_estimators),
            max_depth=int(cfg.max_depth),
            min_samples_leaf=int(cfg.min_samples_leaf),
            random_state=seed,
            n_jobs=1,
        )
    if kind == "gbdt":
        return GradientBoostingClassifier(
            n_estimators=int(cfg.n_estimators),
            max_depth=int(cfg.max_depth),
            min_samples_leaf=int(cfg.min_samples_leaf),
            random_state=seed,
        )
    if kind == "mlp":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(int(cfg.hidden_size),),
                        max_iter=int(cfg.mlp_max_iter),
                        random_state=seed,
                        early_stopping=True,
                    ),
                ),
            ]
        )
    raise ValueError(f"unsupported prior kind: {kind}")


def _fit_binary(clf, X, y, seed: int):
    X = _as_2d(X)
    y = np.asarray(y).reshape(-1).astype(int)
    classes = np.unique(y)
    if classes.size < 2:
        # Degenerate gold slice: fall back to empirical rate as a constant.
        rate = float(np.mean(y)) if y.size else 0.5
        return {"kind": "constant", "rate": rate}
    clf.fit(X, y)
    return {"kind": "model", "model": clf}


def _predict_pos(fit_obj, X, clip: float) -> np.ndarray:
    X = _as_2d(X)
    if fit_obj["kind"] == "constant":
        return np.full(X.shape[0], float(np.clip(fit_obj["rate"], clip, 1.0 - clip)))
    model = fit_obj["model"]
    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba(X), dtype=float)
        classes = np.asarray(model.classes_)
        if 1 in classes:
            col = int(np.where(classes == 1)[0][0])
            return _clip_prob(probs[:, col], clip)
        return _clip_prob(probs[:, -1], clip)
    # Pipeline with MLP
    probs = np.asarray(model.predict_proba(X), dtype=float)
    return _clip_prob(probs[:, 1] if probs.shape[1] > 1 else probs[:, 0], clip)


@dataclass
class ConstantReliability:
    """HERO Stage-A style constant (α_j, β_j) per labeler."""

    alpha: np.ndarray
    beta: np.ndarray
    mu_hist: float
    clip: float = 1e-3

    def predict_alpha(self, X, labeler: int) -> np.ndarray:
        n = _as_2d(X).shape[0]
        return np.full(n, float(self.alpha[labeler]))

    def predict_beta(self, X, labeler: int) -> np.ndarray:
        n = _as_2d(X).shape[0]
        return np.full(n, float(self.beta[labeler]))

    def as_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        return np.asarray(self.alpha, dtype=float), np.asarray(self.beta, dtype=float)


@dataclass
class CovariateReliability:
    """Nonlinear / linear priors α_j(x), β_j(x) fit on gold-routed rows."""

    alpha_fits: List[Dict[str, Any]]
    beta_fits: List[Dict[str, Any]]
    alpha_const: np.ndarray
    beta_const: np.ndarray
    mu_hist: float
    kind: str
    clip: float = 1e-3

    def predict_alpha(self, X, labeler: int) -> np.ndarray:
        return _predict_pos(self.alpha_fits[labeler], X, self.clip)

    def predict_beta(self, X, labeler: int) -> np.ndarray:
        return _predict_pos(self.beta_fits[labeler], X, self.clip)

    def as_constant(self) -> ConstantReliability:
        return ConstantReliability(
            alpha=np.asarray(self.alpha_const, dtype=float),
            beta=np.asarray(self.beta_const, dtype=float),
            mu_hist=float(self.mu_hist),
            clip=self.clip,
        )


def initialize_constant_from_gold(
    Y: np.ndarray,
    Z: np.ndarray,
    A: np.ndarray,
    R: np.ndarray,
    clip: float = 1e-3,
) -> ConstantReliability:
    """Gold-only initialization used by HERO Stage A."""
    Y = np.asarray(Y).reshape(-1).astype(int)
    Z = np.asarray(Z).astype(int)
    A = np.asarray(A).astype(int)
    R = np.asarray(R).reshape(-1).astype(int)
    g = R == 1
    if not np.any(g):
        raise ValueError("need at least one gold-routed historical row")
    m = Z.shape[1]
    mu = float(np.mean(Y[g]))
    alpha = np.full(m, 0.5)
    beta = np.full(m, 0.5)
    for j in range(m):
        mask_pos = g & (A[:, j] == 1) & (Y == 1)
        mask_neg = g & (A[:, j] == 1) & (Y == 0)
        if np.any(mask_pos):
            alpha[j] = float(np.mean(Z[mask_pos, j]))
        if np.any(mask_neg):
            beta[j] = float(1.0 - np.mean(Z[mask_neg, j]))
    return ConstantReliability(
        alpha=_clip_prob(alpha, clip),
        beta=_clip_prob(beta, clip),
        mu_hist=float(np.clip(mu, clip, 1.0 - clip)),
        clip=clip,
    )


def em_constant_reliability(
    Y: np.ndarray,
    Z: np.ndarray,
    A: np.ndarray,
    R: np.ndarray,
    *,
    clip: float = 1e-3,
    max_iter: int = 80,
    tol: float = 1e-6,
) -> ConstantReliability:
    """Anchored Dawid–Skene EM (HERO Stage A)."""
    init = initialize_constant_from_gold(Y, Z, A, R, clip=clip)
    Y = np.asarray(Y).reshape(-1).astype(float)
    Z = np.asarray(Z).astype(float)
    A = np.asarray(A).astype(int)
    R = np.asarray(R).reshape(-1).astype(int)
    n, m = Z.shape
    alpha = init.alpha.copy()
    beta = init.beta.copy()
    mu = float(init.mu_hist)
    gamma = np.zeros(n, dtype=float)

    def instance_lik(y_val: int) -> np.ndarray:
        # product over available labelers
        lik = np.ones(n, dtype=float)
        for j in range(m):
            avail = A[:, j] == 1
            if y_val == 1:
                p = np.where(Z[:, j] == 1, alpha[j], 1.0 - alpha[j])
            else:
                p = np.where(Z[:, j] == 1, 1.0 - beta[j], beta[j])
            lik[avail] *= p[avail]
        return lik

    prev_ll = -np.inf
    for _ in range(max_iter):
        ell1 = instance_lik(1)
        ell0 = instance_lik(0)
        gold = R == 1
        gamma[gold] = Y[gold]
        ung = ~gold
        num = mu * ell1[ung]
        den = num + (1.0 - mu) * ell0[ung]
        gamma[ung] = np.where(den > 0, num / den, mu)

        mu = float(np.clip(np.mean(gamma), clip, 1.0 - clip))
        for j in range(m):
            avail = A[:, j] == 1
            w = gamma[avail]
            zj = Z[avail, j]
            denom_a = float(np.sum(w))
            denom_b = float(np.sum(1.0 - w))
            if denom_a > 0:
                alpha[j] = float(np.sum(w * zj) / denom_a)
            if denom_b > 0:
                beta[j] = float(np.sum((1.0 - w) * (1.0 - zj)) / denom_b)
        alpha = _clip_prob(alpha, clip)
        beta = _clip_prob(beta, clip)

        ll = 0.0
        for i in range(n):
            if R[i] == 1:
                ll += np.log(ell1[i] if Y[i] == 1 else ell0[i] + 1e-300)
            else:
                ll += np.log(mu * ell1[i] + (1.0 - mu) * ell0[i] + 1e-300)
        if abs(ll - prev_ll) < tol * max(1.0, abs(prev_ll)):
            break
        prev_ll = ll

    return ConstantReliability(alpha=alpha, beta=beta, mu_hist=mu, clip=clip)


def fit_covariate_reliability(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    A: np.ndarray,
    R: np.ndarray,
    *,
    config: Optional[PriorConfig] = None,
    seed: int = 2026,
    constant_fallback: Optional[ConstantReliability] = None,
) -> CovariateReliability:
    """Fit α_j(x), β_j(x) on gold-routed historical rows.

    For sensitivity α_j we regress Z_j on X among gold positives with A_j=1.
    For specificity β_j we regress (1-Z_j) on X among gold negatives.
    """
    cfg = config or PriorConfig()
    X = _as_2d(X)
    Y = np.asarray(Y).reshape(-1).astype(int)
    Z = np.asarray(Z).astype(int)
    A = np.asarray(A).astype(int)
    R = np.asarray(R).reshape(-1).astype(int)
    if constant_fallback is None:
        constant_fallback = em_constant_reliability(Y, Z, A, R, clip=cfg.clip)

    if cfg.kind == "constant":
        m = Z.shape[1]
        alpha_fits = [{"kind": "constant", "rate": float(constant_fallback.alpha[j])} for j in range(m)]
        beta_fits = [{"kind": "constant", "rate": float(constant_fallback.beta[j])} for j in range(m)]
        return CovariateReliability(
            alpha_fits=alpha_fits,
            beta_fits=beta_fits,
            alpha_const=constant_fallback.alpha.copy(),
            beta_const=constant_fallback.beta.copy(),
            mu_hist=float(constant_fallback.mu_hist),
            kind="constant",
            clip=cfg.clip,
        )

    g = R == 1
    m = Z.shape[1]
    alpha_fits: List[Dict[str, Any]] = []
    beta_fits: List[Dict[str, Any]] = []
    for j in range(m):
        pos = g & (A[:, j] == 1) & (Y == 1)
        neg = g & (A[:, j] == 1) & (Y == 0)
        clf_a = _binary_classifier(cfg.kind, cfg, seed + 17 * j)
        clf_b = _binary_classifier(cfg.kind, cfg, seed + 31 * j + 3)
        if np.sum(pos) >= 8:
            alpha_fits.append(_fit_binary(clf_a, X[pos], Z[pos, j], seed + j))
        else:
            alpha_fits.append({"kind": "constant", "rate": float(constant_fallback.alpha[j])})
        if np.sum(neg) >= 8:
            # β = P(Z=0 | Y=0) => train on correct-negative indicator 1-Z
            beta_fits.append(_fit_binary(clf_b, X[neg], 1 - Z[neg, j], seed + 100 + j))
        else:
            beta_fits.append({"kind": "constant", "rate": float(constant_fallback.beta[j])})

    return CovariateReliability(
        alpha_fits=alpha_fits,
        beta_fits=beta_fits,
        alpha_const=constant_fallback.alpha.copy(),
        beta_const=constant_fallback.beta.copy(),
        mu_hist=float(constant_fallback.mu_hist),
        kind=cfg.kind,
        clip=cfg.clip,
    )


def instance_likelihoods(
    Z: np.ndarray,
    A: np.ndarray,
    alpha_mat: np.ndarray,
    beta_mat: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build ℓ_i(1), ℓ_i(0) with possibly instance-specific reliability."""
    Z = np.asarray(Z).astype(float)
    A = np.asarray(A).astype(int)
    alpha_mat = np.asarray(alpha_mat, dtype=float)
    beta_mat = np.asarray(beta_mat, dtype=float)
    n, m = Z.shape
    ell1 = np.ones(n, dtype=float)
    ell0 = np.ones(n, dtype=float)
    for j in range(m):
        avail = A[:, j] == 1
        a = alpha_mat[avail, j]
        b = beta_mat[avail, j]
        zj = Z[avail, j]
        ell1[avail] *= np.where(zj == 1, a, 1.0 - a)
        ell0[avail] *= np.where(zj == 1, 1.0 - b, b)
    return ell1, ell0


def reliability_matrices(
    prior,
    X: np.ndarray,
    n_labelers: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stack per-labeler α(x), β(x) into (n, m) matrices."""
    X = _as_2d(X)
    n = X.shape[0]
    alpha = np.zeros((n, n_labelers), dtype=float)
    beta = np.zeros((n, n_labelers), dtype=float)
    for j in range(n_labelers):
        alpha[:, j] = prior.predict_alpha(X, j)
        beta[:, j] = prior.predict_beta(X, j)
    return alpha, beta
