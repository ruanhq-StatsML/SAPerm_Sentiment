"""OOD-as-regularization for transporting complex labeler priors.

When historical prompt features and the current evaluation set differ, a
flexible α_j(x), β_j(x) can over-extrapolate. We estimate an OOD score for
each current row and shrink the complex prior toward a *local historical
anchor* (kNN gold rates) blended with the constant HERO prior:

    λ(x) ∈ [0, max_λ]
    α_reg(x) = (1-λ(x)) α(x) + λ(x) α_anchor(x)

High λ ⇒ distrust nonlinear extrapolation far from historical support.
Density-based OOD is preferred over a domain classifier: under strong shift
P(current|x) saturates near 1 for almost every current row and would force
λ → 1 globally.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors

from .benchmark_config import OODRegularizationConfig
from .reliability_prior import (
    ConstantReliability,
    CovariateReliability,
    _as_2d,
)


def _rbf_gamma(X: np.ndarray, Y: np.ndarray, max_samples: int = 400) -> float:
    n_x, n_y = len(X), len(Y)
    rng = np.random.default_rng(0)
    if n_x + n_y > max_samples:
        idx_x = rng.choice(n_x, size=min(n_x, max_samples // 2), replace=False)
        idx_y = rng.choice(n_y, size=min(n_y, max_samples // 2), replace=False)
        Z = np.vstack([X[idx_x], Y[idx_y]])
    else:
        Z = np.vstack([X, Y])
    sq = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=2)
    positive = sq[sq > 0]
    if positive.size == 0:
        return 1.0
    return 1.0 / float(np.median(positive))


def rbf_mmd2(X: np.ndarray, Y: np.ndarray, gamma: Optional[float] = None) -> float:
    X = _as_2d(X)
    Y = _as_2d(Y)
    if gamma is None:
        gamma = _rbf_gamma(X, Y)
    XX = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2)
    YY = np.sum((Y[:, None, :] - Y[None, :, :]) ** 2, axis=2)
    XY = np.sum((X[:, None, :] - Y[None, :, :]) ** 2, axis=2)
    return float(
        np.mean(np.exp(-gamma * XX))
        + np.mean(np.exp(-gamma * YY))
        - 2.0 * np.mean(np.exp(-gamma * XY))
    )


def domain_rf_ood_score(
    X_hist: np.ndarray,
    X_curr: np.ndarray,
    *,
    config: Optional[OODRegularizationConfig] = None,
) -> Tuple[np.ndarray, RandomForestClassifier]:
    """Folded P(current|x) from a domain classifier."""
    cfg = config or OODRegularizationConfig()
    X_hist = _as_2d(X_hist)
    X_curr = _as_2d(X_curr)
    X = np.vstack([X_hist, X_curr])
    y = np.concatenate([np.zeros(len(X_hist)), np.ones(len(X_curr))]).astype(int)
    clf = RandomForestClassifier(
        n_estimators=int(cfg.n_estimators),
        max_depth=int(cfg.max_depth),
        min_samples_leaf=max(1, int(np.round(np.sqrt(len(X)) / 2.0))),
        random_state=int(cfg.seed),
        n_jobs=1,
    )
    clf.fit(X, y)
    probs = np.asarray(clf.predict_proba(X_curr), dtype=float)
    classes = np.asarray(clf.classes_)
    col = int(np.where(classes == 1)[0][0])
    raw = probs[:, col]
    score = np.clip(2.0 * np.maximum(raw - 0.5, 0.0), 0.0, 1.0)
    return score, clf


def kernel_density_ood_score(
    X_hist: np.ndarray,
    X_curr: np.ndarray,
    *,
    max_ref: int = 800,
    seed: int = 2026,
) -> np.ndarray:
    """Relative-density OOD proxy via RBF kernel to historical mass.

    Scores are calibrated against the typical historical self-density so that
    in-support current rows sit near 0 and far-shifted rows rise toward 1.
    """
    X_hist = _as_2d(X_hist)
    X_curr = _as_2d(X_curr)
    rng = np.random.default_rng(seed)
    if len(X_hist) > max_ref:
        X_hist = X_hist[rng.choice(len(X_hist), size=max_ref, replace=False)]
    gamma = _rbf_gamma(X_hist, X_curr if len(X_curr) else X_hist)
    # Leave-one-out-ish self density on a hist subsample for calibration.
    n_cal = min(len(X_hist), 200)
    cal = X_hist[rng.choice(len(X_hist), size=n_cal, replace=False)]
    K_self = np.exp(-gamma * np.sum((cal[:, None, :] - X_hist[None, :, :]) ** 2, axis=2))
    self_dens = np.median(K_self.mean(axis=1))
    K = np.exp(-gamma * np.sum((X_curr[:, None, :] - X_hist[None, :, :]) ** 2, axis=2))
    dens = K.mean(axis=1)
    # log-density gap vs historical typical mass; map through a softplus-ish clip.
    gap = np.log(max(self_dens, 1e-12)) - np.log(np.maximum(dens, 1e-12))
    return np.clip(gap / max(np.log(2.0), 1e-6), 0.0, 1.0)


def hybrid_ood_score(
    X_hist: np.ndarray,
    X_curr: np.ndarray,
    *,
    config: Optional[OODRegularizationConfig] = None,
) -> np.ndarray:
    cfg = config or OODRegularizationConfig()
    # Prefer density; domain RF only as a light secondary signal.
    rf_score, _ = domain_rf_ood_score(X_hist, X_curr, config=cfg)
    dens_score = kernel_density_ood_score(X_hist, X_curr, seed=cfg.seed)
    return 0.7 * dens_score + 0.3 * rf_score


def ood_score(
    X_hist: np.ndarray,
    X_curr: np.ndarray,
    *,
    config: Optional[OODRegularizationConfig] = None,
) -> np.ndarray:
    cfg = config or OODRegularizationConfig()
    if cfg.method == "domain_rf":
        score, _ = domain_rf_ood_score(X_hist, X_curr, config=cfg)
        return score
    if cfg.method == "mmd_kernel":
        return kernel_density_ood_score(X_hist, X_curr, seed=cfg.seed)
    if cfg.method == "hybrid":
        return hybrid_ood_score(X_hist, X_curr, config=cfg)
    raise ValueError(f"unknown OOD method: {cfg.method}")


def shrinkage_weights(
    scores: np.ndarray,
    *,
    config: Optional[OODRegularizationConfig] = None,
) -> np.ndarray:
    """Map OOD scores to λ(x) ∈ [min_lambda, max_lambda]."""
    cfg = config or OODRegularizationConfig()
    s = np.asarray(scores, dtype=float).reshape(-1)
    raw = np.power(np.clip(s / max(cfg.temperature, 1e-8), 0.0, 1.0), cfg.power)
    return np.clip(raw, cfg.min_lambda, cfg.max_lambda)


def _local_gold_rates(
    X_hist: np.ndarray,
    Y_hist: np.ndarray,
    Z_hist: np.ndarray,
    A_hist: np.ndarray,
    R_hist: np.ndarray,
    X_curr: np.ndarray,
    n_labelers: int,
    *,
    knn: int = 25,
    clip: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray]:
    """kNN local sensitivity / specificity anchors on gold-routed history."""
    X_hist = _as_2d(X_hist)
    X_curr = _as_2d(X_curr)
    Y_hist = np.asarray(Y_hist).reshape(-1).astype(int)
    Z_hist = np.asarray(Z_hist).astype(int)
    A_hist = np.asarray(A_hist).astype(int)
    R_hist = np.asarray(R_hist).reshape(-1).astype(int)
    gold = np.flatnonzero(R_hist == 1)
    n = len(X_curr)
    alpha = np.full((n, n_labelers), 0.5)
    beta = np.full((n, n_labelers), 0.5)
    if gold.size == 0:
        return alpha, beta

    k = min(int(knn), gold.size)
    nn = NearestNeighbors(n_neighbors=k, algorithm="auto")
    nn.fit(X_hist[gold])
    idx = nn.kneighbors(X_curr, return_distance=False)
    for i in range(n):
        neigh = gold[idx[i]]
        for j in range(n_labelers):
            pos = neigh[(Y_hist[neigh] == 1) & (A_hist[neigh, j] == 1)]
            neg = neigh[(Y_hist[neigh] == 0) & (A_hist[neigh, j] == 1)]
            if pos.size:
                alpha[i, j] = float(np.mean(Z_hist[pos, j]))
            if neg.size:
                beta[i, j] = float(1.0 - np.mean(Z_hist[neg, j]))
    return (
        np.clip(alpha, clip, 1.0 - clip),
        np.clip(beta, clip, 1.0 - clip),
    )


@dataclass
class RegularizedReliability:
    """Complex prior after OOD shrinkage toward local+global anchors."""

    complex_prior: CovariateReliability
    constant_prior: ConstantReliability
    lambda_curr: np.ndarray
    ood_scores: np.ndarray
    X_curr: np.ndarray
    alpha_anchor: np.ndarray
    beta_anchor: np.ndarray

    def predict_alpha(self, X, labeler: int) -> np.ndarray:
        X = _as_2d(X)
        a_c = self.complex_prior.predict_alpha(X, labeler)
        a_k = self._anchor_alpha(X, labeler)
        lam = self._lambda_for(X)
        return (1.0 - lam) * a_c + lam * a_k

    def predict_beta(self, X, labeler: int) -> np.ndarray:
        X = _as_2d(X)
        b_c = self.complex_prior.predict_beta(X, labeler)
        b_k = self._anchor_beta(X, labeler)
        lam = self._lambda_for(X)
        return (1.0 - lam) * b_c + lam * b_k

    def _anchor_alpha(self, X: np.ndarray, labeler: int) -> np.ndarray:
        if X.shape == self.X_curr.shape and np.allclose(X, self.X_curr):
            return self.alpha_anchor[:, labeler]
        return self.constant_prior.predict_alpha(X, labeler)

    def _anchor_beta(self, X: np.ndarray, labeler: int) -> np.ndarray:
        if X.shape == self.X_curr.shape and np.allclose(X, self.X_curr):
            return self.beta_anchor[:, labeler]
        return self.constant_prior.predict_beta(X, labeler)

    def _lambda_for(self, X: np.ndarray) -> np.ndarray:
        X = _as_2d(X)
        if X.shape == self.X_curr.shape and np.allclose(X, self.X_curr):
            return self.lambda_curr
        return np.full(X.shape[0], float(np.mean(self.lambda_curr)))


def regularize_prior(
    complex_prior: CovariateReliability,
    X_hist: np.ndarray,
    X_curr: np.ndarray,
    *,
    config: Optional[OODRegularizationConfig] = None,
    constant_prior: Optional[ConstantReliability] = None,
    Y_hist: Optional[np.ndarray] = None,
    Z_hist: Optional[np.ndarray] = None,
    A_hist: Optional[np.ndarray] = None,
    R_hist: Optional[np.ndarray] = None,
) -> RegularizedReliability:
    cfg = config or OODRegularizationConfig()
    if constant_prior is None:
        constant_prior = complex_prior.as_constant()
    X_curr = _as_2d(X_curr)
    scores = ood_score(X_hist, X_curr, config=cfg)
    lam = shrinkage_weights(scores, config=cfg)

    m = len(constant_prior.alpha)
    n = len(X_curr)
    if Y_hist is not None and Z_hist is not None and A_hist is not None and R_hist is not None:
        local_a, local_b = _local_gold_rates(
            X_hist,
            Y_hist,
            Z_hist,
            A_hist,
            R_hist,
            X_curr,
            m,
            knn=cfg.knn,
            clip=complex_prior.clip,
        )
        blend = float(cfg.local_blend)
        alpha_anchor = blend * local_a + (1.0 - blend) * constant_prior.alpha.reshape(1, -1)
        beta_anchor = blend * local_b + (1.0 - blend) * constant_prior.beta.reshape(1, -1)
    else:
        alpha_anchor = np.repeat(constant_prior.alpha.reshape(1, -1), n, axis=0)
        beta_anchor = np.repeat(constant_prior.beta.reshape(1, -1), n, axis=0)

    return RegularizedReliability(
        complex_prior=complex_prior,
        constant_prior=constant_prior,
        lambda_curr=lam,
        ood_scores=scores,
        X_curr=X_curr,
        alpha_anchor=np.clip(alpha_anchor, complex_prior.clip, 1.0 - complex_prior.clip),
        beta_anchor=np.clip(beta_anchor, complex_prior.clip, 1.0 - complex_prior.clip),
    )


def regularized_reliability_matrices(
    reg: RegularizedReliability,
    X: np.ndarray,
    n_labelers: int,
) -> Tuple[np.ndarray, np.ndarray]:
    X = _as_2d(X)
    n = X.shape[0]
    clip = float(reg.complex_prior.clip)
    alpha = np.zeros((n, n_labelers), dtype=float)
    beta = np.zeros((n, n_labelers), dtype=float)
    for j in range(n_labelers):
        alpha[:, j] = reg.predict_alpha(X, j)
        beta[:, j] = reg.predict_beta(X, j)
    return (
        np.clip(alpha, clip, 1.0 - clip),
        np.clip(beta, clip, 1.0 - clip),
    )
