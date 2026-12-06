"""Synthetic gold/silver LLM-eval DGP with nonlinear labeler response + shift.

True labeler reliability is intentionally *not* constant:

    logit α_j(x) = a0_j + a1_j * difficulty(x) + a2_j * difficulty(x)^2
    logit β_j(x) = b0_j + b1_j * difficulty(x)

so a constant HERO prior is misspecified, and a flexible prior helps —
unless the current X is OOD relative to historical support, in which case
OOD-as-regularization should win.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=float), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class SimConfig:
    n_hist: int = 800
    n_curr: int = 250
    n_labelers: int = 6
    p_features: int = 4
    gold_rate: float = 0.12
    label_rate: float = 0.55  # P(A_ij=1)
    shift_gamma: float = 0.6  # covariate shift intensity
    concept_beta: float = 0.0  # extra concept drift on μ(x)
    seed: int = 2026


def difficulty(X: np.ndarray) -> np.ndarray:
    """Scalar prompt difficulty used by the nonlinear labeler prior."""
    X = np.asarray(X, dtype=float)
    # Nonlinear combination: length-like + domain marker interaction.
    return X[:, 0] + 0.5 * X[:, 1] ** 2 - 0.3 * X[:, 2] * X[:, 3]


def true_mu_x(X: np.ndarray, concept_beta: float = 0.0) -> np.ndarray:
    d = difficulty(X)
    # Base prevalence depends smoothly on difficulty; concept_beta tilts it.
    return _sigmoid(-0.2 + 0.9 * d + concept_beta * (d ** 2 - 1.0))


def labeler_params(n_labelers: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """Draw heterogeneous nonlinear prior coefficients per labeler."""
    # Sensitive / specific mix: some labelers degrade sharply on hard prompts.
    a0 = rng.normal(1.2, 0.35, size=n_labelers)
    a1 = rng.normal(-0.8, 0.45, size=n_labelers)  # harder ⇒ lower sensitivity
    a2 = rng.normal(-0.35, 0.25, size=n_labelers)  # quadratic penalty
    b0 = rng.normal(0.9, 0.4, size=n_labelers)
    b1 = rng.normal(-0.55, 0.35, size=n_labelers)
    return {"a0": a0, "a1": a1, "a2": a2, "b0": b0, "b1": b1}


def alpha_beta_of_x(
    X: np.ndarray,
    params: Dict[str, np.ndarray],
    clip: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray]:
    d = difficulty(X)
    m = len(params["a0"])
    n = len(X)
    alpha = np.zeros((n, m))
    beta = np.zeros((n, m))
    for j in range(m):
        alpha[:, j] = _sigmoid(
            params["a0"][j] + params["a1"][j] * d + params["a2"][j] * (d ** 2)
        )
        beta[:, j] = _sigmoid(params["b0"][j] + params["b1"][j] * d)
    return (
        np.clip(alpha, clip, 1.0 - clip),
        np.clip(beta, clip, 1.0 - clip),
    )


def sample_features(
    n: int,
    p: int,
    rng: np.random.Generator,
    *,
    shift_gamma: float = 0.0,
    hist_mean: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Draw prompt features; shift_gamma moves mass along the first two axes."""
    X = rng.normal(size=(n, p))
    if hist_mean is None:
        hist_mean = np.zeros(p)
    # Covariate shift: translate + mild scale change on the difficulty drivers.
    delta = np.zeros(p)
    delta[0] = 1.4 * shift_gamma
    delta[1] = -1.1 * shift_gamma
    scale = 1.0 + 0.35 * shift_gamma
    X = hist_mean + scale * X + delta
    return X


def sample_labels(
    X: np.ndarray,
    params: Dict[str, np.ndarray],
    rng: np.random.Generator,
    *,
    gold_rate: float,
    label_rate: float,
    concept_beta: float = 0.0,
) -> Dict[str, np.ndarray]:
    n, _ = X.shape
    m = len(params["a0"])
    mu = true_mu_x(X, concept_beta=concept_beta)
    Y = (rng.uniform(size=n) < mu).astype(int)
    alpha, beta = alpha_beta_of_x(X, params)
    A = (rng.uniform(size=(n, m)) < label_rate).astype(int)
    # Guarantee ≥1 silver label per row.
    for i in range(n):
        if A[i].sum() == 0:
            A[i, rng.integers(0, m)] = 1
    Z = np.zeros((n, m), dtype=int)
    for j in range(m):
        p_pos = np.where(Y == 1, alpha[:, j], 1.0 - beta[:, j])
        Z[:, j] = (rng.uniform(size=n) < p_pos).astype(int)
        Z[A[:, j] == 0, j] = 0
    R = (rng.uniform(size=n) < gold_rate).astype(int)
    return {
        "X": X,
        "Y": Y,
        "Z": Z,
        "A": A,
        "R": R,
        "mu_x": mu,
        "alpha": alpha,
        "beta": beta,
    }


def make_dataset(cfg: Optional[SimConfig] = None) -> Dict[str, np.ndarray]:
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    params = labeler_params(cfg.n_labelers, rng)

    X_hist = sample_features(cfg.n_hist, cfg.p_features, rng, shift_gamma=0.0)
    hist = sample_labels(
        X_hist,
        params,
        rng,
        gold_rate=cfg.gold_rate,
        label_rate=cfg.label_rate,
        concept_beta=0.0,
    )

    X_curr = sample_features(
        cfg.n_curr,
        cfg.p_features,
        rng,
        shift_gamma=cfg.shift_gamma,
        hist_mean=X_hist.mean(axis=0),
    )
    curr = sample_labels(
        X_curr,
        params,
        rng,
        gold_rate=0.0,  # HERO setting: no gold on current
        label_rate=cfg.label_rate,
        concept_beta=cfg.concept_beta,
    )
    # Keep gold only for oracle metrics.
    curr_oracle = sample_labels(
        X_curr,
        params,
        np.random.default_rng(cfg.seed + 99),
        gold_rate=1.0,
        label_rate=cfg.label_rate,
        concept_beta=cfg.concept_beta,
    )

    return {
        "X_hist": hist["X"],
        "Y_hist": hist["Y"],
        "Z_hist": hist["Z"],
        "A_hist": hist["A"],
        "R_hist": hist["R"],
        "X_curr": curr["X"],
        "Z_curr": curr["Z"],
        "A_curr": curr["A"],
        "Y_curr": curr_oracle["Y"],  # oracle gold for evaluation only
        "mu_true": float(np.mean(curr_oracle["Y"])),
        "params": params,
        "config": cfg,
    }
