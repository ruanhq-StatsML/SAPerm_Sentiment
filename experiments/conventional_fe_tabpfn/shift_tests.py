"""Distribution-shift detection on feature blocks.

Aligns with the SAPerm benchmark menu:
  - C2ST (Lopez-Paz & Oquab 2016) — classifier two-sample
  - mean embedding / MMD-style energy on scaled features
  - label-aware risk gap (concept / R-risk spirit)
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def c2st_accuracy(
    X0: np.ndarray,
    X1: np.ndarray,
    seed: int = 0,
    pca_dim: int = 8,
    protect_last: bool = False,
) -> float:
    """Classifier two-sample test accuracy (5-fold CV).

    If protect_last=True, PCA is fit only on leading columns and the last
    column (typically Y) is concatenated back — needed for joint (X,Y) tests.
    """
    X = np.vstack([X0, X1])
    y = np.hstack([np.zeros(len(X0)), np.ones(len(X1))]).astype(int)
    if protect_last and X.shape[1] >= 2:
        Z, last = X[:, :-1], X[:, -1:]
        k = int(min(pca_dim, Z.shape[0] - 1, Z.shape[1]))
        pipe = make_pipeline(StandardScaler(), PCA(n_components=k, random_state=seed))
        Zp = pipe.fit_transform(Z)
        X_use = np.hstack([Zp, last])
        clf = LogisticRegression(max_iter=1000, random_state=seed)
        pred = cross_val_predict(clf, X_use, y, cv=5, method="predict")
    else:
        k = int(min(pca_dim, X.shape[0] - 1, X.shape[1]))
        steps = [StandardScaler()]
        if k >= 1:
            steps.append(PCA(n_components=k, random_state=seed))
        steps.append(LogisticRegression(max_iter=1000, random_state=seed))
        clf = make_pipeline(*steps)
        pred = cross_val_predict(clf, X, y, cv=5, method="predict")
    return float((pred == y).mean())


def c2st_perm_pvalue(
    X0: np.ndarray,
    X1: np.ndarray,
    n_perm: int = 50,
    seed: int = 0,
    protect_last: bool = False,
) -> Dict[str, float]:
    """Permutation p-value for C2ST accuracy vs chance."""
    rng = np.random.default_rng(seed)
    obs = c2st_accuracy(X0, X1, seed=seed, protect_last=protect_last)
    X = np.vstack([X0, X1])
    n0 = len(X0)
    null = np.empty(n_perm, dtype=float)
    for b in range(n_perm):
        idx = rng.permutation(len(X))
        Xp0, Xp1 = X[idx[:n0]], X[idx[n0:]]
        null[b] = c2st_accuracy(
            Xp0, Xp1, seed=seed + b + 1, protect_last=protect_last
        )
    p = (1.0 + np.sum(null >= obs)) / (n_perm + 1.0)
    return {"stat": obs, "pvalue": float(p), "null_mean": float(null.mean())}


def mean_l2_shift(X0: np.ndarray, X1: np.ndarray) -> float:
    return float(np.linalg.norm(X0.mean(0) - X1.mean(0)))


def mmd_rbf_stat(X0: np.ndarray, X1: np.ndarray, seed: int = 0) -> float:
    """Biased MMD^2 with median-heuristic RBF (Gretton et al. style)."""
    rng = np.random.default_rng(seed)
    X0 = StandardScaler().fit_transform(np.asarray(X0, float))
    X1 = StandardScaler().fit_transform(np.asarray(X1, float))
    # subsample for speed
    n0 = min(len(X0), 120)
    n1 = min(len(X1), 120)
    A = X0[rng.choice(len(X0), n0, replace=False)]
    B = X1[rng.choice(len(X1), n1, replace=False)]
    Z = np.vstack([A, B])
    # median heuristic on a subsample of pairwise distances
    idx = rng.choice(len(Z), size=min(80, len(Z)), replace=False)
    D = np.linalg.norm(Z[idx, None, :] - Z[None, idx, :], axis=-1)
    med = float(np.median(D[D > 0])) if np.any(D > 0) else 1.0
    gamma = 1.0 / (2.0 * med * med + 1e-12)

    def k(U, V):
        d2 = np.sum((U[:, None, :] - V[None, :, :]) ** 2, axis=-1)
        return np.exp(-gamma * d2)

    mmd = k(A, A).mean() + k(B, B).mean() - 2.0 * k(A, B).mean()
    return float(mmd)


def mmd_perm_pvalue(
    X0: np.ndarray, X1: np.ndarray, n_perm: int = 40, seed: int = 0
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    obs = mmd_rbf_stat(X0, X1, seed=seed)
    X = np.vstack([X0, X1])
    n0 = len(X0)
    null = np.empty(n_perm)
    for b in range(n_perm):
        idx = rng.permutation(len(X))
        null[b] = mmd_rbf_stat(X[idx[:n0]], X[idx[n0:]], seed=seed + b + 1)
    p = (1.0 + np.sum(null >= obs)) / (n_perm + 1.0)
    return {"stat": obs, "pvalue": float(p)}


def risk_gap_pvalue(
    X0: np.ndarray,
    y0: np.ndarray,
    X1: np.ndarray,
    y1: np.ndarray,
    n_perm: int = 40,
    seed: int = 0,
) -> Dict[str, float]:
    """Label-aware concept probe (R-risk spirit): train on env0, CE gap env1-env0.

    Large positive gap => outcome law changed. Permute pooled labels within X
    blocks by shuffling environment assignment of rows for null.
    """
    rng = np.random.default_rng(seed)

    def gap(Xa, ya, Xb, yb) -> float:
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=seed),
        )
        Xtr, Xte, ytr, yte = train_test_split(
            Xa, ya, test_size=0.3, random_state=seed, stratify=ya if len(np.unique(ya)) > 1 else None
        )
        clf.fit(Xtr, ytr)
        # calibrate gap on held-out env0 vs full env1
        p0 = clf.predict_proba(Xte)
        p1 = clf.predict_proba(Xb)
        # align columns
        ll0 = log_loss(yte, p0, labels=[0, 1])
        ll1 = log_loss(yb, p1, labels=[0, 1])
        return float(ll1 - ll0)

    obs = gap(X0, y0, X1, y1)
    X = np.vstack([X0, X1])
    y = np.hstack([y0, y1])
    n0 = len(X0)
    null = np.empty(n_perm)
    for b in range(n_perm):
        idx = rng.permutation(len(X))
        null[b] = gap(X[idx[:n0]], y[idx[:n0]], X[idx[n0:]], y[idx[n0:]])
    # one-sided: concept flip should increase env1 CE
    p = (1.0 + np.sum(null >= obs)) / (n_perm + 1.0)
    return {"stat": obs, "pvalue": float(p)}
