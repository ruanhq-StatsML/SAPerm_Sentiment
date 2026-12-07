"""Doubly robust pseudo-outcome objects from the OOD-Uniform notes.

Population identities (notes §2):
  ψ = m̂1 - m̂0 + T(Y-m̂1)/ê - (1-T)(Y-m̂0)/(1-ê)
  R_PO(g) = E[(ψ - g(X))²]
  ΔR_PO = R_PO(0) - R_PO(τ̂) = E[2 τ̂ ψ - τ̂²]
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def clip_propensity(e: np.ndarray, clip: float = 0.01) -> np.ndarray:
    return np.clip(np.asarray(e, dtype=float).ravel(), clip, 1.0 - clip)


def fit_nuisances(
    X: np.ndarray,
    Y: np.ndarray,
    T: np.ndarray,
    *,
    seed: int = 0,
    clip: float = 0.01,
    n_estimators: int = 80,
) -> Dict[str, Any]:
    """Cross-fit-lite: holdout split for audit; fit on train fold only."""
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float).ravel()
    T = np.asarray(T, dtype=int).ravel()
    try:
        Xtr, Xte, Ytr, Yte, Ttr, Tte = train_test_split(
            X, Y, T, test_size=0.5, random_state=seed, stratify=T
        )
    except ValueError:
        Xtr, Xte, Ytr, Yte, Ttr, Tte = train_test_split(
            X, Y, T, test_size=0.5, random_state=seed
        )

    m0 = RandomForestRegressor(
        n_estimators=n_estimators, max_depth=6, random_state=seed, n_jobs=1
    )
    m1 = RandomForestRegressor(
        n_estimators=n_estimators, max_depth=6, random_state=seed + 1, n_jobs=1
    )
    if (Ttr == 0).sum() >= 5:
        m0.fit(Xtr[Ttr == 0], Ytr[Ttr == 0])
    else:
        m0.fit(Xtr, Ytr)
    if (Ttr == 1).sum() >= 5:
        m1.fit(Xtr[Ttr == 1], Ytr[Ttr == 1])
    else:
        m1.fit(Xtr, Ytr)

    e_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=seed),
    )
    # RF propensity option for robustness
    if len(np.unique(Ttr)) > 1:
        e_model.fit(Xtr, Ttr)
        e_te = clip_propensity(e_model.predict_proba(Xte)[:, 1], clip)
        e_all = clip_propensity(e_model.predict_proba(X)[:, 1], clip)
    else:
        e_te = np.full(len(Xte), 0.5)
        e_all = np.full(len(X), 0.5)

    mu0_te = m0.predict(Xte)
    mu1_te = m1.predict(Xte)
    mu0_all = m0.predict(X)
    mu1_all = m1.predict(X)

    # contrast regression τ̂(x) on train pseudo-outcomes
    e_tr = (
        clip_propensity(e_model.predict_proba(Xtr)[:, 1], clip)
        if len(np.unique(Ttr)) > 1
        else np.full(len(Xtr), 0.5)
    )
    psi_tr = dr_pseudo_outcome(Ytr, Ttr, m0.predict(Xtr), m1.predict(Xtr), e_tr, clip)
    tau = RandomForestRegressor(
        n_estimators=n_estimators, max_depth=5, random_state=seed + 2, n_jobs=1
    )
    tau.fit(Xtr, psi_tr)

    return {
        "m0": m0,
        "m1": m1,
        "e_model": e_model,
        "tau": tau,
        "X_audit": Xte,
        "Y_audit": Yte,
        "T_audit": Tte,
        "mu0_audit": mu0_te,
        "mu1_audit": mu1_te,
        "e_audit": e_te,
        "mu0_all": mu0_all,
        "mu1_all": mu1_all,
        "e_all": e_all,
        "clip": clip,
    }


def dr_pseudo_outcome(
    Y: np.ndarray,
    T: np.ndarray,
    mu0: np.ndarray,
    mu1: np.ndarray,
    e: np.ndarray,
    clip: float = 0.01,
) -> np.ndarray:
    Y = np.asarray(Y, dtype=float).ravel()
    T = np.asarray(T, dtype=float).ravel()
    mu0 = np.asarray(mu0, dtype=float).ravel()
    mu1 = np.asarray(mu1, dtype=float).ravel()
    e = clip_propensity(e, clip)
    return mu1 - mu0 + T * (Y - mu1) / e - (1.0 - T) * (Y - mu0) / (1.0 - e)


def po_risk(psi: np.ndarray, g: np.ndarray) -> float:
    """R_PO(g) = mean (ψ - g)²."""
    return float(np.mean((np.asarray(psi) - np.asarray(g)) ** 2))


def delta_po_risk(psi: np.ndarray, tau_hat: np.ndarray) -> float:
    """ΔR_PO = R_PO(0) - R_PO(τ̂) = E[2 τ̂ ψ - τ̂²]."""
    psi = np.asarray(psi, dtype=float).ravel()
    t = np.asarray(tau_hat, dtype=float).ravel()
    return float(np.mean(2.0 * t * psi - t ** 2))


def audit_po(
    nuis: Dict[str, Any],
) -> Dict[str, float]:
    """Held-out PO risk audit on the nuisance fit's audit fold."""
    psi = dr_pseudo_outcome(
        nuis["Y_audit"],
        nuis["T_audit"],
        nuis["mu0_audit"],
        nuis["mu1_audit"],
        nuis["e_audit"],
        nuis["clip"],
    )
    tau = nuis["tau"].predict(nuis["X_audit"])
    r0 = po_risk(psi, np.zeros_like(psi))
    rt = po_risk(psi, tau)
    dlt = delta_po_risk(psi, tau)
    # overlap diagnostics
    e = nuis["e_audit"]
    return {
        "R_PO_0": r0,
        "R_PO_tau": rt,
        "delta_R_PO": dlt,
        "delta_R_PO_identity": float(r0 - rt),  # should ≈ dlt
        "mean_abs_tau": float(np.mean(np.abs(tau))),
        "overlap_min_e": float(np.min(e)),
        "overlap_max_e": float(np.max(e)),
        "n_audit": float(len(psi)),
    }
