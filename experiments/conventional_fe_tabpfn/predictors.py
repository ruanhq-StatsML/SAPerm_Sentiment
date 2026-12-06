"""Predictive accuracy: TabPFN series (+ RF / logistic / HGB surrogate)."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _safe_auc(y_true: np.ndarray, proba: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, proba))


def eval_sklearn_clf(
    model,
    X: np.ndarray,
    y: np.ndarray,
    seed: int = 0,
    test_size: float = 0.3,
) -> Dict[str, float]:
    Xtr, Xte, ytr, yte = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y if len(np.unique(y)) > 1 else None,
    )
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    out = {"accuracy": float(accuracy_score(yte, pred))}
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(Xte)
        if proba.ndim == 2 and proba.shape[1] == 2:
            out["auc"] = _safe_auc(yte, proba[:, 1])
        else:
            out["auc"] = float("nan")
    else:
        out["auc"] = float("nan")
    out["n_train"] = float(len(Xtr))
    out["n_test"] = float(len(Xte))
    return out


def make_baselines(seed: int = 0) -> Dict[str, Any]:
    return {
        "logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=seed),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=seed, n_jobs=1
        ),
        "hist_gbm": HistGradientBoostingClassifier(
            max_depth=6, learning_rate=0.08, max_iter=150, random_state=seed
        ),
    }


def make_tabpfn(device: str = "cpu") -> Any:
    from tabpfn import TabPFNClassifier

    try:
        return TabPFNClassifier(device=device, ignore_pretraining_limits=True)
    except TypeError:
        return TabPFNClassifier(device=device)


def try_tabpfn_or_surrogate(
    X: np.ndarray,
    y: np.ndarray,
    seed: int = 0,
    test_size: float = 0.3,
    device: str = "cpu",
) -> Tuple[Dict[str, float], Any, str]:
    """Fit TabPFN if license/weights available; else HistGBM surrogate.

    Returns (holdout_metrics, fitted_model_on_full_Xy_caller_refits, model_name).
    """
    Xtr, Xte, ytr, yte = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y if len(np.unique(y)) > 1 else None,
    )
    model_name = "tabpfn"
    try:
        clf = make_tabpfn(device=device)
        clf.fit(Xtr, ytr)
    except Exception as exc:  # noqa: BLE001 — license / download / API
        model_name = "tabpfn_series_surrogate_hgb"
        clf = HistGradientBoostingClassifier(
            max_depth=6, learning_rate=0.08, max_iter=200, random_state=seed
        )
        clf.fit(Xtr, ytr)
        # stash reason for logs
        holdout = {
            "accuracy": float(accuracy_score(yte, clf.predict(Xte))),
            "auc": float("nan"),
            "fallback_reason": str(exc.__class__.__name__),
            "model": model_name,
            "n_train": float(len(Xtr)),
            "n_test": float(len(Xte)),
        }
        if hasattr(clf, "predict_proba"):
            proba = clf.predict_proba(Xte)
            if proba.ndim == 2 and proba.shape[1] == 2:
                holdout["auc"] = _safe_auc(yte, proba[:, 1])
        return holdout, clf, model_name

    pred = clf.predict(Xte)
    holdout = {
        "accuracy": float(accuracy_score(yte, pred)),
        "model": model_name,
        "n_train": float(len(Xtr)),
        "n_test": float(len(Xte)),
    }
    try:
        proba = clf.predict_proba(Xte)
        holdout["auc"] = (
            _safe_auc(yte, proba[:, 1])
            if proba.ndim == 2 and proba.shape[1] == 2
            else float("nan")
        )
    except Exception:  # noqa: BLE001
        holdout["auc"] = float("nan")
    return holdout, clf, model_name
