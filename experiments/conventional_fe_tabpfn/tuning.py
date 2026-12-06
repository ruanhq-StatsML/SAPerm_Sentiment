"""Light RandomizedSearchCV for foundation-ish tabular models (not TabPFN).

TabPFN is prior-fitted / essentially hyperparam-free at inference; boosters and
classical models get a small random search on the train fold only.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold


# Keep the search cheap: enough to show FE lift is not an untuned artifact.
DEFAULT_N_ITER = 8
DEFAULT_CV = 3


def search_space(model_name: str) -> Optional[Dict[str, Any]]:
    """Return a compact param distribution, or None if the model is not tuned."""
    if model_name == "logistic":
        return {
            "logisticregression__C": np.logspace(-2, 2, 12),
        }
    if model_name == "random_forest":
        return {
            "n_estimators": [100, 200, 300],
            "max_depth": [6, 10, 14, None],
            "min_samples_leaf": [1, 2, 4],
        }
    if model_name == "hist_gbm":
        return {
            "max_depth": [3, 5, 7, None],
            "learning_rate": [0.03, 0.06, 0.1, 0.15],
            "max_iter": [100, 150, 250],
            "l2_regularization": [0.0, 0.1, 1.0],
        }
    if model_name == "mlp":
        # MLP CV is slow; keep default weights — FE claim does not need MLP tuning.
        return None
    if model_name == "xgboost":
        return {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.03, 0.06, 0.1, 0.15],
            "subsample": [0.7, 0.9, 1.0],
            "colsample_bytree": [0.7, 0.9, 1.0],
            "reg_lambda": [0.5, 1.0, 2.0],
        }
    if model_name == "lightgbm":
        return {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 5, 7, -1],
            "learning_rate": [0.03, 0.06, 0.1, 0.15],
            "subsample": [0.7, 0.9, 1.0],
            "colsample_bytree": [0.7, 0.9, 1.0],
            "num_leaves": [15, 31, 63],
        }
    # TabPFN panel / unknown → no RandomSearchCV
    return None


def maybe_random_search(
    model: BaseEstimator,
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    seed: int = 0,
    n_iter: int = DEFAULT_N_ITER,
    cv: int = DEFAULT_CV,
    tune: bool = True,
) -> BaseEstimator:
    """Fit RandomizedSearchCV on (X, y) when a space exists; else return model.

    Caller should pass the **train** fold only. Returns a fitted estimator
    (``best_estimator_`` or the original after ``fit``).
    """
    space = search_space(model_name) if tune else None
    if not space:
        model.fit(X, y)
        return model

    n_splits = min(cv, max(2, int(np.min(np.bincount(y.astype(int))))))
    # Need at least 2 classes represented in enough folds
    if n_splits < 2 or len(np.unique(y)) < 2:
        model.fit(X, y)
        return model

    try:
        search = RandomizedSearchCV(
            estimator=clone(model) if hasattr(model, "get_params") else model,
            param_distributions=space,
            n_iter=n_iter,
            cv=StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed),
            scoring="accuracy",
            n_jobs=1,
            random_state=seed,
            refit=True,
            error_score="raise",
        )
        search.fit(X, y)
        return search.best_estimator_
    except Exception:  # noqa: BLE001 — fall back to untuned fit, never NaN path
        model.fit(X, y)
        return model
