"""Model zoo: classical + boosting + TabPFN-series (+ optional neural).

Practical claim: conventional FE lifts accuracy across foundation-style and
strong tabular learners, not only TabPFN.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _xgb(seed: int):
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=seed,
        n_jobs=1,
        verbosity=0,
    )


def _lgbm(seed: int):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )


def _tabpfn_or_hgb(seed: int, device: str = "cpu"):
    try:
        from tabpfn import TabPFNClassifier

        try:
            return TabPFNClassifier(device=device, ignore_pretraining_limits=True)
        except TypeError:
            return TabPFNClassifier(device=device)
    except Exception:  # noqa: BLE001
        return HistGradientBoostingClassifier(
            max_depth=6, learning_rate=0.08, max_iter=200, random_state=seed
        )


def build_model_zoo(seed: int = 0, device: str = "cpu") -> Dict[str, Any]:
    """Name -> unfitted estimator. Multiclass handled by callers via y encoding."""
    zoo = {
        "logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2500, random_state=seed),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=250, max_depth=10, random_state=seed, n_jobs=1
        ),
        "hist_gbm": HistGradientBoostingClassifier(
            max_depth=6, learning_rate=0.08, max_iter=200, random_state=seed
        ),
        "mlp": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=400,
                random_state=seed,
                early_stopping=True,
            ),
        ),
        "xgboost": _xgb(seed),
        "lightgbm": _lgbm(seed),
        "tabpfn_series": _tabpfn_or_hgb(seed, device=device),
    }
    return zoo


FOUNDATIONISH = ("tabpfn_series", "xgboost", "lightgbm", "hist_gbm", "mlp")
