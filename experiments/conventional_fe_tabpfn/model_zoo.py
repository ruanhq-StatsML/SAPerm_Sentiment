"""Model zoo: classical + boosting + TabPFN-series panel (+ optional neural).

Practical claim: conventional FE lifts accuracy across foundation-style and
strong tabular learners, not only a single TabPFN checkpoint.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.conventional_fe_tabpfn.tabpfn_panel import (
    TABPFN_PANEL,
    build_tabpfn_panel,
)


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


def build_model_zoo(
    seed: int = 0,
    device: str = "cpu",
    include_tabpfn_panel: bool = True,
    force_tabpfn_surrogate: bool = False,
) -> Dict[str, Any]:
    """Name -> unfitted estimator. Multiclass handled by callers via y encoding."""
    zoo: Dict[str, Any] = {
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
    }
    if include_tabpfn_panel:
        zoo.update(
            build_tabpfn_panel(
                seed=seed, device=device, force_surrogate=force_tabpfn_surrogate
            )
        )
    else:
        # single slot kept for backward compatibility with older docs
        from experiments.conventional_fe_tabpfn.tabpfn_panel import make_tabpfn_variant

        zoo["tabpfn_series"] = make_tabpfn_variant(
            "tabpfn_v3_5",
            seed=seed,
            device=device,
            force_surrogate=force_tabpfn_surrogate,
        )
    return zoo


FOUNDATIONISH: Tuple[str, ...] = (
    "xgboost",
    "lightgbm",
    "hist_gbm",
    "mlp",
) + TABPFN_PANEL

STRUCTURE_DATASETS: Tuple[str, ...] = (
    "ratio_concept_synth",
    "ratio_hard_synth",
    "ratio_sparse_synth",
)

INFORMATIVE_DATASETS: Tuple[str, ...] = (
    "sklearn_wine",
    "sklearn_breast_cancer",
    "sklearn_iris",
    "sklearn_digits",
    "openml_adult_numeric",
    "openml_diabetes",
    "openml_banknote",
    "openml_phoneme",
    "openml_blood",
    "openml_credit_g",
    "openml_kc2",
    "openml_spambase",
    "openml_qsar_biodeg",
    "openml_climate",
    "openml_steel_plates",
)
