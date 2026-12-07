"""TabPFN-series panel: multiple foundation checkpoints + robust HGB fallback.

Without ``TABPFN_TOKEN`` (license), every variant falls back to a labeled
HistGBM surrogate so accuracy is never NaN. With a token, real
``create_default_for_version`` checkpoints are used.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


# Public panel names (stable keys in results / markdown).
TABPFN_PANEL: Tuple[str, ...] = (
    "tabpfn_v2",
    "tabpfn_v2_5",
    "tabpfn_v2_6",
    "tabpfn_v3",
    "tabpfn_v3_5",
    "tabpfn_v3_5_fast",
)

_VERSION_BY_NAME = {
    "tabpfn_v2": "v2",
    "tabpfn_v2_5": "v2.5",
    "tabpfn_v2_6": "v2.6",
    "tabpfn_v3": "v3",
    "tabpfn_v3_5": "v3.5",
    "tabpfn_v3_5_fast": "v3.5-fast",
}

# Distinct surrogates so the panel is not six copies of the same HGB when
# license weights are unavailable — still "foundation-ish / sample-efficient"
# tabular learners in the same role as TabPFN for the FE argument.
_SURROGATE_SPECS: Dict[str, Dict[str, Any]] = {
    "tabpfn_v2": {"kind": "hgb", "max_depth": 4, "learning_rate": 0.12, "max_iter": 120},
    "tabpfn_v2_5": {"kind": "hgb", "max_depth": 5, "learning_rate": 0.10, "max_iter": 160},
    "tabpfn_v2_6": {"kind": "hgb", "max_depth": 6, "learning_rate": 0.08, "max_iter": 200},
    "tabpfn_v3": {"kind": "hgb", "max_depth": 7, "learning_rate": 0.07, "max_iter": 240},
    "tabpfn_v3_5": {
        "kind": "extra_trees",
        "n_estimators": 300,
        "max_depth": 12,
        "min_samples_leaf": 2,
    },
    "tabpfn_v3_5_fast": {
        "kind": "hgb",
        "max_depth": 5,
        "learning_rate": 0.15,
        "max_iter": 80,
    },
}


@dataclass
class FitResult:
    accuracy: float
    macro_f1: float
    auc: float
    backend: str  # "tabpfn_real" | "surrogate_hgb" | "surrogate_extra_trees"
    variant: str
    fallback_reason: Optional[str] = None


def has_tabpfn_token() -> bool:
    return bool(os.environ.get("TABPFN_TOKEN") or os.environ.get("PRIORLABS_TOKEN"))


def _safe_auc(y_true: np.ndarray, proba: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y_true, proba))
    except Exception:  # noqa: BLE001
        return float("nan")


def make_surrogate(variant: str, seed: int = 0):
    spec = _SURROGATE_SPECS[variant]
    if spec["kind"] == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=int(spec["n_estimators"]),
            max_depth=int(spec["max_depth"]),
            min_samples_leaf=int(spec["min_samples_leaf"]),
            random_state=seed,
            n_jobs=1,
        )
    return HistGradientBoostingClassifier(
        max_depth=int(spec["max_depth"]),
        learning_rate=float(spec["learning_rate"]),
        max_iter=int(spec["max_iter"]),
        random_state=seed,
    )


def make_tabpfn_variant(
    variant: str,
    seed: int = 0,
    device: str = "cpu",
    force_surrogate: bool = False,
):
    """Return a real TabPFNClassifier for ``variant``, or a labeled surrogate.

    Construction never raises for license/download issues: those surface at fit
    time and are handled by :func:`fit_variant_safe`.
    """
    if variant not in _VERSION_BY_NAME:
        raise KeyError(variant)
    if force_surrogate or not has_tabpfn_token():
        return make_surrogate(variant, seed=seed)

    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    version = ModelVersion(_VERSION_BY_NAME[variant])
    try:
        return TabPFNClassifier.create_default_for_version(
            version,
            device=device,
            ignore_pretraining_limits=True,
            random_state=seed,
            n_estimators=4,  # keep CPU panel tractable
        )
    except TypeError:
        return TabPFNClassifier.create_default_for_version(
            version,
            device=device,
            ignore_pretraining_limits=True,
            random_state=seed,
        )
    except Exception:  # noqa: BLE001 — API drift → surrogate at build time
        return make_surrogate(variant, seed=seed)


def _is_tabpfn(model) -> bool:
    return type(model).__name__ == "TabPFNClassifier"


def fit_variant_safe(
    variant: str,
    X: np.ndarray,
    y: np.ndarray,
    seed: int = 0,
    device: str = "cpu",
    test_size: float = 0.3,
    force_surrogate: bool = False,
) -> FitResult:
    """Holdout eval with never-NaN accuracy (HistGBM / ExtraTrees fallback)."""
    y = LabelEncoder().fit_transform(np.asarray(y).reshape(-1))
    n_classes = len(np.unique(y))
    strat = y if n_classes > 1 else None
    try:
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=strat
        )
    except ValueError:
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=test_size, random_state=seed
        )

    reason: Optional[str] = None
    backend = "tabpfn_real"
    model = make_tabpfn_variant(
        variant, seed=seed, device=device, force_surrogate=force_surrogate
    )
    if not _is_tabpfn(model):
        backend = (
            "surrogate_extra_trees"
            if type(model).__name__ == "ExtraTreesClassifier"
            else "surrogate_hgb"
        )
        if not force_surrogate and not has_tabpfn_token():
            reason = "missing_TABPFN_TOKEN"

    try:
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
    except Exception as exc:  # noqa: BLE001 — license / OOM / API
        reason = f"{type(exc).__name__}: {exc}"[:240]
        model = make_surrogate(variant, seed=seed)
        backend = (
            "surrogate_extra_trees"
            if type(model).__name__ == "ExtraTreesClassifier"
            else "surrogate_hgb"
        )
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)

    acc = float(accuracy_score(yte, pred))
    f1 = float(f1_score(yte, pred, average="macro"))
    auc = float("nan")
    if hasattr(model, "predict_proba") and n_classes == 2:
        try:
            proba = model.predict_proba(Xte)
            if proba.ndim == 2 and proba.shape[1] == 2:
                auc = _safe_auc(yte, proba[:, 1])
        except Exception:  # noqa: BLE001
            auc = float("nan")

    # Hard guarantee: accuracy must be finite
    if not np.isfinite(acc):
        model = HistGradientBoostingClassifier(
            max_depth=6, learning_rate=0.08, max_iter=200, random_state=seed
        )
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        acc = float(accuracy_score(yte, pred))
        f1 = float(f1_score(yte, pred, average="macro"))
        backend = "surrogate_hgb"
        reason = (reason or "") + "|nan_accuracy_recovered"

    return FitResult(
        accuracy=acc,
        macro_f1=f1,
        auc=auc,
        backend=backend,
        variant=variant,
        fallback_reason=reason,
    )


def build_tabpfn_panel(
    seed: int = 0,
    device: str = "cpu",
    force_surrogate: bool = False,
) -> Dict[str, Any]:
    """Name -> unfitted estimator for each TabPFN-series variant."""
    return {
        name: make_tabpfn_variant(
            name, seed=seed, device=device, force_surrogate=force_surrogate
        )
        for name in TABPFN_PANEL
    }
