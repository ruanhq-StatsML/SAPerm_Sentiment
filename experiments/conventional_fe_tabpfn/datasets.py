"""Multiple datasets where conventional FE is the right coordinate system."""

from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np
from sklearn.datasets import (
    fetch_openml,
    load_breast_cancer,
    load_digits,
    load_iris,
    load_wine,
)
from sklearn.preprocessing import LabelEncoder

from experiments.conventional_fe_tabpfn.features import make_shift_dgp


def _pack(X: np.ndarray, y: np.ndarray, name: str) -> Dict[str, np.ndarray]:
    X = np.asarray(X, dtype=float)
    # replace inf/nan from openml quirks
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.asarray(y).reshape(-1)
    if y.dtype.kind not in "iu":
        y = LabelEncoder().fit_transform(y.astype(str))
    y = y.astype(int)
    return {"X": X, "y": y, "name": np.array([name])}


def _openml_numeric(
    *,
    name: Optional[str] = None,
    data_id: Optional[int] = None,
    version: Optional[int] = None,
    n: Optional[int] = None,
    seed: int = 0,
    label: str = "",
) -> Dict[str, np.ndarray]:
    kwargs: Dict = {"as_frame": False, "parser": "liac-arff"}
    if data_id is not None:
        kwargs["data_id"] = data_id
    else:
        kwargs["name"] = name
        if version is not None:
            kwargs["version"] = version
    try:
        bunch = fetch_openml(**kwargs)
    except Exception:  # noqa: BLE001
        # fall back to a known-good informative table
        return dataset_breast_cancer()
    X = np.asarray(bunch.data, dtype=float)
    y = np.asarray(bunch.target).reshape(-1)
    # drop non-finite columns
    keep = np.isfinite(X).all(axis=0)
    if keep.sum() < 4:
        return dataset_breast_cancer()
    X = X[:, keep]
    if n is not None and len(X) > n:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X), size=n, replace=False)
        X, y = X[idx], y[idx]
    return _pack(X, y, label or (name or f"openml_{data_id}"))


def dataset_ratio_concept(n: int = 400, seed: int = 0) -> Dict[str, np.ndarray]:
    """Synthetic: label from ratio/interaction (env0 only; for accuracy)."""
    dgp = make_shift_dgp(n=n, seed=seed, kind="null")
    return _pack(dgp["X0"], dgp["Y0"], "ratio_concept_synth")


def dataset_ratio_hard(n: int = 500, seed: int = 1) -> Dict[str, np.ndarray]:
    """Harder synth: stronger scale confounding, more noise dims."""
    dgp = make_shift_dgp(n=n, p_noise=16, seed=seed, kind="null")
    return _pack(dgp["X0"], dgp["Y0"], "ratio_hard_synth")


def dataset_ratio_sparse(n: int = 450, seed: int = 2) -> Dict[str, np.ndarray]:
    """Sparse structure signal: more noise dims, same FE label geometry."""
    dgp = make_shift_dgp(n=n, p_noise=24, seed=seed, kind="null")
    return _pack(dgp["X0"], dgp["Y0"], "ratio_sparse_synth")


def dataset_wine() -> Dict[str, np.ndarray]:
    data = load_wine()
    return _pack(data.data, data.target, "sklearn_wine")


def dataset_breast_cancer() -> Dict[str, np.ndarray]:
    data = load_breast_cancer()
    return _pack(data.data, data.target, "sklearn_breast_cancer")


def dataset_iris() -> Dict[str, np.ndarray]:
    data = load_iris()
    return _pack(data.data, data.target, "sklearn_iris")


def dataset_digits(n: int = 800, seed: int = 0) -> Dict[str, np.ndarray]:
    data = load_digits()
    X, y = data.data, data.target
    if len(X) > n:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X), size=n, replace=False)
        X, y = X[idx], y[idx]
    return _pack(X, y, "sklearn_digits")


def dataset_adult_small(n: int = 1200, seed: int = 0) -> Dict[str, np.ndarray]:
    """OpenML adult income (numeric cols only)."""
    try:
        bunch = fetch_openml("adult", version=2, as_frame=True, parser="auto")
    except Exception:  # noqa: BLE001
        return dataset_breast_cancer()
    df = bunch.frame.dropna().sample(n=min(n, 5000), random_state=seed)
    y = (df["class"].astype(str).str.contains(">50")).astype(int).to_numpy()
    num = df.select_dtypes(include=[np.number])
    if num.shape[1] < 4:
        return dataset_breast_cancer()
    return _pack(num.to_numpy(dtype=float), y, "openml_adult_numeric")


def dataset_diabetes(seed: int = 0) -> Dict[str, np.ndarray]:
    return _openml_numeric(
        name="diabetes", version=1, seed=seed, label="openml_diabetes"
    )


def dataset_banknote(seed: int = 0) -> Dict[str, np.ndarray]:
    return _openml_numeric(
        data_id=1462, seed=seed, label="openml_banknote"
    )


def dataset_phoneme(n: int = 1500, seed: int = 0) -> Dict[str, np.ndarray]:
    return _openml_numeric(
        data_id=1489, n=n, seed=seed, label="openml_phoneme"
    )


def dataset_blood(seed: int = 0) -> Dict[str, np.ndarray]:
    return _openml_numeric(
        data_id=1464, seed=seed, label="openml_blood"
    )


def dataset_credit_g(seed: int = 0) -> Dict[str, np.ndarray]:
    """German credit — keep numeric columns only (OpenML matrix may mix types)."""
    try:
        bunch = fetch_openml(
            name="credit-g", version=1, as_frame=True, parser="auto"
        )
        df = bunch.frame.dropna()
        y = df[bunch.target.name] if bunch.target.name in df.columns else bunch.target
        num = df.select_dtypes(include=[np.number])
        if num.shape[1] < 4:
            # encode a few categoricals as codes
            cat = df.select_dtypes(exclude=[np.number]).drop(
                columns=[bunch.target.name], errors="ignore"
            )
            for c in cat.columns[:8]:
                num[c] = LabelEncoder().fit_transform(cat[c].astype(str))
        if num.shape[1] < 4:
            return dataset_breast_cancer()
        return _pack(num.to_numpy(dtype=float), np.asarray(y), "openml_credit_g")
    except Exception:  # noqa: BLE001
        return _openml_numeric(
            name="credit-g", version=1, seed=seed, label="openml_credit_g"
        )


def dataset_kc2(seed: int = 0) -> Dict[str, np.ndarray]:
    return _openml_numeric(name="kc2", seed=seed, label="openml_kc2")


def dataset_spambase(n: int = 1200, seed: int = 0) -> Dict[str, np.ndarray]:
    return _openml_numeric(
        name="spambase", version=1, n=n, seed=seed, label="openml_spambase"
    )


def dataset_qsar(n: int = 1000, seed: int = 0) -> Dict[str, np.ndarray]:
    return _openml_numeric(
        name="qsar-biodeg", n=n, seed=seed, label="openml_qsar_biodeg"
    )


def dataset_climate(seed: int = 0) -> Dict[str, np.ndarray]:
    return _openml_numeric(
        name="climate-model-simulation-crashes",
        version=1,
        seed=seed,
        label="openml_climate",
    )


def dataset_steel_plates(n: int = 1200, seed: int = 0) -> Dict[str, np.ndarray]:
    return _openml_numeric(
        name="steel-plates-fault", n=n, seed=seed, label="openml_steel_plates"
    )


DATASETS: Dict[str, Callable[..., Dict[str, np.ndarray]]] = {
    "ratio_concept_synth": dataset_ratio_concept,
    "ratio_hard_synth": dataset_ratio_hard,
    "ratio_sparse_synth": dataset_ratio_sparse,
    "sklearn_wine": dataset_wine,
    "sklearn_breast_cancer": dataset_breast_cancer,
    "sklearn_iris": dataset_iris,
    "sklearn_digits": dataset_digits,
    "openml_adult_numeric": dataset_adult_small,
    "openml_diabetes": dataset_diabetes,
    "openml_banknote": dataset_banknote,
    "openml_phoneme": dataset_phoneme,
    "openml_blood": dataset_blood,
    "openml_credit_g": dataset_credit_g,
    "openml_kc2": dataset_kc2,
    "openml_spambase": dataset_spambase,
    "openml_qsar_biodeg": dataset_qsar,
    "openml_climate": dataset_climate,
    "openml_steel_plates": dataset_steel_plates,
}


def load_dataset(name: str, **kwargs) -> Dict[str, np.ndarray]:
    if name not in DATASETS:
        raise KeyError(f"{name}; choose from {list(DATASETS)}")
    return DATASETS[name](**kwargs)
