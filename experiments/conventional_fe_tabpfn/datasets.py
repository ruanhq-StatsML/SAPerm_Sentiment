"""Multiple datasets where conventional FE is the right coordinate system."""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np
from sklearn.datasets import fetch_openml, load_breast_cancer, load_wine
from sklearn.preprocessing import LabelEncoder

from experiments.conventional_fe_tabpfn.features import make_shift_dgp


def _pack(X: np.ndarray, y: np.ndarray, name: str) -> Dict[str, np.ndarray]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).reshape(-1)
    if y.dtype.kind not in "iu":
        y = LabelEncoder().fit_transform(y)
    # ensure binary or multiclass ints
    y = y.astype(int)
    return {"X": X, "y": y, "name": np.array([name])}


def dataset_ratio_concept(n: int = 400, seed: int = 0) -> Dict[str, np.ndarray]:
    """Synthetic: label from ratio/interaction (env0 only; for accuracy)."""
    dgp = make_shift_dgp(n=n, seed=seed, kind="null")
    return _pack(dgp["X0"], dgp["Y0"], "ratio_concept_synth")


def dataset_ratio_hard(n: int = 500, seed: int = 1) -> Dict[str, np.ndarray]:
    """Harder synth: stronger scale confounding, more noise dims."""
    dgp = make_shift_dgp(n=n, p_noise=16, seed=seed, kind="null")
    return _pack(dgp["X0"], dgp["Y0"], "ratio_hard_synth")


def dataset_wine() -> Dict[str, np.ndarray]:
    data = load_wine()
    return _pack(data.data, data.target, "sklearn_wine")


def dataset_breast_cancer() -> Dict[str, np.ndarray]:
    data = load_breast_cancer()
    return _pack(data.data, data.target, "sklearn_breast_cancer")


def dataset_adult_small(n: int = 1200, seed: int = 0) -> Dict[str, np.ndarray]:
    """OpenML adult income (numeric cols only) — FE ratios still help linear models."""
    try:
        bunch = fetch_openml("adult", version=2, as_frame=True, parser="auto")
    except Exception:  # noqa: BLE001
        # fallback if offline
        return dataset_breast_cancer()
    df = bunch.frame.dropna().sample(n=min(n, 5000), random_state=seed)
    y = (df["class"].astype(str).str.contains(">50")).astype(int).to_numpy()
    num = df.select_dtypes(include=[np.number])
    if num.shape[1] < 4:
        return dataset_breast_cancer()
    X = num.to_numpy(dtype=float)
    # pad to >=4 handled by FE; adult has enough
    return _pack(X, y, "openml_adult_numeric")


DATASETS: Dict[str, Callable[..., Dict[str, np.ndarray]]] = {
    "ratio_concept_synth": dataset_ratio_concept,
    "ratio_hard_synth": dataset_ratio_hard,
    "sklearn_wine": dataset_wine,
    "sklearn_breast_cancer": dataset_breast_cancer,
    "openml_adult_numeric": dataset_adult_small,
}


def load_dataset(name: str, **kwargs) -> Dict[str, np.ndarray]:
    if name not in DATASETS:
        raise KeyError(f"{name}; choose from {list(DATASETS)}")
    return DATASETS[name](**kwargs)
