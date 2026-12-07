"""Synthetic streams for OOD-Uniform prototype demos."""

from __future__ import annotations

from typing import Dict

import numpy as np


def make_shift_stream(
    n0: int = 600,
    n1: int = 600,
    p: int = 10,
    kind: str = "concept",
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Two environments with batch indicator T.

    kind:
      null      — identical laws
      covariate — noise-dim mean shift; label rule fixed
      concept   — label rule flips on FE geometry; P(X) fixed
      mixed     — concept + covariate
    """
    rng = np.random.default_rng(seed)
    n = n0 + n1
    X = rng.normal(size=(n, p))
    scale = np.exp(0.3 * rng.normal(size=n))
    X[:, 0] = rng.normal(size=n)
    X[:, 1] = scale * X[:, 0] + 0.05 * rng.normal(size=n)

    def fe_score(Xrow: np.ndarray, flip: bool = False) -> np.ndarray:
        r = Xrow[:, 0] / (np.abs(Xrow[:, 1]) + 1e-6)
        inter = Xrow[:, 2] * Xrow[:, 3]
        s = 2.5 * (r - np.median(r)) + 1.5 * inter
        return -s if flip else s

    T = np.concatenate([np.zeros(n0), np.ones(n1)]).astype(int)
    if kind == "covariate":
        X[n0:, 6:] = X[n0:, 6:] + 1.5
        s = fe_score(X, False)
    elif kind == "concept":
        s = np.concatenate(
            [fe_score(X[:n0], False), fe_score(X[n0:], True)]
        )
    elif kind == "mixed":
        X[n0:, 6:] = X[n0:, 6:] + 1.2
        s = np.concatenate(
            [fe_score(X[:n0], False), fe_score(X[n0:], True)]
        )
    elif kind == "null":
        s = fe_score(X, False)
    else:
        raise KeyError(kind)

    prob = 1.0 / (1.0 + np.exp(-np.clip(s, -20, 20)))
    Y = (rng.uniform(size=n) < prob).astype(float)
    return {"X": X, "Y": Y, "T": T, "kind": np.array([kind])}
