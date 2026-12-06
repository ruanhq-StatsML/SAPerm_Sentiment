"""Polished FSDS-style pooling for quality / site blocks.

Used here to pool gold/silver quality strata and (optionally) site-level
importance vectors under distribution shift.
"""

from __future__ import annotations

import itertools
from math import factorial
from typing import Dict, Mapping, Optional, Sequence

import numpy as np
from scipy.stats import spearmanr


def uniform_agg(stack: np.ndarray) -> np.ndarray:
    return np.asarray(stack, dtype=float).mean(axis=0)


def n_weighted_agg(stack: np.ndarray, sizes: Sequence[float]) -> np.ndarray:
    w = np.asarray(sizes, dtype=float)
    w = w / max(w.sum(), 1e-12)
    return (w[:, None] * np.asarray(stack, dtype=float)).sum(axis=0)


def median_agg(stack: np.ndarray) -> np.ndarray:
    return np.median(np.asarray(stack, dtype=float), axis=0)


def ivw(vimp: np.ndarray, std: np.ndarray) -> np.ndarray:
    varis = np.asarray(std, dtype=float) ** 2 + 1e-4
    w = 1.0 / varis
    w = w / w.sum(axis=0, keepdims=True)
    return (w * np.asarray(vimp, dtype=float)).sum(axis=0)


def topk_mask(v: np.ndarray, k: int) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    out = np.zeros_like(v)
    if k <= 0 or v.size == 0:
        return out
    idx = np.argsort(-v)[: min(k, v.size)]
    out[idx] = 1.0
    return out


def pairwise_alignment(V: Sequence[np.ndarray], S: Sequence[int]) -> float:
    if len(S) <= 1:
        return 0.0
    vals = []
    for a, b in itertools.combinations(S, 2):
        rho = spearmanr(V[a], V[b]).statistic
        vals.append(0.0 if np.isnan(rho) else float(rho))
    return float(np.mean(vals))


def shapley_weights(V: Sequence[np.ndarray], ns: Sequence[float]) -> np.ndarray:
    """Agreement Shapley weights across block VIMP vectors."""
    k = len(V)
    phi = np.zeros(k, dtype=float)
    for i in range(k):
        rest = [j for j in range(k) if j != i]
        for r in range(len(rest) + 1):
            coef = factorial(r) * factorial(k - r - 1) / factorial(k)
            for S in itertools.combinations(rest, r):
                S = list(S)
                phi[i] += coef * (
                    pairwise_alignment(V, S + [i]) - pairwise_alignment(V, S)
                )
    phi = np.maximum(phi, 0.0)
    if phi.sum() < 1e-8:
        w = np.asarray(ns, dtype=float)
        return w / max(w.sum(), 1e-12)
    return phi / phi.sum()


def pool_rankings(
    stack: np.ndarray,
    sizes: Sequence[float],
    fsds_vec: np.ndarray,
    std: Optional[np.ndarray] = None,
) -> dict:
    stack = np.asarray(stack, dtype=float)
    pooled = {
        "uniform": uniform_agg(stack),
        "n_weighted": n_weighted_agg(stack, sizes),
        "median": median_agg(stack),
    }
    w = shapley_weights([stack[i] for i in range(len(stack))], sizes)
    pooled["shapley"] = (w[:, None] * stack).sum(axis=0)
    pooled["topk3"] = n_weighted_agg(
        np.vstack([topk_mask(v, 3) for v in stack]), sizes
    )
    pooled["topk5"] = n_weighted_agg(
        np.vstack([topk_mask(v, 5) for v in stack]), sizes
    )
    if std is not None:
        pooled["ivw"] = ivw(stack, std)
    return {
        "fsds_ranking": np.argsort(-np.asarray(fsds_vec, dtype=float)),
        "pooled": pooled,
        "pooled_ranking": {name: np.argsort(-vec) for name, vec in pooled.items()},
        "spearman": {
            name: float(spearmanr(vec, fsds_vec).statistic)
            for name, vec in pooled.items()
        },
    }


def quality_strata(
    quality: np.ndarray,
    quantiles: Sequence[float] = (0.33, 0.67),
) -> Dict[str, np.ndarray]:
    """Split instances into low / mid / high posterior-certainty blocks."""
    q = np.asarray(quality, dtype=float).reshape(-1)
    cuts = np.quantile(q, list(quantiles))
    low = np.flatnonzero(q <= cuts[0])
    high = np.flatnonzero(q > cuts[-1])
    mid = np.flatnonzero((q > cuts[0]) & (q <= cuts[-1]))
    return {"low_quality": low, "mid_quality": mid, "high_quality": high}


def pool_quality_estimates(
    block_mu: Mapping[str, float],
    strata: Mapping[str, np.ndarray],
) -> Dict[str, float]:
    """Pool stratum-wise μ̂ with uniform / n-weighted / high-quality-only."""
    names = [k for k in block_mu if np.isfinite(block_mu[k]) and len(strata.get(k, [])) > 0]
    if not names:
        return {"uniform": float("nan"), "n_weighted": float("nan"), "high_only": float("nan")}
    vals = np.asarray([block_mu[k] for k in names], dtype=float)
    sizes = np.asarray([len(strata[k]) for k in names], dtype=float)
    out = {
        "uniform": float(vals.mean()),
        "n_weighted": float(np.sum(vals * sizes) / max(sizes.sum(), 1e-12)),
        "high_only": float(block_mu.get("high_quality", float("nan"))),
    }
    return out
