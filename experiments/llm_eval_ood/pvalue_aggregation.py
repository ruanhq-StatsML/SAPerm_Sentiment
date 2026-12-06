"""Cleaned multi-block p-value aggregation (from the OnlineRFPerm draft).

Combiners: Cauchy, Fisher, harmonic mean, Simes, Stouffer, inverse-p Stouffer
(SSFed), and a small-sample CFGA split. Intended for feature-block significance
paths that later feed ADDIS / SAFFRON; this module stays dependency-light and
does not import onlinePermOOB.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.stats import binom, chi2, norm


def _as_block_matrix(p_values) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    if p.ndim == 1:
        p = p.reshape(1, -1)
    return np.clip(p, 1e-12, 1.0 - 1e-12)


def cfga_aggregation(p_values, alpha: float = 0.05) -> np.ndarray:
    p = _as_block_matrix(p_values)
    n_blocks = p.shape[1]
    mid = n_blocks // 2
    halves = (np.arange(0, mid), np.arange(mid, n_blocks))
    out = np.empty(len(p), dtype=float)
    for t in range(len(p)):
        row = p[t]
        fold_p = []
        for rank_idx, score_idx in (halves, halves[::-1]):
            if len(rank_idx) == 0 or len(score_idx) == 0:
                fold_p.append(1.0)
                continue
            rank = np.sort(row[rank_idx])
            k = len(rank)
            thr = 0.0
            for j in range(k, 0, -1):
                cut = (j / k) * (alpha / 2.0)
                if rank[j - 1] <= cut:
                    thr = cut
                    break
            if thr <= 0.0:
                fold_p.append(1.0)
                continue
            hits = int(np.sum(row[score_idx] <= thr))
            if hits == 0:
                fold_p.append(1.0)
            else:
                fold_p.append(
                    float(binom.sf(hits - 1, len(score_idx), min(thr, 1.0)))
                )
        out[t] = min(1.0, 2.0 * min(fold_p))
    return out


def cauchy_aggregation(p_values, weights=None) -> np.ndarray:
    p = _as_block_matrix(p_values)
    if weights is None:
        weights = np.ones(p.shape[1], dtype=float)
    w = np.asarray(weights, dtype=float).reshape(1, -1)
    t_stats = np.sum(w * np.tan((0.5 - p) * np.pi), axis=1)
    return 0.5 - np.arctan(t_stats / np.sum(w)) / np.pi


def fisher_aggregation(p_values, weights=None) -> np.ndarray:
    del weights
    p = _as_block_matrix(p_values)
    stat = -2.0 * np.sum(np.log(p), axis=1)
    return np.clip(1.0 - chi2.cdf(stat, df=2 * p.shape[1]), 0.0, 1.0)


def hmp_aggregation(p_values, weights=None) -> np.ndarray:
    p = _as_block_matrix(p_values)
    if weights is None:
        weights = np.ones(p.shape[1], dtype=float)
    w = np.asarray(weights, dtype=float).reshape(1, -1)
    return np.sum(w, axis=1) / np.sum(w / p, axis=1)


def simes_aggregation(p_values, weights=None) -> np.ndarray:
    del weights
    p = np.sort(_as_block_matrix(p_values), axis=1)
    m = p.shape[1]
    return np.minimum(1.0, np.min(p * m / np.arange(1, m + 1), axis=1))


def stouffer(ps, weights=None) -> np.ndarray:
    p = _as_block_matrix(ps)
    z = norm.ppf(1.0 - p)
    if weights is None:
        z_bar = np.sum(z, axis=1) / np.sqrt(p.shape[1])
    else:
        w = np.asarray(weights, dtype=float).reshape(1, -1)
        z_bar = np.sum(w * z, axis=1) / np.sqrt(np.sum(w ** 2))
    return np.clip(1.0 - norm.cdf(z_bar), 0.0, 1.0)


def ssfed_p(p_values) -> np.ndarray:
    """Inverse-p weighted Stouffer, applied row-wise."""
    p = _as_block_matrix(p_values)
    out = np.empty(p.shape[0], dtype=float)
    for i in range(p.shape[0]):
        out[i] = float(stouffer(p[i], weights=1.0 / p[i])[0])
    return out


def combine_block_pvalues(p_block, weights: Optional[np.ndarray] = None) -> dict:
    p_block = _as_block_matrix(p_block)
    if weights is None:
        weights = np.ones(p_block.shape[1], dtype=float)
    return {
        "cauchy": cauchy_aggregation(p_block, weights),
        "hmp": hmp_aggregation(p_block, weights),
        "simes": simes_aggregation(p_block),
        "fisher": fisher_aggregation(p_block),
        "stouffer": stouffer(p_block, weights),
        "ssfed": ssfed_p(p_block),
        "cfga": cfga_aggregation(p_block),
    }
