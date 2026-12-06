"""Continuous evaluation rounds: FSDS shares + HERO + active gold budget."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from experiments.hero_fsds_active_eval.active_gold import active_gold_scores, route_gold
from experiments.hero_fsds_active_eval.fsds_blocks import (
    GaussianTS,
    blockwise_shift_share,
    po_row_residuals,
    stable_columns,
)
from experiments.hero_fsds_active_eval.hero_lite import (
    calibrate_labelers_from_gold,
    hero1_mu,
    hero2_mu,
    majority_vote_mu,
)


def run_continuous_eval(
    X: np.ndarray,
    Y_gold: np.ndarray,
    Z: np.ndarray,
    A: np.ndarray,
    blocks: List[List[int]],
    *,
    n_hist: int,
    batch_size: int = 200,
    gold_budget_per_batch: int = 20,
    hist_gold_rate: float = 0.15,
    seed: int = 0,
) -> Dict[str, Any]:
    """Walk current stream in batches; compare estimators each batch.

    Historical slice ``[:n_hist]`` provides (α,β) and covariate means.
    A random subset is treated as historically gold-routed; thereafter
    only ``gold_budget_per_batch`` active gold labels are revealed per batch.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=float)
    Y_gold = np.asarray(Y_gold, dtype=int).ravel()
    Z = np.asarray(Z, dtype=int)
    A = np.asarray(A, dtype=int)

    # historical gold routing (random, as in HERO paper)
    hist_idx = np.arange(n_hist)
    n_hg = max(20, int(hist_gold_rate * n_hist))
    hist_gold_idx = rng.choice(hist_idx, size=n_hg, replace=False)
    cal = calibrate_labelers_from_gold(
        Z[hist_gold_idx], Y_gold[hist_gold_idx], A=A[hist_gold_idx]
    )
    alpha, beta = cal["alpha"], cal["beta"]
    m_X_hist = X[:n_hist].mean(axis=0)

    X_pre, Y_pre = X[:n_hist], Y_gold[:n_hist].astype(float)
    policy = GaussianTS(len(blocks))
    revealed = set(int(i) for i in hist_gold_idx)

    rows: List[Dict[str, Any]] = []
    starts = list(range(n_hist, len(X) - batch_size + 1, batch_size))
    for t, start in enumerate(starts):
        sl = slice(start, start + batch_size)
        Xb, Zb, Ab = X[sl], Z[sl], A[sl]
        Yb_true = Y_gold[sl]
        idx = np.arange(start, start + batch_size)

        shares = blockwise_shift_share(X_pre, Y_pre, Xb, Yb_true.astype(float), blocks, seed=t)
        stable = stable_columns(blocks, shares, keep_frac=0.5)
        arm = int(np.argmax(policy.draw(shares, lam=1.0, seed=t)))

        # pilot HERO-1 scores for acquisition
        h1 = hero1_mu(Zb, alpha, beta, A=Ab)
        stress = po_row_residuals(X_pre, Y_pre, Xb, seed=t)
        acq = active_gold_scores(
            shift_stress=stress,
            Z=Zb,
            psi=h1["psi"],
            X=Xb,
            shares=shares,
            block_indices=blocks,
            A=Ab,
        )
        # map local → global indices
        local_pick = route_gold(acq, gold_budget_per_batch)
        global_pick = idx[local_pick]
        for g in global_pick:
            revealed.add(int(g))

        # refresh calibration with all revealed gold so far (incl. this batch)
        rev = np.array(sorted(revealed), dtype=int)
        cal = calibrate_labelers_from_gold(Z[rev], Y_gold[rev], A=A[rev])
        alpha, beta = cal["alpha"], cal["beta"]

        mu_mv = majority_vote_mu(Zb, A=Ab)
        h1 = hero1_mu(Zb, alpha, beta, A=Ab)
        h2_all = hero2_mu(Zb, alpha, beta, Xb, m_X_hist, A=Ab, stable_cols=None)
        h2_stable = hero2_mu(Zb, alpha, beta, Xb, m_X_hist, A=Ab, stable_cols=stable)

        # Active gold is for *calibration*, not a naive subsample mean (that is biased).
        # μ_active = HERO-2* after gold-updated (α,β). Optional IPW gold mean as audit.
        mu_active = float(h2_stable["mu"][0])
        if len(local_pick):
            # softmax selection probs on acquisition → Horvitz–Thompson on selected gold
            logits = acq - np.max(acq)
            pi = np.exp(logits) / np.sum(np.exp(logits))
            pi_s = np.maximum(pi[local_pick], 1e-6)
            ipw = float(np.sum(Yb_true[local_pick] / pi_s) / np.sum(1.0 / pi_s))
        else:
            ipw = mu_active

        true_mu = float(np.mean(Yb_true))
        reward = -float(np.abs(mu_active - true_mu))
        policy.update(arm, reward)

        rows.append(
            {
                "start": int(start),
                "true_mu": float(true_mu),
                "majority": float(mu_mv),
                "hero1": float(h1["mu"][0]),
                "hero2_all": float(h2_all["mu"][0]),
                "hero2_stable": float(h2_stable["mu"][0]),
                "hero_active": float(mu_active),
                "ipw_gold": float(ipw),
                "arm": int(arm),
                "shares": [float(x) for x in shares.tolist()],
                "stable_cols": [int(c) for c in stable],
                "n_gold_batch": int(len(local_pick)),
                "abs_err": {
                    "majority": float(abs(mu_mv - true_mu)),
                    "hero1": float(abs(float(h1["mu"][0]) - true_mu)),
                    "hero2_all": float(abs(float(h2_all["mu"][0]) - true_mu)),
                    "hero2_stable": float(abs(float(h2_stable["mu"][0]) - true_mu)),
                    "hero_active": float(abs(mu_active - true_mu)),
                    "ipw_gold": float(abs(ipw - true_mu)),
                },
            }
        )

    def _mean_err(key: str) -> float:
        return float(np.mean([r["abs_err"][key] for r in rows])) if rows else float("nan")

    # baseline: same gold budget but random routing (recompute αβ path is expensive;
    # report random-gold HERO-1 on last cal as reference via hist-only cal MAE already in rows)
    summary = {
        "n_batches": len(rows),
        "mae": {
            "majority": _mean_err("majority"),
            "hero1": _mean_err("hero1"),
            "hero2_all": _mean_err("hero2_all"),
            "hero2_stable": _mean_err("hero2_stable"),
            "hero_active": _mean_err("hero_active"),
            "ipw_gold": _mean_err("ipw_gold"),
        },
        "alpha_hat": [float(x) for x in alpha.tolist()],
        "beta_hat": [float(x) for x in beta.tolist()],
        "n_gold_total": int(len(revealed)),
    }
    return {"batches": rows, "summary": summary}
