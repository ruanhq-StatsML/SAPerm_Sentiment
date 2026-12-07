"""Continuous evaluation rounds: FSDS shares + HERO + explore-traffic gold.

Iterate v2
----------
- No gold leak into FSDS: cur outcomes use silver soft labels.
- Explore traffic: mixture propensity π = (1-ε)softmax(acq) + ε Uniform.
- Fair ablation: same gold budget under random vs mixture routing.
- Active gold refreshes (α,β); μ̂ from HERO-2* (stable CV); IPW is the audit.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from experiments.hero_fsds_active_eval.active_gold import (
    acquisition_to_propensity,
    active_gold_scores,
    ipw_mean,
    route_gold,
)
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


def _silver_soft_labels(Z: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Availability-weighted mean silver vote ∈ [0,1] (no gold)."""
    Z = np.asarray(Z, dtype=float)
    A = np.asarray(A, dtype=float)
    return np.sum(Z * A, axis=1) / np.maximum(A.sum(axis=1), 1.0)


def _run_stream(
    X: np.ndarray,
    Y_gold: np.ndarray,
    Z: np.ndarray,
    A: np.ndarray,
    blocks: List[List[int]],
    *,
    n_hist: int,
    batch_size: int,
    gold_budget_per_batch: int,
    hist_gold_rate: float,
    seed: int,
    route_mode: str,
    explore_eps: float,
    temperature: float,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=float)
    Y_gold = np.asarray(Y_gold, dtype=int).ravel()
    Z = np.asarray(Z, dtype=int)
    A = np.asarray(A, dtype=int)

    hist_idx = np.arange(n_hist)
    n_hg = max(20, int(hist_gold_rate * n_hist))
    hist_gold_idx = rng.choice(hist_idx, size=n_hg, replace=False)
    cal = calibrate_labelers_from_gold(
        Z[hist_gold_idx], Y_gold[hist_gold_idx], A=A[hist_gold_idx]
    )
    alpha, beta = cal["alpha"], cal["beta"]
    m_X_hist = X[:n_hist].mean(axis=0)

    # Historical reference uses true gold only on hist window for outcome model
    # in FSDS; production can swap for a frozen pre-shift model.
    X_pre, Y_pre = X[:n_hist], Y_gold[:n_hist].astype(float)
    policy = GaussianTS(len(blocks))
    revealed = set(int(i) for i in hist_gold_idx)

    rows: List[Dict[str, Any]] = []
    starts = list(range(n_hist, len(X) - batch_size + 1, batch_size))
    for t, start in enumerate(starts):
        sl = slice(start, start + batch_size)
        Xb, Zb, Ab = X[sl], Z[sl], A[sl]
        Yb_true = Y_gold[sl]
        Yb_silver = _silver_soft_labels(Zb, Ab)
        idx = np.arange(start, start + batch_size)

        # FSDS without gold leak on current batch
        shares = blockwise_shift_share(
            X_pre, Y_pre, Xb, Yb_silver, blocks, seed=seed + t
        )
        stable = stable_columns(blocks, shares, keep_frac=0.5)
        arm = int(np.argmax(policy.draw(shares, lam=1.0, seed=seed + t)))

        h1_pilot = hero1_mu(Zb, alpha, beta, A=Ab)
        stress = po_row_residuals(X_pre, Y_pre, Xb, seed=seed + t)
        acq = active_gold_scores(
            shift_stress=stress,
            Z=Zb,
            psi=h1_pilot["psi"],
            X=Xb,
            shares=shares,
            block_indices=blocks,
            A=Ab,
        )
        pi = acquisition_to_propensity(
            acq,
            temperature=temperature,
            explore_eps=explore_eps if route_mode == "mixture" else (
                1.0 if route_mode == "random" else 0.0
            ),
        )
        # already-labeled within this batch (none initially)
        local_pick, pi_used = route_gold(
            acq,
            gold_budget_per_batch,
            already=None,
            mode=route_mode,
            propensity=pi,
            seed=seed + 17 * t,
        )
        for g in idx[local_pick]:
            revealed.add(int(g))

        rev = np.array(sorted(revealed), dtype=int)
        cal = calibrate_labelers_from_gold(Z[rev], Y_gold[rev], A=A[rev])
        alpha, beta = cal["alpha"], cal["beta"]

        mu_mv = majority_vote_mu(Zb, A=Ab)
        h1 = hero1_mu(Zb, alpha, beta, A=Ab)
        h2_all = hero2_mu(Zb, alpha, beta, Xb, m_X_hist, A=Ab, stable_cols=None)
        h2_stable = hero2_mu(
            Zb, alpha, beta, Xb, m_X_hist, A=Ab, stable_cols=stable
        )
        mu_active = float(h2_stable["mu"][0])
        ipw = ipw_mean(Yb_true, local_pick, pi_used)

        true_mu = float(np.mean(Yb_true))
        # TS reward: prefer arms whose stable-CV estimate tracks (proxy via -|err|)
        # In production replace with delayed outcome / uplift reward.
        policy.update(arm, -abs(mu_active - true_mu))

        rows.append(
            {
                "start": int(start),
                "true_mu": float(true_mu),
                "majority": float(mu_mv),
                "hero1": float(h1["mu"][0]),
                "hero2_all": float(h2_all["mu"][0]),
                "hero2_stable": float(mu_active),
                "hero_active": float(mu_active),
                "ipw_gold": float(ipw["mu"]) if np.isfinite(ipw["mu"]) else float("nan"),
                "ipw_ess": float(ipw["ess"]),
                "arm": int(arm),
                "shares": [float(x) for x in shares.tolist()],
                "stable_cols": [int(c) for c in stable],
                "n_gold_batch": int(len(local_pick)),
                "route_mode": route_mode,
                "abs_err": {
                    "majority": float(abs(mu_mv - true_mu)),
                    "hero1": float(abs(float(h1["mu"][0]) - true_mu)),
                    "hero2_all": float(abs(float(h2_all["mu"][0]) - true_mu)),
                    "hero2_stable": float(abs(mu_active - true_mu)),
                    "hero_active": float(abs(mu_active - true_mu)),
                    "ipw_gold": float(abs(ipw["mu"] - true_mu))
                    if np.isfinite(ipw["mu"])
                    else float("nan"),
                },
            }
        )

    def _mean_err(key: str) -> float:
        xs = [r["abs_err"][key] for r in rows if np.isfinite(r["abs_err"][key])]
        return float(np.mean(xs)) if xs else float("nan")

    summary = {
        "n_batches": len(rows),
        "route_mode": route_mode,
        "explore_eps": float(explore_eps),
        "mae": {
            "majority": _mean_err("majority"),
            "hero1": _mean_err("hero1"),
            "hero2_all": _mean_err("hero2_all"),
            "hero2_stable": _mean_err("hero2_stable"),
            "hero_active": _mean_err("hero_active"),
            "ipw_gold": _mean_err("ipw_gold"),
        },
        "mean_ipw_ess": float(np.nanmean([r["ipw_ess"] for r in rows])),
        "alpha_hat": [float(x) for x in alpha.tolist()],
        "beta_hat": [float(x) for x in beta.tolist()],
        "n_gold_total": int(len(revealed)),
    }
    return {"batches": rows, "summary": summary}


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
    route_mode: str = "mixture",
    explore_eps: float = 0.15,
    temperature: float = 0.35,
    compare_random: bool = True,
) -> Dict[str, Any]:
    """Run explore-traffic continuous eval; optionally compare random gold budget."""
    primary = _run_stream(
        X,
        Y_gold,
        Z,
        A,
        blocks,
        n_hist=n_hist,
        batch_size=batch_size,
        gold_budget_per_batch=gold_budget_per_batch,
        hist_gold_rate=hist_gold_rate,
        seed=seed,
        route_mode=route_mode,
        explore_eps=explore_eps,
        temperature=temperature,
    )
    out: Dict[str, Any] = {
        "batches": primary["batches"],
        "summary": primary["summary"],
    }
    # hist-only: no current-round gold
    hist_only = _run_stream(
        X,
        Y_gold,
        Z,
        A,
        blocks,
        n_hist=n_hist,
        batch_size=batch_size,
        gold_budget_per_batch=0,
        hist_gold_rate=hist_gold_rate,
        seed=seed,
        route_mode="random",
        explore_eps=1.0,
        temperature=temperature,
    )
    out["ablation_hist_only_mae"] = hist_only["summary"]["mae"]

    if compare_random and gold_budget_per_batch > 0:
        rnd = _run_stream(
            X,
            Y_gold,
            Z,
            A,
            blocks,
            n_hist=n_hist,
            batch_size=batch_size,
            gold_budget_per_batch=gold_budget_per_batch,
            hist_gold_rate=hist_gold_rate,
            seed=seed,
            route_mode="random",
            explore_eps=1.0,
            temperature=temperature,
        )
        out["ablation_random_gold_mae"] = rnd["summary"]["mae"]
        out["summary"]["mae"]["hero_random_gold"] = rnd["summary"]["mae"]["hero_active"]
    return out
