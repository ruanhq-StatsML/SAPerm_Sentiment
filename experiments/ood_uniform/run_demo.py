#!/usr/bin/env python3
"""OOD-Uniform prototype: diagnostics → weight bus → subscriber effects.

Demonstrates notes identities and three decision interfaces:
  (A) PO audit (ΔR_PO identity)
  (B) PAI explore traffic with uniform floor vs random / no-floor
  (C) Sampler tilt exposure reduction under λ

Usage:
  PYTHONPATH=. python -m experiments.ood_uniform.run_demo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.ood_uniform.controller import (
    Action,
    ControllerState,
    select_action,
    update_intensity,
)
from experiments.ood_uniform.pseudo_outcome import audit_po, fit_nuisances
from experiments.ood_uniform.scores import magnitude_score
from experiments.ood_uniform.simulate import make_shift_stream
from experiments.ood_uniform.subscribers import (
    hajek_mu,
    pai_select,
    sampler_tilt_weights,
)

DEFAULT_OUT = Path(__file__).resolve().parent / "results"


def _rmse(a: float, b: float) -> float:
    return float(abs(a - b))


def experiment_po_audit(kinds: List[str], seed: int = 0) -> Dict[str, Any]:
    rows = []
    for k, kind in enumerate(kinds):
        stream = make_shift_stream(kind=kind, seed=seed + k)
        nuis = fit_nuisances(stream["X"], stream["Y"], stream["T"], seed=seed + k)
        aud = audit_po(nuis)
        rows.append({"kind": kind, **aud})
    return {"rows": rows}


def experiment_pai(
    n_rep: int = 8,
    budget: int = 40,
    seed: int = 0,
) -> Dict[str, Any]:
    """Estimate E[Y] on a shifted pool with limited labels."""
    policies = ("uniform", "pai_plain", "pai_floor", "pai_po_floor")
    errs = {p: [] for p in policies}
    for r in range(n_rep):
        stream = make_shift_stream(kind="mixed", n0=500, n1=500, seed=seed + 11 * r)
        X, Y, T = stream["X"], stream["Y"], stream["T"]
        # labeled seed from pre; pool = post
        pre = T == 0
        cur = T == 1
        X_lab, y_lab = X[pre][:120], Y[pre][:120]
        X_pool, y_pool = X[cur], Y[cur]
        true_mu = float(np.mean(y_pool))

        nuis = fit_nuisances(X, Y, T, seed=seed + r)
        tau_pool = nuis["tau"].predict(X_pool)

        # uniform
        rng = np.random.default_rng(seed + r)
        pick_u = rng.choice(len(X_pool), size=budget, replace=False)
        pi_u = np.ones(len(X_pool)) / len(X_pool)
        errs["uniform"].append(_rmse(hajek_mu(y_pool, pick_u, pi_u), true_mu))

        # PAI no floor
        pick, pi, _ = pai_select(
            X_pool, y_lab, X_lab, budget=budget, uniform_floor=0.0, seed=seed + r
        )
        errs["pai_plain"].append(_rmse(hajek_mu(y_pool, pick, pi), true_mu))

        # PAI with uniform floor (notes §7.1)
        pick, pi, _ = pai_select(
            X_pool, y_lab, X_lab, budget=budget, uniform_floor=0.05, seed=seed + r
        )
        errs["pai_floor"].append(_rmse(hajek_mu(y_pool, pick, pi), true_mu))

        # PAI + PO features + floor
        pick, pi, _ = pai_select(
            X_pool,
            y_lab,
            X_lab,
            budget=budget,
            uniform_floor=0.05,
            use_po_features=True,
            tau_hat_pool=tau_pool,
            seed=seed + r,
        )
        errs["pai_po_floor"].append(_rmse(hajek_mu(y_pool, pick, pi), true_mu))

    summary = {
        p: {"mae": float(np.mean(v)), "se": float(np.std(v, ddof=1) / np.sqrt(len(v)))}
        for p, v in errs.items()
    }
    return {"summary": summary, "n_rep": n_rep, "budget": budget}


def experiment_tilt_exposure(seed: int = 0) -> Dict[str, Any]:
    """Show mechanical exposure reduction under exponential tilt (notes §3)."""
    stream = make_shift_stream(kind="concept", seed=seed)
    nuis = fit_nuisances(stream["X"], stream["Y"], stream["T"], seed=seed)
    tau = nuis["tau"].predict(stream["X"])
    s = magnitude_score(tau, c=float(np.std(tau) + 1e-6))
    base = np.ones(len(s)) / len(s)
    rows = []
    for lam in (0.0, 0.25, 0.5, 1.0, 2.0):
        q = sampler_tilt_weights(s, lam, base=base)
        rows.append(
            {
                "lam": lam,
                "mean_s_under_q": float(np.sum(q * s)),
                "max_tilt": float(np.exp(abs(lam))),
                "ess": float((np.sum(q) ** 2) / np.sum(q ** 2)),
            }
        )
    # identity check: dE_q[s]/dλ ≈ -Var_q(s) via finite difference at λ=0.5
    lam0 = 0.5
    eps = 1e-3
    q0 = sampler_tilt_weights(s, lam0, base=base)
    qp = sampler_tilt_weights(s, lam0 + eps, base=base)
    emp = (np.sum(qp * s) - np.sum(q0 * s)) / eps
    var_s = float(np.sum(q0 * (s - np.sum(q0 * s)) ** 2))
    return {
        "rows": rows,
        "finite_diff_dEs_dlam": float(emp),
        "neg_var_q": float(-var_s),
    }


def experiment_controller(seed: int = 0) -> Dict[str, Any]:
    """Toy Detect→Allocate path with intensity EMA."""
    rng = np.random.default_rng(seed)
    state = ControllerState()
    path = []
    for t in range(12):
        # fake alarm after t>=4
        alarm = t >= 4 and (rng.uniform() < 0.7)
        lam_val = 0.5 if alarm else 0.1
        state = update_intensity(state, alarm=alarm, lam_val=lam_val, rho=0.85)
        actions = [
            Action("exploit_model", g_hat=0.8, u=0.0, omega=0.2, cost=0.1),
            Action("collect_gold", g_hat=0.3, u=0.9, omega=0.05, cost=0.4),
            Action("suppress_source", g_hat=0.1, u=0.0, omega=0.7, cost=0.2),
        ]
        chosen = select_action(actions, beta=0.4, lam=state.lam, gamma=1.0)
        path.append(
            {
                "t": t,
                "alarm": bool(alarm),
                "lam": float(state.lam),
                "action": chosen.name,
            }
        )
    return {"path": path}


def to_markdown(payload: Dict[str, Any]) -> str:
    lines = [
        "# OOD-Uniform prototype results",
        "",
        "Implements the unified diagnostic objects and decision bus from",
        "`docs/manuscripts/OOD_Uniform_Notes.pdf` (Ruan, Dec 2026).",
        "",
        "## A. PO audit identity",
        "",
        "| kind | R_PO(0) | R_PO(τ̂) | ΔR_PO | R0−Rτ | overlap min ê |",
        "|---|---|---|---|---|---|",
    ]
    for r in payload["po_audit"]["rows"]:
        lines.append(
            f"| {r['kind']} | {r['R_PO_0']:.3f} | {r['R_PO_tau']:.3f} | "
            f"{r['delta_R_PO']:.3f} | {r['delta_R_PO_identity']:.3f} | "
            f"{r['overlap_min_e']:.3f} |"
        )
    lines += [
        "",
        "Identity check: ΔR_PO should match R_PO(0)−R_PO(τ̂) (notes §2, factor of two).",
        "",
        "## B. PAI / explore traffic (MAE of Hájek μ̂ on shifted pool)",
        "",
        "| policy | MAE | SE |",
        "|---|---|---|",
    ]
    for name, st in payload["pai"]["summary"].items():
        lines.append(f"| {name} | {st['mae']:.4f} | {st['se']:.4f} |")
    lines += [
        "",
        "Uniform floor (notes §7.1) stabilizes IPW; PO features are optional covariates",
        "for the residual-second-moment model — not a replacement for the estimand.",
        "",
        "## C. Sampler tilt exposure (mechanical, not learning proof)",
        "",
        "| λ | E_q[s] | max tilt e^{|λ|} | ESS |",
        "|---|---|---|---|",
    ]
    for r in payload["tilt"]["rows"]:
        lines.append(
            f"| {r['lam']:.2f} | {r['mean_s_under_q']:.3f} | "
            f"{r['max_tilt']:.2f} | {r['ess']:.1f} |"
        )
    lines += [
        "",
        f"Finite-diff dE_q[s]/dλ @0.5 = **{payload['tilt']['finite_diff_dEs_dlam']:.4f}**;",
        f" −Var_q(s) = **{payload['tilt']['neg_var_q']:.4f}** (notes §3 identity).",
        "",
        "## D. Controller path (Detect → intensity → action)",
        "",
        "| t | alarm | λ_t | action |",
        "|---|---|---|---|",
    ]
    for r in payload["controller"]["path"]:
        lines.append(
            f"| {r['t']} | {r['alarm']} | {r['lam']:.3f} | {r['action']} |"
        )
    lines += [
        "",
        "## Takeaway",
        "",
        "1. Keep **diagnostic validity** (PO audit, overlap) separate from **decision value**.",
        "2. Explore traffic needs a **uniform floor** for identifiable IPW audits.",
        "3. Exponential tilt reduces high-s exposure mechanically; learning gain needs pilots.",
        "4. ACE / HERO-2* sits on this bus: FSDS→Ω shares, explore π, HERO μ̂ on exploit lane.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-rep", type=int, default=8)
    p.add_argument("--budget", type=int, default=40)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    print("OOD-Uniform demo…", flush=True)
    payload = {
        "po_audit": experiment_po_audit(
            ["null", "covariate", "concept", "mixed"], seed=args.seed
        ),
        "pai": experiment_pai(n_rep=args.n_rep, budget=args.budget, seed=args.seed),
        "tilt": experiment_tilt_exposure(seed=args.seed),
        "controller": experiment_controller(seed=args.seed),
        "meta": {
            "seed": args.seed,
            "n_rep": args.n_rep,
            "budget": args.budget,
            "notes": "docs/manuscripts/OOD_Uniform_Notes.pdf",
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "ood_uniform_demo.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    md = to_markdown(payload)
    (args.out_dir / "ood_uniform_demo.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"wrote {args.out_dir / 'ood_uniform_demo.md'}")


if __name__ == "__main__":
    main()
