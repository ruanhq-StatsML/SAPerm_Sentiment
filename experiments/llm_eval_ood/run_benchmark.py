"""Simulation board: gradual gold→silver extrapolation under shift.

Example:
    python -m experiments.llm_eval_ood.run_benchmark --reps 20 --out results/BOARD.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from .benchmark_config import (
    CONCEPT_DRIFT_BETA_GRID,
    COVARIATE_SHIFT_GAMMA_GRID,
    EvalConfig,
    OODRegularizationConfig,
    PriorConfig,
)
from .hero_ood import fit_hero_ood
from .simulation import SimConfig, make_dataset


METHODS = (
    "majority",
    "hero1_constant",
    "hero1_covariate",
    "hero_ood",
    "hero_ood_cv",
)


def _rmse(err: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(err, dtype=float) ** 2)))


def run_one(seed: int, shift_gamma: float, concept_beta: float, prior_kind: str) -> Dict:
    data = make_dataset(
        SimConfig(seed=seed, shift_gamma=shift_gamma, concept_beta=concept_beta)
    )
    cfg = EvalConfig(
        prior=PriorConfig(kind=prior_kind, n_estimators=60, max_depth=2, min_samples_leaf=12),
        ood=OODRegularizationConfig(method="mmd_kernel", temperature=1.4, seed=seed),
        control_variate=True,
    )
    out = fit_hero_ood(
        X_hist=data["X_hist"],
        Y_hist=data["Y_hist"],
        Z_hist=data["Z_hist"],
        A_hist=data["A_hist"],
        R_hist=data["R_hist"],
        X_curr=data["X_curr"],
        Z_curr=data["Z_curr"],
        A_curr=data["A_curr"],
        Y_curr_gold=data["Y_curr"],
        config=cfg,
        seed=seed,
    )
    mu = float(data["mu_true"])
    errors = {k: float(out.estimates[k] - mu) for k in METHODS if k in out.estimates}
    return {
        "seed": seed,
        "shift_gamma": shift_gamma,
        "concept_beta": concept_beta,
        "mu_true": mu,
        "errors": errors,
        "estimates": {k: float(out.estimates[k]) for k in out.estimates},
        "ood_lambda_mean": out.ood_lambda_mean,
        "quality_pooled": out.quality_blocks["pooled"],
    }


def summarize(rows: List[Dict]) -> Dict[str, Dict[str, float]]:
    summary = {}
    for method in METHODS:
        err = np.asarray([r["errors"][method] for r in rows if method in r["errors"]], dtype=float)
        if err.size == 0:
            continue
        summary[method] = {
            "bias": float(np.mean(err)),
            "abs_bias": float(np.mean(np.abs(err))),
            "sd": float(np.std(err, ddof=1)) if err.size > 1 else 0.0,
            "rmse": _rmse(err),
        }
    return summary


def board_markdown(by_shift: Dict[float, Dict[str, Dict[str, float]]]) -> str:
    lines = [
        "# LLM Eval OOD-as-Regularization Board",
        "",
        "Target: current-round gold prevalence μ = E[Y].",
        "Silver labels only on the current round; gold anchors historical reliability.",
        "",
        "Estimators climb from naive silver aggregation → constant HERO →",
        "nonlinear covariate prior → OOD-shrunk prior → control-variate refinement.",
        "",
    ]
    for gamma, summary in sorted(by_shift.items()):
        lines.append(f"## shift_gamma = {gamma:.2f}")
        lines.append("")
        lines.append("| method | abs_bias | sd | rmse |")
        lines.append("| --- | ---: | ---: | ---: |")
        for method in METHODS:
            if method not in summary:
                continue
            s = summary[method]
            lines.append(
                f"| `{method}` | {s['abs_bias']:.4f} | {s['sd']:.4f} | {s['rmse']:.4f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=15)
    p.add_argument("--prior", default="gbdt", choices=("constant", "logistic", "gbdt", "rf", "mlp"))
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "BOARD.md")
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args(argv)

    by_shift = {}
    all_rows = []
    for gamma in COVARIATE_SHIFT_GAMMA_GRID:
        rows = [
            run_one(seed=10_000 + 17 * r + int(100 * gamma), shift_gamma=float(gamma), concept_beta=0.0, prior_kind=args.prior)
            for r in range(args.reps)
        ]
        by_shift[float(gamma)] = summarize(rows)
        all_rows.extend(rows)

    # Optional mild concept-drift spot check at mid shift.
    mid = float(COVARIATE_SHIFT_GAMMA_GRID[len(COVARIATE_SHIFT_GAMMA_GRID) // 2])
    concept_rows = [
        run_one(
            seed=50_000 + 13 * r,
            shift_gamma=mid,
            concept_beta=float(CONCEPT_DRIFT_BETA_GRID[2]),
            prior_kind=args.prior,
        )
        for r in range(max(5, args.reps // 2))
    ]
    by_shift[f"{mid}_concept"] = summarize(concept_rows)
    all_rows.extend(concept_rows)

    md = board_markdown(
        {k: v for k, v in by_shift.items() if isinstance(k, float)}
    )
    # Append concept block
    concept_summary = by_shift[f"{mid}_concept"]
    md += f"\n## shift_gamma = {mid:.2f} + concept_beta = {float(CONCEPT_DRIFT_BETA_GRID[2]):.2f}\n\n"
    md += "| method | abs_bias | sd | rmse |\n| --- | ---: | ---: | ---: |\n"
    for method in METHODS:
        if method not in concept_summary:
            continue
        s = concept_summary[method]
        md += f"| `{method}` | {s['abs_bias']:.4f} | {s['sd']:.4f} | {s['rmse']:.4f} |\n"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md)
    print(md)
    if args.json_out is not None:
        payload = {
            "by_shift": {
                str(k): v for k, v in by_shift.items()
            },
            "n_rows": len(all_rows),
            "prior": args.prior,
        }
        args.json_out.write_text(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
