#!/usr/bin/env python3
"""Demo v2: explore-traffic continuous eval under shift.

Usage:
  PYTHONPATH=. python -m experiments.hero_fsds_active_eval.run_demo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.hero_fsds_active_eval.continuous_loop import run_continuous_eval
from experiments.hero_fsds_active_eval.simulate import (
    generate_stream,
    make_blocks,
    silver_from_gold,
)

DEFAULT_OUT = Path(__file__).resolve().parent / "results"


def to_markdown(payload: dict) -> str:
    s = payload["summary"]
    mae = s["mae"]
    lines = [
        "# HERO × FSDS active continuous evaluation (v2)",
        "",
        "Explore-traffic continuous eval under distribution shift:",
        "",
        "1. Calibrate silver judges from historical gold (**HERO-1**).",
        "2. Control-variate only on **FSDS-stable** blocks (**HERO-2***).",
        "3. Spend a known-propensity **explore lane** gold budget",
        "   $\\pi=(1-\\varepsilon)\\mathrm{softmax}(\\mathrm{acq})+\\varepsilon\\,U$ to refresh",
        "   $(\\alpha,\\beta)$ and audit $\\mu$ via Hájek IPW.",
        "",
        f"- route mode: **{s.get('route_mode', 'mixture')}** "
        f"(explore ε={s.get('explore_eps', float('nan'))})",
        f"- batches: **{s['n_batches']}**",
        f"- total gold revealed (hist + explore): **{s['n_gold_total']}**",
        f"- mean IPW ESS / batch: **{s.get('mean_ipw_ess', float('nan')):.1f}**",
        "",
        "## MAE vs true batch μ (lower is better)",
        "",
        "| estimator | MAE |",
        "|---|---|",
        f"| majority vote | {mae['majority']:.4f} |",
        f"| HERO-1 | {mae['hero1']:.4f} |",
        f"| HERO-2 (all-X CV) | {mae['hero2_all']:.4f} |",
        f"| **HERO-2* + explore-traffic calib** | **{mae['hero_active']:.4f}** |",
        f"| IPW gold (Hájek audit) | {mae.get('ipw_gold', float('nan')):.4f} |",
        "",
    ]
    abl_h = payload.get("ablation_hist_only_mae")
    abl_r = payload.get("ablation_random_gold_mae")
    if abl_h or abl_r:
        lines += ["### Same-budget ablations", ""]
        if abl_h:
            lines.append(
                f"- hist-only calib (budget=0): HERO-2* MAE "
                f"**{abl_h['hero_active']:.4f}**"
            )
        if abl_r:
            lines.append(
                f"- random gold (same budget): HERO-2* MAE "
                f"**{abl_r['hero_active']:.4f}**"
            )
        lines.append(
            f"- explore-traffic mixture: HERO-2* MAE "
            f"**{mae['hero_active']:.4f}**"
        )
        lines.append("")

    lines += [
        "## Readout",
        "",
        "1. HERO-1 beats majority under heterogeneous silver judges.",
        "2. All-X HERO-2 can **inflate error** when covariates shift;",
        "   FSDS-stable CV restores reliability.",
        "3. Explore traffic is not optional garnish: known $\\pi$ makes gold",
        "   usable for calibration **and** IPW audit; naive selected-means are biased.",
        "4. Same-budget random routing is the honest baseline for the acquisition policy.",
        "",
        "Paper hook: https://arxiv.org/abs/2606.29784v1 · "
        "Manuscript: `docs/manuscripts/hero_fsds_active_continuous_eval.tex`",
        "",
        "## Per-batch |error| (first/mid/last)",
        "",
        "| start | true μ | maj | H1 | H2all | H2* | IPW |",
        "|---|---|---|---|---|---|---|",
    ]
    batches = payload["batches"]
    picks = [0, len(batches) // 2, len(batches) - 1] if batches else []
    for i in picks:
        r = batches[i]
        e = r["abs_err"]
        lines.append(
            f"| {r['start']} | {r['true_mu']:.3f} | {e['majority']:.3f} | "
            f"{e['hero1']:.3f} | {e['hero2_all']:.3f} | {e['hero_active']:.3f} | "
            f"{e['ipw_gold']:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-hist", type=int, default=1600)
    p.add_argument("--n-cur", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=150)
    p.add_argument("--gold-budget", type=int, default=18)
    p.add_argument("--explore-eps", type=float, default=0.15)
    p.add_argument("--temperature", type=float, default=0.35)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    stream = generate_stream(
        n_hist=args.n_hist, n_cur=args.n_cur, p=12, seed=args.seed
    )
    sil = silver_from_gold(stream["Y"], m=5, seed=args.seed + 7)
    blocks = make_blocks(12, 3)
    print("running explore-traffic continuous eval…", flush=True)
    payload = run_continuous_eval(
        stream["X"],
        stream["Y"],
        sil["Z"],
        sil["A"],
        blocks,
        n_hist=args.n_hist,
        batch_size=args.batch_size,
        gold_budget_per_batch=args.gold_budget,
        seed=args.seed,
        route_mode="mixture",
        explore_eps=args.explore_eps,
        temperature=args.temperature,
        compare_random=True,
    )
    payload["meta"] = {
        "n_hist": args.n_hist,
        "n_cur": args.n_cur,
        "batch_size": args.batch_size,
        "gold_budget": args.gold_budget,
        "explore_eps": args.explore_eps,
        "temperature": args.temperature,
        "seed": args.seed,
        "alpha_true": sil["alpha_true"].tolist(),
        "beta_true": sil["beta_true"].tolist(),
        "paper": "https://arxiv.org/abs/2606.29784v1",
        "version": "v2-explore-traffic",
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "hero_fsds_active_eval.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    md = to_markdown(payload)
    (args.out_dir / "hero_fsds_active_eval.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"wrote {args.out_dir / 'hero_fsds_active_eval.md'}")


if __name__ == "__main__":
    main()
