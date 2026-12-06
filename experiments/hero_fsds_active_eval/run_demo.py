#!/usr/bin/env python3
"""Demo: HERO × FSDS-stable CV × active gold under distribution shift.

Usage:
  PYTHONPATH=. python -m experiments.hero_fsds_active_eval.run_demo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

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
        "# HERO × FSDS active continuous evaluation",
        "",
        "Shift-robust continuous eval: calibrate silver judges from historical gold "
        "(HERO-1), control-variate on **FSDS-stable** blocks (HERO-2*), and spend a "
        "small **active gold** budget on high PO-stress / disagreement / |ψ| instances.",
        "",
        f"- batches: **{s['n_batches']}**",
        f"- total gold revealed (hist + active): **{s['n_gold_total']}**",
        "",
        "## MAE vs true batch μ (lower is better)",
        "",
        "| estimator | MAE |",
        "|---|---|",
        f"| majority vote | {mae['majority']:.4f} |",
        f"| HERO-1 | {mae['hero1']:.4f} |",
        f"| HERO-2 (all-X CV) | {mae['hero2_all']:.4f} |",
        f"| **HERO-2* + active-gold calib** | **{mae['hero_active']:.4f}** |",
        f"| IPW gold (audit) | {mae.get('ipw_gold', float('nan')):.4f} |",
        "",
    ]
    abl = payload.get("ablation_hist_only_mae")
    if abl:
        lines += [
            "### Ablation: hist-only calib (gold_budget=0)",
            "",
            f"- HERO-2* MAE without active gold refresh: **{abl['hero_active']:.4f}**",
            f"- with active-gold calib refresh: **{mae['hero_active']:.4f}**",
            "",
        ]
    lines += [
        "## Readout",
        "",
        "1. HERO-1 beats naive majority when silver judges are heterogeneous.",
        "2. Full-feature HERO-2 can **hurt** under covariate shift on the CV coordinates;",
        "   FSDS-stable CV keeps variance reduction on blocks that did not drive the shift.",
        "3. Active gold should update **(α,β) calibration**, not a naive selected-mean μ",
        "   (selection bias); IPW is the audit. Continuous eval stays budget-efficient.",
        "",
        "Paper: https://arxiv.org/abs/2606.29784v1 · Doc: `docs/hero_fsds_active_continuous_eval.md`",
        "",
        "## Per-batch |error| (first/mid/last)",
        "",
        "| start | true μ | maj | H1 | H2all | H2stab | active |",
        "|---|---|---|---|---|---|---|",
    ]
    batches = payload["batches"]
    picks = []
    if batches:
        picks = [0, len(batches) // 2, len(batches) - 1]
    for i in picks:
        r = batches[i]
        e = r["abs_err"]
        lines.append(
            f"| {r['start']} | {r['true_mu']:.3f} | {e['majority']:.3f} | "
            f"{e['hero1']:.3f} | {e['hero2_all']:.3f} | {e['hero2_stable']:.3f} | "
            f"{e['hero_active']:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-hist", type=int, default=1600)
    p.add_argument("--n-cur", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=150)
    p.add_argument("--gold-budget", type=int, default=18)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    stream = generate_stream(
        n_hist=args.n_hist, n_cur=args.n_cur, p=12, seed=args.seed
    )
    sil = silver_from_gold(stream["Y"], m=5, seed=args.seed + 7)
    blocks = make_blocks(12, 3)
    print("running continuous eval (active gold)…", flush=True)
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
    )
    # Ablation: same budget but random gold (disable active by zeroing budget path —
    # re-run with hist-only style via gold_budget=0 for HERO-2* without refresh gold)
    print("running ablation gold_budget=0 (hist calib only)…", flush=True)
    base = run_continuous_eval(
        stream["X"],
        stream["Y"],
        sil["Z"],
        sil["A"],
        blocks,
        n_hist=args.n_hist,
        batch_size=args.batch_size,
        gold_budget_per_batch=0,
        seed=args.seed,
    )
    payload["ablation_hist_only_mae"] = base["summary"]["mae"]
    payload["meta"] = {
        "n_hist": args.n_hist,
        "n_cur": args.n_cur,
        "batch_size": args.batch_size,
        "gold_budget": args.gold_budget,
        "seed": args.seed,
        "alpha_true": sil["alpha_true"].tolist(),
        "beta_true": sil["beta_true"].tolist(),
        "paper": "https://arxiv.org/abs/2606.29784v1",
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
