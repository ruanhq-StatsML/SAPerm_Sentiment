# HERO × FSDS — active continuous evaluation under shift

Combines [HERO](https://arxiv.org/abs/2606.29784v1) (history-calibrated silver labels + score control variates) with FSDS block shares / Thompson-style arming, and spends a scarce **gold** budget via active routing.

Argument doc: [`docs/hero_fsds_active_continuous_eval.md`](../../docs/hero_fsds_active_continuous_eval.md)

```bash
PYTHONPATH=. python -m experiments.hero_fsds_active_eval.run_demo
# → results/hero_fsds_active_eval.md
```

| Piece | Role |
|---|---|
| `hero_lite.py` | HERO-1 / HERO-2 estimators |
| `fsds_blocks.py` | fast block shift shares + stable columns + GaussianTS |
| `active_gold.py` | acquisition: PO-stress × disagreement × \|ψ\| × high-w mass |
| `continuous_loop.py` | multi-batch continuous eval |
| uploads (`fsds_thompson*`, `OOD_vimp_wrapper`, …) | production-grade PermuCATE LOGO path; this package keeps a fast surrogate for demos |

Upstream hooks: `experiments/deep_active_sampling` (PO weights), OnlineRFPerm gate, conventional FE `both` coordinates.
