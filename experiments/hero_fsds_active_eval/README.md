# HERO × FSDS — explore-traffic continuous evaluation (v2)

Combines [HERO](https://arxiv.org/abs/2606.29784v1) with FSDS block shares and a **known-propensity explore lane** for gold.

- Argument: [`docs/hero_fsds_active_continuous_eval.md`](../../docs/hero_fsds_active_continuous_eval.md)
- Manuscript: [`docs/manuscripts/hero_fsds_active_continuous_eval.tex`](../../docs/manuscripts/hero_fsds_active_continuous_eval.tex)

```bash
PYTHONPATH=. python -m experiments.hero_fsds_active_eval.run_demo
# → results/hero_fsds_active_eval.md
```

| Piece | Role |
|---|---|
| `hero_lite.py` | HERO-1 / HERO-2 |
| `fsds_blocks.py` | block shift shares + stable columns + GaussianTS |
| `active_gold.py` | acq → π mixture; route modes; Hájek IPW |
| `continuous_loop.py` | ACE batch loop + random/hist ablations |
| uploads (`fsds_thompson*`, …) | full PermuCATE LOGO path for production swap-in |
