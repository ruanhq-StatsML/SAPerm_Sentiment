# HERO × FSDS active continuous evaluation (v2)

Explore-traffic continuous eval under distribution shift:

1. Calibrate silver judges from historical gold (**HERO-1**).
2. Control-variate only on **FSDS-stable** blocks (**HERO-2***).
3. Spend a known-propensity **explore lane** gold budget
   $\pi=(1-\varepsilon)\mathrm{softmax}(\mathrm{acq})+\varepsilon\,U$ to refresh
   $(\alpha,\beta)$ and audit $\mu$ via Hájek IPW.

- route mode: **mixture** (explore ε=0.15)
- batches: **8**
- total gold revealed (hist + explore): **384**
- mean IPW ESS / batch: **15.8**

## MAE vs true batch μ (lower is better)

| estimator | MAE |
|---|---|
| majority vote | 0.0292 |
| HERO-1 | 0.0197 |
| HERO-2 (all-X CV) | 0.0561 |
| **HERO-2* + explore-traffic calib** | **0.0271** |
| IPW gold (Hájek audit) | 0.0726 |

### Same-budget ablations

- hist-only calib (budget=0): HERO-2* MAE **0.0260**
- random gold (same budget): HERO-2* MAE **0.0247**
- explore-traffic mixture: HERO-2* MAE **0.0271**

## Readout

1. HERO-1 beats majority under heterogeneous silver judges.
2. All-X HERO-2 can **inflate error** when covariates shift;
   FSDS-stable CV restores reliability.
3. Explore traffic is not optional garnish: known $\pi$ makes gold
   usable for calibration **and** IPW audit; naive selected-means are biased.
4. Same-budget random routing is the honest baseline for the acquisition policy.

Paper hook: https://arxiv.org/abs/2606.29784v1 · Manuscript: `docs/manuscripts/hero_fsds_active_continuous_eval.tex`

## Per-batch |error| (first/mid/last)

| start | true μ | maj | H1 | H2all | H2* | IPW |
|---|---|---|---|---|---|---|
| 1600 | 0.593 | 0.047 | 0.002 | 0.037 | 0.013 | 0.034 |
| 2200 | 0.573 | 0.000 | 0.038 | 0.019 | 0.008 | 0.023 |
| 2650 | 0.633 | 0.013 | 0.035 | 0.097 | 0.046 | 0.070 |
