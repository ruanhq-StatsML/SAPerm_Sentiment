# HERO × FSDS active continuous evaluation

Shift-robust continuous eval: calibrate silver judges from historical gold (HERO-1), control-variate on **FSDS-stable** blocks (HERO-2*), and spend a small **active gold** budget on high PO-stress / disagreement / |ψ| instances.

- batches: **8**
- total gold revealed (hist + active): **384**

## MAE vs true batch μ (lower is better)

| estimator | MAE |
|---|---|
| majority vote | 0.0292 |
| HERO-1 | 0.0241 |
| HERO-2 (all-X CV) | 0.0571 |
| **HERO-2* + active-gold calib** | **0.0235** |
| IPW gold (audit) | 0.2835 |

### Ablation: hist-only calib (gold_budget=0)

- HERO-2* MAE without active gold refresh: **0.0260**
- with active-gold calib refresh: **0.0235**

## Readout

1. HERO-1 beats naive majority when silver judges are heterogeneous.
2. Full-feature HERO-2 can **hurt** under covariate shift on the CV coordinates;
   FSDS-stable CV keeps variance reduction on blocks that did not drive the shift.
3. Active gold should update **(α,β) calibration**, not a naive selected-mean μ
   (selection bias); IPW is the audit. Continuous eval stays budget-efficient.

## Per-batch |error| (first/mid/last)

| start | true μ | maj | H1 | H2all | H2stab | active |
|---|---|---|---|---|---|---|
| 1600 | 0.593 | 0.047 | 0.006 | 0.051 | 0.017 | 0.017 |
| 2200 | 0.573 | 0.000 | 0.013 | 0.033 | 0.017 | 0.017 |
| 2650 | 0.633 | 0.013 | 0.010 | 0.057 | 0.001 | 0.001 |
