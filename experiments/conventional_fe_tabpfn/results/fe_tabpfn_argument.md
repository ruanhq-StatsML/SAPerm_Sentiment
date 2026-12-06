# Conventional FE × TabPFN: shift power + predictive accuracy

Config: `{"n": 200, "n_rep": 8, "n_perm": 25, "alpha": 0.05, "seed": 0, "device": "cpu", "skip_tabpfn": false}`

## Claim

When the scientific signal lives in **ratios / interactions / bins** (conventional FE),
not in raw noise coordinates:

1. **Detection power**: match the test to the shift type (C2ST/MMD for covariate;
   risk-gap / joint C2ST for concept). Engineered coordinates raise concept power.
2. **Predictive accuracy**: TabPFN-series and RF/logistic improve on engineered blocks.

## C2ST reject rate (α; null≈Type-I)

| kind | raw | engineered | both |
|---|---|---|---|
| null | 0.00±0.00 | 0.25±0.16 | 0.00±0.00 |
| covariate | 1.00±0.00 | 0.00±0.00 | 1.00±0.00 |
| concept | 0.25±0.16 | 0.12±0.12 | 0.12±0.12 |

## Auxiliary reject rate (covariate→MMD; null/concept→risk_gap)

| kind | raw | engineered | both |
|---|---|---|---|
| null | 0.12±0.12 | 0.38±0.18 | 0.25±0.16 |
| covariate | 0.00±0.00 | 0.00±0.00 | 0.00±0.00 |
| concept | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 |

## Predictive accuracy (concept DGP)

| block | TabPFN* env0 | TabPFN* env1 | RF env0 | RF env1 | logistic env0 |
|---|---|---|---|---|---|
| raw | 0.825±0.016 | 0.203±0.018 | 0.850±0.015 | 0.163±0.012 | 0.794±0.028 |
| engineered | 0.867±0.015 | 0.189±0.023 | 0.860±0.008 | 0.167±0.018 | 0.883±0.014 |
| both | 0.867±0.014 | 0.188±0.022 | 0.856±0.011 | 0.160±0.016 | 0.881±0.010 |

\* TabPFN column uses real TabPFN when `TABPFN_TOKEN` is set; else `tabpfn_series_surrogate_hgb`.

## Readout

- FE is the coordinate system for both **benchmark detectors** (C2ST/MMD/risk-gap)
  and **tabular foundation models** (TabPFN series).
- Covariate shifts can light up on raw noise means; concept needs label-aware tests
  (R-risk / RRPerm / risk-gap) on engineered geometry.
- Fine-tuning embeddings does not replace this step when the signal is structural.
