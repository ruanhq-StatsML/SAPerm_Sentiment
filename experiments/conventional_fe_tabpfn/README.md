# Conventional feature engineering × TabPFN

**Full argument (中文):** [`docs/conventional_fe_shift_power_argument.md`](../../docs/conventional_fe_shift_power_argument.md)

**Claim (repo README §2):** cheap hand-built features beat “just embed / just fine-tune” for **distribution-shift detection power**, and the same coordinates also lift **predictive accuracy** — including for **TabPFN-class** tabular foundation models.

## Why this is not contradictory

TabPFN’s prior is strong on *natural* tabular geometries. If the scientific signal sits in ratios, interactions, and bins, but you only feed raw noise dimensions, both:

- two-sample / domain classifiers (C2ST) lose power, and  
- TabPFN / RF / logistic lose accuracy,

because the relevant manifold was never materialised. Conventional FE is the interface.

## Experiment

```bash
# Real TabPFN (Prior Labs): export TABPFN_TOKEN=... then
python -m experiments.conventional_fe_tabpfn.run_argument --n-rep 12 --n-perm 40

# Without token: auto-falls back to HistGBM as tabpfn_series_surrogate_hgb
python -m experiments.conventional_fe_tabpfn.run_argument --n-rep 12 --n-perm 40

# Skip foundation path entirely:
python -m experiments.conventional_fe_tabpfn.run_argument --n-rep 4 --n-perm 20 --skip-tabpfn
```

Outputs: `results/fe_tabpfn_argument.md` + `.json`.

| Block | Contents |
|---|---|
| `raw` | Gaussian coordinates |
| `engineered` | ratios, interactions, rank bins, row summaries |
| `both` | concat |

DGPs: `null` (Type-I), `covariate` (noise mean shift), `concept` (label rule flip on engineered geometry).

## Tie-in to the wider codebase

| Piece | Role |
|---|---|
| `agents/shift-detect/python/power_meta_features.py` | text spaCy/VADER meta-feature power |
| `utils.build_X` / ModaSense / MSR-VTT | multimodal PCA + meta concat |
| `bias_finder_meta_features.py` | embedding configs + meta concat stub |
| this module | **tabular FE + TabPFN** argument, std sklearn C2ST |

Same thesis: **FE for detection power and accuracy; fine-tuning / foundation models consume the engineered table, they do not replace it.**
