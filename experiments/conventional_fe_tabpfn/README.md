# Conventional feature engineering × TabPFN panel

**Full argument (中文):** [`docs/conventional_fe_shift_power_argument.md`](../../docs/conventional_fe_shift_power_argument.md)

**Claim (repo README §2):** cheap hand-built features beat “just embed / just fine-tune” for **distribution-shift detection power**, and the same coordinates also lift **predictive accuracy** — including across the **TabPFN-series panel** (v2 → v3.5-fast) and other foundation-ish tabular models.

## Why this is not contradictory

TabPFN’s prior is strong on *natural* tabular geometries. If the scientific signal sits in ratios, interactions, and bins, but you only feed raw noise dimensions, both:

- two-sample / domain classifiers (C2ST) lose power, and  
- TabPFN / RF / logistic lose accuracy,

because the relevant manifold was never materialised. Conventional FE is the interface.

## Experiment

```bash
# Shift power + accuracy (C2ST/MMD/risk-gap + TabPFN-series)
python -m experiments.conventional_fe_tabpfn.run_argument --n-rep 12 --n-perm 40

# Broader generalization: XGB / LGBM / HistGBM / MLP / TabPFN panel × datasets
# Report splits: structure-signal vs already-informative tables
PYTHONPATH=. python -m experiments.conventional_fe_tabpfn.run_multimodel --n-rep 5

# Real TabPFN weights (all panel variants): export TABPFN_TOKEN=...
# Without token: labeled HistGBM / ExtraTrees surrogates — accuracy never NaN
```

Outputs:

- `results/fe_tabpfn_argument.md` + `.json`
- `results/fe_multimodel.md` + `.json` (sections A/B + TabPFN panel)

| Block | Contents |
|---|---|
| `raw` | Gaussian / original coordinates |
| `engineered` | ratios, interactions, rank bins, row summaries (or mild FE) |
| `both` | concat |

**TabPFN panel:** `tabpfn_v2`, `tabpfn_v2_5`, `tabpfn_v2_6`, `tabpfn_v3`, `tabpfn_v3_5`, `tabpfn_v3_5_fast`.

DGPs / datasets:

- **Structure-signal:** `ratio_concept_synth`, `ratio_hard_synth` — FE should lift
- **Informative tables:** wine / breast_cancer / adult — prefer `both` / mild; engineered-only can hurt

## Tie-in to the wider codebase

| Piece | Role |
|---|---|
| `agents/shift-detect/python/power_meta_features.py` | text spaCy/VADER meta-feature power |
| `utils.build_X` / ModaSense / MSR-VTT | multimodal PCA + meta concat |
| `bias_finder_meta_features.py` | embedding configs + meta concat stub |
| this module | **tabular FE + TabPFN panel** argument, std sklearn C2ST |

Same thesis: **FE for detection power and accuracy; fine-tuning / foundation models consume the engineered table, they do not replace it.**
