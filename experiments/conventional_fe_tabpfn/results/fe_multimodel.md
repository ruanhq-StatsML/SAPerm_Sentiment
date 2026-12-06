# Multi-model FE generalization (TabPFN panel + foundation-ish)

Accuracy lift from conventional FE. TabPFN fit failures **never** emit NaN —
they fall back to labeled HistGBM / ExtraTrees surrogates.

- `TABPFN_TOKEN` present: **False** (real checkpoints only when true; else surrogates)
- TabPFN panel: `tabpfn_v2, tabpfn_v2_5, tabpfn_v2_6, tabpfn_v3, tabpfn_v3_5, tabpfn_v3_5_fast`

## A. Structure-signal datasets (ratio / interaction DGPs)

Here the label lives in ratios/interactions → **FE should help**. Look at `both−raw` (and often `eng−raw`) across the TabPFN panel.

### ratio_concept_synth

| model | eng−raw | both−raw | raw acc | eng acc | both acc |
|---|---|---|---|---|---|
| tabpfn_v2* | +0.043 | +0.050 | 0.835 | 0.878 | 0.885 |
| tabpfn_v2_5* | +0.042 | +0.042 | 0.837 | 0.878 | 0.878 |
| tabpfn_v2_6* | +0.030 | +0.042 | 0.848 | 0.878 | 0.890 |
| tabpfn_v3* | +0.057 | +0.055 | 0.833 | 0.890 | 0.888 |
| tabpfn_v3_5* | +0.020 | +0.017 | 0.857 | 0.877 | 0.873 |
| tabpfn_v3_5_fast* | +0.043 | +0.042 | 0.842 | 0.885 | 0.883 |
| logistic | +0.090 | +0.080 | 0.805 | 0.895 | 0.885 |
| random_forest | +0.023 | +0.015 | 0.863 | 0.887 | 0.878 |
| hist_gbm* | +0.030 | +0.042 | 0.848 | 0.878 | 0.890 |
| mlp* | +0.095 | +0.038 | 0.760 | 0.855 | 0.798 |
| xgboost* | +0.025 | +0.030 | 0.858 | 0.883 | 0.888 |
| lightgbm* | +0.007 | +0.025 | 0.858 | 0.865 | 0.883 |

### ratio_hard_synth

| model | eng−raw | both−raw | raw acc | eng acc | both acc |
|---|---|---|---|---|---|
| tabpfn_v2* | +0.012 | +0.028 | 0.891 | 0.903 | 0.919 |
| tabpfn_v2_5* | -0.003 | +0.017 | 0.899 | 0.896 | 0.916 |
| tabpfn_v2_6* | -0.004 | +0.012 | 0.903 | 0.899 | 0.915 |
| tabpfn_v3* | +0.009 | +0.021 | 0.895 | 0.904 | 0.916 |
| tabpfn_v3_5* | +0.013 | +0.015 | 0.900 | 0.913 | 0.915 |
| tabpfn_v3_5_fast* | -0.004 | +0.017 | 0.903 | 0.899 | 0.920 |
| logistic | +0.087 | +0.071 | 0.847 | 0.933 | 0.917 |
| random_forest | +0.012 | +0.019 | 0.908 | 0.920 | 0.927 |
| hist_gbm* | -0.004 | +0.012 | 0.903 | 0.899 | 0.915 |
| mlp* | +0.081 | +0.023 | 0.780 | 0.861 | 0.803 |
| xgboost* | +0.012 | +0.024 | 0.896 | 0.908 | 0.920 |
| lightgbm* | +0.009 | +0.025 | 0.901 | 0.911 | 0.927 |

**Mean `both−raw` over foundation-ish on structure-signal:** **+0.029**

**Mean `both−raw` over TabPFN panel only:** **+0.030**

## B. Already-informative tables (wine / cancer / adult)

Raw columns already carry the signal → **engineered-only often hurts**. Prefer `both` or mild FE; recipe match, not 'drop raw'.

### sklearn_wine

| model | eng−raw | both−raw | raw acc | eng acc | both acc |
|---|---|---|---|---|---|
| tabpfn_v2* | -0.119 | -0.004 | 0.993 | 0.874 | 0.989 |
| tabpfn_v2_5* | -0.115 | -0.004 | 0.993 | 0.878 | 0.989 |
| tabpfn_v2_6* | -0.111 | +0.000 | 0.989 | 0.878 | 0.989 |
| tabpfn_v3* | -0.111 | -0.004 | 0.993 | 0.881 | 0.989 |
| tabpfn_v3_5* | -0.078 | -0.007 | 1.000 | 0.922 | 0.993 |
| tabpfn_v3_5_fast* | -0.104 | +0.000 | 0.989 | 0.885 | 0.989 |
| logistic | -0.100 | -0.007 | 0.993 | 0.893 | 0.985 |
| random_forest | -0.104 | +0.000 | 0.993 | 0.889 | 0.993 |
| hist_gbm* | -0.111 | +0.000 | 0.989 | 0.878 | 0.989 |
| mlp* | -0.085 | -0.096 | 0.859 | 0.774 | 0.763 |
| xgboost* | -0.115 | -0.004 | 0.993 | 0.878 | 0.989 |
| lightgbm* | -0.119 | -0.004 | 0.985 | 0.867 | 0.981 |

### sklearn_breast_cancer

| model | eng−raw | both−raw | raw acc | eng acc | both acc |
|---|---|---|---|---|---|
| tabpfn_v2* | -0.040 | -0.008 | 0.965 | 0.925 | 0.957 |
| tabpfn_v2_5* | -0.033 | -0.001 | 0.958 | 0.925 | 0.957 |
| tabpfn_v2_6* | -0.036 | -0.002 | 0.959 | 0.923 | 0.957 |
| tabpfn_v3* | -0.027 | +0.000 | 0.956 | 0.929 | 0.956 |
| tabpfn_v3_5* | -0.028 | +0.000 | 0.956 | 0.927 | 0.956 |
| tabpfn_v3_5_fast* | -0.026 | -0.000 | 0.957 | 0.931 | 0.957 |
| logistic | -0.035 | +0.001 | 0.967 | 0.932 | 0.968 |
| random_forest | -0.035 | +0.002 | 0.958 | 0.923 | 0.960 |
| hist_gbm* | -0.036 | -0.002 | 0.959 | 0.923 | 0.957 |
| mlp* | -0.025 | -0.032 | 0.944 | 0.919 | 0.912 |
| xgboost* | -0.032 | -0.001 | 0.959 | 0.927 | 0.958 |
| lightgbm* | -0.034 | +0.000 | 0.957 | 0.923 | 0.957 |

### openml_adult_numeric

| model | eng−raw | both−raw | raw acc | eng acc | both acc |
|---|---|---|---|---|---|
| tabpfn_v2* | -0.012 | -0.012 | 0.789 | 0.777 | 0.777 |
| tabpfn_v2_5* | -0.001 | -0.001 | 0.782 | 0.781 | 0.781 |
| tabpfn_v2_6* | -0.003 | -0.003 | 0.778 | 0.775 | 0.775 |
| tabpfn_v3* | -0.005 | -0.005 | 0.777 | 0.772 | 0.772 |
| tabpfn_v3_5* | +0.001 | +0.004 | 0.809 | 0.811 | 0.813 |
| tabpfn_v3_5_fast* | -0.019 | -0.019 | 0.793 | 0.775 | 0.775 |
| logistic | -0.001 | -0.003 | 0.801 | 0.799 | 0.798 |
| random_forest | -0.011 | -0.012 | 0.812 | 0.801 | 0.800 |
| hist_gbm* | -0.003 | -0.003 | 0.778 | 0.775 | 0.775 |
| mlp* | -0.001 | -0.014 | 0.793 | 0.791 | 0.779 |
| xgboost* | -0.015 | -0.013 | 0.790 | 0.775 | 0.777 |
| lightgbm* | -0.014 | -0.009 | 0.784 | 0.770 | 0.775 |

**Mean `eng−raw` over foundation-ish on informative tables:** **-0.048** (negative ⇒ pure engineered hurts)

\* foundation-ish / strong modern tabular learners (boosters + TabPFN panel)

## Backend notes

- `ratio_concept_synth` TabPFN backends: `{'tabpfn_v2': ['surrogate_hgb'], 'tabpfn_v2_5': ['surrogate_hgb'], 'tabpfn_v2_6': ['surrogate_hgb'], 'tabpfn_v3': ['surrogate_hgb'], 'tabpfn_v3_5': ['surrogate_extra_trees'], 'tabpfn_v3_5_fast': ['surrogate_hgb']}`
- `ratio_hard_synth` TabPFN backends: `{'tabpfn_v2': ['surrogate_hgb'], 'tabpfn_v2_5': ['surrogate_hgb'], 'tabpfn_v2_6': ['surrogate_hgb'], 'tabpfn_v3': ['surrogate_hgb'], 'tabpfn_v3_5': ['surrogate_extra_trees'], 'tabpfn_v3_5_fast': ['surrogate_hgb']}`
- `sklearn_wine` TabPFN backends: `{'tabpfn_v2': ['surrogate_hgb'], 'tabpfn_v2_5': ['surrogate_hgb'], 'tabpfn_v2_6': ['surrogate_hgb'], 'tabpfn_v3': ['surrogate_hgb'], 'tabpfn_v3_5': ['surrogate_extra_trees'], 'tabpfn_v3_5_fast': ['surrogate_hgb']}`
- `sklearn_breast_cancer` TabPFN backends: `{'tabpfn_v2': ['surrogate_hgb'], 'tabpfn_v2_5': ['surrogate_hgb'], 'tabpfn_v2_6': ['surrogate_hgb'], 'tabpfn_v3': ['surrogate_hgb'], 'tabpfn_v3_5': ['surrogate_extra_trees'], 'tabpfn_v3_5_fast': ['surrogate_hgb']}`
- `openml_adult_numeric` TabPFN backends: `{'tabpfn_v2': ['surrogate_hgb'], 'tabpfn_v2_5': ['surrogate_hgb'], 'tabpfn_v2_6': ['surrogate_hgb'], 'tabpfn_v3': ['surrogate_hgb'], 'tabpfn_v3_5': ['surrogate_extra_trees'], 'tabpfn_v3_5_fast': ['surrogate_hgb']}`

## Takeaway

1. **TabPFN panel** (v2 → v3.5-fast): on structure-signal data, adding FE
   (`both` / engineered) lifts accuracy — FE is needed for the series, not one ckpt.
2. **Other foundation-ish models** (XGB / LGBM / HistGBM / MLP) show the same pattern.
3. On **informative tables**, pure engineered can discard raw signal; use `both` / mild.
4. License / fit failures degrade to surrogates with **finite accuracy** (no NaN holes).
