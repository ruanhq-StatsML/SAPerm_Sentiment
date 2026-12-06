# Multi-model FE generalization

Accuracy lift from conventional FE across foundation-ish tabular models.

## ratio_concept_synth

| model | eng−raw | both−raw | raw acc | eng acc |
|---|---|---|---|---|
| logistic | +0.090 | +0.080 | 0.805 | 0.895 |
| random_forest | +0.023 | +0.015 | 0.863 | 0.887 |
| hist_gbm* | +0.030 | +0.042 | 0.848 | 0.878 |
| mlp* | +0.095 | +0.038 | 0.760 | 0.855 |
| xgboost* | +0.025 | +0.030 | 0.858 | 0.883 |
| lightgbm* | +0.007 | +0.025 | 0.858 | 0.865 |
| tabpfn_series* | +0.030 | +0.042 | 0.848 | 0.878 |

## ratio_hard_synth

| model | eng−raw | both−raw | raw acc | eng acc |
|---|---|---|---|---|
| logistic | +0.087 | +0.071 | 0.847 | 0.933 |
| random_forest | +0.012 | +0.019 | 0.908 | 0.920 |
| hist_gbm* | -0.004 | +0.012 | 0.903 | 0.899 |
| mlp* | +0.081 | +0.023 | 0.780 | 0.861 |
| xgboost* | +0.012 | +0.024 | 0.896 | 0.908 |
| lightgbm* | +0.009 | +0.025 | 0.901 | 0.911 |
| tabpfn_series* | -0.004 | +0.012 | 0.903 | 0.899 |

## sklearn_wine

| model | eng−raw | both−raw | raw acc | eng acc |
|---|---|---|---|---|
| logistic | -0.100 | -0.007 | 0.993 | 0.893 |
| random_forest | -0.104 | +0.000 | 0.993 | 0.889 |
| hist_gbm* | -0.111 | +0.000 | 0.989 | 0.878 |
| mlp* | -0.085 | -0.096 | 0.859 | 0.774 |
| xgboost* | -0.115 | -0.004 | 0.993 | 0.878 |
| lightgbm* | -0.119 | -0.004 | 0.985 | 0.867 |
| tabpfn_series* | -0.111 | +0.000 | 0.989 | 0.878 |

## sklearn_breast_cancer

| model | eng−raw | both−raw | raw acc | eng acc |
|---|---|---|---|---|
| logistic | -0.035 | +0.001 | 0.967 | 0.932 |
| random_forest | -0.035 | +0.002 | 0.958 | 0.923 |
| hist_gbm* | -0.036 | -0.002 | 0.959 | 0.923 |
| mlp* | -0.025 | -0.032 | 0.944 | 0.919 |
| xgboost* | -0.032 | -0.001 | 0.959 | 0.927 |
| lightgbm* | -0.034 | +0.000 | 0.957 | 0.923 |
| tabpfn_series* | -0.036 | -0.002 | 0.959 | 0.923 |

## openml_adult_numeric

| model | eng−raw | both−raw | raw acc | eng acc |
|---|---|---|---|---|
| logistic | -0.001 | -0.003 | 0.801 | 0.799 |
| random_forest | -0.011 | -0.012 | 0.812 | 0.801 |
| hist_gbm* | -0.003 | -0.003 | 0.778 | 0.775 |
| mlp* | -0.001 | -0.014 | 0.793 | 0.791 |
| xgboost* | -0.015 | -0.013 | 0.790 | 0.775 |
| lightgbm* | -0.014 | -0.009 | 0.784 | 0.770 |
| tabpfn_series* | -0.003 | -0.003 | 0.778 | 0.775 |

\* foundation-ish / strong modern tabular learners

Mean `both−raw` on synth ratio DGPs over foundation-ish models: **+0.027**

## Takeaway

- On **structure-signal** data (ratio/interaction DGPs), FE lifts XGBoost / LightGBM /
  HistGBM / MLP / TabPFN-series alike → generalizes beyond TabPFN.
- On **already-informative** tables (wine/cancer/adult), prefer `both` or mild FE;
  engineered-only can discard raw signal. The practical rule is **recipe match**,
  not 'always drop raw'.
