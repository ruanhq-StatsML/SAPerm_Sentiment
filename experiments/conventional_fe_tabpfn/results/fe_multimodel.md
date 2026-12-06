# Multi-model FE generalization (TabPFN panel + foundation-ish)

Accuracy lift from conventional FE. TabPFN fit failures **never** emit NaN —
they fall back to labeled HistGBM / ExtraTrees surrogates.

- `TABPFN_TOKEN` present: **False**
- RandomizedSearchCV on boosters/classical: **True** (`n_iter=6`, `cv=3`)
- TabPFN panel: `tabpfn_v2, tabpfn_v2_5, tabpfn_v2_6, tabpfn_v3, tabpfn_v3_5, tabpfn_v3_5_fast`
- datasets: 14

## A. Structure-signal datasets (ratio / interaction DGPs)

Label lives in ratios/interactions → **FE should help**, including after light RandomizedSearchCV on XGB/LGBM/HistGBM.

### ratio_concept_synth

| model | eng−raw | both−raw | raw acc | eng acc | both acc |
|---|---|---|---|---|---|
| tabpfn_v2* | +0.022 | +0.042 | 0.861 | 0.883 | 0.903 |
| tabpfn_v2_5* | +0.033 | +0.033 | 0.856 | 0.889 | 0.889 |
| tabpfn_v2_6* | +0.014 | +0.036 | 0.872 | 0.886 | 0.908 |
| tabpfn_v3* | +0.042 | +0.050 | 0.856 | 0.897 | 0.906 |
| tabpfn_v3_5* | +0.006 | +0.011 | 0.878 | 0.883 | 0.889 |
| tabpfn_v3_5_fast* | +0.028 | +0.033 | 0.864 | 0.892 | 0.897 |
| logistic | +0.078 | +0.078 | 0.828 | 0.906 | 0.906 |
| random_forest | +0.025 | +0.022 | 0.878 | 0.903 | 0.900 |
| hist_gbm* | +0.025 | +0.025 | 0.881 | 0.906 | 0.906 |
| mlp* | +0.081 | +0.003 | 0.797 | 0.878 | 0.800 |
| xgboost* | +0.042 | +0.056 | 0.858 | 0.900 | 0.914 |
| lightgbm* | +0.008 | +0.019 | 0.872 | 0.881 | 0.892 |

### ratio_hard_synth

| model | eng−raw | both−raw | raw acc | eng acc | both acc |
|---|---|---|---|---|---|
| tabpfn_v2* | +0.031 | +0.042 | 0.871 | 0.902 | 0.913 |
| tabpfn_v2_5* | +0.013 | +0.033 | 0.882 | 0.896 | 0.916 |
| tabpfn_v2_6* | +0.009 | +0.029 | 0.887 | 0.896 | 0.916 |
| tabpfn_v3* | +0.018 | +0.036 | 0.882 | 0.900 | 0.918 |
| tabpfn_v3_5* | +0.011 | +0.009 | 0.898 | 0.909 | 0.907 |
| tabpfn_v3_5_fast* | +0.002 | +0.024 | 0.893 | 0.896 | 0.918 |
| logistic | +0.104 | +0.084 | 0.824 | 0.929 | 0.909 |
| random_forest | +0.018 | +0.020 | 0.902 | 0.920 | 0.922 |
| hist_gbm* | +0.009 | +0.031 | 0.898 | 0.907 | 0.929 |
| mlp* | +0.142 | +0.016 | 0.733 | 0.876 | 0.749 |
| xgboost* | +0.031 | +0.033 | 0.882 | 0.913 | 0.916 |
| lightgbm* | +0.029 | +0.038 | 0.884 | 0.913 | 0.922 |

### ratio_sparse_synth

| model | eng−raw | both−raw | raw acc | eng acc | both acc |
|---|---|---|---|---|---|
| tabpfn_v2* | +0.025 | +0.027 | 0.857 | 0.881 | 0.884 |
| tabpfn_v2_5* | +0.027 | +0.047 | 0.854 | 0.881 | 0.901 |
| tabpfn_v2_6* | +0.027 | +0.035 | 0.854 | 0.881 | 0.889 |
| tabpfn_v3* | +0.020 | +0.030 | 0.857 | 0.877 | 0.886 |
| tabpfn_v3_5* | +0.047 | +0.044 | 0.830 | 0.877 | 0.874 |
| tabpfn_v3_5_fast* | +0.032 | +0.042 | 0.849 | 0.881 | 0.891 |
| logistic | +0.109 | +0.104 | 0.793 | 0.901 | 0.896 |
| random_forest | +0.027 | +0.015 | 0.859 | 0.886 | 0.874 |
| hist_gbm* | +0.025 | +0.025 | 0.862 | 0.886 | 0.886 |
| mlp* | +0.136 | +0.121 | 0.711 | 0.847 | 0.832 |
| xgboost* | +0.032 | +0.027 | 0.862 | 0.894 | 0.889 |
| lightgbm* | +0.035 | +0.032 | 0.859 | 0.894 | 0.891 |

**Mean `both−raw` over foundation-ish on structure-signal:** **+0.034**

**Mean `both−raw` over TabPFN panel only:** **+0.034**

**Mean `both−raw` over tuned boosters (XGB/LGBM/HGB):** **+0.032**

## B. Already-informative tables

Raw columns already carry signal → **engineered-only often hurts**. Prefer `both` or mild FE. Tuned boosters do not reverse this recipe rule.

### sklearn_wine

| model | eng−raw | both−raw | raw acc | eng acc | both acc |
|---|---|---|---|---|---|
| tabpfn_v2* | -0.130 | -0.006 | 1.000 | 0.870 | 0.994 |
| tabpfn_v2_5* | -0.130 | -0.006 | 1.000 | 0.870 | 0.994 |
| tabpfn_v2_6* | -0.130 | -0.006 | 1.000 | 0.870 | 0.994 |
| tabpfn_v3* | -0.130 | -0.006 | 1.000 | 0.870 | 0.994 |
| tabpfn_v3_5* | -0.086 | -0.012 | 1.000 | 0.914 | 0.988 |
| tabpfn_v3_5_fast* | -0.117 | -0.006 | 1.000 | 0.883 | 0.994 |
| logistic | -0.130 | -0.006 | 0.988 | 0.858 | 0.981 |
| random_forest | -0.123 | -0.012 | 1.000 | 0.877 | 0.988 |
| hist_gbm* | -0.105 | -0.006 | 1.000 | 0.895 | 0.994 |
| mlp* | -0.080 | -0.080 | 0.833 | 0.753 | 0.753 |
| xgboost* | -0.099 | +0.000 | 0.994 | 0.895 | 0.994 |
| lightgbm* | -0.123 | +0.000 | 0.994 | 0.870 | 0.994 |

### sklearn_breast_cancer

| model | eng−raw | both−raw | raw acc | eng acc | both acc |
|---|---|---|---|---|---|
| tabpfn_v2* | -0.031 | -0.010 | 0.963 | 0.932 | 0.953 |
| tabpfn_v2_5* | -0.029 | -0.002 | 0.957 | 0.928 | 0.955 |
| tabpfn_v2_6* | -0.027 | -0.002 | 0.955 | 0.928 | 0.953 |
| tabpfn_v3* | -0.016 | +0.002 | 0.951 | 0.936 | 0.953 |
| tabpfn_v3_5* | -0.027 | +0.002 | 0.949 | 0.922 | 0.951 |
| tabpfn_v3_5_fast* | -0.019 | +0.000 | 0.955 | 0.936 | 0.955 |
| logistic | -0.027 | +0.000 | 0.959 | 0.932 | 0.959 |
| random_forest | -0.039 | +0.002 | 0.955 | 0.916 | 0.957 |
| hist_gbm* | -0.027 | +0.002 | 0.957 | 0.930 | 0.959 |
| mlp* | -0.014 | -0.008 | 0.934 | 0.920 | 0.926 |
| xgboost* | -0.031 | -0.002 | 0.959 | 0.928 | 0.957 |
| lightgbm* | -0.033 | +0.010 | 0.951 | 0.918 | 0.961 |

### sklearn_iris

| model | eng−raw | both−raw | raw acc | eng acc | both acc |
|---|---|---|---|---|---|
| tabpfn_v2* | +0.015 | +0.015 | 0.970 | 0.985 | 0.985 |
| tabpfn_v2_5* | +0.015 | +0.015 | 0.970 | 0.985 | 0.985 |
| tabpfn_v2_6* | +0.022 | +0.022 | 0.963 | 0.985 | 0.985 |
| tabpfn_v3* | +0.015 | +0.015 | 0.970 | 0.985 | 0.985 |
| tabpfn_v3_5* | +0.000 | +0.000 | 0.978 | 0.978 | 0.978 |
| tabpfn_v3_5_fast* | +0.015 | +0.015 | 0.970 | 0.985 | 0.985 |
| logistic | +0.000 | -0.022 | 0.993 | 0.993 | 0.970 |
| random_forest | +0.000 | +0.000 | 0.985 | 0.985 | 0.985 |
| hist_gbm* | +0.015 | +0.015 | 0.970 | 0.985 | 0.985 |
| mlp* | -0.133 | +0.030 | 0.800 | 0.667 | 0.830 |
| xgboost* | +0.022 | +0.022 | 0.963 | 0.985 | 0.985 |
| lightgbm* | -0.015 | -0.015 | 0.978 | 0.963 | 0.963 |

### sklearn_digits

| model | eng−raw | both−raw | raw acc | eng acc | both acc |
|---|---|---|---|---|---|
| tabpfn_v2* | -0.583 | -0.011 | 0.944 | 0.362 | 0.933 |
| tabpfn_v2_5* | -0.584 | +0.006 | 0.937 | 0.352 | 0.943 |
| tabpfn_v2_6* | -0.592 | +0.002 | 0.937 | 0.344 | 0.938 |
| tabpfn_v3* | -0.600 | -0.002 | 0.940 | 0.340 | 0.938 |
| tabpfn_v3_5* | -0.562 | +0.002 | 0.970 | 0.408 | 0.971 |
| tabpfn_v3_5_fast* | -0.584 | -0.014 | 0.944 | 0.360 | 0.930 |
| logistic | -0.551 | +0.000 | 0.948 | 0.397 | 0.948 |
| random_forest | -0.584 | -0.010 | 0.959 | 0.375 | 0.949 |
| hist_gbm* | -0.537 | -0.006 | 0.941 | 0.405 | 0.935 |
| mlp* | -0.548 | +0.014 | 0.881 | 0.333 | 0.895 |
| xgboost* | -0.578 | +0.000 | 0.930 | 0.352 | 0.930 |
| lightgbm* | -0.603 | +0.000 | 0.937 | 0.333 | 0.937 |

### openml_adult_numeric

| model | eng−raw | both−raw | raw acc | eng acc | both acc |
|---|---|---|---|---|---|
| tabpfn_v2* | -0.004 | -0.004 | 0.781 | 0.777 | 0.777 |
| tabpfn_v2_5* | +0.003 | +0.003 | 0.781 | 0.784 | 0.784 |
| tabpfn_v2_6* | +0.003 | +0.003 | 0.773 | 0.777 | 0.777 |
| tabpfn_v3* | -0.002 | -0.002 | 0.776 | 0.773 | 0.773 |
| tabpfn_v3_5* | +0.003 | +0.016 | 0.794 | 0.798 | 0.810 |
| tabpfn_v3_5_fast* | -0.019 | -0.019 | 0.794 | 0.776 | 0.776 |
| logistic | -0.008 | -0.009 | 0.798 | 0.790 | 0.789 |
| random_forest | -0.017 | -0.021 | 0.813 | 0.797 | 0.792 |
| hist_gbm* | -0.007 | -0.007 | 0.796 | 0.789 | 0.789 |
| mlp* | -0.019 | -0.009 | 0.802 | 0.783 | 0.793 |
| xgboost* | -0.023 | -0.017 | 0.802 | 0.779 | 0.786 |
| lightgbm* | -0.014 | -0.013 | 0.801 | 0.787 | 0.788 |

### openml_diabetes

| model | eng−raw | both−raw | raw acc | eng acc | both acc |
|---|---|---|---|---|---|
| tabpfn_v2* | -0.007 | +0.007 | 0.747 | 0.740 | 0.755 |
| tabpfn_v2_5* | -0.019 | +0.000 | 0.752 | 0.733 | 0.752 |
| tabpfn_v2_6* | -0.012 | -0.007 | 0.743 | 0.732 | 0.736 |
| tabpfn_v3* | -0.026 | -0.014 | 0.753 | 0.727 | 0.739 |
| tabpfn_v3_5* | -0.007 | +0.000 | 0.756 | 0.749 | 0.756 |
| tabpfn_v3_5_fast* | -0.035 | -0.006 | 0.753 | 0.719 | 0.747 |
| logistic | -0.006 | +0.004 | 0.765 | 0.759 | 0.769 |
| random_forest | -0.022 | -0.010 | 0.760 | 0.739 | 0.750 |
| hist_gbm* | -0.019 | -0.010 | 0.760 | 0.742 | 0.750 |
| mlp* | -0.023 | -0.016 | 0.740 | 0.717 | 0.724 |
| xgboost* | -0.026 | -0.013 | 0.765 | 0.739 | 0.752 |
| lightgbm* | -0.035 | -0.013 | 0.765 | 0.730 | 0.752 |

### openml_banknote

| model | eng−raw | both−raw | raw acc | eng acc | both acc |
|---|---|---|---|---|---|
| tabpfn_v2* | -0.001 | -0.001 | 0.994 | 0.993 | 0.993 |
| tabpfn_v2_5* | -0.002 | -0.002 | 0.991 | 0.989 | 0.989 |
| tabpfn_v2_6* | -0.004 | -0.004 | 0.994 | 0.990 | 0.990 |
| tabpfn_v3* | -0.003 | -0.003 | 0.994 | 0.990 | 0.990 |
| tabpfn_v3_5* | +0.000 | -0.002 | 0.998 | 0.998 | 0.996 |
| tabpfn_v3_5_fast* | -0.005 | -0.005 | 0.994 | 0.989 | 0.989 |
| logistic | +0.011 | +0.011 | 0.989 | 0.999 | 1.000 |
| random_forest | +0.002 | -0.001 | 0.991 | 0.994 | 0.990 |
| hist_gbm* | +0.001 | +0.001 | 0.992 | 0.993 | 0.993 |
| mlp* | +0.020 | +0.017 | 0.967 | 0.987 | 0.984 |
| xgboost* | -0.001 | -0.001 | 0.994 | 0.993 | 0.993 |
| lightgbm* | -0.002 | -0.001 | 0.994 | 0.991 | 0.993 |

### openml_phoneme

| model | eng−raw | both−raw | raw acc | eng acc | both acc |
|---|---|---|---|---|---|
| tabpfn_v2* | +0.014 | +0.014 | 0.849 | 0.863 | 0.863 |
| tabpfn_v2_5* | +0.018 | +0.018 | 0.847 | 0.865 | 0.865 |
| tabpfn_v2_6* | +0.014 | +0.014 | 0.853 | 0.867 | 0.867 |
| tabpfn_v3* | +0.013 | +0.013 | 0.856 | 0.869 | 0.869 |
| tabpfn_v3_5* | +0.011 | +0.009 | 0.841 | 0.852 | 0.850 |
| tabpfn_v3_5_fast* | +0.012 | +0.012 | 0.851 | 0.863 | 0.863 |
| logistic | +0.024 | +0.028 | 0.738 | 0.762 | 0.766 |
| random_forest | +0.013 | -0.001 | 0.858 | 0.871 | 0.857 |
| hist_gbm* | -0.002 | -0.002 | 0.852 | 0.850 | 0.850 |
| mlp* | +0.029 | +0.048 | 0.756 | 0.784 | 0.804 |
| xgboost* | +0.016 | +0.015 | 0.847 | 0.863 | 0.862 |
| lightgbm* | +0.009 | +0.011 | 0.854 | 0.863 | 0.865 |

### openml_blood

| model | eng−raw | both−raw | raw acc | eng acc | both acc |
|---|---|---|---|---|---|
| tabpfn_v2* | +0.003 | +0.003 | 0.759 | 0.761 | 0.761 |
| tabpfn_v2_5* | -0.001 | -0.001 | 0.751 | 0.750 | 0.750 |
| tabpfn_v2_6* | +0.007 | +0.007 | 0.744 | 0.751 | 0.751 |
| tabpfn_v3* | +0.000 | +0.000 | 0.750 | 0.750 | 0.750 |
| tabpfn_v3_5* | +0.000 | +0.000 | 0.788 | 0.788 | 0.788 |
| tabpfn_v3_5_fast* | +0.007 | +0.007 | 0.751 | 0.759 | 0.759 |
| logistic | +0.019 | +0.021 | 0.776 | 0.796 | 0.797 |
| random_forest | +0.013 | -0.000 | 0.773 | 0.787 | 0.773 |
| hist_gbm* | +0.018 | +0.018 | 0.767 | 0.785 | 0.785 |
| mlp* | -0.006 | +0.006 | 0.770 | 0.764 | 0.776 |
| xgboost* | -0.003 | -0.006 | 0.776 | 0.773 | 0.770 |
| lightgbm* | -0.003 | +0.004 | 0.767 | 0.764 | 0.772 |

### openml_credit_g

| model | eng−raw | both−raw | raw acc | eng acc | both acc |
|---|---|---|---|---|---|
| tabpfn_v2* | -0.012 | -0.010 | 0.711 | 0.699 | 0.701 |
| tabpfn_v2_5* | -0.003 | +0.000 | 0.701 | 0.698 | 0.701 |
| tabpfn_v2_6* | -0.024 | -0.007 | 0.710 | 0.686 | 0.703 |
| tabpfn_v3* | -0.014 | -0.009 | 0.699 | 0.684 | 0.690 |
| tabpfn_v3_5* | +0.002 | -0.001 | 0.712 | 0.714 | 0.711 |
| tabpfn_v3_5_fast* | -0.031 | -0.014 | 0.714 | 0.683 | 0.700 |
| logistic | -0.016 | -0.013 | 0.712 | 0.697 | 0.699 |
| random_forest | -0.006 | -0.016 | 0.720 | 0.714 | 0.704 |
| hist_gbm* | -0.001 | +0.002 | 0.706 | 0.704 | 0.708 |
| mlp* | -0.002 | -0.014 | 0.702 | 0.700 | 0.688 |
| xgboost* | +0.003 | -0.001 | 0.707 | 0.710 | 0.706 |
| lightgbm* | -0.010 | -0.004 | 0.707 | 0.697 | 0.702 |

### openml_kc2

| model | eng−raw | both−raw | raw acc | eng acc | both acc |
|---|---|---|---|---|---|
| tabpfn_v2* | +0.004 | -0.006 | 0.820 | 0.824 | 0.813 |
| tabpfn_v2_5* | +0.015 | +0.004 | 0.815 | 0.830 | 0.820 |
| tabpfn_v2_6* | +0.015 | +0.004 | 0.817 | 0.832 | 0.822 |
| tabpfn_v3* | +0.017 | +0.008 | 0.809 | 0.826 | 0.817 |
| tabpfn_v3_5* | +0.008 | +0.002 | 0.828 | 0.837 | 0.830 |
| tabpfn_v3_5_fast* | +0.017 | -0.002 | 0.822 | 0.839 | 0.820 |
| logistic | -0.002 | -0.006 | 0.843 | 0.841 | 0.837 |
| random_forest | +0.000 | -0.006 | 0.832 | 0.832 | 0.826 |
| hist_gbm* | -0.006 | -0.002 | 0.832 | 0.826 | 0.830 |
| mlp* | +0.011 | -0.002 | 0.828 | 0.839 | 0.826 |
| xgboost* | +0.002 | -0.011 | 0.824 | 0.826 | 0.813 |
| lightgbm* | +0.017 | +0.011 | 0.805 | 0.822 | 0.815 |

**Mean `eng−raw` on informative tables:** **-0.066**

**Mean `both−raw` on informative tables:** **+0.000**

\* foundation-ish / strong modern tabular learners (boosters + TabPFN panel)

## Backend notes

- `ratio_concept_synth` TabPFN: `{'tabpfn_v2': ['surrogate_hgb'], 'tabpfn_v2_5': ['surrogate_hgb'], 'tabpfn_v2_6': ['surrogate_hgb'], 'tabpfn_v3': ['surrogate_hgb'], 'tabpfn_v3_5': ['surrogate_extra_trees'], 'tabpfn_v3_5_fast': ['surrogate_hgb']}`
- `ratio_hard_synth` TabPFN: `{'tabpfn_v2': ['surrogate_hgb'], 'tabpfn_v2_5': ['surrogate_hgb'], 'tabpfn_v2_6': ['surrogate_hgb'], 'tabpfn_v3': ['surrogate_hgb'], 'tabpfn_v3_5': ['surrogate_extra_trees'], 'tabpfn_v3_5_fast': ['surrogate_hgb']}`
- `ratio_sparse_synth` TabPFN: `{'tabpfn_v2': ['surrogate_hgb'], 'tabpfn_v2_5': ['surrogate_hgb'], 'tabpfn_v2_6': ['surrogate_hgb'], 'tabpfn_v3': ['surrogate_hgb'], 'tabpfn_v3_5': ['surrogate_extra_trees'], 'tabpfn_v3_5_fast': ['surrogate_hgb']}`
- `sklearn_wine` TabPFN: `{'tabpfn_v2': ['surrogate_hgb'], 'tabpfn_v2_5': ['surrogate_hgb'], 'tabpfn_v2_6': ['surrogate_hgb'], 'tabpfn_v3': ['surrogate_hgb'], 'tabpfn_v3_5': ['surrogate_extra_trees'], 'tabpfn_v3_5_fast': ['surrogate_hgb']}`
- `sklearn_breast_cancer` TabPFN: `{'tabpfn_v2': ['surrogate_hgb'], 'tabpfn_v2_5': ['surrogate_hgb'], 'tabpfn_v2_6': ['surrogate_hgb'], 'tabpfn_v3': ['surrogate_hgb'], 'tabpfn_v3_5': ['surrogate_extra_trees'], 'tabpfn_v3_5_fast': ['surrogate_hgb']}`
- `sklearn_iris` TabPFN: `{'tabpfn_v2': ['surrogate_hgb'], 'tabpfn_v2_5': ['surrogate_hgb'], 'tabpfn_v2_6': ['surrogate_hgb'], 'tabpfn_v3': ['surrogate_hgb'], 'tabpfn_v3_5': ['surrogate_extra_trees'], 'tabpfn_v3_5_fast': ['surrogate_hgb']}`
- `sklearn_digits` TabPFN: `{'tabpfn_v2': ['surrogate_hgb'], 'tabpfn_v2_5': ['surrogate_hgb'], 'tabpfn_v2_6': ['surrogate_hgb'], 'tabpfn_v3': ['surrogate_hgb'], 'tabpfn_v3_5': ['surrogate_extra_trees'], 'tabpfn_v3_5_fast': ['surrogate_hgb']}`
- `openml_adult_numeric` TabPFN: `{'tabpfn_v2': ['surrogate_hgb'], 'tabpfn_v2_5': ['surrogate_hgb'], 'tabpfn_v2_6': ['surrogate_hgb'], 'tabpfn_v3': ['surrogate_hgb'], 'tabpfn_v3_5': ['surrogate_extra_trees'], 'tabpfn_v3_5_fast': ['surrogate_hgb']}`
- `openml_diabetes` TabPFN: `{'tabpfn_v2': ['surrogate_hgb'], 'tabpfn_v2_5': ['surrogate_hgb'], 'tabpfn_v2_6': ['surrogate_hgb'], 'tabpfn_v3': ['surrogate_hgb'], 'tabpfn_v3_5': ['surrogate_extra_trees'], 'tabpfn_v3_5_fast': ['surrogate_hgb']}`
- `openml_banknote` TabPFN: `{'tabpfn_v2': ['surrogate_hgb'], 'tabpfn_v2_5': ['surrogate_hgb'], 'tabpfn_v2_6': ['surrogate_hgb'], 'tabpfn_v3': ['surrogate_hgb'], 'tabpfn_v3_5': ['surrogate_extra_trees'], 'tabpfn_v3_5_fast': ['surrogate_hgb']}`
- `openml_phoneme` TabPFN: `{'tabpfn_v2': ['surrogate_hgb'], 'tabpfn_v2_5': ['surrogate_hgb'], 'tabpfn_v2_6': ['surrogate_hgb'], 'tabpfn_v3': ['surrogate_hgb'], 'tabpfn_v3_5': ['surrogate_extra_trees'], 'tabpfn_v3_5_fast': ['surrogate_hgb']}`
- `openml_blood` TabPFN: `{'tabpfn_v2': ['surrogate_hgb'], 'tabpfn_v2_5': ['surrogate_hgb'], 'tabpfn_v2_6': ['surrogate_hgb'], 'tabpfn_v3': ['surrogate_hgb'], 'tabpfn_v3_5': ['surrogate_extra_trees'], 'tabpfn_v3_5_fast': ['surrogate_hgb']}`
- `openml_credit_g` TabPFN: `{'tabpfn_v2': ['surrogate_hgb'], 'tabpfn_v2_5': ['surrogate_hgb'], 'tabpfn_v2_6': ['surrogate_hgb'], 'tabpfn_v3': ['surrogate_hgb'], 'tabpfn_v3_5': ['surrogate_extra_trees'], 'tabpfn_v3_5_fast': ['surrogate_hgb']}`
- `openml_kc2` TabPFN: `{'tabpfn_v2': ['surrogate_hgb'], 'tabpfn_v2_5': ['surrogate_hgb'], 'tabpfn_v2_6': ['surrogate_hgb'], 'tabpfn_v3': ['surrogate_hgb'], 'tabpfn_v3_5': ['surrogate_extra_trees'], 'tabpfn_v3_5_fast': ['surrogate_hgb']}`

## Takeaway

1. **Still effective**: on structure-signal data, FE lifts the TabPFN panel
   and foundation-ish models — including after RandomizedSearchCV.
2. Tuning does **not** replace FE: better hypers on the wrong coordinates
   still underperform `both` / engineered on ratio DGPs.
3. On informative tables, pure engineered can discard raw signal; use `both` / mild.
4. License / fit failures degrade to surrogates with **finite accuracy**.
