# LLM Eval · Gold/Silver · OOD-as-Regularization

Polish of the FSDS aggregation / OOD-VIMP drafts, specialized to **LLM
evaluation** where a scarce **gold** audit set coexists with abundant noisy
**silver** labels (crowd / vendor / LLM-as-judge).

## Why

HERO ([arXiv:2606.29784](https://arxiv.org/abs/2606.29784)) shows how to
transfer constant labeler reliability \((\alpha_j,\beta_j)\) from historical
gold-routed rounds and stabilize \(\widehat{\mu}\) with score-level control
variates. In practice a labeler's error profile is **not** constant: it bends
with prompt difficulty, domain markers, length, toxicity cues, etc. A richer
prior \(\alpha_j(x),\beta_j(x)\) helps **in-support**, but can hurt under
**distribution shift**. This package treats OOD mass as a regularizer:

\[
\alpha^{\mathrm{reg}}_j(x)=(1-\lambda(x))\,\alpha_j(x)+\lambda(x)\,\alpha_j^{\mathrm{anchor}}(x)
\]

with \(\lambda(x)\) rising when current \(x\) has low density under the
historical prompt cloud (kernel density by default; domain RF / hybrid
optional). The anchor is a **local kNN gold rate** blended with the global
HERO constant, and \(\lambda\) is capped so the covariate prior is never
fully discarded.

## Estimator ladder (gradual extrapolation)

| step | estimator | role |
| --- | --- | --- |
| 0 | `gold_only` | oracle mean when current gold exists |
| 1 | `majority` | naive silver aggregation |
| 2 | `hero1_constant` | HERO Step 1 |
| 3 | `hero1_covariate` | nonlinear / logistic prior, no shrink |
| 4 | `hero_ood` | covariate prior + OOD shrinkage |
| 5 | `hero_ood_cv` | + HERO Step 2 control variates |

Quality strata (low / mid / high posterior certainty) are pooled with the
same FSDS-style uniform / \(n\)-weighted / high-only aggregators.

## Quick start

```python
from experiments.llm_eval_ood import make_dataset, fit_hero_ood
from experiments.llm_eval_ood.benchmark_config import EvalConfig, PriorConfig

data = make_dataset()
out = fit_hero_ood(
    X_hist=data["X_hist"], Y_hist=data["Y_hist"],
    Z_hist=data["Z_hist"], A_hist=data["A_hist"], R_hist=data["R_hist"],
    X_curr=data["X_curr"], Z_curr=data["Z_curr"], A_curr=data["A_curr"],
    Y_curr_gold=data["Y_curr"],
    config=EvalConfig(prior=PriorConfig(kind="gbdt")),
)
print(out.estimates)
```

Board:

```bash
python -m experiments.llm_eval_ood.run_benchmark --reps 15
python -m pytest experiments/llm_eval_ood/tests -q
```

## Files

- `reliability_prior.py` — constant EM + logistic / GBDT / RF / MLP priors
- `ood_regularization.py` — OOD scores and shrinkage
- `hero_ood.py` — estimator ladder
- `aggregation.py` — polished FSDS block pooling
- `simulation.py` — nonlinear labeler DGP with covariate shift
- `pvalue_aggregation.py` — cleaned multi-block p-value combiners (ADDIS/SAFFRON-ready)
