"""Default knobs for gold/silver LLM-eval under distribution shift."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class PriorConfig:
    """How labeler sensitivity/specificity depend on covariates.

    ``constant`` recovers HERO's (α_j, β_j).
    ``logistic`` is a linear logit prior (HERO + covariate interaction).
    ``gbdt`` / ``mlp`` are the practical nonlinear priors: labeler decisions
    typically depend on prompt difficulty, length, domain markers, etc.
    """

    kind: str = "gbdt"
    clip: float = 1e-3
    # GBDT / RF
    n_estimators: int = 80
    max_depth: int = 3
    min_samples_leaf: int = 15
    # MLP
    hidden_size: int = 16
    mlp_max_iter: int = 400
    # logistic ridge strength
    logistic_C: float = 1.0


@dataclass(frozen=True)
class OODRegularizationConfig:
    """Shrink complex priors under shift.

    λ(x) = clip( ood_score(x) / temperature )^power, then
    α_reg(x) = (1-λ) α(x) + λ α_anchor(x),
    where α_anchor is a kNN local historical gold rate blended with the
    constant HERO prior (global only when neighbors are scarce).
    """

    method: str = "mmd_kernel"  # mmd_kernel | domain_rf | hybrid
    temperature: float = 1.4
    power: float = 1.25
    min_lambda: float = 0.0
    max_lambda: float = 0.65  # never fully drop the covariate prior
    knn: int = 25
    local_blend: float = 0.7  # weight on local kNN vs global constant
    n_estimators: int = 120
    max_depth: int = 4
    seed: int = 2026


@dataclass(frozen=True)
class EvalConfig:
    prior: PriorConfig = field(default_factory=PriorConfig)
    ood: OODRegularizationConfig = field(default_factory=OODRegularizationConfig)
    em_max_iter: int = 80
    em_tol: float = 1e-6
    quality_quantiles: Sequence[float] = (0.33, 0.67)
    control_variate: bool = True
    ridge_eps: float = 1e-6


DEFAULT_EVAL_CONFIG = EvalConfig()

# Mild grids used by the simulation board (not exhaustive).
COVARIATE_SHIFT_GAMMA_GRID = np.round(np.linspace(0.0, 1.0, 6), 2)
CONCEPT_DRIFT_BETA_GRID = np.round(np.linspace(0.0, 1.0, 6), 2)
