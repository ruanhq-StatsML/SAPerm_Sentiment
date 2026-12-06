"""Gold/silver LLM evaluation with OOD-as-regularization.

Builds on HERO (arXiv:2606.29784) but replaces the constant labeler prior
with a covariate-dependent nonlinear prior, then shrinks that prior toward
the constant HERO solution when current prompts look out-of-distribution
relative to historical evaluation rounds.
"""

from .aggregation import pool_rankings, quality_strata
from .hero_ood import HeroOODResult, fit_hero_ood
from .ood_regularization import ood_score, regularize_prior
from .reliability_prior import (
    ConstantReliability,
    CovariateReliability,
    em_constant_reliability,
    fit_covariate_reliability,
)
from .simulation import SimConfig, make_dataset

__all__ = [
    "ConstantReliability",
    "CovariateReliability",
    "HeroOODResult",
    "SimConfig",
    "em_constant_reliability",
    "fit_covariate_reliability",
    "fit_hero_ood",
    "make_dataset",
    "ood_score",
    "pool_rankings",
    "quality_strata",
    "regularize_prior",
]
