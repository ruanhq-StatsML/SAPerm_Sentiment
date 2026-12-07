"""HERO × FSDS: shift-robust continuous evaluation with explore-traffic gold."""

from experiments.hero_fsds_active_eval.active_gold import (
    active_gold_scores,
    acquisition_to_propensity,
    ipw_mean,
    route_gold,
)
from experiments.hero_fsds_active_eval.continuous_loop import run_continuous_eval
from experiments.hero_fsds_active_eval.hero_lite import (
    calibrate_labelers_from_gold,
    hero1_mu,
    hero2_mu,
)

__all__ = [
    "active_gold_scores",
    "acquisition_to_propensity",
    "ipw_mean",
    "route_gold",
    "run_continuous_eval",
    "calibrate_labelers_from_gold",
    "hero1_mu",
    "hero2_mu",
]
