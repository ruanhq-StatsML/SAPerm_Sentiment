"""Smoke + correctness checks for gold/silver OOD-regularized eval."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.llm_eval_ood.aggregation import pool_rankings, quality_strata
from experiments.llm_eval_ood.benchmark_config import (
    EvalConfig,
    OODRegularizationConfig,
    PriorConfig,
)
from experiments.llm_eval_ood.hero_ood import fit_hero_ood, majority_vote_mu
from experiments.llm_eval_ood.ood_regularization import ood_score, shrinkage_weights
from experiments.llm_eval_ood.pvalue_aggregation import combine_block_pvalues
from experiments.llm_eval_ood.reliability_prior import (
    em_constant_reliability,
    fit_covariate_reliability,
)
from experiments.llm_eval_ood.simulation import SimConfig, make_dataset


def test_make_dataset_shapes():
    data = make_dataset(SimConfig(n_hist=120, n_curr=40, n_labelers=4, seed=7))
    assert data["X_hist"].shape == (120, 4)
    assert data["Z_curr"].shape == (40, 4)
    assert data["A_hist"].shape == data["Z_hist"].shape
    assert 0.0 < data["mu_true"] < 1.0
    assert data["R_hist"].sum() >= 1


def test_constant_em_recovers_reasonable_rates():
    data = make_dataset(SimConfig(n_hist=400, n_curr=80, gold_rate=0.25, shift_gamma=0.0, seed=11))
    const = em_constant_reliability(
        data["Y_hist"], data["Z_hist"], data["A_hist"], data["R_hist"]
    )
    assert const.alpha.shape == (6,)
    assert np.all((const.alpha > 0.05) & (const.alpha < 0.99))
    assert np.all((const.beta > 0.05) & (const.beta < 0.99))


def test_covariate_prior_kinds():
    data = make_dataset(SimConfig(n_hist=300, n_curr=60, gold_rate=0.3, seed=3))
    for kind in ("constant", "logistic", "gbdt"):
        prior = fit_covariate_reliability(
            data["X_hist"],
            data["Y_hist"],
            data["Z_hist"],
            data["A_hist"],
            data["R_hist"],
            config=PriorConfig(kind=kind, n_estimators=20, max_depth=2, min_samples_leaf=8),
            seed=3,
        )
        a = prior.predict_alpha(data["X_curr"], 0)
        assert a.shape == (60,)
        assert np.all(np.isfinite(a))


def test_ood_scores_increase_with_shift():
    in_dist = make_dataset(SimConfig(n_hist=250, n_curr=80, shift_gamma=0.0, seed=5))
    shifted = make_dataset(SimConfig(n_hist=250, n_curr=80, shift_gamma=1.0, seed=5))
    cfg = OODRegularizationConfig(method="mmd_kernel", seed=5)
    s0 = ood_score(in_dist["X_hist"], in_dist["X_curr"], config=cfg)
    s1 = ood_score(shifted["X_hist"], shifted["X_curr"], config=cfg)
    assert float(np.mean(s1)) >= float(np.mean(s0)) - 0.05
    lam = shrinkage_weights(s1, config=cfg)
    assert lam.min() >= 0.0 and lam.max() <= cfg.max_lambda + 1e-9


def test_fit_hero_ood_ladder():
    data = make_dataset(SimConfig(n_hist=350, n_curr=100, shift_gamma=0.7, gold_rate=0.2, seed=21))
    cfg = EvalConfig(
        prior=PriorConfig(kind="gbdt", n_estimators=30, max_depth=2, min_samples_leaf=10),
        ood=OODRegularizationConfig(method="mmd_kernel", temperature=1.4, seed=21),
    )
    out = fit_hero_ood(
        X_hist=data["X_hist"],
        Y_hist=data["Y_hist"],
        Z_hist=data["Z_hist"],
        A_hist=data["A_hist"],
        R_hist=data["R_hist"],
        X_curr=data["X_curr"],
        Z_curr=data["Z_curr"],
        A_curr=data["A_curr"],
        Y_curr_gold=data["Y_curr"],
        config=cfg,
        seed=21,
    )
    for key in ("majority", "hero1_constant", "hero1_covariate", "hero_ood", "hero_ood_cv", "gold_only"):
        assert key in out.estimates
        assert np.isfinite(out.estimates[key])
    assert "pooled" in out.quality_blocks
    # Under moderate shift, OOD-regularized RMSE vs truth should not explode
    # relative to majority vote.
    mu = data["mu_true"]
    err_maj = abs(out.estimates["majority"] - mu)
    err_ood = abs(out.estimates["hero_ood"] - mu)
    assert err_ood < err_maj + 0.35


def test_quality_strata_and_pool_rankings():
    q = np.linspace(0, 1, 90)
    strata = quality_strata(q)
    assert set(strata) == {"low_quality", "mid_quality", "high_quality"}
    assert sum(len(v) for v in strata.values()) == 90

    rng = np.random.default_rng(0)
    stack = rng.normal(size=(4, 6))
    fsds = stack.mean(axis=0)
    out = pool_rankings(stack, sizes=[10, 10, 10, 10], fsds_vec=fsds)
    assert "shapley" in out["pooled"]
    assert "spearman" in out


def test_pvalue_combiners():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.9, size=(12, 5))
    out = combine_block_pvalues(p)
    assert set(out) >= {"cauchy", "fisher", "simes", "stouffer", "ssfed", "cfga"}
    for v in out.values():
        assert v.shape == (12,)
        assert np.all((v >= 0) & (v <= 1))


def test_majority_vote_basic():
    Z = np.array([[1, 1, 0], [0, 0, 0], [1, 1, 1]], dtype=float)
    A = np.ones_like(Z, dtype=int)
    assert majority_vote_mu(Z, A) == pytest.approx(2 / 3)
