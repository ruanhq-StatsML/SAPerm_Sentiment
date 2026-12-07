"""Continuous OOD controller (notes §1, §3).

Generic action rule:
  a_t ∈ arg max_a { Ĝ_t(a) + β_t U_t(a) − λ_t Ω_t(a) − γ C_t(a) }

Intensity after a valid alarm:
  λ_t = 0 before open;  λ_t = ρ λ_{t-1} + (1-ρ) λ^val_t after.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np


@dataclass
class Action:
    name: str
    g_hat: float = 0.0  # predicted incremental utility
    u: float = 0.0  # exploration value
    omega: float = 0.0  # validated risk proxy Ω
    cost: float = 0.0


@dataclass
class ControllerState:
    open: bool = False
    lam: float = 0.0
    history: List[Dict] = field(default_factory=list)


def score_action(
    action: Action,
    *,
    beta: float,
    lam: float,
    gamma: float,
) -> float:
    """Additive objective from notes Eq. (1)."""
    return (
        float(action.g_hat)
        + float(beta) * float(action.u)
        - float(lam) * float(action.omega)
        - float(gamma) * float(action.cost)
    )


def select_action(
    actions: Sequence[Action],
    *,
    beta: float = 0.0,
    lam: float = 0.0,
    gamma: float = 1.0,
    include_noop: bool = True,
) -> Action:
    pool = list(actions)
    if include_noop:
        pool = pool + [Action(name="noop", g_hat=0.0, u=0.0, omega=0.0, cost=0.0)]
    best = max(pool, key=lambda a: score_action(a, beta=beta, lam=lam, gamma=gamma))
    return best


def update_intensity(
    state: ControllerState,
    *,
    alarm: bool,
    lam_val: float,
    rho: float = 0.85,
    lam_grid: Sequence[float] = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0),
) -> ControllerState:
    """EMA intensity after opening; closed until first valid alarm."""
    lam_val = float(np.clip(lam_val, min(lam_grid), max(lam_grid)))
    if not state.open:
        if alarm:
            state.open = True
            state.lam = lam_val
        else:
            state.lam = 0.0
    else:
        state.lam = float(rho) * state.lam + (1.0 - float(rho)) * lam_val
    state.history.append({"open": state.open, "lam": state.lam, "alarm": bool(alarm)})
    return state


def pairwise_tax_threshold(u_k: float, u_j: float, h_k: float, h_j: float) -> float:
    """λ > (u_k - u_j)/(h_k - h_j) reverses taxed ranking (notes §8.1)."""
    denom = float(h_k - h_j)
    if abs(denom) < 1e-12:
        return float("inf")
    return float(u_k - u_j) / denom
