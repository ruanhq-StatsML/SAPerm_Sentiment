"""OOD-Uniform: shared diagnostic bus + decision subscribers."""

from experiments.ood_uniform.controller import select_action, update_intensity
from experiments.ood_uniform.pseudo_outcome import (
    audit_po,
    delta_po_risk,
    dr_pseudo_outcome,
    fit_nuisances,
)
from experiments.ood_uniform.scores import (
    attribution_shares,
    exponential_tilt,
    magnitude_score,
    pai_draw_probs,
)

__all__ = [
    "select_action",
    "update_intensity",
    "audit_po",
    "delta_po_risk",
    "dr_pseudo_outcome",
    "fit_nuisances",
    "attribution_shares",
    "exponential_tilt",
    "magnitude_score",
    "pai_draw_probs",
]
