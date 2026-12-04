"""Search × fraud RCA replay: missing device → UNKNOWN hub.

Fixed 100k search sessions / 10k payment attempts. Only the device-graph
construction changes. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Dict, List


N_SESSIONS = 100_000
N_PAYMENTS = 10_000  # 10% start checkout
DEVICE_MISSING_RATE = 0.06
CHANNEL_SUCCESS = 0.95
TABLE_BLOCK = 0.05  # baseline table-model block rate on all payments
# Of the missing-device payments, how many the table branch already blocks
TABLE_BLOCK_AMONG_MISSING = 100  # absolute count in the 600 missing-device pays


@dataclass
class GraphBuild:
    name: str
    map_missing_to_unknown: bool


def payments_with_missing_device() -> int:
    return int(N_PAYMENTS * DEVICE_MISSING_RATE)


def simulate(build: GraphBuild) -> Dict[str, float]:
    missing = payments_with_missing_device()  # 600
    # Reference: skip missing device edges → UNKNOWN degree 0
    # Fault: all missing share UNKNOWN → hub links 600 historical accounts (reported)
    unknown_accounts = missing if build.map_missing_to_unknown else 0

    # Graph branch extra blocks among missing-device payments beyond table
    if build.map_missing_to_unknown:
        # 500 incremental blocks from UNKNOWN hub; 100 already table-blocked
        graph_extra_blocks = missing - TABLE_BLOCK_AMONG_MISSING  # 500
    else:
        graph_extra_blocks = 0

    table_blocks = int(N_PAYMENTS * TABLE_BLOCK)  # 500
    # Avoid double-counting the 100 missing already in table_blocks narrative:
    # total blocks = table_blocks + graph_extra_blocks
    total_blocks = table_blocks + graph_extra_blocks
    released = N_PAYMENTS - total_blocks
    success = released * CHANNEL_SUCCESS
    return {
        "build": build.name,
        "raw_device_missing_rate": DEVICE_MISSING_RATE,
        "unknown_hub_accounts": float(unknown_accounts),
        "payments": float(N_PAYMENTS),
        "released": float(released),
        "release_rate": released / N_PAYMENTS,
        "channel_success": CHANNEL_SUCCESS,
        "success_payments": success,
        "success_per_session": success / N_SESSIONS,
        "graph_extra_blocks": float(graph_extra_blocks),
        "decision_flips_vs_skip_missing": float(graph_extra_blocks),
    }


def compare() -> Dict[str, object]:
    ref = simulate(GraphBuild("reference_skip_missing", False))
    fault = simulate(GraphBuild("fault_unknown_hub", True))
    fixed = simulate(GraphBuild("fixed_skip_missing", False))
    lost = ref["success_payments"] - fault["success_payments"]
    return {
        "sessions": N_SESSIONS,
        "payment_attempts": N_PAYMENTS,
        "reference": ref,
        "fault": fault,
        "fixed": fixed,
        "lost_success_payments": lost,
        "funnel_localization": (
            "checkout_start fixed at 10%; channel success fixed at 95%; "
            "only release rate moved 95% → 90%"
        ),
        "hypotheses": [
            {
                "name": "construction_bug",
                "evidence": "new edges concentrate on placeholder UNKNOWN; replay restores",
                "action": "fix keying; recompute affected features",
            },
            {
                "name": "benign_shared_infra",
                "evidence": "store/enterprise NAT; similar venues; explainable audits",
                "action": "baseline by entity type; down-weight public nodes",
            },
            {
                "name": "true_collusion",
                "evidence": "multi-source edges + independent review + mature loss",
                "action": "case merge; verify/ review/ block scope",
            },
        ],
        "limit": (
            "Replay shows 500 action flips; cannot alone count true good users. "
            "Need independent review / controlled policy / mature loss."
        ),
    }


def interaction_grid_demo() -> Dict[str, object]:
    """Two strategies each win alone; together lose (illustrative CNY / 10k users)."""
    grid = {
        ("old_rank", "old_risk"): 10000,
        ("old_rank", "new_risk"): 10200,
        ("new_rank", "old_risk"): 10800,
        ("new_rank", "new_risk"): 9600,
    }
    interaction = (grid[("new_rank", "new_risk")] - grid[("new_rank", "old_risk")]) - (
        grid[("old_rank", "new_risk")] - grid[("old_rank", "old_risk")]
    )
    return {
        "grid_net_contrib_per_10k": {f"{a}|{b}": v for (a, b), v in grid.items()},
        "interaction_cny": interaction,
        "note": "Estimate interaction with 2x2 randomization; mechanism via same-query slate replay.",
    }


def verification_harm_bounds(p0: float = 0.90, p1: float = 0.87) -> Dict[str, float]:
    """Identification range for P(G0=1, G1=0) from margins only."""
    net = p0 - p1
    # Frechet bounds
    lower = max(0.0, p0 - p1)  # = net when p1 <= p0
    upper = min(p0, 1.0 - p1)
    return {
        "p_success_no_verify": p0,
        "p_success_verify": p1,
        "net_drop": net,
        "harm_lower_bound": lower,
        "harm_upper_bound": upper,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extras", action="store_true", help="print interaction + harm bounds")
    args = parser.parse_args()
    out = compare()
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.extras:
        print(json.dumps(interaction_grid_demo(), ensure_ascii=False, indent=2))
        print(json.dumps(verification_harm_bounds(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
