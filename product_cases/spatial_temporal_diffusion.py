"""Spatial-temporal risk diffusion on a segment graph.

u_{t+1} = (1 - delta) u_t + alpha P u_t + beta s_t + gamma noise

Intended use with FSDS / R-risk:
  1) detect concept-drift segment g
  2) run diffusion on the induced subgraph
  3) compare Delta-u against mature same-age losses (real risk)
     vs construction artifacts (e.g. UNKNOWN hub)
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass
class DiffusionConfig:
    alpha: float = 0.35  # spatial mixing
    delta: float = 0.08  # temporal decay
    beta: float = 1.0  # shock scale
    gamma: float = 0.0  # process noise
    steps: int = 12
    seed: int = 0


def row_normalize(adj: List[List[float]]) -> List[List[float]]:
    n = len(adj)
    P = [[0.0] * n for _ in range(n)]
    for i in range(n):
        s = sum(adj[i])
        if s <= 0:
            P[i][i] = 1.0
            continue
        for j in range(n):
            P[i][j] = adj[i][j] / s
    return P


def matvec(M: List[List[float]], v: List[float]) -> List[float]:
    return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]


def axpy(a: float, x: List[float], b: float, y: List[float]) -> List[float]:
    return [a * x[i] + b * y[i] for i in range(len(x))]


def diffuse(
    adj: List[List[float]],
    u0: Sequence[float],
    shocks: Optional[Sequence[Sequence[float]]] = None,
    cfg: DiffusionConfig = DiffusionConfig(),
) -> Dict[str, object]:
    """Run discrete ST diffusion; return trajectory and summary stats."""
    rng = random.Random(cfg.seed)
    n = len(adj)
    if len(u0) != n:
        raise ValueError("u0 length must match adjacency")
    P = row_normalize(adj)
    u = [float(x) for x in u0]
    traj = [list(u)]
    if shocks is None:
        shocks = [[0.0] * n for _ in range(cfg.steps)]
    if len(shocks) < cfg.steps:
        raise ValueError("shocks must cover all steps")

    for t in range(cfg.steps):
        spread = matvec(P, u)
        noise = [rng.gauss(0.0, 1.0) for _ in range(n)] if cfg.gamma else [0.0] * n
        # u <- (1-delta) u + alpha P u + beta s + gamma noise
        u = [
            (1.0 - cfg.delta) * u[i]
            + cfg.alpha * spread[i]
            + cfg.beta * float(shocks[t][i])
            + cfg.gamma * noise[i]
            for i in range(n)
        ]
        traj.append(list(u))

    final = traj[-1]
    delta_u = [final[i] - float(u0[i]) for i in range(n)]
    order = sorted(range(n), key=lambda i: delta_u[i], reverse=True)
    return {
        "trajectory": traj,
        "delta_u": delta_u,
        "top_nodes": order[: min(5, n)],
        "energy": [sum(abs(x) for x in row) for row in traj],
        "config": cfg.__dict__,
    }


def demo_segment_graph() -> Tuple[List[str], List[List[float]], List[float], List[List[float]]]:
    """Toy segment: accounts linked by device/merchant; one confirmed fraud shock."""
    names = ["A_good", "A_nbr", "A_far", "Device_store", "Merchant_X", "A_risk"]
    # undirected weights
    edges = [
        (0, 3, 1.0),
        (1, 3, 1.0),
        (5, 3, 1.0),  # shared store device (public hub)
        (5, 4, 1.2),
        (1, 4, 0.4),
        (2, 4, 0.1),
    ]
    n = len(names)
    adj = [[0.0] * n for _ in range(n)]
    for i, j, w in edges:
        adj[i][j] += w
        adj[j][i] += w
    u0 = [0.02, 0.03, 0.01, 0.0, 0.05, 0.20]
    steps = 10
    shocks = [[0.0] * n for _ in range(steps)]
    # t=2: confirm fraud on A_risk
    shocks[2][5] = 1.0
    return names, adj, u0, shocks


def fairness_path_mask_example() -> Dict[str, object]:
    """Illustrate restricting fairness: down-weight illegal proxy edges before diffuse."""
    names, adj, u0, shocks = demo_segment_graph()
    # Suppose device hub is an illegal proxy path for a protected attribute → shrink those edges
    illegal = {(0, 3), (3, 0), (1, 3), (3, 1), (5, 3), (3, 5)}
    adj_fair = [row[:] for row in adj]
    for i, j in illegal:
        adj_fair[i][j] *= 0.15
    cfg = DiffusionConfig(steps=10, seed=1)
    raw = diffuse(adj, u0, shocks, cfg)
    fair = diffuse(adj_fair, u0, shocks, cfg)
    return {
        "names": names,
        "delta_u_raw": raw["delta_u"],
        "delta_u_fair_restricted": fair["delta_u"],
        "top_raw": [names[i] for i in raw["top_nodes"]],
        "top_fair": [names[i] for i in fair["top_nodes"]],
        "note": "Restricting illegal device-proxy edges changes who absorbs the shock.",
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--demo", action="store_true")
    p.add_argument("--fairness", action="store_true", help="also run illegal-path edge shrink")
    args = p.parse_args()
    if not args.demo and not args.fairness:
        args.demo = True
    names, adj, u0, shocks = demo_segment_graph()
    out = diffuse(adj, u0, shocks, DiffusionConfig(steps=10, seed=0))
    summary = {
        "nodes": names,
        "delta_u": {names[i]: round(out["delta_u"][i], 4) for i in range(len(names))},
        "top_nodes": [names[i] for i in out["top_nodes"]],
        "final_energy": round(out["energy"][-1], 4),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.fairness:
        print(json.dumps(fairness_path_mask_example(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
