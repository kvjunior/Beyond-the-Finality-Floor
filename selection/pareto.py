"""Cost-latency Pareto frontiers per corridor.

On a corridor, a protocol is *dominated* if another is at least as fast and at
least as cheap, and strictly better on one of the two. The protocols that are
not dominated form the frontier: the menu of rational choices, from which a
cost-minimising SLA policy picks the cheapest point that meets its target.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from ..data import schema
from .sla import DECISION_KEY

FRONTIER_COLUMNS: list[str] = [
    *DECISION_KEY, "protocol", "settlement_class", "latency_s", "cost_usd", "n",
]  # fmt: skip


def pareto_frontier(
    cells: pd.DataFrame,
    protocol_order: Sequence[str],
    latency_quantile: str = "Q2",
    cost_quantile: str = "Q2",
    min_n: int = 1,
) -> pd.DataFrame:
    """Non-dominated protocols of every corridor in ``cells``.

    Only cells with at least ``min_n`` transfers and both coordinates present
    are considered. Among protocols with identical latency and cost the first
    in ``protocol_order`` is kept. Returns one row per frontier point, sorted
    by corridor and then by increasing latency.
    """
    latency = schema.qcol("latency", latency_quantile)
    cost = schema.qcol("cost", cost_quantile)
    usable = cells.loc[
        (cells[schema.N_COL] >= min_n) & cells[latency].notna() & cells[cost].notna()
    ]
    rank = {p: i for i, p in enumerate(protocol_order)}
    rows: list[pd.DataFrame] = []
    for _, corridor in usable.groupby(DECISION_KEY, sort=True):
        order = np.lexsort(
            [
                corridor["protocol"].map(rank).to_numpy(),
                corridor[cost].to_numpy(dtype=float),
                corridor[latency].to_numpy(dtype=float),
            ]
        )
        ordered = corridor.iloc[order]
        # In order of increasing latency, a point is on the frontier exactly
        # when it is strictly cheaper than every point at least as fast.
        costs = ordered[cost].to_numpy(dtype=float)
        best = np.minimum.accumulate(np.concatenate([[np.inf], costs[:-1]]))
        rows.append(ordered.loc[costs < best])
    if not rows:
        return pd.DataFrame(columns=FRONTIER_COLUMNS)
    frontier = pd.concat(rows, ignore_index=True).rename(
        columns={latency: "latency_s", cost: "cost_usd"}
    )
    return frontier[FRONTIER_COLUMNS]
