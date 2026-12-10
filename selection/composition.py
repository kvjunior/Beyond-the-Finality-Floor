"""Two-hop composition: reaching a destination through an intermediate chain.

When no single protocol serves a corridor ``s -> d`` within a target, a
transfer can be routed ``s -> v -> d`` through an intermediate chain ``v``,
using one protocol per leg. The second leg starts when the first has
delivered, so end-to-end latency and cost are the sums over the two legs, and
each leg pays the finality floor of its own source chain.

What can be guaranteed about a sum
----------------------------------
A quantile of a sum is *not* the sum of the quantiles, and the dependence
between the two legs is unknown. A bound that holds under any dependence
follows from the union bound: if each leg exceeds its ``p``-quantile with
probability at most ``1 - p``, the sum exceeds the sum of those quantiles with
probability at most ``2 (1 - p)``. Hence

    sum of the legs' p-quantiles  >=  the (1 - 2 (1 - p))-quantile of the sum,

and in general, for ``k`` legs, level ``1 - k (1 - p)``. To guarantee an
end-to-end quantile ``q`` each leg must therefore be taken at level
``1 - (1 - q) / k``: an end-to-end upper-quartile guarantee over two hops
needs the legs' 87.5th percentiles. With quartiles only, summing the legs'
upper quartiles guarantees the end-to-end *median*. Both facts are exposed
here (:func:`guaranteed_level`, :func:`required_leg_level`) so that a result
is never reported at a level the data cannot support.

Complexity
----------
With ``m`` chains and at most ``P`` protocols per corridor, a corridor has at
most ``(m - 2) P^2`` two-hop routes, so evaluating every corridor costs
``O(m^3 P^2)`` and is done here by one relational join. For routes of
unbounded length the problem is a resource-constrained shortest path (minimise
cost subject to a latency budget), which is NP-hard in general and admits the
standard pseudo-polynomial label-setting algorithm; two hops suffice for the
corridor sets studied.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from ..data import schema
from .sla import DECISION_KEY, SLA

ROUTE_COLUMNS: list[str] = [
    *DECISION_KEY, "via", "protocol_1", "protocol_2",
    "latency_bound_s", "cost_usd", "n_min",
]  # fmt: skip


def guaranteed_level(leg_level: float, hops: int = 2) -> float:
    """End-to-end quantile level bounded by the sum of the legs' quantiles.

    May be zero or negative, in which case the sum bounds nothing useful.
    """
    if not 0.0 < leg_level < 1.0:
        raise ValueError(f"leg_level must lie in (0, 1), got {leg_level!r}.")
    if hops < 1:
        raise ValueError("hops must be at least 1.")
    return 1.0 - hops * (1.0 - leg_level)


def required_leg_level(end_to_end_level: float, hops: int = 2) -> float:
    """Quantile level each leg must be taken at to guarantee an end-to-end level."""
    if not 0.0 < end_to_end_level < 1.0:
        raise ValueError(f"end_to_end_level must lie in (0, 1), got {end_to_end_level!r}.")
    if hops < 1:
        raise ValueError("hops must be at least 1.")
    return 1.0 - (1.0 - end_to_end_level) / hops


def two_hop_routes(cells: pd.DataFrame, sla: SLA) -> pd.DataFrame:
    """Every two-hop route ``s -> v -> d`` built from selectable legs.

    A leg is a selectable cell under ``sla``; its latency is taken at the SLA
    quantile and its cost at the SLA's cost quantile. Routes are formed within
    a window, with ``v`` different from both endpoints. ``latency_bound_s`` is
    the sum of the two leg latencies, which bounds the end-to-end latency at
    level ``guaranteed_level(level of the SLA quantile)``; ``n_min`` is the
    smaller of the two legs' sample counts. All routes are returned, whether or
    not they meet the target.
    """
    legs = cells.loc[
        sla.selectable(cells),
        ["window", "src", "dst", "protocol", schema.N_COL, sla.latency_column, sla.cost_column],
    ].rename(columns={sla.latency_column: "latency", sla.cost_column: "cost"})
    first = legs.rename(
        columns={
            "dst": "via", "protocol": "protocol_1", schema.N_COL: "n_1",
            "latency": "latency_1", "cost": "cost_1",
        }
    )  # fmt: skip
    second = legs.rename(
        columns={
            "src": "via", "protocol": "protocol_2", schema.N_COL: "n_2",
            "latency": "latency_2", "cost": "cost_2",
        }
    )  # fmt: skip
    routes = first.merge(second, on=["window", "via"])
    routes = routes.loc[routes["src"] != routes["dst"]]
    routes = routes.assign(
        latency_bound_s=routes["latency_1"] + routes["latency_2"],
        cost_usd=routes["cost_1"] + routes["cost_2"],
        n_min=np.minimum(routes["n_1"], routes["n_2"]),
    )
    order = [*DECISION_KEY, "via", "protocol_1", "protocol_2"]
    return routes.sort_values(order, kind="mergesort").reset_index(drop=True)[ROUTE_COLUMNS]


def best_two_hop(routes: pd.DataFrame, sla: SLA, protocol_order: Sequence[str]) -> pd.DataFrame:
    """Per corridor, the cheapest two-hop route whose latency bound meets the target.

    Ties are broken by the lower latency bound, then by the intermediate chain
    and the canonical order of the two protocols, so the result is
    deterministic. Corridors with no qualifying route are absent.
    """
    rank = {p: i for i, p in enumerate(protocol_order)}
    feasible = routes.loc[routes["latency_bound_s"] <= sla.latency_target_s].copy()
    feasible["_r1"] = feasible["protocol_1"].map(rank)
    feasible["_r2"] = feasible["protocol_2"].map(rank)
    feasible = feasible.sort_values(
        [*DECISION_KEY, "cost_usd", "latency_bound_s", "via", "_r1", "_r2"], kind="mergesort"
    )
    best = feasible.drop_duplicates(DECISION_KEY, keep="first")
    return best.reset_index(drop=True)[ROUTE_COLUMNS]
