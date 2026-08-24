"""QoS-aware bridge selection and SLA provisioning (the management core).

This module turns the measured QoS matrix into operational decisions: given a
corridor and a service-level agreement, which bridge protocol should carry the
transfer -- or is the SLA *infeasible* on that corridor? It also aggregates
those per-corridor decisions into demand-weighted SLA-coverage curves, the
headline management result of the paper.

Design choices that keep the comparison honest
-----------------------------------------------
* **An SLA is a tail guarantee.** A latency target ``T`` is checked against the
  upper quartile (``sla_quantile``, default Q3), i.e. "at least ~75% of
  transfers arrive within ``T``". This is where cross-chain risk concentrates:
  intent bridges deliver most transfers in seconds but shift finality-scale
  settlement onto solvers, so their rare slow or failed transfers arise from
  solver-liquidity exhaustion in the availability tail (Augusto et al. 2026) --
  precisely what a median-based rule is blind to. Checking the *median* instead
  is therefore a distinct, deliberately weaker policy (``MedianOnlyMinCost``),
  included to show that a tail-blind rule looks cheaper yet violates the SLA at
  the tail.
* **Every policy sees the same feasible set.** A protocol is *selectable* on a
  corridor only if it has enough underlying samples (``min_n``) and complete
  QoS (latency and cost present at the relevant quantiles). No policy may pick a
  bridge the data cannot support, so differences between policies come from
  their objective, not from information asymmetry.
* **Cost is the objective; latency (and optionally cost) is the constraint.**
  The proposed policy minimises typical cost (``cost_objective_quantile``,
  default Q2) subject to the tail-latency SLA and an optional tail-cost budget.
* **INFEASIBLE is a result, not an error.** When no selectable protocol meets
  the SLA, the corridor is reported infeasible -- a provisioning-gap finding in
  its own right.

FALM as an optional plug-in
---------------------------
Selection reads latency/cost from whatever QoS frame it is given. To evaluate
*model-driven* selection (e.g. choosing on corridors held out from FALM), a
caller overrides the latency columns with FALM predictions via
:func:`override_latency` and passes the result in. This module therefore has no
dependency on :mod:`xbridge_qos.falm`.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from . import config

CORRIDOR_KEYS = ["route", "direction"]

# Sentinel protocol value meaning "no protocol chosen" (SLA infeasible or no
# selectable bridge on the corridor).
INFEASIBLE: None = None


# ---------------------------------------------------------------------------
# SLA specification and a single decision
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SLA:
    """A service-level agreement for a cross-chain transfer.

    Attributes
    ----------
    latency_target_s:
        Deadline in seconds. Satisfied by a protocol iff its latency at
        ``sla_quantile`` is <= this value.
    cost_budget_usd:
        Optional maximum cost. When set, a protocol satisfies the budget iff its
        cost at ``sla_quantile`` (the conservative tail cost) is <= this value.
    sla_quantile:
        Quantile at which constraints are checked (Q3 = a conservative tail).
    cost_objective_quantile:
        Quantile of cost minimised by cost-minimising policies (Q2 = typical
        cost paid by a user).
    min_n:
        Minimum underlying sample count for a (corridor, protocol) cell to be
        selectable.
    """

    latency_target_s: float
    cost_budget_usd: float | None = None
    sla_quantile: str = config.EXPERIMENT.sla_quantile
    cost_objective_quantile: str = "Q2"
    min_n: int = config.EXPERIMENT.min_n_for_selection

    def __post_init__(self) -> None:
        for q in (self.sla_quantile, self.cost_objective_quantile):
            if q not in config.QUANTILE_TARGETS:
                raise ValueError(f"quantile {q!r} not in {config.QUANTILE_TARGETS}")
        if self.latency_target_s < 0:
            raise ValueError("latency_target_s must be non-negative")
        if self.cost_budget_usd is not None and self.cost_budget_usd < 0:
            raise ValueError("cost_budget_usd must be non-negative when set")


@dataclass
class Selection:
    """The outcome of applying one policy to one corridor."""

    route: str
    direction: str
    policy: str
    protocol: str | None
    reason: str
    # QoS snapshot of the chosen protocol (NaN when none chosen). Both the
    # median and the tail are stored so any metric -- including tail-violation
    # of a choice a policy made on the median -- can be evaluated honestly.
    median_latency_s: float = float("nan")
    tail_latency_s: float = float("nan")
    median_cost_usd: float = float("nan")
    tail_cost_usd: float = float("nan")
    n: float = float("nan")
    meets_sla: bool = False

    @property
    def committed(self) -> bool:
        return self.protocol is not None


# ---------------------------------------------------------------------------
# Feasibility predicates
# ---------------------------------------------------------------------------
def selectable(cells: pd.DataFrame, sla: SLA) -> pd.Series:
    """Boolean mask over ``cells``: sufficient samples and complete QoS.

    A protocol must have at least ``min_n`` samples and a defined latency (at
    the SLA quantile) and cost (at the objective quantile); with a budget it
    must also have a defined tail cost. Cells failing this cannot be provisioned
    and are invisible to every policy.
    """
    ok = cells["n"] >= sla.min_n
    ok &= cells[f"latency_{sla.sla_quantile}"].notna()
    ok &= cells[f"cost_{sla.cost_objective_quantile}"].notna()
    if sla.cost_budget_usd is not None:
        ok &= cells[f"cost_{sla.sla_quantile}"].notna()
    return ok


def sla_feasible(cells: pd.DataFrame, sla: SLA) -> pd.Series:
    """Selectable protocols that also meet the tail-latency SLA and any budget."""
    ok = selectable(cells, sla)
    ok &= cells[f"latency_{sla.sla_quantile}"] <= sla.latency_target_s
    if sla.cost_budget_usd is not None:
        ok &= cells[f"cost_{sla.sla_quantile}"] <= sla.cost_budget_usd
    return ok


# ---------------------------------------------------------------------------
# Pareto frontier
# ---------------------------------------------------------------------------
def pareto_frontier(
    cells: pd.DataFrame,
    latency_quantile: str = "Q2",
    cost_quantile: str = "Q2",
    require_complete: bool = True,
) -> pd.DataFrame:
    """Return the cost-latency non-dominated protocols on a single corridor.

    A protocol is Pareto-optimal if no other available protocol is both no
    slower and no more expensive (with at least one strictly better). The
    frontier is the menu of rational choices; a cost-minimising SLA policy picks
    its cheapest feasible point.

    Protocols missing either coordinate are dropped when ``require_complete``.
    Ties (identical latency and cost) keep the first protocol in config order.
    """
    lat_col, cost_col = f"latency_{latency_quantile}", f"cost_{cost_quantile}"
    sub = cells[["protocol", lat_col, cost_col]].copy()
    if require_complete:
        sub = sub.dropna(subset=[lat_col, cost_col])
    if sub.empty:
        return sub.assign(on_frontier=pd.Series(dtype=bool))

    order = {p: i for i, p in enumerate(config.PROTOCOLS)}
    sub = sub.sort_values(
        by=[lat_col, cost_col, "protocol"],
        key=lambda s: s.map(order) if s.name == "protocol" else s,
        kind="mergesort",
    ).reset_index(drop=True)

    # Sorted by increasing latency, a point is non-dominated iff its cost is
    # strictly below the best (lowest) cost seen among all faster-or-equal points.
    costs = sub[cost_col].to_numpy(dtype=float)
    on_frontier = np.zeros(len(sub), dtype=bool)
    best_cost = np.inf
    for i in range(len(sub)):
        if costs[i] < best_cost - 1e-12:
            on_frontier[i] = True
            best_cost = costs[i]
    sub["on_frontier"] = on_frontier
    return sub[sub["on_frontier"]].reset_index(drop=True)


def frontier_table(
    qos: pd.DataFrame,
    latency_quantile: str = "Q2",
    cost_quantile: str = "Q2",
) -> pd.DataFrame:
    """Pareto frontier for every corridor, tagged with corridor keys."""
    out = []
    for (route, direction), cells in qos.groupby(CORRIDOR_KEYS):
        fr = pareto_frontier(cells, latency_quantile, cost_quantile)
        fr.insert(0, "direction", direction)
        fr.insert(0, "route", route)
        out.append(fr)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# ---------------------------------------------------------------------------
# Selection policies (one interface, fair comparison)
# ---------------------------------------------------------------------------
def _argmin_protocol(sub: pd.DataFrame, by: Sequence[str]) -> str:
    """Deterministic arg-min over rows by the given columns, then config order."""
    order = {p: i for i, p in enumerate(config.PROTOCOLS)}
    ranked = sub.assign(_ord=sub["protocol"].map(order)).sort_values(
        by=list(by) + ["_ord"], kind="mergesort"
    )
    return str(ranked.iloc[0]["protocol"])


def _stable_seed(*parts: object) -> int:
    """A process-independent 64-bit seed derived from the given parts.

    Python's built-in ``hash`` of a string is randomised per process
    (PYTHONHASHSEED), which would make a hash-seeded random policy irreproducible
    across runs. Deriving the seed from a SHA-256 digest instead keeps random
    baselines reproducible from one session to the next.
    """
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "little")


class SelectionPolicy(ABC):
    """Base class: choose a protocol for a corridor, or return ``INFEASIBLE``."""

    name: str = "policy"

    @abstractmethod
    def choose(self, cells: pd.DataFrame, sla: SLA) -> tuple[str | None, str]:
        """Return (protocol or None, human-readable reason)."""


class SlaAwareMinCost(SelectionPolicy):
    """Proposed policy: cheapest protocol that meets the tail-latency SLA."""

    name = "sla_aware_min_cost"

    def choose(self, cells, sla):
        feas = cells[sla_feasible(cells, sla)]
        if feas.empty:
            return INFEASIBLE, "no selectable protocol meets the tail-latency SLA"
        p = _argmin_protocol(
            feas, by=[f"cost_{sla.cost_objective_quantile}", f"latency_{sla.sla_quantile}"]
        )
        return p, "cheapest protocol meeting tail SLA"


class MedianOnlyMinCost(SelectionPolicy):
    """Tail-blind baseline: like the proposed policy but checks the median.

    Commits to the cheapest protocol whose *median* latency meets ``T``; because
    it ignores the tail, it may commit choices whose Q3 exceeds ``T`` -- these
    surface as tail violations in evaluation.
    """

    name = "median_only_min_cost"

    def choose(self, cells, sla):
        ok = selectable(cells, sla) & (cells["latency_Q2"] <= sla.latency_target_s)
        if sla.cost_budget_usd is not None:
            ok &= cells["cost_Q2"] <= sla.cost_budget_usd
        feas = cells[ok]
        if feas.empty:
            return INFEASIBLE, "no selectable protocol meets the median-latency target"
        p = _argmin_protocol(feas, by=["cost_Q2", "latency_Q2"])
        return p, "cheapest protocol meeting median (tail-blind)"


class AlwaysCheapest(SelectionPolicy):
    """Baseline: cheapest selectable protocol, latency ignored."""

    name = "always_cheapest"

    def choose(self, cells, sla):
        feas = cells[selectable(cells, sla)]
        if feas.empty:
            return INFEASIBLE, "no selectable protocol on corridor"
        return _argmin_protocol(feas, by=[f"cost_{sla.cost_objective_quantile}"]), "cheapest overall"


class AlwaysFastest(SelectionPolicy):
    """Baseline: fastest selectable protocol (min tail latency), cost ignored."""

    name = "always_fastest"

    def choose(self, cells, sla):
        feas = cells[selectable(cells, sla)]
        if feas.empty:
            return INFEASIBLE, "no selectable protocol on corridor"
        return _argmin_protocol(feas, by=[f"latency_{sla.sla_quantile}"]), "fastest overall"


class SingleProtocol(SelectionPolicy):
    """Baseline: always use one fixed protocol when it is selectable."""

    def __init__(self, protocol: str):
        if protocol not in config.PROTOCOLS:
            raise ValueError(f"unknown protocol {protocol!r}")
        self.protocol = protocol
        self.name = f"single_{protocol}"

    def choose(self, cells, sla):
        row = cells[cells["protocol"] == self.protocol]
        if row.empty or not bool(selectable(row, sla).iloc[0]):
            return INFEASIBLE, f"{self.protocol} unavailable or under-sampled on corridor"
        return self.protocol, f"fixed protocol {self.protocol}"


class RandomChoice(SelectionPolicy):
    """Baseline: a fixed random selectable protocol per corridor.

    The choice is seeded per corridor from ``seed`` so it is reproducible and
    independent of evaluation order.
    """

    name = "random"

    def __init__(self, seed: int = config.EXPERIMENT.random_seed):
        self.seed = seed

    def choose(self, cells, sla):
        feas = cells[selectable(cells, sla)]
        if feas.empty:
            return INFEASIBLE, "no selectable protocol on corridor"
        route = str(feas.iloc[0]["route"])
        direction = str(feas.iloc[0]["direction"])
        rng = np.random.default_rng(_stable_seed(self.seed, route, direction))
        protocols = sorted(feas["protocol"].tolist())  # sort for determinism
        return str(rng.choice(protocols)), "uniform random selectable"


def default_policies(seed: int = config.EXPERIMENT.random_seed) -> dict[str, SelectionPolicy]:
    """The standard comparison set used throughout the paper."""
    policies: list[SelectionPolicy] = [
        SlaAwareMinCost(),
        MedianOnlyMinCost(),
        AlwaysCheapest(),
        AlwaysFastest(),
        SingleProtocol("across"),
        RandomChoice(seed=seed),
    ]
    return {p.name: p for p in policies}


# ---------------------------------------------------------------------------
# Applying a policy
# ---------------------------------------------------------------------------
def _make_selection(cells: pd.DataFrame, sla: SLA, policy: SelectionPolicy) -> Selection:
    route = str(cells.iloc[0]["route"])
    direction = str(cells.iloc[0]["direction"])
    protocol, reason = policy.choose(cells, sla)
    sel = Selection(route=route, direction=direction, policy=policy.name,
                    protocol=protocol, reason=reason)
    if protocol is not None:
        row = cells[cells["protocol"] == protocol].iloc[0]
        sel.median_latency_s = float(row["latency_Q2"])
        sel.tail_latency_s = float(row[f"latency_{sla.sla_quantile}"])
        sel.median_cost_usd = float(row["cost_Q2"]) if pd.notna(row["cost_Q2"]) else float("nan")
        sel.tail_cost_usd = (
            float(row[f"cost_{sla.sla_quantile}"])
            if pd.notna(row[f"cost_{sla.sla_quantile}"]) else float("nan")
        )
        sel.n = float(row["n"])
        # meets_sla is recomputed from the *tail* even for a choice a policy made
        # on the median, so a tail-blind commitment whose Q3 exceeds T is counted
        # as a violation rather than being hidden.
        meets = sel.tail_latency_s <= sla.latency_target_s
        if sla.cost_budget_usd is not None:
            meets = meets and (sel.tail_cost_usd <= sla.cost_budget_usd)
        sel.meets_sla = bool(meets)
    return sel


def select(cells: pd.DataFrame, sla: SLA, policy: SelectionPolicy) -> Selection:
    """Apply ``policy`` to a single corridor's protocol rows."""
    return _make_selection(cells, sla, policy)


def select_all(qos: pd.DataFrame, sla: SLA, policy: SelectionPolicy) -> pd.DataFrame:
    """Apply ``policy`` to every corridor; return one row per corridor."""
    records = []
    for _, cells in qos.groupby(CORRIDOR_KEYS):
        s = _make_selection(cells, sla, policy)
        records.append(
            {
                "route": s.route, "direction": s.direction, "policy": s.policy,
                "protocol": s.protocol, "committed": s.committed, "meets_sla": s.meets_sla,
                "median_latency_s": s.median_latency_s, "tail_latency_s": s.tail_latency_s,
                "median_cost_usd": s.median_cost_usd, "tail_cost_usd": s.tail_cost_usd,
                "n": s.n, "reason": s.reason,
            }
        )
    return pd.DataFrame.from_records(records)


# ---------------------------------------------------------------------------
# Coverage (the headline management result)
# ---------------------------------------------------------------------------
def corridors(qos: pd.DataFrame) -> pd.DataFrame:
    """Unique corridors with their source/destination chains."""
    return qos[CORRIDOR_KEYS + ["src", "dst"]].drop_duplicates().reset_index(drop=True)


def coverable(qos: pd.DataFrame, sla: SLA) -> pd.DataFrame:
    """Per-corridor oracle: does any selectable protocol meet the SLA?

    Returns the corridor table with a boolean ``coverable`` column -- the
    ceiling that the SLA-aware policy attains.
    """
    feas = sla_feasible(qos, sla)
    hit = (
        qos[feas].groupby(CORRIDOR_KEYS).size().rename("n_feasible")
        if feas.any() else pd.Series(dtype=int, name="n_feasible")
    )
    base = corridors(qos).set_index(CORRIDOR_KEYS)
    base["coverable"] = base.index.map(lambda k: hit.get(k, 0) > 0)
    return base.reset_index()


def _weighted_fraction(mask: np.ndarray, weight: np.ndarray) -> float:
    denom = weight.sum()
    return float((weight * mask).sum() / denom) if denom > 0 else float("nan")


def _aggregate_selection(
    sel: pd.DataFrame,
    coverable_col: pd.Series,
    weight: np.ndarray,
) -> dict:
    committed = sel["committed"].to_numpy()
    meets = sel["meets_sla"].to_numpy()
    cost = sel["median_cost_usd"].to_numpy(dtype=float)
    cov = coverable_col.to_numpy()

    served_frac = _weighted_fraction(meets, weight)
    coverable_frac = _weighted_fraction(cov, weight)
    # Violation rate is conditional on having committed a choice.
    comm_w = weight * committed
    viol = committed & (~meets)
    violation_rate = (
        float((weight * viol).sum() / comm_w.sum()) if comm_w.sum() > 0 else float("nan")
    )
    # Mean (typical, i.e. median-quantile) cost over the served (within-SLA)
    # corridors, demand-weighted.
    served_mask = meets & np.isfinite(cost)
    served_w = weight * served_mask
    mean_cost = (
        float((served_w * np.where(served_mask, cost, 0.0)).sum() / served_w.sum())
        if served_w.sum() > 0 else float("nan")
    )
    return {
        "coverable_frac": coverable_frac,
        "served_frac": served_frac,
        "violation_rate": violation_rate,
        "mean_cost_served_usd": mean_cost,
        "n_corridors": int(len(sel)),
        "n_committed": int(committed.sum()),
        "n_served": int(meets.sum()),
    }


def sla_coverage(
    qos: pd.DataFrame,
    policies: Mapping[str, SelectionPolicy] | None = None,
    latency_grid_s: Sequence[float] = config.EXPERIMENT.sla_latency_grid_s,
    demand_weights: pd.DataFrame | None = None,
    cost_budget_usd: float | None = None,
    sla_quantile: str = config.EXPERIMENT.sla_quantile,
    min_n: int = config.EXPERIMENT.min_n_for_selection,
) -> pd.DataFrame:
    """Sweep the latency SLA target and summarise each policy's coverage.

    Returns a tidy long table with one row per
    (latency_target_s, policy, weighting), where ``weighting`` is "unweighted"
    over all corridors and, when ``demand_weights`` is provided, "demand" over
    the demand-covered corridors (weighted by corridor demand -- realised
    cross-chain volume, per :func:`data.corridor_demand_weights`).
    ``coverable_frac`` is the policy-independent ceiling at each target.
    """
    policies = policies or default_policies()
    corr = corridors(qos).set_index(CORRIDOR_KEYS)

    # Prepare weighting vectors aligned to the corridor order used by select_all
    # (groupby sorts by the keys, so we align everything to that sorted order).
    corr_sorted = corr.sort_index()
    unit_weight = np.ones(len(corr_sorted), dtype=float)

    demand_series = None
    if demand_weights is not None:
        dw = demand_weights.set_index(CORRIDOR_KEYS)["demand_weight"]
        demand_series = corr_sorted.index.map(lambda k: dw.get(k, np.nan)).to_numpy(dtype=float)

    rows = []
    for target in latency_grid_s:
        sla = SLA(latency_target_s=float(target), cost_budget_usd=cost_budget_usd,
                  sla_quantile=sla_quantile, min_n=min_n)
        cov = coverable(qos, sla).set_index(CORRIDOR_KEYS).sort_index()["coverable"]
        for name, policy in policies.items():
            sel = select_all(qos, sla, policy)
            sel = sel.set_index(CORRIDOR_KEYS).sort_index().reset_index()
            cov_aligned = cov.reindex(
                pd.MultiIndex.from_frame(sel[CORRIDOR_KEYS])
            ).fillna(False)

            # unweighted
            agg = _aggregate_selection(sel, cov_aligned, unit_weight)
            rows.append({"latency_target_s": float(target), "policy": name,
                         "weighting": "unweighted", **agg})

            # demand-weighted (covered corridors only: NaN weights -> 0)
            if demand_series is not None:
                w = np.nan_to_num(demand_series, nan=0.0)
                aggd = _aggregate_selection(sel, cov_aligned, w)
                aggd["n_corridors"] = int(np.isfinite(demand_series).sum())
                rows.append({"latency_target_s": float(target), "policy": name,
                             "weighting": "demand", **aggd})

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# FALM plug-in helper (optional; keeps this module falm-independent)
# ---------------------------------------------------------------------------
def override_latency(
    qos: pd.DataFrame,
    predictions: Mapping[str, Sequence[float]],
) -> pd.DataFrame:
    """Return a copy of ``qos`` with latency quantile columns replaced.

    ``predictions`` maps a quantile name (e.g. "Q2", "Q3") to an array aligned
    row-for-row with ``qos``. Used by the evaluation harness to drive selection
    from FALM predictions instead of measured quantiles, so that model-based
    provisioning can be scored on held-out corridors. Cost columns are left
    untouched (FALM models latency only).
    """
    out = qos.copy()
    for quantile, values in predictions.items():
        col = f"latency_{quantile}"
        if col not in out.columns:
            raise KeyError(f"{col} not a column of qos")
        vals = np.asarray(values, dtype=float)
        if len(vals) != len(out):
            raise ValueError(f"predictions[{quantile!r}] length {len(vals)} != {len(out)} rows")
        out[col] = vals
    return out
