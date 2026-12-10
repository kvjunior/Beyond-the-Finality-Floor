"""From decisions to outcomes: what was promised and what was delivered.

Selection is evaluated in two separate steps, because conflating them is what
makes an in-sample result look like evidence.

:func:`decide` applies a policy to a cell table and records, per corridor, the
decision and the latency and cost the policy *relied on* -- the quote.

:func:`realise` then looks the chosen protocol up in a cell table and records
the latency and cost that were *measured*. If that is the table the decision
was taken from, the realised values equal the quoted ones and a policy that
only commits to protocols meeting the target cannot be seen to violate it: the
result follows from the policy's definition. If it is a table from a later
window, the comparison is a genuine test of whether the commitment held.

:func:`summarise` reduces the outcomes to coverage, violation rate and cost,
optionally weighted by corridor demand.

Definitions
-----------
A committed corridor is *met* if the realised latency at the SLA quantile is
within the target, *violated* if it exceeds it, and *unobserved* if the chosen
cell cannot be assessed in the evaluation table (absent, too few transfers or
no latency). Then, over corridors and with weights ``w``:

* coverable fraction -- share of corridors on which some selectable protocol
  meets the target, i.e. what any policy could serve;
* served fraction    -- share of corridors committed and met;
* violation rate     -- violated / (met + violated), among committed corridors
  that could be assessed;
* mean cost served   -- mean realised cost over met corridors.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from ..config import Config
from ..data import schema
from . import sla as sla_rules
from .policies import COMMITTED, Policy, build_policy
from .sla import DECISION_KEY, SLA

MET = "met"
VIOLATED = "violated"
UNOBSERVED = "unobserved"

DECISION_COLUMNS: list[str] = [
    "policy", "latency_target_s", *DECISION_KEY, "feasibility", "status", "protocol", "reason",
    "quoted_latency_s", "quoted_median_latency_s", "quoted_cost_usd", "quoted_n",
]  # fmt: skip
OUTCOME_COLUMNS: list[str] = [
    *DECISION_COLUMNS, "realised_latency_s", "realised_cost_usd", "realised_n", "outcome",
]  # fmt: skip

SUMMARY_FIELDS: tuple[str, ...] = (
    "n_corridors", "n_no_evidence", "n_infeasible", "n_feasible",
    "n_committed", "n_met", "n_violated", "n_unobserved",
    "coverable_frac", "served_frac", "violation_rate", "mean_cost_served_usd",
)  # fmt: skip


def decide(cells: pd.DataFrame, sla: SLA, policy: Policy) -> pd.DataFrame:
    """Apply ``policy`` to every corridor of ``cells`` under ``sla``.

    Returns one row per (window, corridor), sorted by that key, in the layout
    of ``DECISION_COLUMNS``. ``feasibility`` is the corridor's policy-independent
    state (:func:`xbridge_qos.selection.sla.corridor_feasibility`); the quoted
    columns describe the chosen protocol and are NaN when none was chosen.
    """
    schema.assert_cell_schema(cells, quantiles=())
    feasibility = sla_rules.corridor_feasibility(cells, sla).set_index(DECISION_KEY)["feasibility"]
    median, cost = schema.qcol("latency", "Q2"), sla.cost_column
    rows: list[dict] = []
    for key, corridor in cells.groupby(DECISION_KEY, sort=True):
        choice = policy.decide(corridor, sla)
        row = {
            "policy": policy.name,
            "latency_target_s": float(sla.latency_target_s),
            **dict(zip(DECISION_KEY, key, strict=True)),
            "feasibility": feasibility.loc[key],
            "status": choice.status,
            "protocol": choice.protocol,
            "reason": choice.reason,
            "quoted_latency_s": np.nan,
            "quoted_median_latency_s": np.nan,
            "quoted_cost_usd": np.nan,
            "quoted_n": np.nan,
        }
        if choice.status == COMMITTED:
            chosen = corridor.loc[corridor["protocol"] == choice.protocol].iloc[0]
            row["quoted_latency_s"] = float(chosen[sla.latency_column])
            row["quoted_median_latency_s"] = float(chosen[median]) if median in chosen else np.nan
            row["quoted_cost_usd"] = float(chosen[cost])
            row["quoted_n"] = float(chosen[schema.N_COL])
        rows.append(row)
    return pd.DataFrame(rows, columns=DECISION_COLUMNS)


def realise(decisions: pd.DataFrame, cells: pd.DataFrame, sla: SLA, min_n: int = 1) -> pd.DataFrame:
    """Attach to each decision what was measured for the chosen protocol.

    ``cells`` is the evaluation table and must hold a single window. The chosen
    protocol of each committed corridor is looked up by (source, destination,
    protocol). ``outcome`` is ``met``, ``violated`` or ``unobserved`` for
    committed corridors and missing otherwise. A chosen cell is assessed only
    if it has at least ``min_n`` transfers in the evaluation table.
    """
    if cells["window"].nunique() > 1:
        raise ValueError("The evaluation table must hold a single window.")
    key = [*schema.CORRIDOR_KEY, "protocol"]
    measured = cells[[*key, schema.N_COL, sla.latency_column, sla.cost_column]].rename(
        columns={
            schema.N_COL: "realised_n",
            sla.latency_column: "realised_latency_s",
            sla.cost_column: "realised_cost_usd",
        }
    )
    out = decisions.merge(measured, on=key, how="left", validate="many_to_one")
    out["realised_n"] = out["realised_n"].astype(float)

    committed = (out["status"] == COMMITTED).to_numpy()
    latency = out["realised_latency_s"].to_numpy(dtype=float)
    assessable = committed & ~np.isnan(latency) & (out["realised_n"].to_numpy() >= min_n)
    outcome = np.full(len(out), None, dtype=object)
    outcome[committed] = UNOBSERVED
    outcome[assessable & (latency <= sla.latency_target_s)] = MET
    outcome[assessable & (latency > sla.latency_target_s)] = VIOLATED
    out["outcome"] = outcome
    # Realised values are reported only where they were assessed.
    for column in ("realised_latency_s", "realised_cost_usd", "realised_n"):
        out[column] = out[column].where(assessable)
    return out[OUTCOME_COLUMNS]


def summarise(outcomes: pd.DataFrame, weights: pd.Series | None = None) -> dict[str, float]:
    """Coverage, violation rate and cost of one policy at one target.

    ``weights`` maps a corridor ``(src, dst)`` to its demand weight. Corridors
    it does not cover, or covers with NaN, are left out entirely, so a weighted
    summary speaks only for the corridors whose demand is known. Without
    weights every corridor counts once. Counts (``n_*``) are unweighted numbers
    of the corridors included.
    """
    if weights is None:
        w = np.ones(len(outcomes))
    else:
        pairs = pd.MultiIndex.from_frame(outcomes[schema.CORRIDOR_KEY])
        w = weights.reindex(pairs).to_numpy(dtype=float)
    included = ~np.isnan(w)
    frame, w = outcomes.loc[included], w[included]
    if (w < 0).any():
        raise ValueError("Corridor weights must be non-negative.")

    feasibility = frame["feasibility"].to_numpy(dtype=object)
    outcome = frame["outcome"].to_numpy(dtype=object)
    committed = (frame["status"] == COMMITTED).to_numpy()
    met, violated = outcome == MET, outcome == VIOLATED
    cost = frame["realised_cost_usd"].to_numpy(dtype=float)
    total = w.sum()

    def share(mask: np.ndarray, of: float) -> float:
        return float((w * mask).sum() / of) if of > 0 else float("nan")

    assessed = (w * (met | violated)).sum()
    paid = met & ~np.isnan(cost)
    paid_weight = (w * paid).sum()
    return {
        "n_corridors": int(len(frame)),
        "n_no_evidence": int((feasibility == sla_rules.NO_EVIDENCE).sum()),
        "n_infeasible": int((feasibility == sla_rules.INFEASIBLE).sum()),
        "n_feasible": int((feasibility == sla_rules.FEASIBLE).sum()),
        "n_committed": int(committed.sum()),
        "n_met": int(met.sum()),
        "n_violated": int(violated.sum()),
        "n_unobserved": int((outcome == UNOBSERVED).sum()),
        "coverable_frac": share(feasibility == sla_rules.FEASIBLE, total),
        "served_frac": share(met, total),
        "violation_rate": share(violated, assessed),
        "mean_cost_served_usd": (
            float((w * np.where(paid, cost, 0.0)).sum() / paid_weight)
            if paid_weight > 0
            else float("nan")
        ),
    }


def evaluate(
    cells: pd.DataFrame,
    sla: SLA,
    policy: Policy,
    evaluation_cells: pd.DataFrame | None = None,
    evaluation_min_n: int = 1,
) -> pd.DataFrame:
    """Decide on ``cells`` and realise on ``evaluation_cells`` (default: the same)."""
    decisions = decide(cells, sla, policy)
    target = cells if evaluation_cells is None else evaluation_cells
    return realise(decisions, target, sla, min_n=evaluation_min_n)


def sweep(
    cells: pd.DataFrame,
    cfg: Config,
    policies: Iterable[str],
    targets_s: Iterable[float] | None = None,
    weightings: Mapping[str, pd.Series | None] | None = None,
    evaluation_cells: pd.DataFrame | None = None,
    quantile: str | None = None,
    min_n: int | None = None,
    evaluation_min_n: int = 1,
) -> pd.DataFrame:
    """Summaries for every policy, latency target and weighting.

    ``weightings`` maps a label to corridor weights (``None`` for unweighted);
    the default is ``{"unweighted": None}``. Returns a tidy table with one row
    per (latency target, policy, weighting) and the fields of
    ``SUMMARY_FIELDS``.
    """
    targets = cfg.selection.sla_latency_grid_s if targets_s is None else tuple(targets_s)
    weightings = {"unweighted": None} if weightings is None else dict(weightings)
    built = [build_policy(name, cfg) for name in policies]
    rows: list[dict] = []
    for target in targets:
        sla = SLA.from_config(cfg, target, quantile=quantile, min_n=min_n)
        for policy in built:
            outcomes = evaluate(cells, sla, policy, evaluation_cells, evaluation_min_n)
            for label, weights in weightings.items():
                rows.append(
                    {
                        "latency_target_s": float(target),
                        "policy": policy.name,
                        "weighting": label,
                        **summarise(outcomes, weights),
                    }
                )
    return pd.DataFrame(rows, columns=["latency_target_s", "policy", "weighting", *SUMMARY_FIELDS])
