"""E07, E10, E13 and E14: selection, its cost advantage, what-ifs and composition."""

from __future__ import annotations

import pandas as pd

from ..data import schema
from ..selection import composition, coverage, policies, scenarios
from ..selection import sla as rules
from ..selection.pareto import pareto_frontier
from ..selection.sla import SLA
from ..stats import paired
from .base import Context, Tables, with_keys

PROPOSED = "sla_aware_min_cost"
MATCHED_FASTEST = "always_fastest_abstain"
# Models used to predict latency under a counterfactual floor. The proposed
# model moves hard-finality latency only; the free-weight variant also moves
# bonded-relayer latency by its fitted coefficient. Reporting both brackets the
# answer, since how relayers would react to a new floor is not known.
SCENARIO_MODELS: tuple[str, ...] = ("falm", "falm_free_weight", "falm_v1")
SINGLE_SLOT_SECONDS = 12.0


def selection_in_sample(ctx: Context) -> Tables:
    """E07 -- selection on the table it is decided from.

    ``corridor_states`` is policy-independent: per target, how many corridors
    lack evidence, are infeasible, or are feasible. ``policies_submitted``
    compares the policies as in the submitted manuscript (baselines commit
    regardless); ``policies_matched`` lets target-blind baselines abstain when
    the proposed policy does. Both are given for every available weighting.
    ``decisions`` lists what the proposed policy decides on each corridor at
    each target, and ``pareto`` the cost-latency frontiers.

    The proposed policy's zero violation rate in these tables follows from its
    definition; it is evidence only when evaluated on other data.
    """
    cfg, cells = ctx.cfg, ctx.cells
    weightings = ctx.weightings()
    state_rows, decision_tables = [], []
    proposed = policies.build_policy(PROPOSED, cfg)
    for target in cfg.selection.sla_latency_grid_s:
        sla = SLA.from_config(cfg, target)
        counts = rules.corridor_feasibility(cells, sla)["feasibility"].value_counts()
        state_rows.append(
            {
                "latency_target_s": target,
                **{s: int(counts.get(s, 0)) for s in rules.FEASIBILITY_STATES},
            }
        )
        decision_tables.append(coverage.evaluate(cells, sla, proposed))
    return {
        "corridor_states": pd.DataFrame(state_rows),
        "policies_submitted": coverage.sweep(
            cells, cfg, policies.SUBMITTED_POLICIES, weightings=weightings
        ),
        "policies_matched": coverage.sweep(
            cells, cfg, policies.MATCHED_POLICIES, weightings=weightings
        ),
        "decisions": pd.concat(decision_tables, ignore_index=True),
        "pareto": pareto_frontier(cells, cfg.protocol_order, min_n=cfg.selection.min_n_select),
        "pareto_all_cells": pareto_frontier(cells, cfg.protocol_order, min_n=1),
    }


def cost_significance(ctx: Context) -> Tables:
    """E10 -- is the proposed policy cheaper where a matched baseline also serves?

    Paired by corridor, at every target, against always-fastest with matched
    abstention (identical coverage, so cost is the only difference). Reports
    how many corridors differ at all, robust effect sizes and two tests.
    """
    cfg, cells = ctx.cfg, ctx.cells
    ours, theirs = policies.build_policy(PROPOSED, cfg), policies.build_policy(MATCHED_FASTEST, cfg)
    rows, difference_tables = [], []
    for target in cfg.selection.sla_latency_grid_s:
        sla = SLA.from_config(cfg, target)
        a, b = coverage.evaluate(cells, sla, ours), coverage.evaluate(cells, sla, theirs)
        rows.append(
            {
                "latency_target_s": target,
                "a": PROPOSED,
                "b": MATCHED_FASTEST,
                **paired.compare_costs(a, b),
            }
        )
        difference_tables.append(
            with_keys(paired.paired_differences(a, b), latency_target_s=target)
        )
    return {
        "paired_cost": pd.DataFrame(rows),
        "differences": pd.concat(difference_tables, ignore_index=True),
    }


def _coverable(ctx: Context, table: pd.DataFrame, target: float) -> dict[str, float]:
    """Coverable fraction of the run's corridors under each weighting."""
    feasible = rules.corridor_feasibility(table, SLA.from_config(ctx.cfg, target))
    return {
        label: scenarios.coverable_fraction(ctx.cells, feasible, weights)
        for label, weights in ctx.weightings().items()
    }


def what_if(ctx: Context) -> Tables:
    """E13 -- faster finality, and the loss of a protocol or a settlement class.

    ``single_slot_finality`` compares, for each scenario model, the model's own
    rendering of the status quo with its prediction when the Ethereum domain
    finalises in one 12 s slot; only the difference between the two arms of one
    model is meaningful. Coverage and the mean cost of the proposed policy's
    served set are reported, because faster finality can change which protocol
    is cheapest without changing whether a corridor can be served.

    ``outage`` removes one protocol, or one whole settlement class, from the
    measured cells and recomputes what can be covered.
    """
    cfg, cells = ctx.cfg, ctx.cells
    quantiles = (cfg.selection.sla_quantile, "Q2")
    faster = ctx.registry.with_nominal_floor("ethereum", SINGLE_SLOT_SECONDS)
    proposed = policies.build_policy(PROPOSED, cfg)

    floor_rows = []
    for model in SCENARIO_MODELS:
        arms = {
            "status_quo": scenarios.predicted_cells(cells, cfg, model, quantiles, ctx.registry),
            "single_slot_finality": scenarios.predicted_cells(
                cells, cfg, model, quantiles, ctx.registry, scenario=faster
            ),
        }
        for scenario, table in arms.items():
            for target in cfg.selection.sla_latency_grid_s:
                sla = SLA.from_config(cfg, target)
                outcomes = coverage.evaluate(table, sla, proposed)
                chosen = outcomes["protocol"].map(cfg.settlement_class_of, na_action="ignore")
                for label, value in _coverable(ctx, table, target).items():
                    weights = ctx.weightings()[label]
                    floor_rows.append(
                        {
                            "model": model,
                            "scenario": scenario,
                            "latency_target_s": target,
                            "weighting": label,
                            "coverable_frac": value,
                            "mean_cost_served_usd": coverage.summarise(outcomes, weights)[
                                "mean_cost_served_usd"
                            ],
                            "n_committed_finality": int((chosen == "finality").sum()),
                            "n_committed_relayer": int((chosen == "relayer").sum()),
                            "n_committed_intent": int((chosen == "intent").sum()),
                        }
                    )

    removals: dict[str, list[str]] = {"none": []}
    removals.update({f"protocol:{p}": [p] for p in cfg.protocol_order})
    removals.update(
        {
            f"class:{k}": [p for p in cfg.protocol_order if cfg.settlement_class_of(p) == k]
            for k in cfg.class_order
        }
    )
    outage_rows = []
    for label, removed in removals.items():
        table = scenarios.without_protocols(cells, removed)
        for target in cfg.selection.sla_latency_grid_s:
            for weighting, value in _coverable(ctx, table, target).items():
                outage_rows.append(
                    {
                        "removed": label,
                        "latency_target_s": target,
                        "weighting": weighting,
                        "coverable_frac": value,
                    }
                )
    return {
        "single_slot_finality": pd.DataFrame(floor_rows),
        "outage": pd.DataFrame(outage_rows),
    }


def two_hop(ctx: Context) -> Tables:
    """E14 -- what routing through one intermediate chain adds.

    For each target, the best two-hop route of every corridor is set beside the
    proposed policy's direct decision. ``gain`` says whether the route serves a
    corridor that could not be served directly (``newly_served``), is cheaper
    than the direct choice (``cheaper``), or neither. A route's latency bound
    is the sum of its legs' latencies at the SLA quantile, which guarantees the
    end-to-end latency only at the level reported in ``levels`` -- lower than
    the level of a direct commitment.
    """
    cfg, cells = ctx.cfg, ctx.cells
    proposed = policies.build_policy(PROPOSED, cfg)
    leg_level = cfg.selection.sla_quantile
    level = schema.quantile_level(leg_level)
    levels = pd.DataFrame(
        [
            {
                "leg_quantile": leg_level,
                "leg_level": level,
                "hops": 2,
                "guaranteed_end_to_end_level": composition.guaranteed_level(level, 2),
                "leg_level_needed_for_same_guarantee": composition.required_leg_level(level, 2),
            }
        ]
    )
    summary_rows, comparison_tables = [], []
    for target in cfg.selection.sla_latency_grid_s:
        sla = SLA.from_config(cfg, target)
        direct = coverage.decide(cells, sla, proposed)
        best = composition.best_two_hop(
            composition.two_hop_routes(cells, sla), sla, cfg.protocol_order
        )
        merged = direct.merge(best, on=rules.DECISION_KEY, how="left")
        committed = merged["status"] == policies.COMMITTED
        has_route = merged["via"].notna()
        cheaper = committed & has_route & (merged["cost_usd"] < merged["quoted_cost_usd"])
        merged["gain"] = "none"
        merged.loc[~committed & has_route, "gain"] = "newly_served"
        merged.loc[cheaper, "gain"] = "cheaper"
        comparison_tables.append(merged)
        summary_rows.append(
            {
                "latency_target_s": target,
                "n_corridors": int(len(merged)),
                "n_direct": int(committed.sum()),
                "n_with_two_hop_route": int(has_route.sum()),
                "n_newly_served": int((merged["gain"] == "newly_served").sum()),
                "n_newly_served_without_evidence": int(
                    (
                        (merged["gain"] == "newly_served")
                        & (merged["feasibility"] == rules.NO_EVIDENCE)
                    ).sum()
                ),
                "n_cheaper_than_direct": int(cheaper.sum()),
            }
        )
    return {
        "levels": levels,
        "summary": pd.DataFrame(summary_rows),
        "routes": pd.concat(comparison_tables, ignore_index=True),
    }
