"""E06, E08, E09, E16 and E17: experiments on cells rebuilt from per-transfer records.

These experiments need the tables written by ``xbridge-qos data build``. They
exist to replace in-sample statements by out-of-sample ones: a model fitted, or
a selection decided, on the first part of the study window is judged on the
part that follows it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import demand, schema
from ..models.base import fit_eligible
from ..models.registry import build_model
from ..selection import composition, coverage, policies
from ..selection import sla as rules
from ..selection.sla import SLA
from ..validation.schemes import PREDICTION_COLUMNS
from .base import Context, Tables, score_groups, with_keys

TEMPORAL_MODELS: tuple[str, ...] = (
    "falm", "falm_free_weight", "falm_v1", "no_floor",
    "family_indicator", "chain_effects", "uipcc", "pmf", "bmf", "nimf",
)  # fmt: skip
PERSISTENCE = "persistence"
_CELL = ["src", "dst", "protocol"]


def _predictions(
    ctx: Context, model: str, train: pd.DataFrame, test: pd.DataFrame, target: str
) -> pd.DataFrame:
    """Predictions for the test cells from a model fitted on the train cells."""
    fitted = build_model(model, ctx.cfg, ctx.registry).fit(train, target)
    seen = set(zip(train["protocol"], train["direction"], strict=True))
    out = ctx.registry.annotate(test, quantiles=())[PREDICTION_COLUMNS[4:11]].copy()
    out.insert(0, "fold", "test")
    out.insert(0, "target", target)
    out.insert(0, "scheme", "temporal")
    out.insert(0, "model", model)
    out["n"] = test[schema.N_COL].to_numpy()
    out["y"] = test[schema.qcol("latency", target)].to_numpy(dtype=float)
    out["yhat"] = fitted.predict(test)
    out["overhead_seen"] = [
        pair in seen for pair in zip(test["protocol"], test["direction"], strict=True)
    ]
    return out[PREDICTION_COLUMNS]


def temporal_generalisation(ctx: Context) -> Tables:
    """E06 -- models fitted on the train window, judged on the test window.

    Every model is fitted to the cells of the train window and predicts the
    cells of the test window. ``persistence`` predicts that a cell's latency
    will be what it was in the train window; it is the natural yardstick for a
    forecast over time, and it exists only for cells observed in both windows,
    so all models are also scored on that subset (``seen_in_train``).
    ``drift`` describes how much the measured quantiles themselves moved
    between the two windows.
    """
    cfg = ctx.cfg
    score_tables, prediction_tables, drift_rows = [], [], []
    for target in cfg.model.target_quantiles:
        column = schema.qcol("latency", target)
        train = fit_eligible(ctx.window_cells(cfg.transfers.train), cfg, target)
        test = fit_eligible(ctx.window_cells(cfg.transfers.test), cfg, target)
        earlier = train.set_index(_CELL)[column]
        test_keys = pd.MultiIndex.from_frame(test[_CELL])
        in_train = test_keys.isin(earlier.index)

        tables = {m: _predictions(ctx, m, train, test, target) for m in TEMPORAL_MODELS}
        naive = tables[TEMPORAL_MODELS[0]].loc[in_train].copy()
        naive["model"] = PERSISTENCE
        naive["yhat"] = earlier.reindex(test_keys[in_train]).to_numpy()
        tables[PERSISTENCE] = naive

        for model, table in tables.items():
            prediction_tables.append(table)
            subsets = {"seen_in_train": table if model == PERSISTENCE else table.loc[in_train]}
            if model != PERSISTENCE:
                subsets["all"] = table
            for subset, part in subsets.items():
                score_tables.append(
                    with_keys(score_groups(part, cfg), target=target, model=model, subset=subset)
                )

        both = test.loc[in_train].assign(_before=earlier.reindex(test_keys[in_train]).to_numpy())
        change = both[column] - both["_before"]
        for klass, part in change.groupby(both["settlement_class"], sort=True):
            before = both.loc[part.index, "_before"]
            drift_rows.append(
                {
                    "target": target,
                    "settlement_class": klass,
                    "n_cells": int(len(part)),
                    "median_change_s": float(part.median()),
                    "median_abs_change_s": float(part.abs().median()),
                    "median_abs_relative_change": float(
                        (part.abs() / before.abs().clip(lower=1.0)).median()
                    ),
                }
            )
    return {
        "scores": pd.concat(score_tables, ignore_index=True),
        "predictions": pd.concat(prediction_tables, ignore_index=True),
        "drift": pd.DataFrame(drift_rows),
    }


def _test_weights(ctx: Context) -> dict[str, pd.Series | None]:
    test = ctx.window_cells(ctx.cfg.transfers.test)
    return {"unweighted": None, "transfers": demand.transfer_weights(test)}


def _transfer_level(
    ctx: Context, outcomes: pd.DataFrame, window_label: str, target: float, level: float
) -> dict:
    """Share of a window's transfers, on committed cells, slower than the target."""
    committed = outcomes.loc[outcomes["status"] == policies.COMMITTED, _CELL]
    table = ctx.exceedance
    table = table[(table["window"] == window_label) & (table["latency_target_s"] == target)]
    merged = committed.merge(table, on=_CELL, how="left")
    observed = merged.dropna(subset=["share_exceeding"])
    transfers = float(observed["n"].sum())
    allowed = 1.0 - level
    return {
        "n_committed": int(len(committed)),
        "n_observed": int(len(observed)),
        "transfers": transfers,
        "share_of_transfers_exceeding": (
            float((observed["n"] * observed["share_exceeding"]).sum() / transfers)
            if transfers > 0
            else float("nan")
        ),
        "allowed_share": allowed,
        "share_of_cells_above_allowed": (
            float((observed["share_exceeding"] > allowed + 1e-12).mean())
            if len(observed)
            else float("nan")
        ),
    }


def selection_out_of_sample(ctx: Context) -> Tables:
    """E08 -- commitments decided on the train window, judged on the test window.

    ``policies`` gives, per target, policy and weighting, how many commitments
    were met, violated or could not be assessed in the test window (a chosen
    cell needs enough transfers there to be assessed). ``decisions`` lists the
    proposed policy's quotes beside what was realised. ``transfer_level``
    judges the proposed policy on transfers instead of on a quantile: the share
    of test-window transfers on committed cells that were slower than the
    target, against the share the SLA quantile allows, with the same figure for
    the train window as the in-sample reference.
    """
    cfg = ctx.cfg
    train = ctx.window_cells(cfg.transfers.train)
    test = ctx.window_cells(cfg.transfers.test)
    minimum = cfg.selection.min_n_select
    level = schema.quantile_level(cfg.selection.sla_quantile)
    proposed = policies.build_policy("sla_aware_min_cost", cfg)

    decision_tables, transfer_rows = [], []
    for target in cfg.selection.sla_latency_grid_s:
        sla = SLA.from_config(cfg, target)
        outcomes = coverage.evaluate(train, sla, proposed, test, evaluation_min_n=minimum)
        decision_tables.append(outcomes)
        for label, window in (("train", cfg.transfers.train), ("test", cfg.transfers.test)):
            transfer_rows.append(
                {
                    "latency_target_s": target,
                    "judged_on": label,
                    **_transfer_level(ctx, outcomes, window.label, target, level),
                }
            )
    return {
        "policies": coverage.sweep(
            train,
            cfg,
            policies.MATCHED_POLICIES,
            weightings=_test_weights(ctx),
            evaluation_cells=test,
            evaluation_min_n=minimum,
        ),  # fmt: skip
        "decisions": pd.concat(decision_tables, ignore_index=True),
        "transfer_level": pd.DataFrame(transfer_rows),
    }


def tail_quantiles(ctx: Context) -> Tables:
    """E09 -- service-level agreements checked deeper in the tail.

    For the configured SLA quantile and every tail quantile the processed cells
    carry: the state of the corridors over the whole window (``states``), and
    the proposed policy decided on the train window and judged on the test
    window (``out_of_sample``). ``two_hop_levels`` states what a two-hop route
    guarantees when its legs are taken at each available quantile.
    """
    cfg = ctx.cfg
    full = ctx.window_cells(cfg.study)
    train = ctx.window_cells(cfg.transfers.train)
    test = ctx.window_cells(cfg.transfers.test)
    available = schema.quantiles_present(full, "latency")
    labels = [
        q
        for q in dict.fromkeys([cfg.selection.sla_quantile, *cfg.tail_quantiles])
        if q in available
    ]
    proposed = policies.build_policy("sla_aware_min_cost", cfg)

    state_rows, outcome_rows = [], []
    for label in labels:
        for target in cfg.selection.sla_latency_grid_s:
            sla = SLA.from_config(cfg, target, quantile=label)
            counts = rules.corridor_feasibility(full, sla)["feasibility"].value_counts()
            state_rows.append(
                {
                    "sla_quantile": label,
                    "latency_target_s": target,
                    **{s: int(counts.get(s, 0)) for s in rules.FEASIBILITY_STATES},
                }
            )
            outcomes = coverage.evaluate(
                train, sla, proposed, test, evaluation_min_n=cfg.selection.min_n_select
            )
            outcome_rows.append(
                {"sla_quantile": label, "latency_target_s": target, **coverage.summarise(outcomes)}
            )
    levels = pd.DataFrame(
        [
            {
                "leg_quantile": label,
                "leg_level": schema.quantile_level(label),
                "hops": 2,
                "guaranteed_end_to_end_level": composition.guaranteed_level(
                    schema.quantile_level(label), 2
                ),
            }
            for label in labels
        ]
    )
    return {
        "states": pd.DataFrame(state_rows),
        "out_of_sample": pd.DataFrame(outcome_rows),
        "two_hop_levels": levels,
    }


def new_domains(ctx: Context) -> Tables:
    """E16 -- source chains that the submitted study did not contain.

    The proposed model is fitted to the rebuilt cells of the chains of the
    submitted study and predicts the hard-finality cells of every other
    declared source chain, using nothing about those chains but their declared
    floor. ``sources`` lists, for each source chain in the rebuilt cells, how
    many hard-finality cells it has; ``predictions`` is empty when the rebuilt
    data hold no new source chain.
    """
    cfg = ctx.cfg
    full = ctx.window_cells(cfg.study)
    known = set(ctx.cells["src"]) | set(ctx.cells["dst"])
    is_finality = full["settlement_class"] == "finality"
    counts = (
        full.assign(_finality=is_finality, _eligible=full[schema.N_COL] >= cfg.model.min_n_fit)
        .groupby("src", sort=True)
        .agg(n_cells=("protocol", "size"), n_finality_cells=("_finality", "sum"),
             n_eligible_cells=("_eligible", "sum"))
        .reset_index()
    )  # fmt: skip
    counts["in_submitted_study"] = counts["src"].isin(known)
    counts["settlement_domain"] = counts["src"].map(ctx.registry.domain)

    tables = []
    for target in cfg.model.target_quantiles:
        eligible = fit_eligible(full, cfg, target)
        train = eligible[eligible["src"].isin(known) & eligible["dst"].isin(known)]
        new = eligible[~eligible["src"].isin(known) & (eligible["settlement_class"] == "finality")]
        if new.empty or train.empty:
            continue
        table = _predictions(
            ctx, "falm", train.reset_index(drop=True), new.reset_index(drop=True), target
        )
        table["scheme"] = "new_source"
        table["floor_s"] = [ctx.registry.floor_quantile(s, target) for s in table["src"]]
        tables.append(table)
    predictions = (
        pd.concat(tables, ignore_index=True)
        if tables
        else pd.DataFrame(columns=[*PREDICTION_COLUMNS, "floor_s"])
    )
    return {"sources": counts, "predictions": predictions}


def _weighted_r2(y: np.ndarray, fitted: np.ndarray, w: np.ndarray) -> float:
    total = float((w * (y - np.average(y, weights=w)) ** 2).sum())
    return 1.0 - float((w * (y - fitted) ** 2).sum()) / total if total > 0 else float("nan")


def epoch_phase(ctx: Context) -> Tables:
    """E17 -- does hard-finality latency follow the source slot's place in its epoch?

    If a bridge waits for checkpoint finality, the wait from a source block at
    slot ``j`` of its epoch is ``W(j) = k E + ((S - j) mod S) s``: over slots
    ``1, ..., S - 1`` a transfer sent one slot later waits one slot less, and a
    transfer at slot 0, itself a checkpoint, waits least of all. ``slopes``
    gives, per protocol and source chain:

    * the weighted least-squares slope of median latency on ``j`` over slots
      ``1, ..., S - 1``, to be compared with ``expected_slope_s`` (minus one
      slot duration), and the latency range over those slots against
      ``expected_range_s`` (``(S - 2) s``);
    * the contrast between slot 0 and slot 1, to be compared with
      ``expected_slot0_contrast_s`` (``-(S - 1) s``);
    * ``r2_wait_model``: the share of the across-slot variance of median
      latency explained by ``W(j)`` plus one constant overhead, a test of the
      derived shape with no slope parameter fitted.

    Weights are the transfer counts per slot. ``by_slot`` is the underlying
    table.
    """
    table = ctx.epoch_phase
    rows = []
    for (protocol, src), part in table.groupby(["protocol", "src"], sort=True):
        params = ctx.registry.gasper[ctx.registry.domain(src)]
        j = part["slot_in_epoch"].to_numpy(dtype=int)
        y = part["median_latency_s"].to_numpy(dtype=float)
        w = part["n"].to_numpy(dtype=float)
        later = j >= 1
        x, yl, wl = j[later].astype(float), y[later], w[later]
        slope = intercept = r2 = float("nan")
        if later.sum() >= 3 and np.ptp(x) > 0:
            slope, intercept = np.polyfit(x, yl, 1, w=np.sqrt(wl))
            r2 = _weighted_r2(yl, slope * x + intercept, wl)
        contrast = float("nan")
        if (j == 0).any() and (j == 1).any():
            contrast = float(y[j == 0][0] - y[j == 1][0])
        wait = params.wait_from_slot_seconds(j)
        overhead = float(np.average(y - wait, weights=w))
        r2_wait = _weighted_r2(y, wait + overhead, w) if len(part) >= 3 else float("nan")
        rows.append(
            {
                "protocol": protocol,
                "src": src,
                "n_transfers": int(w.sum()),
                "n_slots_observed": int(len(part)),
                "slope_s_per_slot": float(slope),
                "expected_slope_s": -float(params.slot_seconds),
                "intercept_s": float(intercept),
                "r2": float(r2),
                "latency_range_s": float(yl.max() - yl.min()) if later.any() else float("nan"),
                "expected_range_s": float((params.slots_per_epoch - 2) * params.slot_seconds),
                "slot0_contrast_s": contrast,
                "expected_slot0_contrast_s": -float(
                    (params.slots_per_epoch - 1) * params.slot_seconds
                ),
                "overhead_s": overhead,
                "r2_wait_model": float(r2_wait),
                "epoch_s": params.epoch_seconds,
            }
        )
    columns = [
        "protocol", "src", "n_transfers", "n_slots_observed", "slope_s_per_slot",
        "expected_slope_s", "intercept_s", "r2", "latency_range_s", "expected_range_s",
        "slot0_contrast_s", "expected_slot0_contrast_s", "overhead_s", "r2_wait_model",
        "epoch_s",
    ]  # fmt: skip
    return {"slopes": pd.DataFrame(rows, columns=columns), "by_slot": table}
