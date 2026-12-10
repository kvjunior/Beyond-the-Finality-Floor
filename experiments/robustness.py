"""E11 and E15: sensitivity of the results to analysis choices, and scalability."""

from __future__ import annotations

import time
from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pandas as pd

from ..config import ChainSpec, Config
from ..data import schema
from ..floors.declared import FloorRegistry
from ..models.base import fit_eligible, sample_weights
from ..models.registry import build_model
from ..selection import coverage, policies
from ..selection import sla as rules
from ..selection.sla import SLA
from ..validation import metrics, schemes
from .base import Context, Tables

# Headline quantities recomputed under each variation.
_HEADLINE_MODELS: tuple[str, ...] = ("falm", "falm_v1", "no_floor")
_COVERAGE_TARGETS_S: tuple[float, ...] = (60.0, 300.0)
BENCHMARK_CHAINS: tuple[int, ...] = (8, 25, 50, 100, 200)
# The per-corridor policy loop is timed only up to this many chains.
BENCHMARK_LOOP_LIMIT = 50


def _headline(
    cells: pd.DataFrame, cfg: Config, registry: FloorRegistry, min_n: int | None = None
) -> dict[str, float]:
    """Accuracy on hard-finality cells and the free floor coefficient."""
    out: dict[str, float] = {"n_cells_eligible": float(len(fit_eligible(cells, cfg, "Q2", min_n)))}
    for model in _HEADLINE_MODELS:
        for scheme in ("corridor", "source", "domain"):
            predictions = schemes.cross_validate(
                model, cells, scheme, "Q2", cfg, registry, min_n
            ).predictions
            part = predictions[predictions["settlement_class"] == "finality"]
            if scheme == "domain":
                part = part[part["overhead_seen"]]
            weights = sample_weights(part["n"], cfg.model.sample_weight)
            scores = metrics.weighted_metrics(
                part["y"].to_numpy(), part["yhat"].to_numpy(), weights
            )
            out[f"{model}.{scheme}.finality_mae_s"] = scores["mae"]
            out[f"{model}.{scheme}.finality_r2"] = scores["r2"]
    free = build_model("falm_free_weight", cfg, registry).fit(
        fit_eligible(cells, cfg, "Q2", min_n), "Q2"
    )
    out["free_weight_finality"] = free.sensitivity()["finality"]
    return out


def sensitivity(ctx: Context) -> Tables:
    """E11 -- do the conclusions survive other reasonable analysis choices?

    Four choices are varied one at a time, the others held at their configured
    value: the minimum number of transfers for a cell to be used (``min_n``),
    the cell weighting (``weights``), the declared floors (``floors``) and the
    exclusion of cells with incomplete data (``exclusions``). Each table
    reports, for hard-finality cells at the median, the out-of-fold error of
    the proposed model, the submitted model and the no-floor ablation under the
    corridor, source-chain and settlement-domain hold-outs (the last on cells
    whose overhead was seen), and the freely estimated floor coefficient.
    ``min_n`` also reports selection coverage.
    """
    cfg, cells, registry = ctx.cfg, ctx.cells, ctx.registry

    threshold_rows = []
    for threshold in cfg.sensitivity.min_n_grid:
        row: dict[str, float] = {"min_n": threshold, **_headline(cells, cfg, registry, threshold)}
        for target in _COVERAGE_TARGETS_S:
            sla = SLA.from_config(cfg, target, min_n=threshold)
            counts = rules.corridor_feasibility(cells, sla)["feasibility"].value_counts()
            total = int(counts.sum())
            row[f"no_evidence_at_{target:g}s"] = int(counts.get(rules.NO_EVIDENCE, 0))
            row[f"coverable_at_{target:g}s"] = counts.get(rules.FEASIBLE, 0) / total
        threshold_rows.append(row)

    weight_rows = []
    for scheme in cfg.sensitivity.sample_weights:
        variant = replace(cfg, model=replace(cfg.model, sample_weight=scheme))
        weight_rows.append({"sample_weight": scheme, **_headline(cells, variant, registry)})

    floors: dict[str, FloorRegistry] = {"declared": registry}
    nominal = dict(registry.nominal_finality_s)
    for label, factor in (("fast_floors_halved", 0.5), ("fast_floors_doubled", 2.0)):
        variant_registry = registry
        for chain, seconds in nominal.items():
            variant_registry = variant_registry.with_nominal_floor(chain, seconds * factor)
        floors[label] = variant_registry
    for domain, params in registry.gasper.items():
        # The strict two-epoch bound at every quantile, instead of the quantile floor.
        floors[f"{domain}_strict_floor_only"] = registry.with_nominal_floor(
            domain, params.min_finality_seconds
        )
        # One epoch later at every quantile: a deliberately wrong floor.
        floors[f"{domain}_one_epoch_late"] = registry.with_nominal_floor(
            domain, params.quantile_seconds(0.5) + params.epoch_seconds
        )
    used = {s for s in cells["src"]}
    floor_rows = []
    for label, variant_registry in floors.items():
        relevant = any(
            variant_registry.floor_quantile(c, "Q2") != registry.floor_quantile(c, "Q2")
            for c in used
        )
        if label != "declared" and not relevant:
            continue  # a variation of a domain no source chain belongs to
        floor_rows.append({"floors": label, **_headline(cells, cfg, variant_registry)})

    cost_column = schema.qcol("cost", cfg.selection.cost_objective_quantile)
    exclusions = {
        "none": cells,
        "cells_without_cost": cells[cells[cost_column].notna()],
        "zk_rollup_sources": cells[cells["src"].map(lambda s: cfg.chain(s).rollup_type != "zk")],
    }
    exclusion_rows = [
        {
            "excluded": label,
            "n_cells": int(len(table)),
            **_headline(table.reset_index(drop=True), cfg, registry),
        }
        for label, table in exclusions.items()
    ]
    return {
        "min_n": pd.DataFrame(threshold_rows),
        "weights": pd.DataFrame(weight_rows),
        "floors": pd.DataFrame(floor_rows),
        "exclusions": pd.DataFrame(exclusion_rows),
    }


# ---------------------------------------------------------------------------
# E15
# ---------------------------------------------------------------------------
def synthetic_market(n_chains: int, cfg: Config, seed: int) -> tuple[pd.DataFrame, FloorRegistry]:
    """A fully connected synthetic market: every protocol on every corridor.

    Returns the cell table and a matching floor registry in which every chain
    is an L1 with its own nominal floor. Used only to measure running time.
    """
    rng = np.random.default_rng(seed)
    chains = [f"chain{i:04d}" for i in range(n_chains)]
    src, dst = np.meshgrid(np.arange(n_chains), np.arange(n_chains), indexing="ij")
    keep = src != dst
    src, dst = src[keep], dst[keep]
    protocols = list(cfg.protocol_order)
    n_cells = len(src) * len(protocols)
    names = np.array(chains, dtype=object)
    q2 = rng.uniform(1.0, 2000.0, n_cells)
    spread = rng.uniform(0.05, 0.5, n_cells)
    cost = rng.uniform(0.0, 5.0, n_cells)
    cells = pd.DataFrame(
        {
            "window": "synthetic",
            "src": np.repeat(names[src], len(protocols)),
            "dst": np.repeat(names[dst], len(protocols)),
            "protocol": np.tile(np.array(protocols, dtype=object), len(src)),
            "direction": "L1->L1",
            schema.N_COL: rng.integers(30, 10_000, n_cells),
            schema.N_COST_COL: np.nan,
            "latency_Q1": q2 * (1 - spread),
            "latency_Q2": q2,
            "latency_Q3": q2 * (1 + spread),
            "cost_Q1": cost * 0.8,
            "cost_Q2": cost,
            "cost_Q3": cost * 1.2,
        }
    )
    cells["route"] = cells["src"] + " -> " + cells["dst"]
    cells["settlement_class"] = cells["protocol"].map(cfg.settlement_class_of)
    cells[schema.N_COST_COL] = cells[schema.N_COL].astype(float)
    registry = FloorRegistry(
        chains=MappingProxyType({c: ChainSpec(c, "L1", c) for c in chains}),
        gasper=MappingProxyType({}),
        nominal_finality_s=MappingProxyType(
            {c: float(v) for c, v in zip(chains, rng.uniform(1.0, 900.0, n_chains), strict=True)}
        ),
    )
    return cells[schema.cell_columns()], registry


def _best_of(function, repeats: int = 3) -> float:
    """Shortest wall-clock time of ``repeats`` calls, in seconds."""
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        best = min(best, time.perf_counter() - start)
    return best


def scalability(ctx: Context) -> Tables:
    """E15 -- running time of selection and of model fitting as the market grows.

    Synthetic markets with every protocol on every corridor are generated for
    an increasing number of chains. Selection is timed in its vectorised form
    and, up to a limit, in the per-corridor form used elsewhere; the two are
    checked to agree. Fitting the proposed model is timed on the same cells.
    Times are wall-clock on the machine of the run and are not reproducible to
    the digit; the scaling is what the table is for.
    """
    cfg = ctx.cfg
    sla = SLA.from_config(cfg, 300.0)
    proposed = policies.build_policy("sla_aware_min_cost", cfg)
    rows = []
    for n_chains in BENCHMARK_CHAINS:
        cells, registry = synthetic_market(n_chains, cfg, cfg.seed)
        fast = policies.select_min_cost(cells, sla, cfg.protocol_order)
        row: dict[str, float] = {
            "n_chains": n_chains,
            "n_corridors": n_chains * (n_chains - 1),
            "n_cells": len(cells),
            "n_committed": len(fast),
            "select_vectorised_s": _best_of(
                lambda c=cells: policies.select_min_cost(c, sla, cfg.protocol_order)
            ),
            "select_per_corridor_s": float("nan"),
            "fit_falm_s": _best_of(
                lambda c=cells, r=registry: build_model("falm", cfg, r).fit(c, "Q2"), repeats=1
            ),
        }
        if n_chains <= BENCHMARK_LOOP_LIMIT:
            start = time.perf_counter()
            slow = coverage.decide(cells, sla, proposed)
            row["select_per_corridor_s"] = time.perf_counter() - start
            committed = slow.loc[
                slow["status"] == policies.COMMITTED, [*rules.DECISION_KEY, "protocol"]
            ]
            if not committed.reset_index(drop=True).astype(str).equals(fast.astype(str)):
                raise RuntimeError("Vectorised and per-corridor selection disagree.")
        rows.append(row)
    table = pd.DataFrame(rows)
    table["select_vectorised_us_per_corridor"] = (
        1e6 * table["select_vectorised_s"] / table["n_corridors"]
    )
    return {"timings": table}
