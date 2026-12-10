"""The data contract shared by every module.

A *cell* is one (corridor, protocol) pair observed over a time window. It
carries the number of underlying transfers and the latency (seconds) and cost
(US dollars) quantiles of those transfers. Every stage of the pipeline -- the
legacy aggregates of the submitted manuscript and the cells rebuilt from
per-transfer records alike -- produces and consumes the same tidy table, whose
column names and types are defined here and nowhere else.

This module is pure: constants and small functions, no I/O and no dependency on
the rest of the package, so it can be imported from anywhere without cycles.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import pandas as pd

# ---------------------------------------------------------------------------
# Quantiles
# ---------------------------------------------------------------------------
# Label -> probability level. Q-labels follow the manuscript's notation
# (L_Q2 is the median latency); P-labels are the tail quantiles that become
# available once cells are rebuilt from per-transfer records.
QUANTILE_LEVELS: Mapping[str, float] = {
    "Q1": 0.25,
    "Q2": 0.50,
    "Q3": 0.75,
    "P90": 0.90,
    "P95": 0.95,
    "P99": 0.99,
}

# Quantiles present in every cell table, including the legacy aggregates.
BASE_QUANTILES: tuple[str, ...] = ("Q1", "Q2", "Q3")

# QoS metrics carried by a cell: latency in seconds, cost in US dollars.
METRICS: tuple[str, ...] = ("latency", "cost")

# ---------------------------------------------------------------------------
# Topology
# ---------------------------------------------------------------------------
LAYERS: tuple[str, ...] = ("L1", "L2")
DIRECTIONS: tuple[str, ...] = ("L1->L1", "L1->L2", "L2->L1", "L2->L2")

# ---------------------------------------------------------------------------
# Columns of the tidy cell table
# ---------------------------------------------------------------------------
# A cell is identified by the window it was measured over and by its corridor
# and protocol; a corridor is an ordered (source, destination) pair.
CELL_KEY: list[str] = ["window", "src", "dst", "protocol"]
CORRIDOR_KEY: list[str] = ["src", "dst"]

# Columns that describe a cell but are functions of its key and the config.
CELL_ATTRIBUTES: list[str] = ["route", "direction", "settlement_class"]

# Number of transfers behind the latency quantiles and behind the cost
# quantiles. ``n_cost`` is NaN when no cost sample exists for the cell.
N_COL = "n"
N_COST_COL = "n_cost"

# Columns added by :class:`xbridge_qos.floors.declared.FloorRegistry`.
DOMAIN_COL = "settlement_domain"
FLOOR_MIN_COL = "floor_min_s"


class SchemaError(ValueError):
    """Raised when a table does not satisfy the cell contract."""


def quantile_level(label: str) -> float:
    """Probability level of a quantile label, e.g. ``"Q3" -> 0.75``."""
    try:
        return QUANTILE_LEVELS[label]
    except KeyError:
        raise KeyError(
            f"Unknown quantile label {label!r}; expected one of {sorted(QUANTILE_LEVELS)}."
        ) from None


def qcol(metric: str, label: str) -> str:
    """Column holding quantile ``label`` of ``metric``, e.g. ``latency_Q3``."""
    if metric not in METRICS:
        raise KeyError(f"Unknown metric {metric!r}; expected one of {METRICS}.")
    quantile_level(label)  # validates the label
    return f"{metric}_{label}"


def floor_col(label: str) -> str:
    """Column holding the floor at quantile ``label``, e.g. ``floor_Q2_s``."""
    quantile_level(label)
    return f"floor_{label}_s"


def route_label(src: str, dst: str) -> str:
    """Human-readable corridor label, e.g. ``"ethereum -> base"``."""
    return f"{src} -> {dst}"


def direction_label(src_layer: str, dst_layer: str) -> str:
    """Topology direction of a corridor, e.g. ``("L2", "L1") -> "L2->L1"``."""
    for layer in (src_layer, dst_layer):
        if layer not in LAYERS:
            raise KeyError(f"Unknown layer {layer!r}; expected one of {LAYERS}.")
    return f"{src_layer}->{dst_layer}"


def cell_columns(quantiles: Iterable[str] = BASE_QUANTILES) -> list[str]:
    """Ordered columns of a cell table that carries the given quantiles."""
    labels = list(quantiles)
    return (
        CELL_KEY
        + CELL_ATTRIBUTES
        + [N_COL, N_COST_COL]
        + [qcol(metric, label) for metric in METRICS for label in labels]
    )


def quantiles_present(cells: pd.DataFrame, metric: str = "latency") -> list[str]:
    """Quantile labels for which ``cells`` has a column of ``metric``."""
    return [label for label in QUANTILE_LEVELS if f"{metric}_{label}" in cells.columns]


def assert_cell_schema(cells: pd.DataFrame, quantiles: Iterable[str] = BASE_QUANTILES) -> None:
    """Raise :class:`SchemaError` unless ``cells`` satisfies the cell contract.

    Checks that every required column is present, that ``n`` is an integer
    column and that the numeric columns are numeric. It does not check values;
    that is the job of :mod:`xbridge_qos.data.validate`.
    """
    required = cell_columns(quantiles)
    missing = [c for c in required if c not in cells.columns]
    if missing:
        raise SchemaError(f"Cell table is missing column(s): {missing}")

    if not pd.api.types.is_integer_dtype(cells[N_COL]):
        raise SchemaError(f"Column {N_COL!r} must be integer, got {cells[N_COL].dtype}.")

    numeric = [N_COST_COL] + [qcol(metric, label) for metric in METRICS for label in quantiles]
    bad = [c for c in numeric if not pd.api.types.is_numeric_dtype(cells[c])]
    if bad:
        raise SchemaError(f"Column(s) must be numeric: {bad}")
