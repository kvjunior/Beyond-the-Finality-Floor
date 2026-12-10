"""E01 and E02: what the measurements show before any model is fitted."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import schema
from ..models.base import fit_eligible
from .base import Context, Tables


def _median(values: pd.Series) -> float:
    """Median of the non-missing values; NaN, without a warning, when there is none."""
    present = values.dropna()
    return float(present.median()) if len(present) else float("nan")


def landscape(ctx: Context) -> Tables:
    """E01 -- the QoS landscape and the distance of each cell from its floor.

    Every summary carries, next to the number of cells, the number backed by
    enough transfers to be used for fitting, so that a figure resting on
    under-sampled cells can be recognised as such.
    """
    cfg = ctx.cfg
    cells = ctx.registry.annotate(ctx.cells, quantiles=())
    cells["floor_ratio"] = cells["latency_Q2"] / cells[schema.FLOOR_MIN_COL]
    cells["eligible"] = cells[schema.N_COL] >= cfg.model.min_n_fit

    class_rows = []
    for klass in cfg.class_order:
        group = cells[cells["settlement_class"] == klass]
        class_rows.append(
            {
                "settlement_class": klass,
                "protocols": ", ".join(
                    p for p in cfg.protocol_order if p in set(group["protocol"])
                ),
                "n_cells": int(len(group)),
                "n_cells_eligible": int(group["eligible"].sum()),
                "transfers": int(group[schema.N_COL].sum()),
                "median_latency_Q2_s": _median(group["latency_Q2"]),
                "median_cost_Q2_usd": _median(group["cost_Q2"]),
                "floor_ratio_median": float(group["floor_ratio"].median()),
                "floor_ratio_min": float(group["floor_ratio"].min()),
                "floor_ratio_max": float(group["floor_ratio"].max()),
                "share_Q1_above_floor": float(
                    (group["latency_Q1"] >= group[schema.FLOOR_MIN_COL]).mean()
                ),
            }
        )

    source_rows = []
    for (src, protocol), group in cells.groupby(["src", "protocol"], sort=True):
        source_rows.append(
            {
                "src": src,
                "protocol": protocol,
                "settlement_domain": group[schema.DOMAIN_COL].iloc[0],
                "n_cells": int(len(group)),
                "n_cells_eligible": int(group["eligible"].sum()),
                "transfers": int(group[schema.N_COL].sum()),
                "median_latency_Q2_s": _median(group["latency_Q2"]),
                "median_cost_Q2_usd": _median(group["cost_Q2"]),
            }
        )

    distance = cells[
        [*schema.CELL_KEY, "settlement_class", schema.DOMAIN_COL, schema.N_COL, "eligible",
         "latency_Q1", "latency_Q2", "latency_Q3", schema.FLOOR_MIN_COL, "floor_ratio"]
    ]  # fmt: skip
    return {
        "class_summary": pd.DataFrame(class_rows),
        "source_protocol_medians": pd.DataFrame(source_rows),
        "floor_distance": distance,
        "validation": ctx.validation.to_frame(),
        "pairwise": ctx.legacy.pairwise,
    }


def floor_distribution(ctx: Context) -> Tables:
    """E02 -- measured quartiles of hard-finality latency against the derived floor.

    The floor is a distribution: for a Gasper domain the wait for finality is
    uniform over the ``S`` slot-spaced values from two epochs upwards, so its
    quartiles and its interquartile range (half an epoch) are known before any
    measurement. This
    experiment sets the measured quartiles of each adequately sampled
    hard-finality cell beside those predictions. ``excess_*`` is what the cell
    adds to the floor at that quartile; ``iqr_minus_floor_iqr`` is how much
    wider the cell's distribution is than the finality wait alone.
    """
    cfg, registry = ctx.cfg, ctx.registry
    eligible = fit_eligible(ctx.cells, cfg, "Q2")
    cells = registry.annotate(
        eligible[eligible["settlement_class"] == "finality"], quantiles=schema.BASE_QUANTILES
    )
    layer = cells["src"].map(lambda s: cfg.chain(s).layer)
    gasper = cells["src"].map(registry.is_gasper)
    cells["source_group"] = np.where(
        gasper, np.where(layer == "L1", "gasper_L1", "gasper_L2"), "fast_L1"
    )
    cells["floor_iqr_s"] = cells["src"].map(registry.floor_iqr).astype(float)
    cells["measured_iqr_s"] = cells["latency_Q3"] - cells["latency_Q1"]
    cells["iqr_minus_floor_iqr"] = cells["measured_iqr_s"] - cells["floor_iqr_s"]
    for label in schema.BASE_QUANTILES:
        cells[f"excess_{label}_s"] = (
            cells[schema.qcol("latency", label)] - cells[schema.floor_col(label)]
        )

    per_cell = cells[
        ["source_group", *schema.CELL_KEY, schema.N_COL,
         "latency_Q1", "latency_Q2", "latency_Q3",
         "floor_Q1_s", "floor_Q2_s", "floor_Q3_s",
         "excess_Q1_s", "excess_Q2_s", "excess_Q3_s",
         "measured_iqr_s", "floor_iqr_s", "iqr_minus_floor_iqr"]
    ].sort_values(["source_group", *schema.CELL_KEY])  # fmt: skip

    rows = []
    for (group, protocol), part in cells.groupby(["source_group", "protocol"], sort=True):
        weights = part[schema.N_COL].to_numpy(dtype=float)
        rows.append(
            {
                "source_group": group,
                "protocol": protocol,
                "n_cells": int(len(part)),
                "transfers": int(weights.sum()),
                "floor_Q2_s": float(part["floor_Q2_s"].iloc[0]),
                "median_latency_Q2_s": float(part["latency_Q2"].median()),
                "median_excess_Q1_s": float(part["excess_Q1_s"].median()),
                "median_excess_Q2_s": float(part["excess_Q2_s"].median()),
                "median_excess_Q3_s": float(part["excess_Q3_s"].median()),
                "floor_iqr_s": float(part["floor_iqr_s"].iloc[0]),
                "mean_measured_iqr_s": float(part["measured_iqr_s"].mean()),
                "weighted_measured_iqr_s": float(
                    np.average(part["measured_iqr_s"], weights=weights)
                ),
                "min_measured_iqr_s": float(part["measured_iqr_s"].min()),
                "max_measured_iqr_s": float(part["measured_iqr_s"].max()),
            }
        )
    return {"cells": per_cell.reset_index(drop=True), "summary": pd.DataFrame(rows)}
