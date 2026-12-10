"""Corridor demand weights.

Coverage results are more informative when corridors are weighted by how much
they are used. Two independent measures are provided.

Observed transfers
    The number of transfers recorded on a corridor in the latency data itself,
    summed over protocols. It refers to exactly the corridors, protocols and
    period under study and is available for every corridor. Its limitation is
    that it measures the demand served by the five protocols studied, not total
    cross-chain demand.

Chain-day panel
    An external measure: per chain, an aggregate of a daily series of the
    panel of Cao et al. (realised cross-chain capital flow by default) over a
    window, combined for a corridor as the geometric mean of its two endpoints
    -- a corridor is only as active as both of its ends. It is independent of
    the latency data, but it is a chain-level proxy and not a corridor-level
    measurement, and corridors touching a chain the panel does not cover have
    no weight.

The two are reported side by side. By default the panel is restricted to the
study window so that demand and latency describe the same period; the
submitted manuscript aggregated the whole panel, which remains available by
passing ``window=None``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import DEMAND_AGGREGATES, Config, Window
from . import schema
from .validate import ValidationReport

PANEL_CHAIN_COL = "chain"
PANEL_DATE_COL = "date_common"

# Sentinel meaning "use the window configured in cfg.demand".
_CONFIGURED = object()


def transfer_weights(cells: pd.DataFrame) -> pd.Series:
    """Transfers recorded per corridor, summed over protocols.

    Returns a Series indexed by ``(src, dst)``. ``cells`` must hold a single
    window, so that a transfer is not counted twice.
    """
    if cells["window"].nunique() > 1:
        raise ValueError("Transfer weights need the cells of a single window.")
    totals = cells.groupby(schema.CORRIDOR_KEY, sort=True)[schema.N_COL].sum()
    return totals.astype(float).rename("transfer_weight")


def load_panel(cfg: Config) -> pd.DataFrame:
    """Read the chain-day panel, with a lower-cased ``chain`` and parsed dates."""
    path = cfg.legacy_path("panel")
    if not path.is_file():
        raise FileNotFoundError(
            f"Demand panel not found at {path}. Place the file named in configs/base.yaml "
            f"(legacy_inputs.panel.file) in data/legacy/."
        )
    panel = pd.read_stata(path)
    for column in (PANEL_CHAIN_COL, PANEL_DATE_COL, cfg.demand.metric):
        if column not in panel.columns:
            raise ValueError(f"{path.name}: missing column {column!r}.")
    panel[PANEL_CHAIN_COL] = panel[PANEL_CHAIN_COL].astype(str).str.strip().str.lower()
    panel[PANEL_DATE_COL] = pd.to_datetime(panel[PANEL_DATE_COL])
    return panel


def chain_demand(
    panel: pd.DataFrame,
    metric: str,
    aggregate: str,
    window: Window | None = None,
) -> pd.Series:
    """One demand value per chain: an aggregate of its daily ``metric``.

    ``window`` restricts the days used (both ends included); ``None`` uses the
    whole panel. Days on which the metric is missing are ignored. Returns a
    Series indexed by chain; a chain with no usable day is absent.
    """
    if metric not in panel.columns:
        raise KeyError(f"Demand metric {metric!r} is not a column of the panel.")
    if aggregate not in DEMAND_AGGREGATES:
        raise ValueError(f"aggregate must be one of {DEMAND_AGGREGATES}, got {aggregate!r}.")
    days = panel
    if window is not None:
        dates = panel[PANEL_DATE_COL]
        days = panel.loc[
            (dates >= pd.Timestamp(window.start)) & (dates <= pd.Timestamp(window.end))
        ]
    days = days.loc[days[metric].notna()]
    return days.groupby(PANEL_CHAIN_COL, sort=True)[metric].agg(aggregate).astype(float)


def panel_weights(
    cells: pd.DataFrame,
    panel: pd.DataFrame,
    cfg: Config,
    window: Window | None | object = _CONFIGURED,
) -> pd.DataFrame:
    """Panel-based demand of every corridor in ``cells``.

    One row per corridor with the demand of its source and destination chains,
    ``demand_weight`` (their geometric mean) and ``covered``. The weight is NaN
    when the panel lacks either endpoint. ``window`` defaults to
    ``cfg.demand.window``; pass ``None`` for the whole panel.
    """
    used = cfg.demand.window if window is _CONFIGURED else window
    demand = chain_demand(panel, cfg.demand.metric, cfg.demand.aggregate, used)
    corridors = cells[schema.CORRIDOR_KEY].drop_duplicates().sort_values(schema.CORRIDOR_KEY)
    out = corridors.reset_index(drop=True)
    out["src_demand"] = out["src"].map(demand).astype(float)
    out["dst_demand"] = out["dst"].map(demand).astype(float)
    out["covered"] = out["src_demand"].notna() & out["dst_demand"].notna()
    out["demand_weight"] = np.sqrt(out["src_demand"] * out["dst_demand"])
    return out


def as_weights(table: pd.DataFrame, column: str = "demand_weight") -> pd.Series:
    """Corridor weights as a Series indexed by ``(src, dst)``, NaN where unknown."""
    return table.set_index(schema.CORRIDOR_KEY)[column].astype(float)


def validate_panel(panel: pd.DataFrame, cells: pd.DataFrame, cfg: Config) -> ValidationReport:
    """Checks on the demand panel and on how much of the study it covers."""
    report = ValidationReport()
    metric = cfg.demand.metric
    values = panel[metric].to_numpy(dtype=float)
    negative = int((values < 0).sum())
    report.add(
        "panel.metric_nonnegative", negative == 0, "error",
        f"{negative} negative value(s) of {metric}",
    )  # fmt: skip

    duplicated = int(panel.duplicated([PANEL_CHAIN_COL, PANEL_DATE_COL]).sum())
    report.add(
        "panel.unique_chain_day", duplicated == 0, "error",
        f"{duplicated} duplicated (chain, day) row(s)",
    )  # fmt: skip

    study_chains = sorted(set(cells["src"]) | set(cells["dst"]))
    window = cfg.demand.window
    covered = set(chain_demand(panel, metric, cfg.demand.aggregate, window).index)
    absent = [c for c in study_chains if c not in covered]
    corridors = cells[schema.CORRIDOR_KEY].drop_duplicates()
    untouched = ~(corridors["src"].isin(absent) | corridors["dst"].isin(absent))
    report.add(
        "panel.demand_coverage", not absent, "warning",
        f"chain(s) without panel demand in {window.label}: {absent}; "
        f"{int(untouched.sum())} of {len(corridors)} corridors can be demand-weighted",
    )  # fmt: skip
    return report
