"""From per-transfer records to the tables the experiments read.

The derived per-transfer table (:mod:`xbridge_qos.data.upstream`) is reduced
here to four small tables, written under ``data/processed``:

``cells.csv``
    The cell table of :mod:`xbridge_qos.data.schema` for several windows: the
    whole study window, the train and test windows of the temporal split, and
    every calendar month. Besides the quartiles it carries the tail quantiles
    configured in ``tail_quantiles``.
``exceedance.csv``
    Per cell and latency target, the share of transfers slower than the
    target. It lets a commitment be judged on transfers rather than on a
    quantile of them.
``epoch_phase.csv``
    For hard-finality transfers from a Gasper L1 whose genesis time is
    declared: latency by the position of the source transaction's slot within
    its epoch. If these bridges wait for checkpoint finality, latency must fall
    by one slot duration for each slot later in the epoch.
``legacy_check.csv``
    The rebuilt whole-window cells set beside the aggregates released by the
    dataset's authors, cell by cell. Agreement shows that the upstream
    derivation has been reproduced; it is the acceptance test of the import.

Quantiles use linear interpolation between order statistics, as upstream.
A transfer belongs to a window by the UTC date of its source transaction.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config, Window
from ..floors.declared import FloorRegistry
from . import schema
from .upstream import TRANSFER_COLUMNS

CELLS_FILE = "cells.csv"
EXCEEDANCE_FILE = "exceedance.csv"
EPOCH_PHASE_FILE = "epoch_phase.csv"
LEGACY_CHECK_FILE = "legacy_check.csv"

EXCEEDANCE_COLUMNS: list[str] = [
    "window", "src", "dst", "protocol", "latency_target_s", "n", "share_exceeding",
]  # fmt: skip
EPOCH_PHASE_COLUMNS: list[str] = [
    "protocol", "src", "slot_in_epoch", "n", "mean_latency_s", "median_latency_s",
]  # fmt: skip
_FLOAT_FORMAT = "%.10g"
_SECONDS_PER_DAY = 86_400


# ---------------------------------------------------------------------------
# Interim storage of the derived per-transfer table
# ---------------------------------------------------------------------------
def transfers_path(cfg: Config, protocol: str) -> Path:
    return cfg.paths.interim_dir / f"transfers_{protocol}.csv.gz"


def write_transfers(transfers: pd.DataFrame, path: str | Path) -> Path:
    """Write a derived per-transfer table as gzip CSV with a fixed header time."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    transfers[TRANSFER_COLUMNS].to_csv(
        path, index=False, float_format=_FLOAT_FORMAT, lineterminator="\n",
        compression={"method": "gzip", "mtime": 0},
    )  # fmt: skip
    return path


def read_transfers(path: str | Path) -> pd.DataFrame:
    """Read a table written by :func:`write_transfers`."""
    return pd.read_csv(
        path,
        dtype={
            "protocol": str, "src": str, "dst": str,
            "src_timestamp": np.int64, "dst_timestamp": np.int64, "latency_s": np.int64,
            "cost_usd": float, "amount_usd": float,
        },
    )[TRANSFER_COLUMNS]  # fmt: skip


def load_transfers(cfg: Config) -> pd.DataFrame:
    """All imported per-transfer tables, in the canonical protocol order."""
    paths = [transfers_path(cfg, p) for p in cfg.protocol_order]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Per-transfer table(s) {missing} not found in {cfg.paths.interim_dir}. "
            f"Import them first: xbridge-qos data import --dump-dir <directory> "
            f"(see docs/PER_TRANSFER_DATA.md)."
        )
    return pd.concat([read_transfers(p) for p in paths], ignore_index=True)


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------
def _epoch_seconds(day: str) -> int:
    return int(pd.Timestamp(day, tz="UTC").timestamp())


def in_window(timestamps: pd.Series | np.ndarray, window: Window) -> np.ndarray:
    """Mask of Unix timestamps whose UTC date lies in ``window`` (ends included)."""
    values = np.asarray(timestamps, dtype=np.int64)
    return (values >= _epoch_seconds(window.start)) & (
        values < _epoch_seconds(window.end) + _SECONDS_PER_DAY
    )


def monthly_windows(window: Window) -> list[Window]:
    """The calendar months that ``window`` touches, each clipped to it."""
    first, last = pd.Timestamp(window.start), pd.Timestamp(window.end)
    months = []
    for period in pd.period_range(first, last, freq="M"):
        start = max(period.start_time.normalize(), first)
        end = min(period.end_time.normalize(), last)
        months.append(Window(start.date().isoformat(), end.date().isoformat()))
    return months


def study_windows(cfg: Config) -> list[Window]:
    """Every window for which cells are built, without duplicates."""
    windows = [cfg.study, cfg.transfers.train, cfg.transfers.test, *monthly_windows(cfg.study)]
    return list(dict.fromkeys(windows))


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def _declared(transfers: pd.DataFrame, cfg: Config) -> np.ndarray:
    """Transfers between declared chains over a declared protocol."""
    chains, protocols = set(cfg.chains), set(cfg.protocols)
    return (
        transfers["src"].isin(chains) & transfers["dst"].isin(chains)
        & transfers["protocol"].isin(protocols) & (transfers["src"] != transfers["dst"])
    ).to_numpy()  # fmt: skip


def cells_from_transfers(
    transfers: pd.DataFrame,
    cfg: Config,
    window: Window | None,
    quantiles: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Cell table of the transfers in ``window`` (all transfers when ``None``).

    One row per (corridor, protocol) with at least one transfer between
    declared chains. ``n`` is the number of transfers and ``n_cost`` the same
    number, as upstream, whether or not a cost could be computed for each of
    them; cost quantiles ignore transfers without a cost and are missing when
    none has one. The ``window`` column is the label of ``window``, or of the
    study window when ``window`` is ``None``.
    """
    labels = list(quantiles) if quantiles is not None else [
        *schema.BASE_QUANTILES, *cfg.tail_quantiles
    ]  # fmt: skip
    keep = _declared(transfers, cfg)
    if window is not None:
        keep = keep & in_window(transfers["src_timestamp"], window)
    part = transfers.loc[keep]
    label = (window or cfg.study).label
    if part.empty:
        empty = pd.DataFrame(columns=schema.cell_columns(labels))
        return empty.astype({schema.N_COL: np.int64})

    key = ["src", "dst", "protocol"]
    levels = [schema.quantile_level(q) for q in labels]
    grouped = part.groupby(key, sort=True)
    out = grouped.size().rename(schema.N_COL).reset_index()
    for metric, column in (("latency", "latency_s"), ("cost", "cost_usd")):
        wide = grouped[column].quantile(levels).unstack()
        wide.columns = [schema.qcol(metric, q) for q in labels]
        out = out.merge(wide.reset_index(), on=key, how="left", validate="one_to_one")
    out[schema.N_COL] = out[schema.N_COL].astype(np.int64)
    out[schema.N_COST_COL] = out[schema.N_COL].astype(float)
    out["window"] = label
    out["route"] = [schema.route_label(s, d) for s, d in zip(out["src"], out["dst"], strict=True)]
    out["direction"] = [cfg.direction(s, d) for s, d in zip(out["src"], out["dst"], strict=True)]
    out["settlement_class"] = out["protocol"].map(cfg.settlement_class_of)
    cells = out[schema.cell_columns(labels)].sort_values(schema.CELL_KEY, kind="mergesort")
    return cells.reset_index(drop=True)


def exceedance(
    transfers: pd.DataFrame, cfg: Config, window: Window, targets_s: Iterable[float]
) -> pd.DataFrame:
    """Per cell and target, the share of transfers in ``window`` slower than the target."""
    keep = _declared(transfers, cfg) & in_window(transfers["src_timestamp"], window)
    part = transfers.loc[keep, ["src", "dst", "protocol", "latency_s"]]
    frames = []
    for target in targets_s:
        slower = part.assign(_slower=(part["latency_s"] > target).astype(float))
        table = slower.groupby(["src", "dst", "protocol"], sort=True)["_slower"].agg(
            ["size", "mean"]
        )
        table = table.rename(columns={"size": "n", "mean": "share_exceeding"}).reset_index()
        table.insert(0, "window", window.label)
        table.insert(4, "latency_target_s", float(target))
        frames.append(table)
    if not frames:
        return pd.DataFrame(columns=EXCEEDANCE_COLUMNS)
    return pd.concat(frames, ignore_index=True)[EXCEEDANCE_COLUMNS]


def epoch_phase(
    transfers: pd.DataFrame, cfg: Config, registry: FloorRegistry | None = None
) -> pd.DataFrame:
    """Hard-finality latency by the source slot's position in its epoch.

    Covers transfers of the study window, over hard-finality protocols, whose
    source chain is itself a Gasper chain with a declared genesis time (a
    rollup's own timestamps do not place it in an L1 epoch).
    """
    registry = registry if registry is not None else FloorRegistry.from_config(cfg)
    protocols = [p for p in cfg.protocol_order if cfg.settlement_class_of(p) == "finality"]
    chains = [c for c, g in registry.gasper.items() if g.genesis_time is not None]
    keep = (
        _declared(transfers, cfg)
        & in_window(transfers["src_timestamp"], cfg.study)
        & transfers["protocol"].isin(protocols).to_numpy()
        & transfers["src"].isin(chains).to_numpy()
    )
    part = transfers.loc[keep, ["protocol", "src", "src_timestamp", "latency_s"]].copy()
    if part.empty:
        return pd.DataFrame(columns=EPOCH_PHASE_COLUMNS)
    slot = np.zeros(len(part), dtype=np.int64)
    source = part["src"].to_numpy(dtype=object)
    for chain in chains:
        rows = source == chain
        if rows.any():
            slot[rows] = registry.gasper[chain].slot_in_epoch(part.loc[rows, "src_timestamp"])
    part["slot_in_epoch"] = slot
    table = (
        part.groupby(["protocol", "src", "slot_in_epoch"], sort=True)["latency_s"]
        .agg(["size", "mean", "median"])
        .rename(columns={"size": "n", "mean": "mean_latency_s", "median": "median_latency_s"})
        .reset_index()
    )
    return table[EPOCH_PHASE_COLUMNS]


# ---------------------------------------------------------------------------
# Acceptance test of the import
# ---------------------------------------------------------------------------
def compare_with_legacy(rebuilt: pd.DataFrame, legacy: pd.DataFrame) -> pd.DataFrame:
    """Rebuilt cells beside the released aggregates, cell by cell.

    Both tables are matched on (source, destination, protocol). For each cell
    the result gives ``status`` -- ``both``, ``legacy_only`` or
    ``rebuilt_only`` -- the two sample counts, and for every quartile of
    latency and cost the absolute difference (missing where either side is).
    The released aggregates are rounded to two decimals, so differences up to
    0.005 are expected.
    """
    key = ["src", "dst", "protocol"]
    columns = [schema.qcol(m, q) for m in schema.METRICS for q in schema.BASE_QUANTILES]
    merged = legacy[[*key, schema.N_COL, *columns]].merge(
        rebuilt[[*key, schema.N_COL, *columns]],
        on=key, how="outer", suffixes=("_legacy", "_rebuilt"), indicator=True,
    )  # fmt: skip
    status = merged["_merge"].map(
        {"both": "both", "left_only": "legacy_only", "right_only": "rebuilt_only"}
    )
    out = merged[key].copy()
    out["status"] = status.astype(str)
    out["n_legacy"] = merged[f"{schema.N_COL}_legacy"]
    out["n_rebuilt"] = merged[f"{schema.N_COL}_rebuilt"]
    out["n_equal"] = out["n_legacy"] == out["n_rebuilt"]
    for column in columns:
        out[f"abs_diff_{column}"] = (merged[f"{column}_rebuilt"] - merged[f"{column}_legacy"]).abs()
    return out.sort_values(key, kind="mergesort").reset_index(drop=True)


def summarise_legacy_check(check: pd.DataFrame, tolerance: float = 0.0051) -> dict[str, float]:
    """Headline figures of :func:`compare_with_legacy`.

    ``reproduced`` is true when every released cell was rebuilt with the same
    sample count and every quartile within ``tolerance`` of the released value.
    """
    both = check[check["status"] == "both"]
    differences = both[[c for c in check.columns if c.startswith("abs_diff_")]]
    worst = float(np.nanmax(differences.to_numpy())) if differences.notna().any().any() else 0.0
    counts_equal = bool(both["n_equal"].all()) if len(both) else False
    legacy_only = int((check["status"] == "legacy_only").sum())
    return {
        "cells_in_both": int(len(both)),
        "cells_legacy_only": legacy_only,
        "cells_rebuilt_only": int((check["status"] == "rebuilt_only").sum()),
        "cells_with_equal_n": int(both["n_equal"].sum()),
        "max_abs_difference": worst,
        "reproduced": bool(
            len(both) > 0 and legacy_only == 0 and counts_equal and worst <= tolerance
        ),
    }


# ---------------------------------------------------------------------------
# Building and loading the processed tables
# ---------------------------------------------------------------------------
def build_processed(
    transfers: pd.DataFrame, cfg: Config, legacy_cells: pd.DataFrame | None = None
) -> dict[str, Path]:
    """Write the processed tables from a derived per-transfer table.

    The legacy check is written when ``legacy_cells`` is given; it compares
    cells built from *all* transfers, as upstream did, with the released ones.
    """
    directory = cfg.paths.processed_dir
    directory.mkdir(parents=True, exist_ok=True)
    grid = cfg.selection.sla_latency_grid_s
    cells = pd.concat(
        [cells_from_transfers(transfers, cfg, w) for w in study_windows(cfg)], ignore_index=True
    )
    tables = {
        CELLS_FILE: cells,
        EXCEEDANCE_FILE: pd.concat(
            [
                exceedance(transfers, cfg, w, grid)
                for w in (cfg.study, cfg.transfers.train, cfg.transfers.test)
            ],
            ignore_index=True,
        ),
        EPOCH_PHASE_FILE: epoch_phase(transfers, cfg),
    }
    if legacy_cells is not None:
        everything = cells_from_transfers(transfers, cfg, None, schema.BASE_QUANTILES)
        tables[LEGACY_CHECK_FILE] = compare_with_legacy(everything, legacy_cells)
    written = {}
    for name, table in tables.items():
        path = directory / name
        table.to_csv(path, index=False, float_format=_FLOAT_FORMAT, lineterminator="\n")
        written[name] = path
    return written


def has_processed(cfg: Config) -> bool:
    """Whether the processed per-transfer tables have been built."""
    return (cfg.paths.processed_dir / CELLS_FILE).is_file()


def _load(cfg: Config, name: str) -> pd.DataFrame:
    path = cfg.paths.processed_dir / name
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Build the processed tables first: xbridge-qos data import ..., "
            f"then xbridge-qos data build (see docs/PER_TRANSFER_DATA.md)."
        )
    return pd.read_csv(path)


def load_processed_cells(cfg: Config) -> pd.DataFrame:
    """The processed cell table, all windows, in the cell contract."""
    cells = _load(cfg, CELLS_FILE)
    cells[schema.N_COL] = cells[schema.N_COL].astype(np.int64)
    schema.assert_cell_schema(cells, schema.quantiles_present(cells))
    return cells


def load_exceedance(cfg: Config) -> pd.DataFrame:
    return _load(cfg, EXCEEDANCE_FILE)


def load_epoch_phase(cfg: Config) -> pd.DataFrame:
    return _load(cfg, EPOCH_PHASE_FILE)
