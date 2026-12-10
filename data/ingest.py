"""Ingestion: turn released files into the tidy cell table.

This module reads the aggregated files used by the submitted manuscript
(``data/legacy``) and returns them in the cell contract of
:mod:`xbridge_qos.data.schema`. Cells rebuilt from per-transfer records are
produced by :mod:`xbridge_qos.data.aggregate` in the same contract, so every
later stage is indifferent to where its cells came from.

Format of the legacy files, verified against the released bytes
---------------------------------------------------------------
* ``latency_results.csv`` and ``cost_results.csv`` are *wide*: one row per
  corridor (``route``, ``direction``) and, for each protocol stem, the columns
  ``<stem>_n``, ``_Q1``, ``_Q2``, ``_Q3`` and ``_IQR``. Latency is in seconds,
  cost in US dollars. Both files hold the same 56 corridors.
* A protocol never observed on a corridor has all five fields empty.
* A protocol observed for latency but whose cost could not be computed has ``n``
  filled and its cost quartiles set to ``--`` (five CCIP cells from Optimism).
* ``stats_pairwise.csv`` names protocols by display name and reports adjusted
  p-values that may be censored (``<0.0001``).

Reading is strict. A token that is neither a number nor a declared missing-value
marker, an undeclared protocol or chain, a duplicated corridor, an inconsistent
row, or a direction that contradicts the chain registry raises ``ValueError``
naming the file and the offending rows: malformed input never becomes a silent
``NaN``. Value-level checks that should be *reported* rather than abort the run
live in :mod:`xbridge_qos.data.validate`.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from . import schema

logger = logging.getLogger(__name__)

# Tokens that mean "no value" in the released CSVs.
MISSING_TOKENS: tuple[str, ...] = ("", "--", "NA", "N/A", "NaN", "nan", "None", "null")

# Per-protocol fields of the wide files, in file order.
_WIDE_FIELDS: tuple[str, ...] = ("n", "Q1", "Q2", "Q3", "IQR")

_PAIRWISE_COLUMNS: tuple[str, ...] = (
    "metric",
    "direction",
    "protocol_a",
    "protocol_b",
    "p_adj",
    "r",
    "effect",
)
PAIRWISE_EFFECTS: tuple[str, ...] = ("negligible", "small", "medium", "large")


class ChecksumError(ValueError):
    """Raised when an input file does not match its declared SHA-256 digest."""


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------
def sha256_file(path: str | Path) -> str:
    """SHA-256 hex digest of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_legacy_inputs(
    cfg: Config, names: tuple[str, ...] | None = None, strict: bool = True
) -> dict[str, str]:
    """Hash the legacy inputs and compare them with ``configs/base.yaml``.

    Returns ``{name: sha256}`` for the requested inputs (all by default). A
    missing file raises ``FileNotFoundError``. A digest mismatch raises
    :class:`ChecksumError` when ``strict`` and is logged as a warning otherwise,
    so that an exploratory run on modified inputs is possible but never silent.
    """
    digests: dict[str, str] = {}
    for name in names if names is not None else tuple(cfg.legacy_inputs):
        path = cfg.legacy_path(name)
        if not path.is_file():
            raise FileNotFoundError(
                f"Legacy input {name!r} not found at {path}. Place the file named in "
                f"configs/base.yaml (legacy_inputs.{name}.file) in data/legacy/."
            )
        actual = sha256_file(path)
        expected = cfg.legacy_inputs[name].sha256
        if actual != expected:
            message = f"{path.name}: SHA-256 {actual} does not match the declared {expected}."
            if strict:
                raise ChecksumError(message)
            logger.warning("%s", message)
        digests[name] = actual
    return digests


# ---------------------------------------------------------------------------
# Wide quartile files
# ---------------------------------------------------------------------------
def _rows(frame: pd.DataFrame, mask: pd.Series, limit: int = 5) -> str:
    """Compact description of offending (route, protocol) rows for messages."""
    bad = frame.loc[mask, ["route", "protocol"]]
    shown = "; ".join(f"{r} [{p}]" for r, p in bad.head(limit).itertuples(index=False))
    more = f" (+{len(bad) - limit} more)" if len(bad) > limit else ""
    return shown + more


def _to_number(text: pd.Series, path: Path, column: str) -> pd.Series:
    """Parse a text column to float; missing-value tokens become NaN.

    Any other token that is not a number raises, naming the file and column.
    """
    stripped = text.astype(str).str.strip()
    missing = stripped.isin(MISSING_TOKENS)
    values = pd.to_numeric(stripped.where(~missing), errors="coerce").astype(float)
    bad = ~missing & values.isna()
    if bad.any():
        tokens = sorted(set(stripped[bad]))[:5]
        raise ValueError(f"{path.name}: column {column!r} has non-numeric value(s) {tokens}.")
    return values


def read_wide_quartiles(path: str | Path, cfg: Config, iqr_tolerance: float) -> pd.DataFrame:
    """Read one wide quartile file into long form.

    Returns one row per (corridor, protocol) that has a sample count, with
    columns ``route``, ``direction``, ``protocol``, ``n`` (int), ``Q1``, ``Q2``
    and ``Q3`` (float; all NaN when the quartiles are marked missing). The
    redundant ``IQR`` column is checked against ``Q3 - Q1`` and dropped.
    """
    path = Path(path)
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    raw.columns = [str(c).strip() for c in raw.columns]

    protocols = cfg.protocol_order
    expected = ["route", "direction"] + [f"{p}_{f}" for p in protocols for f in _WIDE_FIELDS]
    missing = [c for c in expected if c not in raw.columns]
    if missing:
        raise ValueError(f"{path.name}: missing column(s) {missing}.")
    extra = [c for c in raw.columns if c not in expected]
    if extra:
        raise ValueError(
            f"{path.name}: unexpected column(s) {extra}. A protocol must be declared in "
            f"configs/protocols.yaml before its data can be read."
        )

    raw["route"] = raw["route"].str.strip()
    raw["direction"] = raw["direction"].str.strip()
    duplicated = raw["route"][raw["route"].duplicated()].tolist()
    if duplicated:
        raise ValueError(f"{path.name}: duplicated corridor(s) {sorted(set(duplicated))}.")

    blocks = []
    for protocol in protocols:
        block = raw[["route", "direction"]].copy()
        block["protocol"] = protocol
        for field in _WIDE_FIELDS:
            column = f"{protocol}_{field}"
            block[field] = _to_number(raw[column], path, column)
        blocks.append(block)
    long = pd.concat(blocks, ignore_index=True)

    # The quartiles and their IQR are present together or missing together.
    present = long[["Q1", "Q2", "Q3", "IQR"]].notna()
    observed = long["n"].notna()

    orphan = ~observed & present.any(axis=1)
    if orphan.any():
        raise ValueError(f"{path.name}: quartiles without a sample count: {_rows(long, orphan)}.")

    bad_n = observed & ((long["n"] <= 0) | (long["n"] != np.floor(long["n"])))
    if bad_n.any():
        raise ValueError(
            f"{path.name}: sample count must be a positive integer: {_rows(long, bad_n)}."
        )

    partial = observed & present.any(axis=1) & ~present.all(axis=1)
    if partial.any():
        raise ValueError(f"{path.name}: incomplete quartiles: {_rows(long, partial)}.")

    complete = observed & present.all(axis=1)
    iqr_gap = (long["IQR"] - (long["Q3"] - long["Q1"])).abs()
    bad_iqr = complete & (iqr_gap > iqr_tolerance)
    if bad_iqr.any():
        raise ValueError(
            f"{path.name}: IQR differs from Q3 - Q1 by more than {iqr_tolerance}: "
            f"{_rows(long, bad_iqr)}."
        )

    long = long.loc[observed, ["route", "direction", "protocol", "n", "Q1", "Q2", "Q3"]]
    long = long.astype({"n": np.int64}).reset_index(drop=True)
    if long.empty:
        raise ValueError(f"{path.name}: no observation found; check the file.")
    return long


def _split_routes(routes: pd.Series, source: str) -> pd.DataFrame:
    """Split ``"src -> dst"`` labels into lower-cased ``src`` and ``dst``."""
    parts = routes.str.split("->", expand=True)
    if parts.shape[1] != 2 or parts.isna().any().any():
        raise ValueError(f"{source}: every route must have the form 'src -> dst'.")
    out = pd.DataFrame(
        {
            "src": parts[0].str.strip().str.lower(),
            "dst": parts[1].str.strip().str.lower(),
        },
        index=routes.index,
    )
    bad = (out["src"] == "") | (out["dst"] == "") | (out["src"] == out["dst"])
    if bad.any():
        raise ValueError(f"{source}: malformed route(s) {sorted(set(routes[bad]))[:5]}.")
    return out


def load_legacy_cells(cfg: Config) -> pd.DataFrame:
    """Load the legacy latency and cost aggregates as one tidy cell table.

    Latency defines which cells exist; cost is joined to it. A cell observed
    for latency whose cost is marked missing keeps its latency and carries NaN
    cost. A cost cell without a latency counterpart means the two files are
    misaligned and raises.

    The returned table satisfies :func:`schema.assert_cell_schema` for the base
    quantiles, is sorted by the cell key, and carries the study window as its
    ``window``. ``direction`` and ``settlement_class`` are derived from the
    configuration; the file's own ``direction`` column must agree with it.
    """
    tolerance = cfg.validation.iqr_abs_tolerance
    lat_path, cost_path = cfg.legacy_path("latency"), cfg.legacy_path("cost")
    latency = read_wide_quartiles(lat_path, cfg, tolerance)
    cost = read_wide_quartiles(cost_path, cfg, tolerance)

    quartiles = list(schema.BASE_QUANTILES)
    latency = latency.rename(columns={q: schema.qcol("latency", q) for q in quartiles})
    cost = cost.rename(
        columns={
            **{q: schema.qcol("cost", q) for q in quartiles},
            "n": schema.N_COST_COL,
            "direction": "direction_cost",
        }
    )

    merged = latency.merge(
        cost, on=["route", "protocol"], how="outer", validate="one_to_one", indicator=True
    )
    cost_only = merged["_merge"] == "right_only"
    if cost_only.any():
        raise ValueError(
            f"{cost_path.name}: cost cell(s) without a latency counterpart in "
            f"{lat_path.name}: {_rows(merged, cost_only)}."
        )
    both = merged["_merge"] == "both"
    disagree = both & (merged["direction"] != merged["direction_cost"])
    if disagree.any():
        raise ValueError(
            f"{lat_path.name} and {cost_path.name} give different directions for "
            f"{sorted(set(merged.loc[disagree, 'route']))[:5]}."
        )
    merged = merged.drop(columns=["_merge", "direction_cost"])

    merged[["src", "dst"]] = _split_routes(merged["route"], lat_path.name)

    # Direction is a function of the chain registry; the file must agree.
    corridors = merged[["src", "dst"]].drop_duplicates()
    derived = {(s, d): cfg.direction(s, d) for s, d in corridors.itertuples(index=False)}
    expected_direction = pd.Series(
        [derived[key] for key in zip(merged["src"], merged["dst"], strict=True)], index=merged.index
    )
    wrong = merged["direction"] != expected_direction
    if wrong.any():
        raise ValueError(
            f"{lat_path.name}: direction contradicts the chain registry "
            f"(configs/floors.yaml) for {sorted(set(merged.loc[wrong, 'route']))[:5]}."
        )

    merged["route"] = [
        schema.route_label(s, d) for s, d in zip(merged["src"], merged["dst"], strict=True)
    ]
    merged["settlement_class"] = merged["protocol"].map(cfg.settlement_class_of)
    merged["window"] = cfg.study.label
    merged[schema.N_COL] = merged[schema.N_COL].astype(np.int64)
    merged[schema.N_COST_COL] = merged[schema.N_COST_COL].astype(float)

    cells = (
        merged[schema.cell_columns(quartiles)]
        .sort_values(schema.CELL_KEY, kind="mergesort")
        .reset_index(drop=True)
    )
    schema.assert_cell_schema(cells, quartiles)
    return cells


# ---------------------------------------------------------------------------
# Pairwise protocol comparisons
# ---------------------------------------------------------------------------
def load_legacy_pairwise(cfg: Config) -> pd.DataFrame:
    """Load the pairwise protocol comparisons computed upstream on raw transfers.

    Protocol display names are mapped to stems. Adjusted p-values are kept as
    reported (``p_adj``) and parsed to ``p_value`` with a ``p_censored`` flag:
    for a censored value such as ``<0.0001``, ``p_value`` is the bound. ``r``
    is the reported effect size and ``effect`` its verbal magnitude.
    """
    path = cfg.legacy_path("pairwise")
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    raw.columns = [str(c).strip() for c in raw.columns]
    missing = [c for c in _PAIRWISE_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"{path.name}: missing column(s) {missing}.")

    out = pd.DataFrame(index=raw.index)
    out["metric"] = raw["metric"].str.strip().str.lower()
    bad_metric = sorted(set(out["metric"]) - set(schema.METRICS))
    if bad_metric:
        raise ValueError(f"{path.name}: unknown metric(s) {bad_metric}.")

    out["direction"] = raw["direction"].str.strip()
    bad_direction = sorted(set(out["direction"]) - set(schema.DIRECTIONS))
    if bad_direction:
        raise ValueError(f"{path.name}: unknown direction(s) {bad_direction}.")

    display_to_stem = cfg.display_to_stem
    for column in ("protocol_a", "protocol_b"):
        names = raw[column].str.strip()
        unknown = sorted(set(names) - set(display_to_stem))
        if unknown:
            raise ValueError(f"{path.name}: unknown protocol name(s) in {column}: {unknown}.")
        out[column] = names.map(display_to_stem)

    p_text = raw["p_adj"].str.strip()
    out["p_adj"] = p_text
    out["p_censored"] = p_text.str.startswith("<")
    out["p_value"] = _to_number(p_text.str.lstrip("<"), path, "p_adj")
    out["r"] = _to_number(raw["r"], path, "r")
    out["effect"] = raw["effect"].str.strip().str.lower()
    bad_effect = sorted(set(out["effect"]) - set(PAIRWISE_EFFECTS))
    if bad_effect:
        raise ValueError(f"{path.name}: unknown effect label(s) {bad_effect}.")
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Bundle
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LegacyData:
    """The legacy inputs in analysis-ready form, with their provenance."""

    cells: pd.DataFrame
    pairwise: pd.DataFrame
    sha256: Mapping[str, str]


def load_legacy(cfg: Config, strict_checksums: bool = True) -> LegacyData:
    """Verify, read and bundle the legacy latency, cost and pairwise files.

    The demand panel is hashed here as well when it is present, so the run
    manifest records all four inputs; it is read by
    :mod:`xbridge_qos.data.demand`.
    """
    names: tuple[str, ...] = ("latency", "cost", "pairwise")
    if cfg.legacy_path("panel").is_file():
        names += ("panel",)
    digests = verify_legacy_inputs(cfg, names=names, strict=strict_checksums)
    return LegacyData(
        cells=load_legacy_cells(cfg),
        pairwise=load_legacy_pairwise(cfg),
        sha256=digests,
    )
