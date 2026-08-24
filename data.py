"""Data loading, tidying, validation, and the demand join.

This module turns the four raw files into analysis-ready tables and refuses to
proceed silently on malformed input. Everything it knows about the quirks of the
data was verified line-by-line against the released files:

* ``latency_results.csv`` / ``cost_results.csv`` are *wide*: one row per
  (route, direction) with five metric fields per protocol (``<stem>_n``,
  ``_Q1``, ``_Q2``, ``_Q3``, ``_IQR``). Latency is in seconds; cost in USD.
* A protocol that was never observed on a route has all five of its fields
  empty on that row. A protocol that *was* observed but whose metric could not
  be computed has ``n`` populated but the quartiles set to ``'--'`` -- this
  happens for CCIP cost on five optimism-source cells. The two cases are
  distinguished here: the former is dropped (no observation), the latter is kept
  with NaN quartiles and flagged.
* ``stats_pairwise.csv`` names protocols by display name (``Stargate OFT``) and
  reports adjusted p-values that may be censored (``<0.0001``).
* ``Sample_Cleaned.dta`` is a chain-day panel (2022-01-01 .. 2025-10-31, 17
  chains). Demand columns (flows, users, TVL, the interoperability indices) are
  dense; ``inflow_count``/``outflow_count`` have gaps (~81% populated); flow /
  user / TVL columns are non-negative with legitimate zeros; only
  ``net_flow_usd`` may be negative.

The public entry point is :func:`build_dataset`, which returns a
:class:`Dataset` bundling every table plus a :class:`ValidationReport` and the
SHA-256 of each input (for the run manifest).
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

logger = logging.getLogger(__name__)

# Canonical column names for the tidy QoS table produced here.
QOS_KEYS = ["route", "direction", "protocol"]
QOS_META = ["src", "dst", "settlement_class", "finality_floor_s"]


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------
def file_sha256(path: str | Path) -> str:
    """Full SHA-256 hex digest of a file, for provenance in the run manifest."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_route(route: str) -> tuple[str, str]:
    """Split ``'ethereum -> avalanche'`` into ``('ethereum', 'avalanche')``."""
    parts = route.split("->")
    if len(parts) != 2:
        raise ValueError(f"Route {route!r} is not of the form 'src -> dst'.")
    return parts[0].strip().lower(), parts[1].strip().lower()


def _coerce_scalar(value) -> float:
    """Coerce a single cell to float, mapping missing-tokens to NaN.

    Tolerates thousands separators (e.g. ``'1,234'``) defensively: the released
    CSVs use plain decimals, but this prevents a grouped number from silently
    becoming NaN should the upstream export format ever change. Genuinely
    un-parseable cells still become NaN.
    """
    if value is None:
        return np.nan
    s = str(value).strip()
    if s in config.MISSING_TOKENS:
        return np.nan
    try:
        return float(s)
    except ValueError:
        try:
            return float(s.replace(",", ""))  # tolerate thousands separators
        except ValueError:
            return np.nan


# ---------------------------------------------------------------------------
# QoS matrices: wide -> tidy long
# ---------------------------------------------------------------------------
def _load_qos_metric_long(path: str | Path, metric: str) -> pd.DataFrame:
    """Read one wide QoS CSV (latency or cost) into tidy long form.

    Returns one row per (route, direction, protocol) that has at least a sample
    count, with columns ``n`` and ``Q1/Q2/Q3/IQR`` prefixed by ``metric``.
    Rows for protocols never observed on a route are dropped.
    """
    raw = pd.read_csv(path, dtype=str)  # read as text; coerce explicitly below
    required = {"route", "direction"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"{path}: missing required columns {sorted(missing)}")

    records: list[dict] = []
    for _, row in raw.iterrows():
        route = str(row["route"]).strip()
        direction = str(row["direction"]).strip()
        src, dst = _parse_route(route)
        for protocol in config.PROTOCOLS:
            fields = {
                f: _coerce_scalar(row.get(f"{protocol}_{f}"))
                for f in config.QUARTILE_FIELDS
            }
            # An observation exists iff a sample count is present and positive.
            if pd.isna(fields["n"]) or fields["n"] <= 0:
                continue
            records.append(
                {
                    "route": route,
                    "direction": direction,
                    "src": src,
                    "dst": dst,
                    "protocol": protocol,
                    "settlement_class": config.SETTLEMENT_CLASS[protocol],
                    "n": int(fields["n"]),
                    f"{metric}_Q1": fields["Q1"],
                    f"{metric}_Q2": fields["Q2"],
                    f"{metric}_Q3": fields["Q3"],
                    f"{metric}_IQR": fields["IQR"],
                }
            )
    if not records:
        raise ValueError(f"{path}: no observations parsed -- check the schema.")
    return pd.DataFrame.from_records(records)


def load_qos(paths: config.Paths | None = None) -> pd.DataFrame:
    """Load and merge the latency and cost matrices into one tidy QoS table.

    One row per (route, direction, protocol) with both latency and cost
    quartiles, the parsed ``src``/``dst``, the ``settlement_class``, and the
    source ``finality_floor_s``. Cells observed for latency but missing cost
    (the five CCIP ``'--'`` cells) keep their latency values and carry NaN cost.
    """
    paths = paths or config.PATHS
    lat = _load_qos_metric_long(paths.latency_path, "latency")
    cost = _load_qos_metric_long(paths.cost_path, "cost")

    # Latency defines the universe of observed cells; cost is joined on. We use
    # an *indicator* merge so that any cost cell with no latency counterpart is
    # detected and reported rather than silently dropped, then keep only the
    # latency-driven rows (this reproduces a left join: latency-only cells retain
    # NaN cost, cost-only cells are surfaced and excluded).
    cost_cols = QOS_KEYS + ["n"] + [f"cost_{q}" for q in ("Q1", "Q2", "Q3", "IQR")]
    merged = lat.merge(
        cost[cost_cols], on=QOS_KEYS, how="outer", suffixes=("", "_cost"),
        indicator=True,
    )
    cost_only = merged[merged["_merge"] == "right_only"]
    if len(cost_only):
        logger.warning(
            "%d cost cell(s) have no latency counterpart and are dropped: %s",
            len(cost_only), cost_only[QOS_KEYS].to_dict("records"),
        )
    merged = (
        merged[merged["_merge"] != "right_only"]
        .drop(columns="_merge")
        .reset_index(drop=True)
    )

    # Attach the physical finality floor of the source chain's settlement domain.
    merged["finality_floor_s"] = merged["src"].map(config.finality_floor_seconds)

    # ``n`` is the latency sample count and ``n_cost`` the cost sample count;
    # both are kept side by side so validation can assert they agree wherever
    # cost is present (they index the same underlying transfers).
    ordered = QOS_KEYS + QOS_META + ["n", "n_cost"] + [
        f"{m}_{q}" for m in ("latency", "cost") for q in ("Q1", "Q2", "Q3", "IQR")
    ]
    merged = merged[[c for c in ordered if c in merged.columns]]
    return merged.sort_values(QOS_KEYS).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Pairwise statistics
# ---------------------------------------------------------------------------
def load_pairwise(paths: config.Paths | None = None) -> pd.DataFrame:
    """Load pairwise protocol comparisons, normalising names and p-values.

    Protocol display names are mapped to column stems; adjusted p-values that
    are censored (``'<0.0001'``) are parsed to their numeric bound with a
    boolean ``p_censored`` flag.
    """
    paths = paths or config.PATHS
    df = pd.read_csv(paths.pairwise_path)
    expected = {"metric", "direction", "protocol_a", "protocol_b", "p_adj", "r", "effect"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"{paths.pairwise_path}: missing columns {sorted(missing)}")

    df = df.copy()
    df["metric"] = df["metric"].str.strip().str.lower()
    for col in ("protocol_a", "protocol_b"):
        df[col] = df[col].map(config.PROTOCOL_DISPLAY_TO_STEM)
        if df[col].isna().any():
            bad = df.loc[df[col].isna(), col]
            raise ValueError(f"Unmapped protocol display name(s) in {col}: {bad.tolist()}")

    p_str = df["p_adj"].astype(str).str.strip()
    df["p_censored"] = p_str.str.startswith("<")
    df["p_value"] = pd.to_numeric(p_str.str.lstrip("<"), errors="coerce")
    return df


# ---------------------------------------------------------------------------
# Demand panel and corridor weights
# ---------------------------------------------------------------------------
def load_panel(paths: config.Paths | None = None) -> pd.DataFrame:
    """Load the chain-day interoperability panel, adding a lower-cased key."""
    paths = paths or config.PATHS
    panel = pd.read_stata(paths.panel_path)
    panel["chain_l"] = panel["chain"].str.strip().str.lower()
    return panel


def chain_demand(
    panel: pd.DataFrame,
    metric: str = config.EXPERIMENT.demand_weight_metric,
    agg: str = config.EXPERIMENT.demand_agg,
    date_start: str | None = None,
    date_end: str | None = None,
) -> pd.Series:
    """Aggregate a per-day demand column into one value per chain.

    Returns a Series indexed by lower-cased chain name.
    """
    if metric not in panel.columns:
        raise KeyError(f"Demand metric {metric!r} not in panel columns.")
    sub = panel
    if date_start is not None:
        sub = sub[sub["date_common"] >= pd.Timestamp(date_start)]
    if date_end is not None:
        sub = sub[sub["date_common"] <= pd.Timestamp(date_end)]
    return sub.groupby("chain_l")[metric].agg(agg)


def corridor_demand_weights(
    qos: pd.DataFrame,
    panel: pd.DataFrame,
    cfg: config.ExperimentConfig = config.EXPERIMENT,
) -> pd.DataFrame:
    """Compute a demand weight per corridor (route, direction).

    The weight combines the source and destination chains' demand as the
    geometric mean of their aggregated per-chain demand -- a corridor is only as
    active as both of its endpoints. Corridors touching a chain absent from the
    panel (e.g. bnb, scroll) receive a NaN weight and ``demand_covered = False``
    so they can be reported unweighted and excluded from demand-weighted curves.
    """
    demand = chain_demand(
        panel,
        metric=cfg.demand_weight_metric,
        agg=cfg.demand_agg,
        date_start=cfg.demand_date_start,
        date_end=cfg.demand_date_end,
    )
    corridors = qos[["route", "direction", "src", "dst"]].drop_duplicates()
    src_d = corridors["src"].map(demand)
    dst_d = corridors["dst"].map(demand)
    covered = src_d.notna() & dst_d.notna()
    # Geometric mean; NaN where either endpoint is uncovered.
    weight = np.sqrt(src_d.to_numpy(dtype=float) * dst_d.to_numpy(dtype=float))
    out = corridors.copy()
    out["src_demand"] = src_d.to_numpy()
    out["dst_demand"] = dst_d.to_numpy()
    out["demand_weight"] = np.where(covered.to_numpy(), weight, np.nan)
    out["demand_covered"] = covered.to_numpy()
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
@dataclass
class Check:
    name: str
    passed: bool
    severity: str  # "error" | "warning" | "info"
    detail: str = ""


@dataclass
class ValidationReport:
    checks: list[Check] = field(default_factory=list)

    def add(self, name: str, passed: bool, severity: str, detail: str = "") -> None:
        self.checks.append(Check(name, passed, severity, detail))

    @property
    def errors(self) -> list[Check]:
        return [c for c in self.checks if c.severity == "error" and not c.passed]

    @property
    def warnings(self) -> list[Check]:
        return [c for c in self.checks if c.severity == "warning" and not c.passed]

    def raise_on_error(self) -> None:
        if self.errors:
            lines = "\n".join(f"  - {c.name}: {c.detail}" for c in self.errors)
            raise ValueError(f"Data validation failed:\n{lines}")

    def summary(self) -> str:
        n_err = len(self.errors)
        n_warn = len(self.warnings)
        return f"{len(self.checks)} checks | {n_err} errors | {n_warn} warnings"


def _mono_ok(df: pd.DataFrame, prefix: str) -> pd.Series:
    q1, q2, q3 = df[f"{prefix}_Q1"], df[f"{prefix}_Q2"], df[f"{prefix}_Q3"]
    both = q1.notna() & q2.notna() & q3.notna()
    return ~both | ((q1 <= q2) & (q2 <= q3))


def validate(
    qos: pd.DataFrame,
    pairwise: pd.DataFrame,
    panel: pd.DataFrame,
    model_cfg: config.ModelConfig = config.MODEL,
) -> ValidationReport:
    """Run the full battery of integrity checks and return a report.

    Hard failures (schema, monotonicity, floor violations) are severity
    "error"; expected data-quality facts (low-n cells, missing costs) are
    "warning" so the pipeline proceeds but the run manifest records them.
    """
    r = ValidationReport()

    # -- schema --------------------------------------------------------------
    need = set(QOS_KEYS + QOS_META + ["n"])
    r.add("qos.schema", need.issubset(qos.columns), "error",
          f"missing {sorted(need - set(qos.columns))}")

    # -- directions ----------------------------------------------------------
    bad_dir = set(qos["direction"].unique()) - set(config.DIRECTIONS)
    r.add("qos.directions", not bad_dir, "error", f"unexpected directions {bad_dir}")

    # -- non-negativity ------------------------------------------------------
    r.add("qos.n_positive", bool((qos["n"] > 0).all()), "error", "non-positive n present")

    # Cost is strictly non-negative (fees are never negative).
    cost_neg = False
    for q in ("Q1", "Q2", "Q3"):
        col = f"cost_{q}"
        if col in qos:
            cost_neg = cost_neg or bool((qos[col] < 0).any())
    r.add("qos.cost_nonnegative", not cost_neg, "error", "negative cost quartile present")

    # Latency: non-intent classes must be non-negative (a negative would mean
    # corruption). Intent-class latency may be slightly negative due to
    # cross-chain timestamp granularity on near-instant fills, but only within
    # LATENCY_NEG_TOLERANCE_S; beyond that is an error. The (expected) small
    # negatives are surfaced as an informational note, not a failure.
    lat_cols = [f"latency_{q}" for q in ("Q1", "Q2", "Q3") if f"latency_{q}" in qos]
    nonintent = qos[qos["settlement_class"] != "intent"]
    ni_neg = bool((nonintent[lat_cols].to_numpy() < 0).any()) if lat_cols else False
    r.add("qos.latency_nonneg_nonintent", not ni_neg, "error",
          "negative latency for a non-intent (finality/relayer) cell")

    intent = qos[qos["settlement_class"] == "intent"]
    tol = -config.LATENCY_NEG_TOLERANCE_S
    beyond = bool((intent[lat_cols].to_numpy() < tol).any()) if lat_cols else False
    r.add("qos.latency_intent_within_tol", not beyond, "error",
          f"intent latency below -{config.LATENCY_NEG_TOLERANCE_S}s (beyond timestamp granularity)")
    n_small_neg = int((intent[lat_cols].to_numpy() < 0).sum()) if lat_cols else 0
    r.add("qos.latency_intent_small_negative", n_small_neg == 0, "info",
          f"{n_small_neg} intent latency value(s) in [-{config.LATENCY_NEG_TOLERANCE_S}s, 0) "
          f"-- expected near-instant-settlement timestamp artifact")

    # -- quartile monotonicity ----------------------------------------------
    lat_mono = _mono_ok(qos, "latency").all()
    cost_mono = _mono_ok(qos, "cost").all()
    r.add("qos.latency_monotone", bool(lat_mono), "error", "Q1<=Q2<=Q3 violated (latency)")
    r.add("qos.cost_monotone", bool(cost_mono), "error", "Q1<=Q2<=Q3 violated (cost)")

    # -- sample-count agreement between latency and cost ---------------------
    if "n_cost" in qos:
        both = qos["n_cost"].notna()
        mism = int((qos.loc[both, "n"] != qos.loc[both, "n_cost"]).sum())
        r.add("qos.n_agreement", mism == 0, "error",
              f"{mism} cells where latency n != cost n")

    # -- finality-floor invariant (data side) --------------------------------
    # Every finality-class cell must have median latency >= its source floor.
    fin = qos[qos["settlement_class"] == "finality"]
    floor_ok = (fin["latency_Q2"] >= fin["finality_floor_s"]) | fin["latency_Q2"].isna()
    n_viol = int((~floor_ok).sum())
    r.add("qos.finality_floor", n_viol == 0, "error",
          f"{n_viol} finality-class cells below the source finality floor")

    # -- expected data-quality warnings -------------------------------------
    low_n = int((qos["n"] < model_cfg.min_samples_fit).sum())
    r.add("qos.low_n_cells", low_n == 0, "warning",
          f"{low_n} cells with n < {model_cfg.min_samples_fit} (excluded from fitting)")

    if "cost_Q2" in qos:
        cost_missing = int((qos["latency_Q2"].notna() & qos["cost_Q2"].isna()).sum())
        r.add("qos.cost_missing", cost_missing == 0, "warning",
              f"{cost_missing} cells observed for latency but missing cost")

    # -- pairwise ------------------------------------------------------------
    r.add("pairwise.p_parsed", bool(pairwise["p_value"].notna().all()), "warning",
          "some adjusted p-values could not be parsed")

    # -- panel demand coverage ----------------------------------------------
    corridor_chains = set(qos["src"]).union(qos["dst"])
    panel_chains = set(panel["chain_l"].unique())
    uncovered = sorted(corridor_chains - panel_chains)
    r.add("panel.demand_coverage", not uncovered, "warning",
          f"corridor chains absent from demand panel: {uncovered}")

    return r


# ---------------------------------------------------------------------------
# Top-level bundle
# ---------------------------------------------------------------------------
@dataclass
class Dataset:
    qos: pd.DataFrame
    pairwise: pd.DataFrame
    panel: pd.DataFrame
    demand_weights: pd.DataFrame
    validation: ValidationReport
    input_sha256: dict[str, str]

    def fit_frame(self, model_cfg: config.ModelConfig = config.MODEL) -> pd.DataFrame:
        """QoS cells eligible for model fitting (sufficient sample size)."""
        return self.qos[self.qos["n"] >= model_cfg.min_samples_fit].reset_index(drop=True)


def build_dataset(
    paths: config.Paths | None = None,
    model_cfg: config.ModelConfig = config.MODEL,
    exp_cfg: config.ExperimentConfig = config.EXPERIMENT,
    raise_on_error: bool = True,
) -> Dataset:
    """Load everything, validate it, and return an analysis-ready :class:`Dataset`."""
    paths = paths or config.PATHS
    qos = load_qos(paths)
    pairwise = load_pairwise(paths)
    panel = load_panel(paths)
    weights = corridor_demand_weights(qos, panel, exp_cfg)
    report = validate(qos, pairwise, panel, model_cfg)

    if report.warnings:
        for c in report.warnings:
            logger.warning("validation warning [%s]: %s", c.name, c.detail)
    if raise_on_error:
        report.raise_on_error()

    shas = {name: file_sha256(p) for name, p in paths.all_input_paths().items()}
    return Dataset(
        qos=qos,
        pairwise=pairwise,
        panel=panel,
        demand_weights=weights,
        validation=report,
        input_sha256=shas,
    )
