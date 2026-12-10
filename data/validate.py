"""Validation: integrity checks whose outcome is reported, not hidden.

:mod:`xbridge_qos.data.ingest` refuses malformed files. This module then
examines the *values* of a cell table and returns a :class:`ValidationReport`
that the pipeline writes to the results and the run manifest.

Each check has a severity:

* ``error``   -- the data contradict the contract or the physics the study
  rests on (non-monotone quartiles, a hard-finality median below its floor).
  The pipeline aborts unless told otherwise.
* ``warning`` -- an expected limitation of the evidence that restricts what may
  be claimed (under-sampled cells, missing costs, corridors with no usable
  cell). The pipeline proceeds and the limitation is recorded.
* ``info``    -- a fact worth recording that needs no action.

Two checks exist specifically so that limitations of the evidence surface
before any model or policy is run:

* ``cells.corridors_without_evidence`` lists corridors on which no cell is
  selectable. A selection policy can only abstain there, and that abstention
  reflects missing evidence, not a property of the protocols.
* ``cells.floor_contrast_by_class`` lists settlement classes observed under a
  single floor value. A sensitivity of latency to the floor cannot be
  estimated for such a class from these cells.

The functions accept any table in the cell contract, so the same checks apply
to the legacy aggregates and to cells rebuilt from per-transfer records.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import Config
from ..floors.declared import FloorRegistry
from ..selection.sla import selectable_mask
from . import schema

SEVERITIES: tuple[str, ...] = ("error", "warning", "info")


@dataclass(frozen=True)
class Check:
    """Outcome of one check."""

    name: str
    passed: bool
    severity: str
    detail: str = ""


@dataclass
class ValidationReport:
    """An ordered collection of check outcomes."""

    checks: list[Check] = field(default_factory=list)

    def add(self, name: str, passed: bool, severity: str, detail: str = "") -> None:
        if severity not in SEVERITIES:
            raise ValueError(f"Unknown severity {severity!r}; expected one of {SEVERITIES}.")
        if any(c.name == name for c in self.checks):
            raise ValueError(f"Duplicate check name {name!r}.")
        self.checks.append(Check(name, bool(passed), severity, detail if not passed else ""))

    def extend(self, other: ValidationReport) -> ValidationReport:
        """Append another report's checks; returns ``self`` for chaining."""
        for c in other.checks:
            self.add(c.name, c.passed, c.severity, c.detail)
        return self

    def _failed(self, severity: str) -> list[Check]:
        return [c for c in self.checks if c.severity == severity and not c.passed]

    @property
    def errors(self) -> list[Check]:
        return self._failed("error")

    @property
    def warnings(self) -> list[Check]:
        return self._failed("warning")

    @property
    def notes(self) -> list[Check]:
        return self._failed("info")

    @property
    def ok(self) -> bool:
        """True when no error-severity check failed."""
        return not self.errors

    def raise_on_error(self) -> None:
        if self.errors:
            lines = "\n".join(f"  - {c.name}: {c.detail}" for c in self.errors)
            raise ValueError(f"Data validation failed:\n{lines}")

    def summary(self) -> str:
        return (
            f"{len(self.checks)} checks | {len(self.errors)} errors | "
            f"{len(self.warnings)} warnings | {len(self.notes)} notes"
        )

    def to_frame(self) -> pd.DataFrame:
        """One row per check, in the order the checks were run."""
        return pd.DataFrame(
            [
                {"check": c.name, "passed": c.passed, "severity": c.severity, "detail": c.detail}
                for c in self.checks
            ],
            columns=["check", "passed", "severity", "detail"],
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _cells_text(cells: pd.DataFrame, mask: np.ndarray | pd.Series, limit: int = 5) -> str:
    """Compact list of the cells selected by ``mask``, for check details."""
    bad = cells.loc[np.asarray(mask, dtype=bool), ["src", "dst", "protocol"]]
    shown = "; ".join(
        f"{schema.route_label(s, d)} [{p}]" for s, d, p in bad.head(limit).itertuples(index=False)
    )
    more = f" (+{len(bad) - limit} more)" if len(bad) > limit else ""
    return shown + more


def _monotone(cells: pd.DataFrame, metric: str, labels: list[str]) -> np.ndarray:
    """Per row: are the present quantiles of ``metric`` non-decreasing in level?

    ``labels`` must be ordered by level. NaN entries are skipped, so a cell with
    missing cost quantiles is not counted as a violation.
    """
    values = cells[[schema.qcol(metric, q) for q in labels]].to_numpy(dtype=float)
    ok = np.ones(len(cells), dtype=bool)
    last = np.full(len(cells), -np.inf)
    for j in range(values.shape[1]):
        column = values[:, j]
        present = ~np.isnan(column)
        ok &= ~present | (column >= last)
        last = np.where(present, column, last)
    return ok


def _selectable(cells: pd.DataFrame, cfg: Config) -> np.ndarray:
    """Cells a selection policy may choose, by the rule the policies themselves use."""
    sel = cfg.selection
    return selectable_mask(cells, sel.sla_quantile, sel.cost_objective_quantile, sel.min_n_select)


# ---------------------------------------------------------------------------
# Cell checks
# ---------------------------------------------------------------------------
def validate_cells(
    cells: pd.DataFrame, cfg: Config, registry: FloorRegistry | None = None
) -> ValidationReport:
    """Run every cell-level check and return the report.

    ``registry`` defaults to the floors declared in ``cfg``. If the table does
    not satisfy the cell contract, the report contains that single error and no
    further check is attempted.
    """
    report = ValidationReport()
    registry = registry if registry is not None else FloorRegistry.from_config(cfg)
    quartiles = list(schema.BASE_QUANTILES)

    # -- contract ------------------------------------------------------------
    try:
        schema.assert_cell_schema(cells, quartiles)
    except schema.SchemaError as exc:
        report.add("cells.schema", False, "error", str(exc))
        return report
    report.add("cells.schema", True, "error")

    labels = schema.quantiles_present(cells, "latency")  # ordered by level
    cost_labels = schema.quantiles_present(cells, "cost")
    n = cells[schema.N_COL].to_numpy()
    klass = cells["settlement_class"].to_numpy(dtype=object)

    duplicated = cells.duplicated(schema.CELL_KEY).to_numpy()
    report.add(
        "cells.unique_key",
        not duplicated.any(),
        "error",
        f"{int(duplicated.sum())} duplicated cell key(s): {_cells_text(cells, duplicated)}",
    )

    # -- consistency with the configuration ----------------------------------
    chains = set(cells["src"]) | set(cells["dst"])
    undeclared = sorted(chains - set(cfg.chains))
    report.add(
        "cells.chains_declared",
        not undeclared,
        "error",
        f"chain(s) not declared in configs/floors.yaml: {undeclared}",
    )
    unknown = sorted(set(cells["protocol"]) - set(cfg.protocols))
    report.add(
        "cells.protocols_declared",
        not unknown,
        "error",
        f"protocol(s) not declared in configs/protocols.yaml: {unknown}",
    )
    if undeclared or unknown:
        # Floors and classes cannot be looked up; the remaining checks need them.
        return report

    derived_direction = np.array(
        [cfg.direction(s, d) for s, d in zip(cells["src"], cells["dst"], strict=True)], dtype=object
    )
    wrong_direction = cells["direction"].to_numpy(dtype=object) != derived_direction
    report.add(
        "cells.direction_consistent",
        not wrong_direction.any(),
        "error",
        f"direction contradicts the chain registry: {_cells_text(cells, wrong_direction)}",
    )
    derived_class = cells["protocol"].map(cfg.settlement_class_of).to_numpy(dtype=object)
    wrong_class = klass != derived_class
    report.add(
        "cells.class_consistent",
        not wrong_class.any(),
        "error",
        f"settlement class contradicts the protocol registry: {_cells_text(cells, wrong_class)}",
    )

    # -- sample counts -------------------------------------------------------
    report.add(
        "cells.n_positive",
        bool((n > 0).all()),
        "error",
        f"non-positive sample count: {_cells_text(cells, n <= 0)}",
    )
    n_cost = cells[schema.N_COST_COL].to_numpy(dtype=float)
    mismatch = ~np.isnan(n_cost) & (n_cost != n)
    report.add(
        "cells.n_agreement",
        not mismatch.any(),
        "error",
        f"latency and cost sample counts differ: {_cells_text(cells, mismatch)}",
    )

    # -- signs ---------------------------------------------------------------
    cost_values = cells[[schema.qcol("cost", q) for q in cost_labels]].to_numpy(dtype=float)
    negative_cost = (cost_values < 0).any(axis=1)
    report.add(
        "cells.cost_nonnegative",
        not negative_cost.any(),
        "error",
        f"negative cost quantile: {_cells_text(cells, negative_cost)}",
    )

    latency_values = cells[[schema.qcol("latency", q) for q in labels]].to_numpy(dtype=float)
    is_intent = klass == "intent"
    negative_latency = (latency_values < 0).any(axis=1)
    bad_nonintent = negative_latency & ~is_intent
    report.add(
        "cells.latency_nonnegative_nonintent",
        not bad_nonintent.any(),
        "error",
        f"negative latency outside the intent class: {_cells_text(cells, bad_nonintent)}",
    )
    tolerance = cfg.validation.latency_neg_tolerance_s
    beyond = is_intent & (latency_values < -tolerance).any(axis=1)
    report.add(
        "cells.latency_intent_within_tolerance",
        not beyond.any(),
        "error",
        f"intent latency below -{tolerance:g} s: {_cells_text(cells, beyond)}",
    )
    intent_values = latency_values[is_intent]
    n_small_negative = int(((intent_values < 0) & (intent_values >= -tolerance)).sum())
    report.add(
        "cells.latency_intent_small_negative",
        n_small_negative == 0,
        "info",
        f"{n_small_negative} intent latency quantile(s) in [-{tolerance:g}, 0) s: a solver "
        f"can fill the destination leg before the source transaction is included",
    )

    # -- quantile ordering ---------------------------------------------------
    for metric, metric_labels in (("latency", labels), ("cost", cost_labels)):
        disordered = ~_monotone(cells, metric, metric_labels)
        report.add(
            f"cells.{metric}_monotone",
            not disordered.any(),
            "error",
            f"{metric} quantiles decrease with level: {_cells_text(cells, disordered)}",
        )

    # -- finality floor (data side, before any model) -------------------------
    floors = registry.annotate(cells, quantiles=())[schema.FLOOR_MIN_COL].to_numpy(dtype=float)
    is_finality = klass == "finality"
    q1 = cells[schema.qcol("latency", "Q1")].to_numpy(dtype=float)
    q2 = cells[schema.qcol("latency", "Q2")].to_numpy(dtype=float)
    below_median = is_finality & (q2 < floors)
    report.add(
        "cells.finality_floor_median",
        not below_median.any(),
        "error",
        f"hard-finality median latency below the source floor: {_cells_text(cells, below_median)}",
    )
    below_q1 = is_finality & (q1 < floors)
    report.add(
        "cells.finality_floor_lower_quartile",
        not below_q1.any(),
        "warning",
        f"hard-finality lower-quartile latency below the source floor: "
        f"{_cells_text(cells, below_q1)}",
    )

    # -- limits of the evidence ----------------------------------------------
    min_fit = cfg.model.min_n_fit
    low_n = n < min_fit
    report.add(
        "cells.low_n",
        not low_n.any(),
        "warning",
        f"{int(low_n.sum())} cell(s) with n < {min_fit} (reported, excluded from fitting)",
    )

    cost_objective = schema.qcol("cost", cfg.selection.cost_objective_quantile)
    cost_missing = (
        cells[cost_objective].isna().to_numpy()
        if cost_objective in cells.columns
        else np.ones(len(cells), dtype=bool)
    )
    report.add(
        "cells.cost_missing",
        not cost_missing.any(),
        "warning",
        f"{int(cost_missing.sum())} cell(s) with latency but no cost: "
        f"{_cells_text(cells, cost_missing)}",
    )

    # Evidence is assessed per window, so a table holding several windows is
    # judged window by window.
    has_evidence = (
        cells.assign(_selectable=_selectable(cells, cfg))
        .groupby(["window"] + schema.CORRIDOR_KEY, sort=True)["_selectable"]
        .any()
    )
    several_windows = cells["window"].nunique() > 1
    without = [
        schema.route_label(s, d) + (f" @ {w}" if several_windows else "")
        for (w, s, d), has in has_evidence.items()
        if not has
    ]
    report.add(
        "cells.corridors_without_evidence",
        not without,
        "warning",
        f"{len(without)} corridor(s) have no selectable cell "
        f"(n >= {cfg.selection.min_n_select} with latency and cost): {without}",
    )

    eligible = ~low_n
    single_floor = []
    for name in cfg.class_order:
        values = np.unique(floors[eligible & (klass == name)])
        if 0 < len(values) < 2:
            single_floor.append(name)
    report.add(
        "cells.floor_contrast_by_class",
        not single_floor,
        "info",
        f"class(es) observed under a single floor value among cells with n >= {min_fit}: "
        f"{single_floor}; a floor sensitivity is not identifiable for them",
    )
    return report


# ---------------------------------------------------------------------------
# Pairwise checks
# ---------------------------------------------------------------------------
def validate_pairwise(pairwise: pd.DataFrame) -> ValidationReport:
    """Checks on the pairwise protocol comparisons."""
    report = ValidationReport()
    required = ["metric", "direction", "protocol_a", "protocol_b", "p_value", "p_censored", "r"]
    missing = [c for c in required if c not in pairwise.columns]
    report.add("pairwise.schema", not missing, "error", f"missing column(s): {missing}")
    if missing:
        return report

    unparsed = int(pairwise["p_value"].isna().sum())
    report.add(
        "pairwise.p_parsed",
        unparsed == 0,
        "warning",
        f"{unparsed} adjusted p-value(s) could not be parsed",
    )
    p = pairwise["p_value"].to_numpy(dtype=float)
    bad_p = ~np.isnan(p) & ((p < 0) | (p > 1))
    report.add(
        "pairwise.p_range",
        not bad_p.any(),
        "error",
        f"{int(bad_p.sum())} adjusted p-value(s) outside [0, 1]",
    )
    r = pairwise["r"].to_numpy(dtype=float)
    bad_r = np.isnan(r) | (np.abs(r) > 1)
    report.add(
        "pairwise.r_range",
        not bad_r.any(),
        "error",
        f"{int(bad_r.sum())} effect size(s) missing or outside [-1, 1]",
    )
    key = ["metric", "direction", "protocol_a", "protocol_b"]
    duplicated = int(pairwise.duplicated(key).sum())
    report.add(
        "pairwise.unique_key",
        duplicated == 0,
        "error",
        f"{duplicated} duplicated comparison(s)",
    )
    return report
