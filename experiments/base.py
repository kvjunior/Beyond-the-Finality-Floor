"""Shared machinery of the experiments.

An :class:`Experiment` is a function from a :class:`Context` to named tables,
plus the metadata that ties it to the manuscript: an identifier, a title and
the reviewer comments it answers. Experiments compute; they do not write. The
runner writes every table as CSV and records its digest in the run manifest.

The :class:`Context` loads the inputs once and caches cross-validation results,
so that experiments sharing a (model, scheme, target) combination use the very
same predictions.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..data import aggregate, demand, ingest
from ..data.validate import ValidationReport, validate_cells, validate_pairwise
from ..floors.declared import FloorRegistry
from ..models.base import sample_weights
from ..validation import inference, metrics, schemes

Tables = Mapping[str, pd.DataFrame]

# Floats are written with ten significant digits: enough for every reported
# figure, and insensitive to last-bit differences between linear-algebra builds.
FLOAT_FORMAT = "%.10g"


@dataclass
class Context:
    """Inputs and caches shared by the experiments of one run."""

    cfg: Config
    registry: FloorRegistry
    legacy: ingest.LegacyData
    validation: ValidationReport
    panel: pd.DataFrame | None
    _cv: dict[tuple[str, str, str], schemes.CVResult] = field(default_factory=dict)
    _processed: dict[str, pd.DataFrame] = field(default_factory=dict)

    @classmethod
    def create(cls, cfg: Config, strict_checksums: bool = True) -> Context:
        """Load and validate the inputs; abort on a validation error."""
        legacy = ingest.load_legacy(cfg, strict_checksums=strict_checksums)
        report = validate_cells(legacy.cells, cfg).extend(validate_pairwise(legacy.pairwise))
        panel = None
        if cfg.legacy_path("panel").is_file():
            panel = demand.load_panel(cfg)
            report.extend(demand.validate_panel(panel, legacy.cells, cfg))
        report.raise_on_error()
        return cls(
            cfg=cfg,
            registry=FloorRegistry.from_config(cfg),
            legacy=legacy,
            validation=report,
            panel=panel,
        )

    @property
    def cells(self) -> pd.DataFrame:
        return self.legacy.cells

    # ---- tables built from per-transfer records ---------------------------
    @property
    def has_transfers(self) -> bool:
        """Whether the processed per-transfer tables are available."""
        return aggregate.has_processed(self.cfg)

    def _table(self, name: str, loader) -> pd.DataFrame:
        if name not in self._processed:
            self._processed[name] = loader(self.cfg)
        return self._processed[name]

    def window_cells(self, window) -> pd.DataFrame:
        """Cells rebuilt from per-transfer records for one window."""
        cells = self._table("cells", aggregate.load_processed_cells)
        part = cells[cells["window"] == window.label].reset_index(drop=True)
        if part.empty:
            raise ValueError(
                f"The processed cells hold no window {window.label}; rebuild them "
                f"(xbridge-qos data build) after changing the configured windows."
            )
        return part

    @property
    def exceedance(self) -> pd.DataFrame:
        return self._table("exceedance", aggregate.load_exceedance)

    @property
    def epoch_phase(self) -> pd.DataFrame:
        return self._table("epoch_phase", aggregate.load_epoch_phase)

    def cv(self, model: str, scheme: str, target: str) -> schemes.CVResult:
        """Cross-validation under the run's configuration, computed once."""
        key = (model, scheme, target)
        if key not in self._cv:
            self._cv[key] = schemes.cross_validate(
                model, self.cells, scheme, target, self.cfg, self.registry
            )
        return self._cv[key]

    def weightings(self) -> dict[str, pd.Series | None]:
        """Corridor weightings available in this run, by label.

        ``unweighted`` and ``transfers`` always; ``panel`` (study window) and
        ``panel_full`` (whole panel, as in the submitted manuscript) when the
        demand panel is present.
        """
        out: dict[str, pd.Series | None] = {
            "unweighted": None,
            "transfers": demand.transfer_weights(self.cells),
        }
        if self.panel is not None:
            study = demand.panel_weights(self.cells, self.panel, self.cfg)
            whole = demand.panel_weights(self.cells, self.panel, self.cfg, window=None)
            out["panel"] = demand.as_weights(study)
            out["panel_full"] = demand.as_weights(whole)
        return out


@dataclass(frozen=True)
class Experiment:
    """A runnable unit of the study."""

    id: str
    name: str
    title: str
    answers: tuple[str, ...]
    run: Callable[[Context], Tables]
    # False for outputs that depend on the machine (timings).
    deterministic: bool = True
    # True for experiments that read tables built from per-transfer records.
    needs_transfers: bool = False

    @property
    def slug(self) -> str:
        return f"{self.id}_{self.name}"


def write_tables(tables: Tables, directory: Path) -> list[Path]:
    """Write each table as ``<directory>/<name>.csv`` and return the paths."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in tables.items():
        path = directory / f"{name}.csv"
        table.to_csv(path, index=False, float_format=FLOAT_FORMAT, lineterminator="\n")
        paths.append(path)
    return paths


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------
def score_groups(
    predictions: pd.DataFrame, cfg: Config, n_boot: int | None = None, cluster: str | None = None
) -> pd.DataFrame:
    """Metrics overall and per settlement class, with bootstrap intervals.

    Returns one row per group present (``overall`` first) with ``n_cells`` and,
    for each metric, the point value and the bounds ``<metric>_lo`` /
    ``<metric>_hi`` of a percentile interval at the configured level, from
    ``n_boot`` resamples (``cfg.bootstrap.iterations`` by default) of the
    held-out cells, or of whole ``cluster`` groups.
    """
    n_boot = cfg.bootstrap.iterations if n_boot is None else n_boot
    groups = [
        "overall",
        *[k for k in cfg.class_order if (predictions["settlement_class"] == k).any()],
    ]
    light = pd.DataFrame(
        {
            "y": predictions["y"].to_numpy(dtype=float),
            "yhat": predictions["yhat"].to_numpy(dtype=float),
            "w": sample_weights(predictions["n"], cfg.model.sample_weight),
            "klass": predictions["settlement_class"].to_numpy(dtype=object),
        }
    )
    if cluster is not None:
        light[cluster] = predictions[cluster].to_numpy(dtype=object)

    def statistic(frame: pd.DataFrame) -> dict[str, float]:
        y, yhat, w = (frame[c].to_numpy() for c in ("y", "yhat", "w"))
        klass = frame["klass"].to_numpy()
        out: dict[str, float] = {}
        for group in groups:
            mask = np.ones(len(frame), dtype=bool) if group == "overall" else klass == group
            for name, value in metrics.weighted_metrics(y[mask], yhat[mask], w[mask]).items():
                out[f"{group}.{name}"] = value
        return out

    table = inference.bootstrap_ci(
        light, statistic, n_boot, cfg.seed, level=cfg.bootstrap.ci_level, cluster=cluster
    ).set_index("statistic")
    rows = []
    for group in groups:
        mask = np.ones(len(light), dtype=bool) if group == "overall" else light["klass"] == group
        row: dict[str, object] = {"group": group, "n_cells": int(np.sum(mask))}
        for name in metrics.METRIC_NAMES:
            entry = table.loc[f"{group}.{name}"]
            row[name] = entry["point"]
            row[f"{name}_lo"] = entry["lo"]
            row[f"{name}_hi"] = entry["hi"]
        rows.append(row)
    return pd.DataFrame(rows)


def with_keys(table: pd.DataFrame, **keys: object) -> pd.DataFrame:
    """``table`` with constant leading columns, e.g. ``model="falm"``."""
    out = table.copy()
    for position, (name, value) in enumerate(keys.items()):
        out.insert(position, name, value)
    return out
