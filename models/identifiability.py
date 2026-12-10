"""Identifiability: which parameters the data can and cannot determine.

A least-squares parameter is *identified* when changing it necessarily changes
some fitted value. If the design matrix ``X`` is rank deficient there are
directions ``v != 0`` with ``X v = 0``; any parameter with a non-zero entry in
such a direction can be moved, together with others, without changing the fit.
Its reported value then reflects the solver's path, not the data.

This matters here because finality floors take very few distinct values. A
floor sensitivity for a settlement class is identified only if, within at least
one (protocol, direction) group, cells of that class are observed under two
different floors; otherwise ``sensitivity * floor`` is indistinguishable from
the group intercepts. In the legacy cells this holds for the hard-finality and
bonded-relayer classes and fails for the intent class, whose only protocol has
no source outside the Ethereum settlement domain.

The module offers three tools:

* :func:`analyse_design` -- rank and per-parameter identifiability of a design;
* :func:`independent_columns` -- a deterministic greedy choice of the candidate
  columns that add information to a base design, used by the additive models
  to remove terms the training cells cannot determine;
* :func:`floor_contrasts` -- the model-free view: for each class, protocol and
  direction, the floor values under which cells are observed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import Config
from ..data import schema
from ..floors.declared import FloorRegistry

# Singular values below this fraction of the largest are treated as zero.
_RANK_TOL = 1e-8
# A parameter whose null-space weight exceeds this is not identified.
_NULL_TOL = 1e-6


def _unit_columns(X: np.ndarray) -> np.ndarray:
    """Scale columns to unit Euclidean norm (all-zero columns are left as is).

    Rank and null-space *support* are invariant to positive column scaling;
    normalising makes the numerical tolerances independent of units, which
    matters because floor columns are in seconds and intercept columns in ones.
    """
    X = np.asarray(X, dtype=float)
    norms = np.linalg.norm(X, axis=0)
    safe = np.where(norms > 0, norms, 1.0)
    return X / safe


def _rank(X: np.ndarray) -> int:
    if X.size == 0:
        return 0
    singular = np.linalg.svd(X, compute_uv=False)
    if singular.size == 0 or singular[0] == 0:
        return 0
    return int((singular > _RANK_TOL * singular[0]).sum())


@dataclass(frozen=True)
class IdentifiabilityReport:
    """Rank and per-parameter identifiability of a design matrix."""

    n_rows: int
    n_params: int
    rank: int
    table: pd.DataFrame  # columns: parameter, identified, null_weight

    @property
    def full_rank(self) -> bool:
        return self.rank == self.n_params

    @property
    def not_identified(self) -> list[str]:
        return self.table.loc[~self.table["identified"], "parameter"].tolist()


def analyse_design(X: np.ndarray, names: Sequence[str]) -> IdentifiabilityReport:
    """Rank of ``X`` and, per column, whether its coefficient is identified.

    ``null_weight`` is the Euclidean norm of the parameter's coordinates in an
    orthonormal basis of the null space of the column-normalised design; it is
    zero exactly when the parameter is identified.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("The design matrix must be two-dimensional.")
    n_rows, n_params = X.shape
    names = list(names)
    if len(names) != n_params:
        raise ValueError(f"{len(names)} names given for {n_params} columns.")
    if n_params == 0:
        table = pd.DataFrame(columns=["parameter", "identified", "null_weight"])
        return IdentifiabilityReport(n_rows, 0, 0, table)

    _, singular, vt = np.linalg.svd(_unit_columns(X), full_matrices=True)
    top = singular[0] if singular.size else 0.0
    rank = int((singular > _RANK_TOL * top).sum()) if top > 0 else 0
    null_weight = np.linalg.norm(vt[rank:], axis=0) if rank < n_params else np.zeros(n_params)
    table = pd.DataFrame(
        {
            "parameter": names,
            "identified": null_weight <= _NULL_TOL,
            "null_weight": null_weight,
        }
    )
    return IdentifiabilityReport(n_rows, n_params, rank, table)


def independent_columns(base: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Greedy selection of candidate columns that add rank to ``base``.

    Candidates are examined in the order given. One is kept if it is not a
    linear combination of the base columns and the candidates kept so far.
    Returns a boolean mask over the candidates. The result depends on the
    order of the candidates, which callers therefore fix deterministically.
    """
    base = np.asarray(base, dtype=float)
    candidates = np.asarray(candidates, dtype=float)
    if candidates.ndim != 2 or base.ndim != 2 or base.shape[0] != candidates.shape[0]:
        raise ValueError("base and candidates must be 2-D with the same number of rows.")
    current = _unit_columns(base)
    rank = _rank(current)
    keep = np.zeros(candidates.shape[1], dtype=bool)
    for j in range(candidates.shape[1]):
        trial = np.hstack([current, _unit_columns(candidates[:, [j]])])
        trial_rank = _rank(trial)
        if trial_rank > rank:
            keep[j] = True
            current, rank = trial, trial_rank
    return keep


def floor_contrasts(
    cells: pd.DataFrame, cfg: Config, registry: FloorRegistry | None = None
) -> pd.DataFrame:
    """Floor values under which each (class, protocol, direction) is observed.

    One row per group present in ``cells``, with the number of cells, the
    sorted distinct strict-lower-bound floors (s) of their source chains, the
    number of cells per floor, and ``has_contrast``: whether the group spans at
    least two floors. A class's floor sensitivity is identified by the cells if
    and only if at least one of its groups has a contrast. Pass cells already
    restricted to those used for fitting.
    """
    registry = registry if registry is not None else FloorRegistry.from_config(cfg)
    frame = registry.annotate(cells, quantiles=())
    columns = [
        "settlement_class", "protocol", "direction", "n_cells",
        "floors_s", "cells_per_floor", "has_contrast",
    ]  # fmt: skip
    records = []
    class_rank = {name: i for i, name in enumerate(cfg.class_order)}
    protocol_rank = {name: i for i, name in enumerate(cfg.protocol_order)}
    direction_rank = {name: i for i, name in enumerate(schema.DIRECTIONS)}
    groups = frame.groupby(["settlement_class", "protocol", "direction"], sort=False)
    for (klass, protocol, direction), group in groups:
        counts = group[schema.FLOOR_MIN_COL].value_counts().sort_index()
        records.append(
            {
                "settlement_class": klass,
                "protocol": protocol,
                "direction": direction,
                "n_cells": int(len(group)),
                "floors_s": tuple(float(v) for v in counts.index),
                "cells_per_floor": tuple(int(v) for v in counts.to_numpy()),
                "has_contrast": len(counts) >= 2,
            }
        )
    out = pd.DataFrame.from_records(records, columns=columns)
    order = sorted(
        range(len(out)),
        key=lambda i: (
            class_rank[out.at[i, "settlement_class"]],
            protocol_rank[out.at[i, "protocol"]],
            direction_rank[out.at[i, "direction"]],
        ),
    )
    return out.iloc[order].reset_index(drop=True)
