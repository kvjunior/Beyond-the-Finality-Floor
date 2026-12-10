"""What every latency model has in common.

A latency model predicts one latency quantile of a cell -- the *target*, e.g.
``"Q2"`` for the median -- from the cell's corridor and protocol. All models
share one interface so that the validation harness can treat the proposed
model, its ablations and the baselines identically:

* ``fit(cells, target)`` learns from cells in the contract of
  :mod:`xbridge_qos.data.schema`;
* ``predict(cells)`` returns the target quantile, in seconds, for each row;
* ``parameters()`` returns what was learned as a tidy table, with a status for
  each parameter, so that nothing a model estimated -- or failed to estimate --
  is hidden.

Models never see more than the cell table. Anything derived from declared
constants (floors, settlement domains) is obtained through the
:class:`~xbridge_qos.floors.declared.FloorRegistry` the model was built with.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from ..config import SAMPLE_WEIGHT_SCHEMES, Config
from ..data import schema

# Columns of the table returned by ``LatencyModel.parameters``.
PARAMETER_COLUMNS: list[str] = ["parameter", "kind", "value", "status"]

# Parameter statuses.
ESTIMATED = "estimated"  # fitted and identified by the training cells
AT_BOUND = "at_bound"  # fitted, and equal to its lower bound
NOT_IDENTIFIED = "not_identified"  # removed: the training cells cannot determine it
ABSORBED = "absorbed"  # a group level whose effect is carried by other terms
FIXED = "fixed"  # set by the model's structure, not fitted
SOLVER_DEPENDENT = "solver_dependent"  # fitted but not identified; value is arbitrary


def sample_weights(n: np.ndarray | pd.Series, scheme: str) -> np.ndarray:
    """Weight of each cell in a least-squares objective or an error metric.

    ``none`` weights cells equally; ``n`` weights by the number of transfers;
    ``sqrt_n`` and ``log_n`` (``log(1 + n)``) are compromises that favour
    well-sampled cells without letting the largest corridors dominate.
    """
    counts = np.asarray(n, dtype=float)
    if (counts < 0).any():
        raise ValueError("Sample counts must be non-negative.")
    if scheme == "none":
        return np.ones_like(counts)
    if scheme == "log_n":
        return np.log1p(counts)
    if scheme == "sqrt_n":
        return np.sqrt(counts)
    if scheme == "n":
        return counts
    raise ValueError(f"Unknown weight scheme {scheme!r}; expected one of {SAMPLE_WEIGHT_SCHEMES}.")


def fit_eligible(
    cells: pd.DataFrame, cfg: Config, target: str, min_n: int | None = None
) -> pd.DataFrame:
    """Cells a model may be fitted to and scored on for ``target``.

    A cell is eligible when it is backed by at least ``min_n`` transfers
    (``cfg.model.min_n_fit`` by default) and its target latency quantile is
    present. The index is reset so that positions and labels coincide.
    """
    threshold = cfg.model.min_n_fit if min_n is None else int(min_n)
    column = schema.qcol("latency", target)
    if column not in cells.columns:
        raise schema.SchemaError(f"Cell table has no column {column!r}.")
    keep = (cells[schema.N_COL] >= threshold) & cells[column].notna()
    return cells.loc[keep].reset_index(drop=True)


class LatencyModel(ABC):
    """Interface shared by the proposed model, its ablations and the baselines."""

    #: Short identifier used in result tables.
    name: str = "model"
    #: Target quantile label set by ``fit``.
    target_: str | None = None

    @abstractmethod
    def fit(self, cells: pd.DataFrame, target: str) -> LatencyModel:
        """Learn from ``cells`` to predict the latency quantile ``target``."""

    @abstractmethod
    def predict(self, cells: pd.DataFrame) -> np.ndarray:
        """Predicted target quantile (s) for each row of ``cells``."""

    def parameters(self) -> pd.DataFrame:
        """Learned parameters as a tidy table (empty for non-parametric models)."""
        return pd.DataFrame(columns=PARAMETER_COLUMNS)

    def _require_fitted(self) -> str:
        if self.target_ is None:
            raise RuntimeError(f"{type(self).__name__} is not fitted; call fit() first.")
        return self.target_

    @staticmethod
    def _target_values(cells: pd.DataFrame, target: str) -> np.ndarray:
        """Target column as floats; raises if it is absent or has missing values."""
        column = schema.qcol("latency", target)
        if column not in cells.columns:
            raise schema.SchemaError(f"Cell table has no column {column!r}.")
        values = cells[column].to_numpy(dtype=float)
        if len(values) == 0:
            raise ValueError("Cannot fit a model to an empty cell table.")
        if np.isnan(values).any():
            raise ValueError(f"{column} has missing values; pass cells filtered by fit_eligible().")
        return values
