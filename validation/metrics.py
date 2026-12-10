"""Error metrics for predicted latency quantiles.

All metrics are in the unit of the target (seconds) and can be weighted by a
function of each cell's sample count, with the same weighting schemes used for
fitting. Three are reported together because each hides what another shows:

* weighted mean absolute error -- the typical miss, in seconds;
* median absolute error (unweighted) -- robust to a few badly missed cells;
* weighted R-squared -- the share of variance explained *within the scored
  set*. R-squared is relative to the spread of that set: on a small or
  homogeneous set (one settlement class, one held-out fold) a model with small
  absolute errors can still score near or below zero. It is therefore reported
  alongside absolute errors and never alone, and it is undefined (NaN) when
  the scored set has no variance.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from ..models.base import sample_weights

METRIC_NAMES: tuple[str, ...] = ("mae", "median_ae", "r2")


def weighted_metrics(y: np.ndarray, yhat: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    """Weighted MAE, median absolute error and weighted R-squared.

    Returns NaN for every metric when there is nothing to score, and NaN for
    R-squared when the weighted variance of ``y`` is zero.
    """
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if not (len(y) == len(yhat) == len(weights)):
        raise ValueError("y, yhat and weights must have the same length.")
    total = weights.sum() if len(y) else 0.0
    if not total > 0:
        return {"mae": float("nan"), "median_ae": float("nan"), "r2": float("nan")}
    error = np.abs(y - yhat)
    mean = (weights * y).sum() / total
    ss_total = float((weights * (y - mean) ** 2).sum())
    ss_residual = float((weights * (y - yhat) ** 2).sum())
    return {
        "mae": float((weights * error).sum() / total),
        "median_ae": float(np.median(error)),
        "r2": 1.0 - ss_residual / ss_total if ss_total > 0 else float("nan"),
    }


def score(
    predictions: pd.DataFrame,
    weight_scheme: str,
    by: Sequence[str] = (),
) -> pd.DataFrame:
    """Score a table of predictions, overall or within groups.

    ``predictions`` needs the columns ``y``, ``yhat`` and ``n`` (the sample
    count used for weighting) plus any grouping columns. Returns one row per
    group with ``n_cells`` and the metrics; with ``by=()`` a single row.
    """
    for column in ("y", "yhat", "n", *by):
        if column not in predictions.columns:
            raise KeyError(f"Predictions have no column {column!r}.")

    def one(frame: pd.DataFrame) -> dict[str, float]:
        weights = sample_weights(frame["n"], weight_scheme)
        return {
            "n_cells": int(len(frame)),
            **weighted_metrics(frame["y"].to_numpy(), frame["yhat"].to_numpy(), weights),
        }

    columns = [*by, "n_cells", *METRIC_NAMES]
    if not by:
        return pd.DataFrame([one(predictions)], columns=columns)
    rows = []
    for key, frame in predictions.groupby(list(by), sort=True):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key, strict=True)), **one(frame)})
    return pd.DataFrame(rows, columns=columns)
