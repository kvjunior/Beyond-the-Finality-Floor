"""FALM: the Finality-Aware Latency Model.

FALM is a deliberately *white-box* model of cross-chain transfer latency. For a
(corridor, protocol) cell it predicts a chosen latency quantile as

    L_q(cell) = w_class * FinalityFloor(src_domain) + overhead_q(protocol, dir)

where

* ``FinalityFloor(src_domain)`` is a **known physical constant** (config): the
  hard-finality latency of the source chain's settlement domain. Ethereum and
  its rollups take ~768 s (two epochs; reverting finality would require slashing
  >= 1/3 of stake -- Buterin & Griffith 2017; Buterin et al. 2020), whereas
  independent fast-finality L1s take a few seconds.
* ``w_class`` is a **fitted finality-sensitivity weight per settlement class**:
  how much of the source-domain *hard*-finality floor a class's latency actually
  scales with. It is the number that quantifies the paper's thesis:
    - ``w_finality ~ 1`` -- hard-finality bridges (CCTP, CCIP) track finality
      (empirically ~1.3, the excess being attestation + destination inclusion);
    - ``w_relayer`` small (~0.08) -- relayer/DVN bridges wait a fixed *soft*-
      finality confirmation depth (~200 s from Ethereum), so their latency is
      largely finality-INSENSITIVE and the small fixed wait is absorbed by the
      overhead term (Augusto et al. 2025);
    - ``w_intent ~ 0`` -- intent bridges have a solver front liquidity and settle
      the user leg in seconds, decoupling user latency from finality; the
      finality-scale wait is shifted onto the solver's refund path and does not
      appear in user latency (Augusto et al. 2026).
* ``overhead_q(protocol, dir)`` is a **non-negative per-(protocol, direction)
  intercept** capturing protocol processing plus destination-inclusion time at
  quantile ``q`` -- and, for L2 sources, the L2-state-publication time before L1
  finality. It separates, e.g., Stargate Bus (batched) from Stargate OFT.

The model is fit by **bounded-variable least squares** (weighted by cell sample
size). The key constraint ``w_finality >= 1`` together with ``overhead >= 0``
*guarantees by construction* that finality-class predictions never fall below
the source finality floor -- the physical-plausibility property whose absence
sank the prior "network-aware" work. That guarantee is also asserted by the test
suite (:mod:`xbridge_qos.tests`).

Because the model is additive with a handful of interpretable coefficients, it
is honest about what it can and cannot explain: hard-finality latency is almost
entirely finality-determined (high fit), whereas relayer/intent latencies are
governed by protocol-specific confirmation and solver dynamics (more residual).
That asymmetry is a finding, not a defect, and is reported per settlement class.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from . import config

logger = logging.getLogger(__name__)

_WEIGHT_PREFIX = "w"      # finality-sensitivity, one per settlement class
_OVERHEAD_PREFIX = "c"    # overhead, one per (protocol, direction)


def _weight_feature(settlement_class: str) -> str:
    return f"{_WEIGHT_PREFIX}[{settlement_class}]"


def _overhead_feature(protocol: str, direction: str) -> str:
    return f"{_OVERHEAD_PREFIX}[{protocol}|{direction}]"


@dataclass
class FALM:
    """Finality-Aware Latency Model.

    Fit one instance per (metric, target-quantile) pair -- e.g. latency-Q2 for
    the median and latency-Q3 for the tail. After :meth:`fit`, the learned
    coefficients are available via :meth:`coefficients` and
    :meth:`finality_sensitivity`, and predictions via :meth:`predict`.
    """

    model_cfg: config.ModelConfig = field(default_factory=lambda: config.MODEL)

    # learned state (populated by ``fit``)
    metric_: str | None = None
    target_: str | None = None
    feature_names_: list[str] = field(default_factory=list)
    coef_: np.ndarray | None = None
    fitted_: bool = False

    # ---- feature construction --------------------------------------------
    def _target_column(self, metric: str, target: str) -> str:
        return f"{metric}_{target}"

    def _design(
        self,
        df: pd.DataFrame,
        feature_names: Sequence[str] | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        """Build the design matrix for ``df``.

        Columns are one finality-sensitivity weight per settlement class present
        followed by one overhead intercept per (protocol, direction) present. At
        fit time ``feature_names`` is ``None`` and the columns are derived from
        ``df``; at prediction time the caller passes the fitted ``feature_names``
        so columns align, and any (protocol, direction) overhead not seen during
        fitting is skipped (those cells use only the finality term).
        """
        if feature_names is None:
            classes_present = list(dict.fromkeys(df["settlement_class"]))
            weight_feats = [
                _weight_feature(k)
                for k in config.SETTLEMENT_CLASSES
                if k in classes_present
            ]
            overhead_feats = [
                _overhead_feature(p, d)
                for p, d in df[["protocol", "direction"]]
                .drop_duplicates()
                .itertuples(index=False)
            ]
            names = weight_feats + overhead_feats
        else:
            names = list(feature_names)
            seen = set(names)
            unseen = sorted(
                {
                    _overhead_feature(p, d)
                    for p, d in df[["protocol", "direction"]]
                    .drop_duplicates()
                    .itertuples(index=False)
                }
                - seen
            )
            if unseen:
                logger.debug(
                    "predict: %d (protocol,direction) overhead(s) unseen in fit; "
                    "using finality term only for those: %s",
                    len(unseen), unseen,
                )

        # Vectorised assembly (equivalent to a per-row fill, but without the
        # ``DataFrame.iterrows`` anti-pattern). Each row places its source floor
        # in its settlement-class weight column and a 1 in its (protocol,
        # direction) overhead column; columns absent from ``names`` are skipped.
        index = {name: j for j, name in enumerate(names)}
        n = len(df)
        X = np.zeros((n, len(names)), dtype=float)
        rows = np.arange(n)
        floors = df["finality_floor_s"].to_numpy(dtype=float)

        w_cols = (
            df["settlement_class"]
            .map(lambda k: index.get(_weight_feature(k), -1))
            .to_numpy()
        )
        m = w_cols >= 0
        X[rows[m], w_cols[m]] = floors[m]

        o_keys = df["protocol"].astype(str) + "|" + df["direction"].astype(str)
        o_cols = (
            o_keys.map(lambda k: index.get(f"{_OVERHEAD_PREFIX}[{k}]", -1)).to_numpy()
        )
        m = o_cols >= 0
        X[rows[m], o_cols[m]] = 1.0
        return X, names

    def _bounds(self, names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        lb = np.zeros(len(names), dtype=float)
        ub = np.full(len(names), np.inf, dtype=float)
        finality_w = _weight_feature("finality")
        for j, name in enumerate(names):
            if name == finality_w:
                lb[j] = self.model_cfg.w_finality_lower_bound
        return lb, ub

    # ---- fitting ----------------------------------------------------------
    def fit(self, df: pd.DataFrame, metric: str = "latency", target: str = "Q2") -> "FALM":
        """Fit the model to the given cells for one metric/quantile.

        ``df`` should already be restricted to fit-eligible cells (sufficient
        sample size); rows with a missing target value are dropped here.
        """
        col = self._target_column(metric, target)
        if col not in df.columns:
            raise KeyError(f"Target column {col!r} not present.")
        work = df[df[col].notna()].copy()
        if work.empty:
            raise ValueError(f"No rows with a non-missing {col} to fit.")

        X, names = self._design(work)
        y = work[col].to_numpy(dtype=float)
        w = config.sample_weights_from_n(work["n"].to_numpy(), self.model_cfg.sample_weight)
        sw = np.sqrt(w)
        A = X * sw[:, None]
        b = y * sw

        lb, ub = self._bounds(names)
        res = lsq_linear(A, b, bounds=(lb, ub), method="bvls", max_iter=10000)

        self.metric_, self.target_ = metric, target
        self.feature_names_ = names
        self.coef_ = res.x
        self.fitted_ = True
        return self

    def _check_fitted(self) -> None:
        if not self.fitted_ or self.coef_ is None:
            raise RuntimeError("FALM is not fitted; call fit() first.")

    # ---- prediction -------------------------------------------------------
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict the fitted quantile for the given cells.

        Enforces the finality-floor invariant for finality-class rows when
        ``model_cfg.enforce_finality_floor`` is set (a no-op given
        ``w_finality >= 1``, retained as defence in depth), and clips all
        predictions to be non-negative.
        """
        self._check_fitted()
        X, _ = self._design(df, feature_names=self.feature_names_)
        yhat = X @ self.coef_
        if self.model_cfg.enforce_finality_floor:
            is_fin = (df["settlement_class"] == "finality").to_numpy()
            floors = df["finality_floor_s"].to_numpy(dtype=float)
            yhat = np.where(is_fin, np.maximum(yhat, floors), yhat)
        return np.maximum(yhat, 0.0)

    # ---- interpretation ---------------------------------------------------
    def coefficients(self) -> pd.DataFrame:
        """Return all learned coefficients as a tidy, labelled table."""
        self._check_fitted()
        rows = []
        for name, val in zip(self.feature_names_, self.coef_):
            kind = "finality_sensitivity" if name.startswith(_WEIGHT_PREFIX + "[") else "overhead_s"
            rows.append({"feature": name, "kind": kind, "value": float(val)})
        return pd.DataFrame(rows)

    def finality_sensitivity(self) -> dict[str, float]:
        """The fitted ``w_class`` per settlement class -- the thesis in numbers."""
        self._check_fitted()
        out = {}
        for k in config.SETTLEMENT_CLASSES:
            name = _weight_feature(k)
            if name in self.feature_names_:
                out[k] = float(self.coef_[self.feature_names_.index(name)])
        return out

    # ---- scoring ----------------------------------------------------------
    def score(self, df: pd.DataFrame, metric: str | None = None,
              target: str | None = None) -> dict:
        """Weighted fit metrics (overall and per settlement class).

        Returns the sample-size-weighted MAE and a sample-size-weighted R^2 in
        the metric's own unit (seconds for latency), plus the (unweighted)
        median absolute error as a robust companion.
        """
        self._check_fitted()
        metric = metric or self.metric_
        target = target or self.target_
        col = self._target_column(metric, target)
        work = df[df[col].notna()].copy()
        y = work[col].to_numpy(dtype=float)
        yhat = self.predict(work)
        w = config.sample_weights_from_n(work["n"].to_numpy(), self.model_cfg.sample_weight)

        def _metrics(mask: np.ndarray) -> dict:
            if not mask.any():
                return {"n_cells": 0, "mae": float("nan"),
                        "median_ae": float("nan"), "r2": float("nan")}
            yy, hh, ww = y[mask], yhat[mask], w[mask]
            ae = np.abs(yy - hh)
            mae = float(np.sum(ww * ae) / np.sum(ww))
            med = float(np.median(ae))
            ybar = np.sum(ww * yy) / np.sum(ww)
            ss_tot = np.sum(ww * (yy - ybar) ** 2)
            ss_res = np.sum(ww * (yy - hh) ** 2)
            r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
            return {"n_cells": int(mask.sum()), "mae": mae, "median_ae": med, "r2": r2}

        result = {"overall": _metrics(np.ones(len(work), dtype=bool))}
        classes = work["settlement_class"].to_numpy()
        for k in config.SETTLEMENT_CLASSES:
            result[k] = _metrics(classes == k)
        return result


def finality_gap_summary(qos: pd.DataFrame) -> pd.DataFrame:
    """Descriptive: how far each settlement class sits from the finality floor.

    For each class, the ratio (observed median latency / source finality floor)
    summarises whether it pays finality (ratio >= 1, finality class) or beats it
    (ratio << 1, intent class). This is a model-free companion to the fitted
    finality-sensitivity weights.
    """
    df = qos[qos["latency_Q2"].notna()].copy()
    df["latency_over_floor"] = df["latency_Q2"] / df["finality_floor_s"]
    return (
        df.groupby("settlement_class")["latency_over_floor"]
        .agg(["count", "median", "min", "max"])
        .rename(columns={"median": "median_ratio"})
        .reset_index()
    )
