"""Evaluation: cross-validation, confidence intervals, and robustness.

This module turns the point estimates from :mod:`xbridge_qos.falm` and
:mod:`xbridge_qos.selection` into statistically defensible results -- the tables
a reviewer will scrutinise.

What it provides
----------------
* **FALM cross-validation** (:func:`falm_cv_table`): pooled out-of-fold
  leave-one-corridor-out (LOCO) and leave-one-source-chain-out (LOSO) error, per
  settlement class, with an ablation against a finality-floor-free variant to
  isolate the value of the floor term -- the term whose absence produced the
  physically implausible predictions of the prior "network-aware" work. LOSO is
  the stringent test that the finality structure transfers to chains never seen
  in training.
* **Policy comparison** (:func:`evaluate_policies`): the coverage / violation /
  cost of every selection policy at representative SLAs, with bootstrap
  confidence intervals.
* **Robustness / what-if**: a single-slot-finality counterfactual
  (:func:`single_slot_finality_scenario`; SSF finalises within one ~12 s slot),
  per-protocol outages (:func:`protocol_outage_scenario`), and the tail-vs-median
  SLA-design gap (:func:`tail_vs_median_gap`).

A note on the bootstrap
-----------------------
The released QoS data are *aggregated quartiles* over underlying transfers, not
the raw transfers themselves, so a transfer-level bootstrap is impossible. We
therefore use a **case (nonparametric) bootstrap over the observed units** --
QoS cells for the fit metrics, corridors for the coverage metrics -- which
quantifies uncertainty due to the finite set of corridors and protocols
observed. This is the appropriate and honest resampling scheme for this data
regime; confidence intervals are percentile intervals. When the raw dumps are
available, the same functions accept a per-transfer frame unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from . import config
from . import selection as sel
from .falm import FALM, finality_gap_summary

CORRIDOR_KEYS = sel.CORRIDOR_KEYS
_CLASSES = ("overall",) + config.SETTLEMENT_CLASSES
_METRIC_NAMES = ("mae", "median_ae", "r2")


# ---------------------------------------------------------------------------
# Weighted regression metrics
# ---------------------------------------------------------------------------
def weighted_regression_metrics(
    y: np.ndarray, yhat: np.ndarray, w: np.ndarray
) -> dict[str, float]:
    """Sample-weighted MAE, median absolute error, and R^2.

    Errors are in the metric's own unit (seconds for latency). R^2 is the
    weighted coefficient of determination; it is NaN when the target has no
    weighted variance. The median absolute error is unweighted, as a robust
    companion to the weighted mean.
    """
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    w = np.asarray(w, dtype=float)
    if w.sum() <= 0 or len(y) == 0:
        return {"mae": float("nan"), "median_ae": float("nan"),
                "r2": float("nan"), "n": int(len(y))}
    ae = np.abs(y - yhat)
    mae = float((w * ae).sum() / w.sum())
    median_ae = float(np.median(ae))
    ybar = (w * y).sum() / w.sum()
    ss_tot = float((w * (y - ybar) ** 2).sum())
    ss_res = float((w * (y - yhat) ** 2).sum())
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {"mae": mae, "median_ae": median_ae, "r2": r2, "n": int(len(y))}


# ---------------------------------------------------------------------------
# Bootstrap machinery
# ---------------------------------------------------------------------------
def _percentile_ci(samples: Sequence[float], ci: tuple[float, float]) -> tuple[float, float]:
    arr = np.asarray(samples, dtype=float)
    if np.all(np.isnan(arr)):
        return float("nan"), float("nan")
    lo, hi = np.nanpercentile(arr, list(ci))
    return float(lo), float(hi)


def bootstrap_statistic(
    units: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], Mapping[str, float]],
    n_boot: int,
    seed: int,
    ci: tuple[float, float] = (2.5, 97.5),
) -> dict[str, dict[str, float]]:
    """Case bootstrap: resample rows of ``units`` and recompute ``statistic``.

    Returns ``{stat_name: {"point": ..., "lo": ..., "hi": ...}}``. The point
    estimate is on the full sample; ``lo``/``hi`` are percentile-interval bounds
    over ``n_boot`` resamples (NaN when ``n_boot <= 0``). Deterministic given
    ``seed``.
    """
    point = dict(statistic(units))
    if n_boot <= 0:
        return {k: {"point": float(v), "lo": float("nan"), "hi": float("nan")}
                for k, v in point.items()}
    rng = np.random.default_rng(seed)
    n = len(units)
    draws: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        res = statistic(units.iloc[idx])
        for k in point:
            draws[k].append(float(res.get(k, np.nan)))
    out = {}
    for k, v in point.items():
        lo, hi = _percentile_ci(draws[k], ci)
        out[k] = {"point": float(v), "lo": lo, "hi": hi}
    return out


# ---------------------------------------------------------------------------
# FALM cross-validation
# ---------------------------------------------------------------------------
@dataclass
class CVResult:
    scheme: str
    metric: str
    target: str
    oof: pd.DataFrame            # out-of-fold predictions (one row per test cell)
    fold_metrics: pd.DataFrame   # per-fold overall metrics
    n_unseen_overhead: int       # test cells whose (protocol,direction) was unseen in training


def _fold_keys(work: pd.DataFrame, scheme: str) -> list[str]:
    if scheme == "loco":
        return CORRIDOR_KEYS
    if scheme == "loso":
        return ["src"]
    raise ValueError(f"unknown CV scheme {scheme!r} (use 'loco' or 'loso')")


def cross_validate_falm(
    fit_df: pd.DataFrame,
    scheme: str,
    metric: str = "latency",
    target: str = "Q2",
    model_cfg: config.ModelConfig = config.MODEL,
    min_train: int = 10,
) -> CVResult:
    """Pooled out-of-fold cross-validation of FALM.

    For each fold (a corridor for LOCO, a source chain for LOSO) the model is
    fit on the complement and used to predict the held-out cells. Predictions
    are pooled across folds; :func:`falm_cv_table` computes metrics on the pool.
    """
    col = f"{metric}_{target}"
    work = fit_df[fit_df[col].notna()].copy()
    group_cols = _fold_keys(work, scheme)
    # Group by a scalar when there is a single fold key (LOSO) to avoid the
    # single-element-list groupby deprecation; str(key) handles both forms.
    by = group_cols[0] if len(group_cols) == 1 else group_cols

    oof_frames: list[pd.DataFrame] = []
    fold_rows: list[dict] = []
    n_unseen = 0
    for key, test in work.groupby(by, sort=True):
        train = work.drop(index=test.index)
        if len(train) < min_train or train[col].notna().sum() == 0:
            continue
        model = FALM(model_cfg).fit(train, metric=metric, target=target)
        yhat = model.predict(test)

        # count test cells whose overhead (protocol,direction) was unseen in fit
        train_combos = set(map(tuple, train[["protocol", "direction"]].values.tolist()))
        unseen = sum(
            (p, d) not in train_combos
            for p, d in test[["protocol", "direction"]].values.tolist()
        )
        n_unseen += int(unseen)

        rec = test[CORRIDOR_KEYS + ["src", "protocol", "settlement_class", "n"]].copy()
        rec["y"] = test[col].to_numpy(dtype=float)
        rec["yhat"] = yhat
        oof_frames.append(rec)

        w = config.sample_weights_from_n(test["n"].to_numpy(), model_cfg.sample_weight)
        fm = weighted_regression_metrics(rec["y"].to_numpy(), rec["yhat"].to_numpy(), w)
        fold_rows.append({"fold": str(key), "n_cells": fm["n"],
                          "mae": fm["mae"], "median_ae": fm["median_ae"], "r2": fm["r2"]})

    oof = (pd.concat(oof_frames, ignore_index=True)
           if oof_frames else pd.DataFrame(
               columns=CORRIDOR_KEYS + ["src", "protocol", "settlement_class", "n", "y", "yhat"]))
    return CVResult(scheme, metric, target, oof, pd.DataFrame(fold_rows), n_unseen)


def _cv_pool_statistic(oof: pd.DataFrame, weight_scheme: str) -> dict[str, float]:
    """Weighted metrics on a pool of OOF predictions, overall and per class."""
    out: dict[str, float] = {}
    for grp in _CLASSES:
        sub = oof if grp == "overall" else oof[oof["settlement_class"] == grp]
        if len(sub) == 0:
            for m in _METRIC_NAMES:
                out[f"{grp}.{m}"] = float("nan")
            continue
        w = config.sample_weights_from_n(sub["n"].to_numpy(), weight_scheme)
        mm = weighted_regression_metrics(sub["y"].to_numpy(), sub["yhat"].to_numpy(), w)
        for m in _METRIC_NAMES:
            out[f"{grp}.{m}"] = mm[m]
    return out


def falm_cv_table(
    dataset,
    schemes: Sequence[str] = config.EXPERIMENT.cv_schemes,
    targets: Sequence[str] = ("Q2", "Q3"),
    include_ablation: bool = True,
    n_boot: int | None = None,
    model_cfg: config.ModelConfig = config.MODEL,
    exp_cfg: config.ExperimentConfig = config.EXPERIMENT,
) -> pd.DataFrame:
    """Tidy CV table: (scheme, target, model, class) x (mae, median_ae, r2) with CIs.

    ``model`` is ``"falm"`` and, when ``include_ablation``, ``"no_floor"`` -- an
    otherwise-identical model whose finality floor is set to zero, so it reduces
    to a per-(protocol, direction) baseline. Comparing the two isolates how much
    the finality-floor term buys (and, on the finality class, its necessity: the
    no-floor model has no way to reach ~1000 s predictions without it).
    """
    n_boot = exp_cfg.bootstrap_iters if n_boot is None else n_boot
    fit_full = dataset.fit_frame(model_cfg)
    variants = {"falm": fit_full}
    if include_ablation:
        variants["no_floor"] = with_finality_floor(fit_full, zero=True)

    rows: list[dict] = []
    for model_name, frame in variants.items():
        for scheme in schemes:
            for target in targets:
                cv = cross_validate_falm(frame, scheme, "latency", target, model_cfg)
                if cv.oof.empty:
                    continue
                boot = bootstrap_statistic(
                    cv.oof, lambda df: _cv_pool_statistic(df, model_cfg.sample_weight),
                    n_boot, seed=exp_cfg.random_seed,
                )
                for grp in _CLASSES:
                    for m in _METRIC_NAMES:
                        stat = boot[f"{grp}.{m}"]
                        rows.append({
                            "model": model_name, "scheme": scheme, "target": target,
                            "settlement_class": grp, "metric": m,
                            "value": stat["point"], "ci_lo": stat["lo"], "ci_hi": stat["hi"],
                            "n_cells": int((cv.oof["settlement_class"] == grp).sum())
                            if grp != "overall" else int(len(cv.oof)),
                            "n_unseen_overhead": cv.n_unseen_overhead,
                        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Finality-floor manipulation (for scenarios and the ablation)
# ---------------------------------------------------------------------------
def with_finality_floor(
    qos: pd.DataFrame,
    eth_finality_s: float | None = None,
    zero: bool = False,
) -> pd.DataFrame:
    """Return a copy of ``qos`` with a recomputed ``finality_floor_s`` column.

    * ``zero=True`` sets every floor to 0 (the ablation model).
    * ``eth_finality_s`` overrides the Ethereum-domain floor (the single-slot-
      finality counterfactual); non-Ethereum-domain chains keep their declared
      floors.
    Because FALM reads the floor from this column, a counterfactual is obtained
    by predicting with a modified column -- no re-fit of the structural
    coefficients is required.
    """
    out = qos.copy()
    if zero:
        out["finality_floor_s"] = 0.0
    elif eth_finality_s is not None:
        out["finality_floor_s"] = out["src"].map(
            lambda c: eth_finality_s if c in config.ETHEREUM_FINALITY_DOMAIN
            else config.finality_floor_seconds(c)
        )
    return out


# ---------------------------------------------------------------------------
# Policy evaluation with confidence intervals
# ---------------------------------------------------------------------------
def _policy_corridor_outcomes(
    qos: pd.DataFrame, sla: sel.SLA, policy: sel.SelectionPolicy, demand_weights: pd.DataFrame
) -> pd.DataFrame:
    """Per-corridor decision outcomes for one policy, in a fixed corridor order."""
    out = sel.select_all(qos, sla, policy)
    cov = sel.coverable(qos, sla)[CORRIDOR_KEYS + ["coverable"]]
    merged = out.merge(cov, on=CORRIDOR_KEYS).merge(
        demand_weights[CORRIDOR_KEYS + ["demand_weight", "demand_covered"]],
        on=CORRIDOR_KEYS, how="left",
    )
    return merged.sort_values(CORRIDOR_KEYS).reset_index(drop=True)


def _coverage_statistic(df: pd.DataFrame, weighting: str) -> dict[str, float]:
    """Weighted coverage / violation / cost over a corridor frame.

    ``weighting`` is "unweighted" (uniform) or "demand" (by ``demand_weight``,
    uncovered corridors contributing zero). Mirrors the aggregation in
    :func:`selection.sla_coverage`, applied to bootstrap-resampled corridors.
    """
    if weighting == "unweighted":
        w = np.ones(len(df), dtype=float)
    else:
        w = np.nan_to_num(df["demand_weight"].to_numpy(dtype=float), nan=0.0)
    meets = df["meets_sla"].to_numpy()
    committed = df["committed"].to_numpy()
    cost = df["median_cost_usd"].to_numpy(dtype=float)
    cov = df["coverable"].to_numpy()
    tot = w.sum()

    def wfrac(mask):
        return float((w * mask).sum() / tot) if tot > 0 else float("nan")

    comm_w = (w * committed).sum()
    served_mask = meets & np.isfinite(cost)
    served_w = w * served_mask
    return {
        "coverable_frac": wfrac(cov),
        "served_frac": wfrac(meets),
        "violation_rate": (float((w * (committed & ~meets)).sum() / comm_w)
                           if comm_w > 0 else float("nan")),
        "mean_cost_served_usd": (float((served_w * np.where(served_mask, cost, 0.0)).sum()
                                       / served_w.sum()) if served_w.sum() > 0 else float("nan")),
    }


def evaluate_policies(
    dataset,
    policies: Mapping[str, sel.SelectionPolicy] | None = None,
    targets_s: Sequence[float] = (60.0, 300.0, 900.0),
    weightings: Sequence[str] = ("unweighted", "demand"),
    n_boot: int | None = None,
    model_cfg: config.ModelConfig = config.MODEL,
    exp_cfg: config.ExperimentConfig = config.EXPERIMENT,
    qos: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Coverage / violation / cost per policy at representative SLAs, with CIs.

    Bootstrap resamples corridors and reuses the *same* resample indices across
    policies (and targets, which share the corridor set), so policy differences
    are paired. ``qos`` defaults to the measured matrix but can be a
    FALM-predicted matrix for model-driven evaluation.
    """
    n_boot = exp_cfg.bootstrap_iters if n_boot is None else n_boot
    qos = dataset.qos if qos is None else qos
    dw = dataset.demand_weights
    policies = policies or sel.default_policies(exp_cfg.random_seed)

    # Precompute per-corridor outcomes once (choices don't change under
    # resampling; only the corridor set does).
    outcomes: dict[tuple[str, float], pd.DataFrame] = {}
    for target in targets_s:
        sla = sel.SLA(latency_target_s=float(target),
                      sla_quantile=exp_cfg.sla_quantile, min_n=exp_cfg.min_n_for_selection)
        for name, policy in policies.items():
            outcomes[(name, float(target))] = _policy_corridor_outcomes(qos, sla, policy, dw)

    n_corr = len(next(iter(outcomes.values())))
    rng = np.random.default_rng(exp_cfg.random_seed)
    boot_idx = [rng.integers(0, n_corr, n_corr) for _ in range(n_boot)] if n_boot > 0 else []

    rows: list[dict] = []
    for (name, target), merged in outcomes.items():
        for weighting in weightings:
            point = _coverage_statistic(merged, weighting)
            samples: dict[str, list[float]] = {k: [] for k in point}
            for idx in boot_idx:
                res = _coverage_statistic(merged.iloc[idx], weighting)
                for k in point:
                    samples[k].append(res[k])
            row = {"latency_target_s": float(target), "policy": name, "weighting": weighting}
            for k, v in point.items():
                row[k] = v
                if boot_idx:
                    lo, hi = _percentile_ci(samples[k], (2.5, 97.5))
                    row[f"{k}_lo"], row[f"{k}_hi"] = lo, hi
            n_units = (n_corr if weighting == "unweighted"
                       else int(merged["demand_covered"].fillna(False).sum()))
            row["n_corridors"] = n_units
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Robustness / what-if
# ---------------------------------------------------------------------------
def _model_predicted_qos(dataset, floor_qos: pd.DataFrame,
                         model_cfg: config.ModelConfig) -> pd.DataFrame:
    """Predict latency for every cell with FALM (fit on historical data).

    Returns a QoS frame whose latency Q2/Q3 are model predictions under
    ``floor_qos``'s finality-floor column (cost is left as measured). Q3 is
    clamped to be at least Q2 for monotonicity.
    """
    fit = dataset.fit_frame(model_cfg)
    m2 = FALM(model_cfg).fit(fit, "latency", "Q2")
    m3 = FALM(model_cfg).fit(fit, "latency", "Q3")
    p2 = m2.predict(floor_qos)
    p3 = np.maximum(m3.predict(floor_qos), p2)
    return sel.override_latency(floor_qos, {"Q2": p2, "Q3": p3})


def single_slot_finality_scenario(
    dataset,
    eth_finality_s: float = 12.0,
    policy: sel.SelectionPolicy | None = None,
    exp_cfg: config.ExperimentConfig = config.EXPERIMENT,
    model_cfg: config.ModelConfig = config.MODEL,
) -> pd.DataFrame:
    """Counterfactual coverage if Ethereum reached single-slot finality.

    Fits FALM on historical data, then predicts latency under (i) the status-quo
    finality floor and (ii) a reduced Ethereum-domain floor (``eth_finality_s``,
    one ~12 s slot -- the target of single-slot-finality proposals). Selection is
    run on both, so the only difference is the floor -- isolating how much a
    finality upgrade would expand SLA coverage. Both curves are model-predicted
    (apples-to-apples).
    """
    policy = policy or sel.SlaAwareMinCost()
    pol = {policy.name: policy}
    grid = exp_cfg.sla_latency_grid_s
    dw = dataset.demand_weights

    sq = _model_predicted_qos(dataset, dataset.qos, model_cfg)
    ssf = _model_predicted_qos(
        dataset, with_finality_floor(dataset.qos, eth_finality_s=eth_finality_s), model_cfg)

    cov_sq = sel.sla_coverage(sq, pol, grid, dw).assign(scenario="status_quo")
    cov_ssf = sel.sla_coverage(ssf, pol, grid, dw).assign(
        scenario=f"single_slot_finality_{eth_finality_s:g}s")
    return pd.concat([cov_sq, cov_ssf], ignore_index=True)


def protocol_outage_scenario(
    dataset,
    targets_s: Sequence[float] | None = None,
    policy: sel.SelectionPolicy | None = None,
    exp_cfg: config.ExperimentConfig = config.EXPERIMENT,
) -> pd.DataFrame:
    """Coverage when each protocol is removed in turn (systemic dependence).

    Reports the coverable fraction (SLA-aware ceiling) with all protocols and
    with each one withheld, exposing which protocols are load-bearing for which
    latency regimes (e.g. intent bridges for sub-minute SLAs).

    The corridor universe is held *fixed* at the full set: a corridor whose only
    protocol is the withheld one becomes uncoverable rather than disappearing
    from the denominator, so removing a protocol can only lower coverage. (This
    is why coverage is computed directly here rather than via ``sla_coverage``,
    which derives its corridor set from the data it is given.)
    """
    grid = targets_s if targets_s is not None else exp_cfg.sla_latency_grid_s
    qos = dataset.qos
    dw = dataset.demand_weights

    base_idx = pd.MultiIndex.from_frame(sel.corridors(qos)[CORRIDOR_KEYS])
    w_full = dw.set_index(CORRIDOR_KEYS)["demand_weight"].reindex(base_idx)
    w_arr = np.nan_to_num(w_full.to_numpy(dtype=float), nan=0.0)
    n_demand = int(w_full.notna().sum())

    rows: list[dict] = []
    for removed in ("none",) + config.PROTOCOLS:
        q = qos if removed == "none" else qos[qos["protocol"] != removed]
        for target in grid:
            sla = sel.SLA(latency_target_s=float(target),
                          sla_quantile=exp_cfg.sla_quantile, min_n=exp_cfg.min_n_for_selection)
            cov = (sel.coverable(q, sla).set_index(CORRIDOR_KEYS)["coverable"]
                   .reindex(base_idx, fill_value=False).to_numpy())
            rows.append({"removed_protocol": removed, "latency_target_s": float(target),
                         "weighting": "unweighted", "coverable_frac": float(cov.mean()),
                         "n_corridors": len(base_idx)})
            dem = float((cov * w_arr).sum() / w_arr.sum()) if w_arr.sum() > 0 else float("nan")
            rows.append({"removed_protocol": removed, "latency_target_s": float(target),
                         "weighting": "demand", "coverable_frac": dem, "n_corridors": n_demand})
    return pd.DataFrame(rows)


def tail_vs_median_gap(
    dataset,
    exp_cfg: config.ExperimentConfig = config.EXPERIMENT,
) -> pd.DataFrame:
    """The cost of designing an SLA on the median instead of the tail.

    Compares the tail-aware policy with the median-only policy across the SLA
    grid, surfacing the tail-violation rate a median-based design would incur
    while appearing to meet the target.
    """
    pol = {"sla_aware_min_cost": sel.SlaAwareMinCost(),
           "median_only_min_cost": sel.MedianOnlyMinCost()}
    cov = sel.sla_coverage(dataset.qos, pol, exp_cfg.sla_latency_grid_s, dataset.demand_weights)
    keep = ["latency_target_s", "policy", "weighting",
            "served_frac", "violation_rate", "mean_cost_served_usd"]
    return cov[keep].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_all_evaluations(
    dataset,
    model_cfg: config.ModelConfig = config.MODEL,
    exp_cfg: config.ExperimentConfig = config.EXPERIMENT,
    n_boot: int | None = None,
) -> dict[str, pd.DataFrame]:
    """Run every evaluation and return a dict of result tables.

    This is the single call the experiment orchestrator uses; each table is
    ready to be written to ``results/`` and rendered by :mod:`xbridge_qos.plots`.
    """
    return {
        "falm_cv": falm_cv_table(dataset, n_boot=n_boot, model_cfg=model_cfg, exp_cfg=exp_cfg),
        "finality_gap": finality_gap_summary(dataset.qos),
        "policies": evaluate_policies(dataset, n_boot=n_boot, model_cfg=model_cfg, exp_cfg=exp_cfg),
        "single_slot_finality": single_slot_finality_scenario(
            dataset, exp_cfg=exp_cfg, model_cfg=model_cfg),
        "protocol_outage": protocol_outage_scenario(dataset, exp_cfg=exp_cfg),
        "tail_vs_median": tail_vs_median_gap(dataset, exp_cfg=exp_cfg),
    }
