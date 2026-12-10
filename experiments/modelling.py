"""E03, E04, E05 and E12: identification and out-of-sample accuracy of the models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..models import base as model_base
from ..models import identifiability
from ..models.base import fit_eligible, sample_weights
from ..models.registry import build_model
from ..validation import inference, metrics
from ..validation.schemes import SCHEMES
from .base import Context, Tables, score_groups, with_keys

FALM_FAMILY: tuple[str, ...] = ("falm", "falm_free_weight", "falm_v1")
STRUCTURED: tuple[str, ...] = (
    "falm", "falm_free_weight", "falm_v1", "no_floor", "protocol_mean",
    "family_indicator", "domain_indicator", "chain_effects",
)  # fmt: skip
COLLABORATIVE: tuple[str, ...] = ("upcc", "ipcc", "uipcc", "pmf", "bmf", "nimf")
# Schemes whose folds are few enough, and meaningful enough, to report one by one.
FOLDWISE_SCHEMES: tuple[str, ...] = ("source", "domain")


# ---------------------------------------------------------------------------
# E03
# ---------------------------------------------------------------------------
def _refit_bootstrap(ctx: Context, target: str, cluster: str | None) -> list[dict]:
    """Bootstrap of the fitted floor coefficients, refitting on every resample.

    A resample in which a coefficient is not identified contributes no value
    for it; ``share_estimated`` reports how often it could be estimated.
    """
    cfg = ctx.cfg
    cells = fit_eligible(ctx.cells, cfg, target)
    names = ("w[finality]", "w[relayer]")

    def estimate(frame: pd.DataFrame) -> list[float]:
        table = build_model("falm_free_weight", cfg, ctx.registry).fit(frame, target).parameters()
        table = table.set_index("parameter")
        return [
            float(table.loc[name, "value"])
            if name in table.index
            and table.loc[name, "status"] in (model_base.ESTIMATED, model_base.AT_BOUND)
            else float("nan")
            for name in names
        ]

    point = estimate(cells)
    rng = np.random.default_rng(cfg.seed)
    n_boot = cfg.bootstrap.iterations
    draws = np.full((n_boot, len(names)), np.nan)
    if cluster is None:
        for b in range(n_boot):
            draws[b] = estimate(
                cells.iloc[rng.integers(0, len(cells), len(cells))].reset_index(drop=True)
            )
    else:
        labels = cells[cluster].to_numpy(dtype=object)
        groups = [np.flatnonzero(labels == value) for value in sorted(set(labels))]
        for b in range(n_boot):
            index = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
            draws[b] = estimate(cells.iloc[index].reset_index(drop=True))

    tail = 100.0 * (1.0 - cfg.bootstrap.ci_level) / 2.0
    rows = []
    for j, name in enumerate(names):
        column = draws[:, j]
        usable = column[~np.isnan(column)]
        lo, hi = (
            (float(v) for v in np.percentile(usable, [tail, 100.0 - tail]))
            if usable.size
            else (float("nan"), float("nan"))
        )
        rows.append(
            {
                "target": target,
                "parameter": name,
                "resampling": "cells" if cluster is None else f"clusters:{cluster}",
                "estimate": point[j],
                "lo": lo,
                "hi": hi,
                "share_estimated": float(usable.size / n_boot) if n_boot else float("nan"),
            }
        )
    return rows


def identification(ctx: Context) -> Tables:
    """E03 -- which parameters the cells identify, and the free floor coefficients.

    ``design`` gives the rank of each FALM-family design; ``contrasts`` lists
    the floor values under which each class, protocol and direction is
    observed; ``free_weight`` estimates the coefficients the proposed model
    fixes or omits, with intervals from a bootstrap that refits on every
    resample, over cells and over whole source chains.
    """
    cfg = ctx.cfg
    design_rows, contrast_tables, weight_rows = [], [], []
    for target in cfg.model.target_quantiles:
        cells = fit_eligible(ctx.cells, cfg, target)
        for name in FALM_FAMILY:
            X, names = build_model(name, cfg, ctx.registry).design_matrix(cells, target)
            report = identifiability.analyse_design(X, names)
            design_rows.append(
                {
                    "target": target,
                    "model": name,
                    "n_cells": report.n_rows,
                    "n_parameters": report.n_params,
                    "rank": report.rank,
                    "not_identified": "; ".join(report.not_identified),
                }
            )
        contrast_tables.append(
            with_keys(identifiability.floor_contrasts(cells, cfg, ctx.registry), target=target)
        )
        weight_rows += _refit_bootstrap(ctx, target, cluster=None)
        weight_rows += _refit_bootstrap(ctx, target, cluster="src")
    contrasts = pd.concat(contrast_tables, ignore_index=True)
    for column in ("floors_s", "cells_per_floor"):
        contrasts[column] = contrasts[column].map(
            lambda values: " | ".join(f"{v:g}" for v in values)
        )
    return {
        "design": pd.DataFrame(design_rows),
        "contrasts": contrasts,
        "free_weight": pd.DataFrame(weight_rows),
    }


# ---------------------------------------------------------------------------
# E04 / E05
# ---------------------------------------------------------------------------
def _subsets(predictions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {"all": predictions, "overhead_seen": predictions[predictions["overhead_seen"]]}


def _fold_scores(predictions: pd.DataFrame, ctx: Context) -> pd.DataFrame:
    """Per fold and settlement class: size, error and mean truth and prediction."""
    rows = []
    for subset, table in _subsets(predictions).items():
        for (fold, klass), part in table.groupby(["fold", "settlement_class"], sort=True):
            weights = sample_weights(part["n"], ctx.cfg.model.sample_weight)
            scores = metrics.weighted_metrics(
                part["y"].to_numpy(), part["yhat"].to_numpy(), weights
            )
            rows.append(
                {
                    "fold": fold,
                    "group": klass,
                    "subset": subset,
                    "n_cells": int(len(part)),
                    "mean_y": float(part["y"].mean()),
                    "mean_yhat": float(part["yhat"].mean()),
                    **scores,
                }
            )
    return pd.DataFrame(rows)


def _paired_tests(ctx: Context, reference: str, others: tuple[str, ...], target: str) -> list[dict]:
    """Exact tests of ``reference`` against each other model, fold by fold.

    Restricted to hard-finality cells whose overhead was seen in training,
    where the comparison isolates how well the floor was extrapolated.
    """

    def errors(model: str, scheme: str, fold: str) -> pd.Series:
        p = ctx.cv(model, scheme, target).predictions
        p = p[(p["settlement_class"] == "finality") & p["overhead_seen"] & (p["fold"] == fold)]
        key = pd.MultiIndex.from_frame(p[["src", "dst", "protocol"]])
        return pd.Series(np.abs(p["y"] - p["yhat"]).to_numpy(), index=key).sort_index()

    rows = []
    for scheme in FOLDWISE_SCHEMES:
        folds = sorted(set(ctx.cv(reference, scheme, target).predictions["fold"]))
        for fold in folds:
            ours = errors(reference, scheme, fold)
            if ours.empty:
                continue
            for other in others:
                theirs = errors(other, scheme, fold).reindex(ours.index)
                difference = (ours - theirs).to_numpy()
                test = inference.sign_flip_test(difference, seed=ctx.cfg.seed)
                rows.append(
                    {
                        "target": target,
                        "scheme": scheme,
                        "fold": fold,
                        "reference": reference,
                        "other": other,
                        "n_cells": test["n"],
                        "n_reference_better": int((difference < 0).sum()),
                        "mean_abs_error_difference_s": test["mean"],
                        "p_value": test["p_value"],
                        "exact": test["exact"],
                        "smallest_attainable_p": 2.0 ** (1 - test["n_nonzero"]),
                    }
                )
    return rows


def _generalisation(ctx: Context, models: tuple[str, ...], reference: str | None) -> Tables:
    cfg = ctx.cfg
    score_tables, fold_tables, parameter_tables, prediction_tables, tests = [], [], [], [], []
    for target in cfg.model.target_quantiles:
        for model in models:
            for scheme in SCHEMES:
                result = ctx.cv(model, scheme, target)
                keys = {"target": target, "model": model, "scheme": scheme}
                for subset, table in _subsets(result.predictions).items():
                    score_tables.append(with_keys(score_groups(table, cfg), **keys, subset=subset))
                if scheme in FOLDWISE_SCHEMES:
                    fold_tables.append(with_keys(_fold_scores(result.predictions, ctx), **keys))
                    if len(result.parameters):
                        parameter_tables.append(with_keys(result.parameters, **keys))
                prediction_tables.append(result.predictions)
        if reference is not None:
            others = tuple(m for m in models if m != reference)
            tests += _paired_tests(ctx, reference, others, target)
    tables: dict[str, pd.DataFrame] = {
        "scores": pd.concat(score_tables, ignore_index=True),
        "folds": pd.concat(fold_tables, ignore_index=True),
        "predictions": pd.concat(prediction_tables, ignore_index=True),
    }
    if parameter_tables:
        tables["fold_parameters"] = pd.concat(parameter_tables, ignore_index=True)
    if tests:
        tables["paired_tests"] = pd.DataFrame(tests)
    return tables


def generalisation(ctx: Context) -> Tables:
    """E04 -- the proposed model, its variants and the structured baselines.

    Out-of-fold accuracy under the four hold-out schemes, pooled (``scores``,
    with bootstrap intervals, for all held-out cells and for those whose
    overhead was seen in training) and fold by fold for the source-chain and
    settlement-domain schemes (``folds``), the floor parameters fitted in each
    fold (``fold_parameters``) and exact paired tests of the proposed model
    against each alternative on each fold (``paired_tests``).
    """
    return _generalisation(ctx, STRUCTURED, reference="falm")


def qos_baselines(ctx: Context) -> Tables:
    """E05 -- classical QoS prediction under the same four schemes."""
    return _generalisation(ctx, COLLABORATIVE, reference=None)


# ---------------------------------------------------------------------------
# E12
# ---------------------------------------------------------------------------
def intent_class(ctx: Context) -> Tables:
    """E12 -- what can and cannot be predicted about intent latency.

    Scores the intent class under every scheme, separately for held-out cells
    whose (protocol, direction) overhead was present in training and for those
    where it was not, and lists the latter. The intent class has no floor term
    in the proposed model, so these figures are those of the overheads alone.
    """
    cfg = ctx.cfg
    score_rows, unseen_tables = [], []
    for target in cfg.model.target_quantiles:
        for scheme in SCHEMES:
            predictions = ctx.cv("falm", scheme, target).predictions
            intent = predictions[predictions["settlement_class"] == "intent"]
            for seen, part in intent.groupby("overhead_seen", sort=True):
                weights = sample_weights(part["n"], cfg.model.sample_weight)
                scores = metrics.weighted_metrics(
                    part["y"].to_numpy(), part["yhat"].to_numpy(), weights
                )
                score_rows.append(
                    {
                        "target": target,
                        "scheme": scheme,
                        "overhead_seen": bool(seen),
                        "n_cells": int(len(part)),
                        "folds": "; ".join(sorted(set(part["fold"]))) if not seen else "",
                        "mean_latency_s": float(part["y"].mean()),
                        **scores,
                    }
                )
            unseen_tables.append(intent[~intent["overhead_seen"]])
    return {
        "scores": pd.DataFrame(score_rows),
        "unseen_overhead_cells": pd.concat(unseen_tables, ignore_index=True),
    }
