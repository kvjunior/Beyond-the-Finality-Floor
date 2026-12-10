"""Hold-out schemes: what a model is asked to predict without having seen.

Each scheme partitions the cells into folds, fits a fresh model on all folds
but one and predicts the held-out fold. The schemes form a ladder of
increasingly demanding questions:

``cell``      leave one (corridor, protocol) cell out.
    Can a missing entry be filled in from the rest of its corridor and the rest
    of its protocol? This is matrix completion, the setting of classical QoS
    prediction.
``corridor``  leave one corridor out.
    Can a corridor nobody has measured be predicted?
``source``    leave one source chain out.
    Can a chain that has just been connected be predicted? Other chains of the
    same settlement domain remain in training.
``domain``    leave one settlement domain out.
    Can a chain with a consensus nobody has measured be predicted? Every cell
    whose source shares the held-out floor is removed, so the answer cannot be
    interpolated from data and must come from what the model knows a priori.

Predictions from all folds are pooled into one table. Because a
(protocol, direction) pair may be entirely absent from a training fold --
unavoidably so under ``domain``, where L2-source directions exist in one domain
only -- each prediction records ``overhead_seen``: whether the pair was present
in training. Restricting to those rows separates "the floor was extrapolated"
from "the protocol overhead had to be guessed".
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pandas as pd

from ..config import Config
from ..data import schema
from ..floors.declared import FloorRegistry
from ..models.base import PARAMETER_COLUMNS, fit_eligible
from ..models.registry import build_model

# Scheme -> columns whose distinct values define the folds. The window is not
# part of any key: a cell, corridor, chain or domain is held out in every
# window at once, so no fold leaks across time.
SCHEMES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "cell": ("src", "dst", "protocol"),
        "corridor": ("src", "dst"),
        "source": ("src",),
        "domain": (schema.DOMAIN_COL,),
    }
)

PREDICTION_COLUMNS: list[str] = [
    "model", "scheme", "target", "fold",
    "window", "src", "dst", "protocol", "direction", "settlement_class", schema.DOMAIN_COL,
    "n", "y", "yhat", "overhead_seen",
]  # fmt: skip


@dataclass(frozen=True)
class CVResult:
    """Pooled out-of-fold predictions of one model under one scheme."""

    model: str
    scheme: str
    target: str
    predictions: pd.DataFrame  # one row per held-out cell (PREDICTION_COLUMNS)
    folds: pd.DataFrame  # fold, n_train, n_test
    parameters: pd.DataFrame  # fold + non-intercept parameters of each fitted model


def fold_labels(cells: pd.DataFrame, scheme: str, registry: FloorRegistry) -> pd.Series:
    """Fold label of each cell under ``scheme`` (e.g. ``"ethereum -> base"``)."""
    try:
        keys = SCHEMES[scheme]
    except KeyError:
        raise KeyError(f"Unknown scheme {scheme!r}; expected one of {list(SCHEMES)}.") from None
    frame = registry.annotate(cells, quantiles=()) if schema.DOMAIN_COL in keys else cells
    if scheme == "cell":
        labels = [
            f"{schema.route_label(s, d)} [{p}]"
            for s, d, p in zip(frame["src"], frame["dst"], frame["protocol"], strict=True)
        ]
    elif scheme == "corridor":
        labels = [schema.route_label(s, d) for s, d in zip(frame["src"], frame["dst"], strict=True)]
    else:
        labels = frame[keys[0]].astype(str).tolist()
    return pd.Series(labels, index=cells.index, name="fold", dtype=object)


def cross_validate(
    model: str,
    cells: pd.DataFrame,
    scheme: str,
    target: str,
    cfg: Config,
    registry: FloorRegistry | None = None,
    min_n: int | None = None,
) -> CVResult:
    """Out-of-fold predictions of the named model under a hold-out scheme.

    ``cells`` is first restricted to cells eligible for ``target`` (at least
    ``min_n`` transfers, ``cfg.model.min_n_fit`` by default). Folds are visited
    in sorted order of their label and each uses a fresh model, so the result
    is deterministic.
    """
    registry = registry if registry is not None else FloorRegistry.from_config(cfg)
    eligible = fit_eligible(cells, cfg, target, min_n)
    labels = fold_labels(eligible, scheme, registry)
    unique = sorted(set(labels))
    if len(unique) < 2:
        raise ValueError(
            f"Scheme {scheme!r} needs at least two folds; the eligible cells form {len(unique)}."
        )
    annotated = registry.annotate(eligible, quantiles=())
    y_all = eligible[schema.qcol("latency", target)].to_numpy(dtype=float)
    label_values = labels.to_numpy(dtype=object)

    predictions: list[pd.DataFrame] = []
    fold_rows: list[dict] = []
    parameter_frames: list[pd.DataFrame] = []
    for fold in unique:
        is_test = label_values == fold
        train, test = eligible.loc[~is_test], eligible.loc[is_test]
        fitted = build_model(model, cfg, registry).fit(train, target)

        seen = set(zip(train["protocol"], train["direction"], strict=True))
        out = annotated.loc[is_test, PREDICTION_COLUMNS[4:11]].copy()
        out.insert(0, "fold", fold)
        out.insert(0, "target", target)
        out.insert(0, "scheme", scheme)
        out.insert(0, "model", model)
        out["n"] = test[schema.N_COL].to_numpy()
        out["y"] = y_all[is_test]
        out["yhat"] = fitted.predict(test)
        out["overhead_seen"] = [
            pair in seen for pair in zip(test["protocol"], test["direction"], strict=True)
        ]
        predictions.append(out)
        fold_rows.append({"fold": fold, "n_train": int(len(train)), "n_test": int(len(test))})

        params = fitted.parameters()
        params = params[params["kind"] != "intercept"]
        if len(params):
            parameter_frames.append(params.assign(fold=fold))

    pooled = pd.concat(predictions, ignore_index=True)[PREDICTION_COLUMNS]
    parameters = (
        pd.concat(parameter_frames, ignore_index=True)[["fold", *PARAMETER_COLUMNS]]
        if parameter_frames
        else pd.DataFrame(columns=["fold", *PARAMETER_COLUMNS])
    )
    return CVResult(
        model=model,
        scheme=scheme,
        target=target,
        predictions=pooled,
        folds=pd.DataFrame(fold_rows, columns=["fold", "n_train", "n_test"]),
        parameters=parameters,
    )


def in_sample(
    model: str,
    cells: pd.DataFrame,
    target: str,
    cfg: Config,
    registry: FloorRegistry | None = None,
    min_n: int | None = None,
) -> pd.DataFrame:
    """Predictions of a model for the very cells it was fitted to.

    Returned in the layout of :attr:`CVResult.predictions` with scheme
    ``"in_sample"`` and a single fold, so the same scoring code applies.
    """
    registry = registry if registry is not None else FloorRegistry.from_config(cfg)
    eligible = fit_eligible(cells, cfg, target, min_n)
    fitted = build_model(model, cfg, registry).fit(eligible, target)
    out = registry.annotate(eligible, quantiles=())[PREDICTION_COLUMNS[4:11]].copy()
    out.insert(0, "fold", "all")
    out.insert(0, "target", target)
    out.insert(0, "scheme", "in_sample")
    out.insert(0, "model", model)
    out["n"] = eligible[schema.N_COL].to_numpy()
    out["y"] = eligible[schema.qcol("latency", target)].to_numpy(dtype=float)
    out["yhat"] = fitted.predict(eligible)
    out["overhead_seen"] = np.ones(len(eligible), dtype=bool)
    return out.reset_index(drop=True)[PREDICTION_COLUMNS]
