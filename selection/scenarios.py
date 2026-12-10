"""What-if scenarios: the same selection stack on a modified world.

Two kinds of counterfactual are supported.

*A different finality floor.* Latency under a floor that has not been observed
cannot be measured, so it is predicted: :func:`predicted_cells` fits a latency
model on the measured cells and returns a cell table whose latency quantiles
are the model's predictions under a chosen floor registry. A scenario is
always compared with the *same model's* prediction of the status quo, never
with the measured table, so that the difference between the two arms is due to
the floor alone and not to model error.

*A protocol or class that is unavailable.* :func:`without_protocols` removes
cells, after which coverage is recomputed on what remains.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from ..config import Config
from ..data import schema
from ..floors.declared import FloorRegistry
from ..models.additive import AdditiveModel
from ..models.base import fit_eligible
from ..models.registry import build_model


def predicted_cells(
    cells: pd.DataFrame,
    cfg: Config,
    model: str,
    quantiles: Iterable[str],
    registry: FloorRegistry | None = None,
    scenario: FloorRegistry | None = None,
) -> pd.DataFrame:
    """Cells whose latency quantiles are model predictions under ``scenario``.

    For each quantile the named model is fitted on the eligible measured cells
    with the floors of ``registry`` (those declared in ``cfg`` by default) and
    then predicts every cell with the floors of ``scenario`` (``registry`` by
    default, which gives the model's rendering of the status quo). Sample
    counts and costs are left as measured. Only models of the additive family
    can be re-evaluated under other floors.
    """
    registry = registry if registry is not None else FloorRegistry.from_config(cfg)
    out = cells.copy()
    for label in dict.fromkeys(quantiles):
        fitted = build_model(model, cfg, registry).fit(fit_eligible(cells, cfg, label), label)
        if not isinstance(fitted, AdditiveModel):
            raise TypeError(f"Model {model!r} cannot be evaluated under another floor registry.")
        out[schema.qcol("latency", label)] = fitted.predict(cells, registry=scenario)
    return out


def without_protocols(cells: pd.DataFrame, protocols: Iterable[str]) -> pd.DataFrame:
    """``cells`` without the cells of the given protocols.

    Corridors whose every cell is removed disappear from the result; use
    :func:`with_corridors_of` to keep them in a coverage denominator.
    """
    return cells.loc[~cells["protocol"].isin(list(protocols))].reset_index(drop=True)


def coverable_fraction(
    cells: pd.DataFrame,
    feasible: pd.DataFrame,
    weights: pd.Series | None = None,
) -> float:
    """Share of the corridors of ``cells`` that are feasible according to ``feasible``.

    ``feasible`` is the output of
    :func:`xbridge_qos.selection.sla.corridor_feasibility` for a possibly
    reduced table; a corridor of ``cells`` missing from it counts as not
    coverable. ``weights`` maps ``(src, dst)`` to a demand weight; corridors
    without a weight are left out.
    """
    corridors = cells[schema.CORRIDOR_KEY].drop_duplicates()
    index = pd.MultiIndex.from_frame(corridors)
    state = feasible.set_index(schema.CORRIDOR_KEY)["feasibility"].reindex(index)
    covered = (state == "feasible").to_numpy()
    if weights is None:
        return float(covered.mean()) if len(covered) else float("nan")
    w = weights.reindex(index).to_numpy(dtype=float)
    known = ~pd.isna(w)
    total = w[known].sum()
    return float((w[known] * covered[known]).sum() / total) if total > 0 else float("nan")
