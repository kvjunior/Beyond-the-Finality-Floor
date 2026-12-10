"""Baselines that use no physical knowledge of settlement.

Each baseline answers a question a reader may ask of the proposed model.

``no_floor``
    *What if the settlement term is removed?* Intercepts per (protocol,
    direction) only. This is the ablation of the submitted manuscript: the same
    family, cells and target, lacking the floor.
``protocol_mean``
    *Is latency simply an attribute of the provider?* The weighted mean
    latency of each protocol, the plainest form of the classical view.
``family_indicator``
    *Would a single binary feature do?* The floor takes one large value for
    every chain that settles to Ethereum and near-zero values elsewhere, so
    ``no_floor`` plus one free constant per (class, consensus family) -- slow
    checkpoint finality versus fast finality -- is the most economical
    alternative to the proposed model.
``domain_indicator``
    *Would it be enough to know which settlement domain a chain belongs to?*
    ``no_floor`` plus one free constant per (class, settlement domain). The
    model is told the grouping the proposed model uses, but no magnitude: it
    must learn each domain's level from data.
``chain_effects``
    *Would it be enough to identify the source chain?* ``no_floor`` plus one
    free constant per (class, source chain) -- source-chain identity as a
    provider covariate.

The last three fit observed corridors at least as well as the proposed model.
They differ from it on chains or domains absent from training, where a level
that was never observed cannot be learned; that difference is what the
hold-out schemes of :mod:`xbridge_qos.validation.schemes` measure.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import Config
from ..data import schema
from ..floors.declared import FloorRegistry
from . import base
from .additive import FAMILY_COL, AdditiveModel, AdditiveSpec

NO_FLOOR = AdditiveSpec(name="no_floor")


def _build(spec: AdditiveSpec, cfg: Config, registry: FloorRegistry | None) -> AdditiveModel:
    return AdditiveModel(spec, cfg, registry or FloorRegistry.from_config(cfg))


def no_floor(cfg: Config, registry: FloorRegistry | None = None) -> AdditiveModel:
    """Intercepts per (protocol, direction) only."""
    return _build(NO_FLOOR, cfg, registry)


def family_indicator(cfg: Config, registry: FloorRegistry | None = None) -> AdditiveModel:
    """``no_floor`` plus a free constant per (class, consensus family)."""
    spec = AdditiveSpec(
        name="family_indicator", effect_classes=cfg.class_order, effect_group=FAMILY_COL
    )
    return _build(spec, cfg, registry)


def domain_indicator(cfg: Config, registry: FloorRegistry | None = None) -> AdditiveModel:
    """``no_floor`` plus a free constant per (class, settlement domain)."""
    spec = AdditiveSpec(
        name="domain_indicator",
        effect_classes=cfg.class_order,
        effect_group=schema.DOMAIN_COL,
    )
    return _build(spec, cfg, registry)


def chain_effects(cfg: Config, registry: FloorRegistry | None = None) -> AdditiveModel:
    """``no_floor`` plus a free constant per (class, source chain)."""
    spec = AdditiveSpec(name="chain_effects", effect_classes=cfg.class_order, effect_group="src")
    return _build(spec, cfg, registry)


@dataclass
class ProtocolMean(base.LatencyModel):
    """Weighted mean latency per protocol; the global mean for an unseen one."""

    cfg: Config
    target_: str | None = None
    means_: dict[str, float] = field(default_factory=dict)
    global_mean_: float = float("nan")

    def __post_init__(self) -> None:
        self.name = "protocol_mean"

    def fit(self, cells: pd.DataFrame, target: str) -> ProtocolMean:
        y = self._target_values(cells, target)
        weights = base.sample_weights(cells[schema.N_COL], self.cfg.model.sample_weight)
        protocol = cells["protocol"].to_numpy(dtype=object)
        self.global_mean_ = float(np.average(y, weights=weights))
        self.means_ = {
            p: float(np.average(y[protocol == p], weights=weights[protocol == p]))
            for p in sorted(set(protocol))
        }
        self.target_ = target
        return self

    def predict(self, cells: pd.DataFrame) -> np.ndarray:
        self._require_fitted()
        protocol = cells["protocol"].to_numpy(dtype=object)
        return np.array([self.means_.get(p, self.global_mean_) for p in protocol], dtype=float)

    def parameters(self) -> pd.DataFrame:
        self._require_fitted()
        rows = [
            {"parameter": f"mean[{p}]", "kind": "mean", "value": v, "status": base.ESTIMATED}
            for p, v in self.means_.items()
        ]
        return pd.DataFrame(rows, columns=base.PARAMETER_COLUMNS)


def protocol_mean(cfg: Config, registry: FloorRegistry | None = None) -> ProtocolMean:
    """The weighted mean latency of each protocol."""
    del registry  # uses no floor
    return ProtocolMean(cfg)
