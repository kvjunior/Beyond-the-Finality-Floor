"""The Finality-Aware Latency Model (FALM) and its two reference variants.

``falm`` -- the proposed model
    For a cell with source chain ``s``, protocol ``p`` of settlement class
    ``k`` and direction ``d``, the predicted latency quantile ``q`` is

        L_q = 1[k = finality] * F_q(s) + c_q(p, d),          c_q(p, d) >= 0.

    ``F_q(s)`` is the finality floor of the source's settlement domain at
    quantile ``q``, derived from consensus constants; it enters with a
    coefficient of exactly one. ``c_q(p, d)`` is a non-negative overhead per
    (protocol, direction). The model therefore has no fitted settlement
    parameter at all: everything it knows about finality is declared.

    Two properties follow. Because ``c_q >= 0``, every hard-finality prediction
    is at least ``F_q(s)``, hence at least the strict floor ``F_min(s)``, for
    any input: admissibility holds by construction, not through a fitted
    bound. And because no coefficient multiplies the floor, the model can be
    applied to a settlement domain it has never observed without extrapolating
    an estimate; only the overheads are carried over.

    The bonded-relayer and intent classes have no floor term. Their latency is
    governed by a confirmation depth and by solver behaviour respectively,
    neither of which is a declared multiple of the finality floor.

``falm_free_weight`` -- the diagnostic variant
    Estimates what ``falm`` fixes or omits: a hard-finality coefficient on
    ``F_q(s)`` and a bonded-relayer coefficient on ``F_min(s)``. If the floor
    is specified correctly the first should be close to one at every quantile;
    the second measures how far relayer latency moves with the source domain
    *within the domains observed*. Being fitted on very few distinct floor
    values, neither estimate should be extrapolated to an unobserved domain,
    which the domain hold-out demonstrates.

``falm_v1`` -- the model of the submitted manuscript
    One fitted sensitivity per class on the strict floor ``F_min(s)``, with the
    hard-finality sensitivity bounded below by one. Kept unchanged so that the
    submitted numbers can be regenerated; its intent sensitivity is not
    identified and is reported as ``solver_dependent``.
"""

from __future__ import annotations

from ..config import Config
from ..floors.declared import FloorRegistry
from .additive import AdditiveModel, AdditiveSpec, Sensitivity

FALM = AdditiveSpec(name="falm", offset_classes=("finality",))

FALM_FREE_WEIGHT = AdditiveSpec(
    name="falm_free_weight",
    sensitivities=(
        Sensitivity("finality", floor="quantile"),
        Sensitivity("relayer", floor="min"),
    ),
)

FALM_V1 = AdditiveSpec(
    name="falm_v1",
    sensitivities=(
        Sensitivity("finality", floor="min", lower=1.0),
        Sensitivity("relayer", floor="min"),
        Sensitivity("intent", floor="min"),
    ),
    drop_unidentified=False,
    clamp_classes=("finality",),
    intercept_order="appearance",
)


def _build(spec: AdditiveSpec, cfg: Config, registry: FloorRegistry | None) -> AdditiveModel:
    return AdditiveModel(spec, cfg, registry or FloorRegistry.from_config(cfg))


def falm(cfg: Config, registry: FloorRegistry | None = None) -> AdditiveModel:
    """The proposed model: declared quantile floor with unit weight."""
    return _build(FALM, cfg, registry)


def falm_free_weight(cfg: Config, registry: FloorRegistry | None = None) -> AdditiveModel:
    """FALM with fitted hard-finality and bonded-relayer floor coefficients."""
    return _build(FALM_FREE_WEIGHT, cfg, registry)


def falm_v1(cfg: Config, registry: FloorRegistry | None = None) -> AdditiveModel:
    """The model of the submitted manuscript, unchanged."""
    return _build(FALM_V1, cfg, registry)
