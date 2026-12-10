"""Models by name.

The validation harness and the experiments refer to models by the names below,
so a results table can always be traced to the code that produced it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType

from ..config import Config
from ..floors.declared import FloorRegistry
from . import baselines, collaborative, falm
from .base import LatencyModel

ModelBuilder = Callable[[Config, FloorRegistry | None], LatencyModel]

MODEL_BUILDERS: Mapping[str, ModelBuilder] = MappingProxyType(
    {
        # The proposed model and its reference variants.
        "falm": falm.falm,
        "falm_free_weight": falm.falm_free_weight,
        "falm_v1": falm.falm_v1,
        # Baselines without physical knowledge of settlement.
        "no_floor": baselines.no_floor,
        "protocol_mean": baselines.protocol_mean,
        "family_indicator": baselines.family_indicator,
        "domain_indicator": baselines.domain_indicator,
        "chain_effects": baselines.chain_effects,
        # Classical QoS prediction.
        "upcc": collaborative.upcc,
        "ipcc": collaborative.ipcc,
        "uipcc": collaborative.uipcc,
        "pmf": collaborative.pmf,
        "bmf": collaborative.bmf,
        "nimf": collaborative.nimf,
    }
)

MODEL_NAMES: tuple[str, ...] = tuple(MODEL_BUILDERS)


def build_model(name: str, cfg: Config, registry: FloorRegistry | None = None) -> LatencyModel:
    """A fresh, unfitted model.

    ``registry`` supplies the finality floors; the floors declared in ``cfg``
    are used when it is omitted. Models that use no floor ignore it.
    """
    try:
        builder = MODEL_BUILDERS[name]
    except KeyError:
        raise KeyError(f"Unknown model {name!r}; expected one of {list(MODEL_NAMES)}.") from None
    model = builder(cfg, registry)
    if model.name != name:
        raise RuntimeError(f"Model built as {name!r} reports the name {model.name!r}.")
    return model
