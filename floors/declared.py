"""The finality-floor registry.

Maps a source chain to the finality floor of its settlement domain. Floors are
*derived* from declared constants (``configs/floors.yaml``) and never fitted:

* for a Gasper domain the floor is a distribution -- the strict lower bound
  ``k * E`` and the quantiles ``k * E + s * clip(p * S - 1/2, 0, S - 1)`` of
  the slot-exact wait from inclusion to finality (see
  :mod:`xbridge_qos.floors.gasper`);
* for a fast-finality domain it is the single nominal time to finality, used at
  every quantile.

A rollup takes the floor of the L1 it settles to. Its batch-posting delay is
deliberately excluded: it is not a consensus constant, and it is estimated by
the latency model's per-direction overhead instead.

The registry answers for *chains*. Which protocols actually wait for the floor
is a property of their settlement class and is applied by the latency model.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

import pandas as pd

from ..config import ChainSpec, Config
from ..data import schema
from .gasper import GasperParams


@dataclass(frozen=True)
class FloorRegistry:
    """Finality floors by source chain.

    Build one with :meth:`from_config`. Instances are immutable;
    :meth:`with_nominal_floor` returns a modified copy for counterfactuals.
    """

    chains: Mapping[str, ChainSpec]
    gasper: Mapping[str, GasperParams]
    nominal_finality_s: Mapping[str, float]

    @classmethod
    def from_config(cls, cfg: Config) -> FloorRegistry:
        return cls(
            chains=cfg.chains,
            gasper=cfg.gasper,
            nominal_finality_s=cfg.nominal_finality_s,
        )

    # ---- lookups ---------------------------------------------------------
    def domain(self, chain: str) -> str:
        """Settlement domain of ``chain``; raises ``KeyError`` if undeclared."""
        try:
            return self.chains[chain].settlement_domain
        except KeyError:
            raise KeyError(
                f"No finality floor is declared for chain {chain!r}. Add the chain to "
                f"configs/floors.yaml; a floor is never guessed."
            ) from None

    def is_gasper(self, chain: str) -> bool:
        """Whether the chain's settlement domain uses Gasper checkpoint finality."""
        return self.domain(chain) in self.gasper

    def floor_min(self, chain: str) -> float:
        """Strict lower bound (s) on the wait for finality of ``chain``'s domain."""
        domain = self.domain(chain)
        if domain in self.gasper:
            return self.gasper[domain].min_finality_seconds
        return float(self.nominal_finality_s[domain])

    def floor_quantile(self, chain: str, quantile: str | float) -> float:
        """Floor (s) at a quantile, given as a label (``"Q3"``) or a level (0.75)."""
        level = schema.quantile_level(quantile) if isinstance(quantile, str) else float(quantile)
        if not 0.0 <= level <= 1.0:
            raise ValueError(f"Quantile level must lie in [0, 1], got {level!r}.")
        domain = self.domain(chain)
        if domain in self.gasper:
            return self.gasper[domain].quantile_seconds(level)
        return float(self.nominal_finality_s[domain])

    def floor_iqr(self, chain: str) -> float:
        """Predicted interquartile range (s) of the wait for finality."""
        domain = self.domain(chain)
        if domain in self.gasper:
            return self.gasper[domain].iqr_seconds
        return 0.0

    # ---- tables ----------------------------------------------------------
    def annotate(
        self, cells: pd.DataFrame, quantiles: Iterable[str] = schema.BASE_QUANTILES
    ) -> pd.DataFrame:
        """Return a copy of ``cells`` with the floor of each row's source chain.

        Adds ``settlement_domain``, ``floor_min_s`` and one ``floor_<label>_s``
        column per requested quantile. Rows are neither added, dropped nor
        reordered. Raises ``KeyError`` if a source chain is undeclared.
        """
        if "src" not in cells.columns:
            raise schema.SchemaError("Cannot annotate floors: column 'src' is missing.")
        labels = list(quantiles)
        sources = pd.unique(cells["src"])
        out = cells.copy()
        out[schema.DOMAIN_COL] = out["src"].map({c: self.domain(c) for c in sources})
        out[schema.FLOOR_MIN_COL] = (
            out["src"].map({c: self.floor_min(c) for c in sources}).astype(float)
        )
        for label in labels:
            out[schema.floor_col(label)] = (
                out["src"].map({c: self.floor_quantile(c, label) for c in sources}).astype(float)
            )
        return out

    # ---- counterfactuals -------------------------------------------------
    def with_nominal_floor(self, domain: str, seconds: float) -> FloorRegistry:
        """Copy of the registry in which ``domain`` finalises in ``seconds``.

        The domain is given one nominal floor at every quantile, replacing its
        Gasper distribution if it had one. Used for what-if analyses such as
        single-slot finality (Ethereum domain at one 12 s slot).
        """
        if domain not in self.gasper and domain not in self.nominal_finality_s:
            raise KeyError(
                f"{domain!r} is not a settlement domain "
                f"(domains: {sorted(set(self.gasper) | set(self.nominal_finality_s))})."
            )
        seconds = float(seconds)
        if not seconds > 0:
            raise ValueError(f"Finality time must be positive, got {seconds!r}.")
        gasper = {k: v for k, v in self.gasper.items() if k != domain}
        nominal = {**self.nominal_finality_s, domain: seconds}
        return replace(
            self,
            gasper=MappingProxyType(gasper),
            nominal_finality_s=MappingProxyType(nominal),
        )
