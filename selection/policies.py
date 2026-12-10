"""Selection policies: one interface, the same information for all.

A policy looks at the selectable protocols of one corridor and either commits
to one of them or declines. Every decision has a status:

``committed``     a protocol was chosen;
``abstained``     protocols were selectable, and the policy declined by its own
                  rule (for the proposed policy: none meets the SLA, which
                  certifies the corridor as infeasible);
``no_evidence``   no protocol was selectable, so no policy can commit.

The proposed policy, ``sla_aware_min_cost``, commits to the cheapest selectable
protocol whose tail latency meets the target and abstains otherwise. It never
commits to a protocol whose measured tail latency exceeds the target: that is a
property of its definition, not an empirical finding, and is reported as such.

The baselines isolate one design choice each. ``median_only_min_cost`` checks
the target against the median instead of the tail. ``always_fastest`` and
``always_cheapest`` optimise one attribute and ignore the target.
``single_across`` uses one fixed protocol. ``random`` picks uniformly.

Matched abstention
------------------
A baseline that ignores the target must commit on corridors where no protocol
can meet it, and is then charged with a violation the proposed policy avoids by
abstaining. To compare *choices* rather than the right to abstain, the
target-ignoring baselines also come in a ``..._abstain`` form that declines
exactly when the proposed policy does -- when no selectable protocol meets the
SLA -- and otherwise chooses by its own rule among all selectable protocols.
Whatever difference remains is due to the choice alone.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pandas as pd

from ..config import Config
from ..data import schema
from .sla import SLA

COMMITTED = "committed"
ABSTAINED = "abstained"
NO_EVIDENCE = "no_evidence"
DECISION_STATES: tuple[str, ...] = (COMMITTED, ABSTAINED, NO_EVIDENCE)


@dataclass(frozen=True)
class Choice:
    """What a policy decided on one corridor."""

    status: str
    protocol: str | None
    reason: str


def _stable_seed(*parts: object) -> int:
    """A 64-bit seed derived from ``parts``, identical in every process.

    Python's built-in ``hash`` of a string changes between processes, so it
    cannot seed a reproducible choice; a SHA-256 digest can.
    """
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "little")


class Policy(ABC):
    """Chooses a protocol for one corridor, or declines."""

    #: Identifier used in result tables.
    name: str = "policy"

    def __init__(self, protocol_order: Sequence[str]) -> None:
        self._rank = {p: i for i, p in enumerate(protocol_order)}

    def decide(self, corridor: pd.DataFrame, sla: SLA) -> Choice:
        """Decision for the cells of one corridor (one row per protocol)."""
        candidates = corridor.loc[sla.selectable(corridor)]
        if candidates.empty:
            return Choice(NO_EVIDENCE, None, "no selectable protocol on the corridor")
        return self._choose(candidates, sla)

    @abstractmethod
    def _choose(self, candidates: pd.DataFrame, sla: SLA) -> Choice:
        """Decision given a non-empty table of selectable protocols."""

    def _argmin(self, rows: pd.DataFrame, columns: Sequence[str]) -> str:
        """Protocol minimising ``columns`` lexicographically; ties by canonical order."""
        keys = [rows["protocol"].map(self._rank).to_numpy()]
        keys += [rows[c].to_numpy(dtype=float) for c in reversed(columns)]
        return str(rows["protocol"].iloc[int(np.lexsort(keys)[0])])


class SlaAwareMinCost(Policy):
    """Proposed: the cheapest protocol whose tail latency meets the target."""

    name = "sla_aware_min_cost"

    def _choose(self, candidates: pd.DataFrame, sla: SLA) -> Choice:
        feasible = candidates.loc[sla.meets(candidates)]
        if feasible.empty:
            return Choice(ABSTAINED, None, "no selectable protocol meets the tail-latency target")
        protocol = self._argmin(feasible, [sla.cost_column, sla.latency_column])
        return Choice(COMMITTED, protocol, "cheapest protocol meeting the tail-latency target")


class MedianOnlyMinCost(Policy):
    """Tail-blind: the cheapest protocol whose *median* latency meets the target."""

    name = "median_only_min_cost"

    def _choose(self, candidates: pd.DataFrame, sla: SLA) -> Choice:
        median, cost = schema.qcol("latency", "Q2"), schema.qcol("cost", "Q2")
        usable = candidates[median].notna() & candidates[cost].notna()
        feasible = candidates.loc[usable & (candidates[median] <= sla.latency_target_s)]
        if feasible.empty:
            return Choice(ABSTAINED, None, "no selectable protocol meets the target at the median")
        protocol = self._argmin(feasible, [cost, median])
        return Choice(COMMITTED, protocol, "cheapest protocol meeting the target at the median")


class _TargetBlind(Policy):
    """Base for baselines whose choice ignores the latency target."""

    base_name = "target_blind"

    def __init__(self, protocol_order: Sequence[str], abstain_if_infeasible: bool = False) -> None:
        super().__init__(protocol_order)
        self.abstain_if_infeasible = abstain_if_infeasible
        self.name = self.base_name + ("_abstain" if abstain_if_infeasible else "")

    def _choose(self, candidates: pd.DataFrame, sla: SLA) -> Choice:
        if self.abstain_if_infeasible and not sla.meets(candidates).any():
            return Choice(ABSTAINED, None, "no selectable protocol meets the tail-latency target")
        return self._pick(candidates, sla)

    @abstractmethod
    def _pick(self, candidates: pd.DataFrame, sla: SLA) -> Choice:
        """Choice among the selectable protocols, ignoring the target."""


class AlwaysCheapest(_TargetBlind):
    """The cheapest selectable protocol, whatever its latency."""

    base_name = "always_cheapest"

    def _pick(self, candidates: pd.DataFrame, sla: SLA) -> Choice:
        return Choice(COMMITTED, self._argmin(candidates, [sla.cost_column]), "cheapest overall")


class AlwaysFastest(_TargetBlind):
    """The selectable protocol with the lowest tail latency, whatever its cost."""

    base_name = "always_fastest"

    def _pick(self, candidates: pd.DataFrame, sla: SLA) -> Choice:
        return Choice(COMMITTED, self._argmin(candidates, [sla.latency_column]), "fastest overall")


class RandomChoice(_TargetBlind):
    """A selectable protocol drawn uniformly, fixed per corridor by the seed."""

    base_name = "random"

    def __init__(
        self, protocol_order: Sequence[str], seed: int, abstain_if_infeasible: bool = False
    ) -> None:
        super().__init__(protocol_order, abstain_if_infeasible)
        self.seed = seed

    def _pick(self, candidates: pd.DataFrame, sla: SLA) -> Choice:
        first = candidates.iloc[0]
        rng = np.random.default_rng(_stable_seed(self.seed, first["route"], first["direction"]))
        protocols = sorted(candidates["protocol"].tolist())
        return Choice(COMMITTED, str(rng.choice(protocols)), "uniform over selectable protocols")


class SingleProtocol(Policy):
    """One fixed protocol wherever it is selectable."""

    def __init__(self, protocol_order: Sequence[str], protocol: str) -> None:
        super().__init__(protocol_order)
        if protocol not in self._rank:
            raise ValueError(f"Unknown protocol {protocol!r}; expected one of {list(self._rank)}.")
        self.protocol = protocol
        self.name = f"single_{protocol}"

    def _choose(self, candidates: pd.DataFrame, sla: SLA) -> Choice:
        if not (candidates["protocol"] == self.protocol).any():
            return Choice(ABSTAINED, None, f"{self.protocol} is not selectable on the corridor")
        return Choice(COMMITTED, self.protocol, f"fixed protocol {self.protocol}")


def select_min_cost(cells: pd.DataFrame, sla: SLA, protocol_order: Sequence[str]) -> pd.DataFrame:
    """The proposed policy for every corridor at once, without a Python loop.

    Returns one row per (window, corridor) on which some selectable protocol
    meets the target, with the protocol :class:`SlaAwareMinCost` commits to:
    the cheapest, then the lowest tail latency, then canonical order. It exists
    so that selection over very many corridors costs one sort; its agreement
    with the per-corridor policy is tested.
    """
    key = ["window", *schema.CORRIDOR_KEY]
    rank = {p: i for i, p in enumerate(protocol_order)}
    feasible = cells.loc[sla.meets(cells), [*key, "protocol", sla.cost_column, sla.latency_column]]
    feasible = feasible.assign(_rank=feasible["protocol"].map(rank))
    ordered = feasible.sort_values(
        [*key, sla.cost_column, sla.latency_column, "_rank"], kind="mergesort"
    )
    chosen = ordered.drop_duplicates(key, keep="first")
    return chosen[[*key, "protocol"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Policies by name
# ---------------------------------------------------------------------------
PolicyBuilder = Callable[[Config], Policy]

POLICY_BUILDERS: Mapping[str, PolicyBuilder] = MappingProxyType(
    {
        "sla_aware_min_cost": lambda cfg: SlaAwareMinCost(cfg.protocol_order),
        "median_only_min_cost": lambda cfg: MedianOnlyMinCost(cfg.protocol_order),
        "always_fastest": lambda cfg: AlwaysFastest(cfg.protocol_order),
        "always_cheapest": lambda cfg: AlwaysCheapest(cfg.protocol_order),
        "single_across": lambda cfg: SingleProtocol(cfg.protocol_order, "across"),
        "random": lambda cfg: RandomChoice(cfg.protocol_order, cfg.seed),
        "always_fastest_abstain": lambda cfg: AlwaysFastest(cfg.protocol_order, True),
        "always_cheapest_abstain": lambda cfg: AlwaysCheapest(cfg.protocol_order, True),
        "random_abstain": lambda cfg: RandomChoice(cfg.protocol_order, cfg.seed, True),
    }
)

POLICY_NAMES: tuple[str, ...] = tuple(POLICY_BUILDERS)

# The comparison of the submitted manuscript: baselines commit regardless.
SUBMITTED_POLICIES: tuple[str, ...] = (
    "sla_aware_min_cost",
    "median_only_min_cost",
    "always_cheapest",
    "always_fastest",
    "single_across",
    "random",
)

# The matched comparison: target-blind baselines abstain when the proposed one does.
MATCHED_POLICIES: tuple[str, ...] = (
    "sla_aware_min_cost",
    "median_only_min_cost",
    "always_cheapest_abstain",
    "always_fastest_abstain",
    "single_across",
    "random_abstain",
)


def build_policy(name: str, cfg: Config) -> Policy:
    """A policy by name."""
    try:
        builder = POLICY_BUILDERS[name]
    except KeyError:
        raise KeyError(f"Unknown policy {name!r}; expected one of {list(POLICY_NAMES)}.") from None
    policy = builder(cfg)
    if policy.name != name:
        raise RuntimeError(f"Policy built as {name!r} reports the name {policy.name!r}.")
    return policy
