"""Project configuration: the single source of truth.

This module holds *only* declarations -- paths, physical constants, protocol
metadata, and experiment settings. It contains no I/O and no computation beyond
pure lookups, so that every other module (``data``, ``falm``, ``selection``,
``evaluation``, ``plots``, ``experiments``, ``tests``) shares one identical set
of constants. Changing a threshold or a finality value in this file changes it
everywhere, which is what makes runs reproducible and auditable.

Scientific background encoded here
----------------------------------
The central object of the paper is the *finality floor*: for bridges that wait
for source-chain hard finality, cross-chain transfer latency is lower-bounded by
the finality latency of the source chain's **settlement domain**. Empirically
(see ``latency_results.csv``), hard-finality transfers originating on Ethereum
*and on its rollups* (Arbitrum, Base, Optimism, Linea, Scroll) all cluster at
~1000-1600 s, whereas transfers originating on independent fast-finality L1s
(Avalanche, BNB) settle in ~70-85 s. Rollup sources sit at the *higher* end of
that range: an L2's state must be sequenced and published to Ethereum L1 before
L1 finality applies, adding ~300-400 s over Ethereum-source transfers
(Augusto et al. 2025). Rollups are therefore gated by Ethereum L1 finality plus
L2 publication -- never their own ~2 s block time -- so we model the finality
floor at the granularity of the settlement *domain*, and let the model's
per-direction overhead term absorb the extra L2-publication time.

All constants below are documented with their public source. Values that are
approximate (e.g. per-chain confirmation behaviour) are flagged; only the
Ethereum-domain-vs-independent-L1 contrast materially drives the model, and that
contrast is large (two-plus orders of magnitude) and directly visible in the
data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import numpy as np

# ---------------------------------------------------------------------------
# Protocols and their settlement classes
# ---------------------------------------------------------------------------
# Column stems used in ``latency_results.csv`` / ``cost_results.csv``. Every
# per-protocol metric column is named ``<stem>_<field>`` (e.g. ``cctp_Q2``).
PROTOCOLS: tuple[str, ...] = (
    "cctp",
    "ccip",
    "stargate_oft",
    "stargate_bus",
    "across",
)

# Settlement class governs how a protocol relates to the finality floor:
#   * "finality" -- waits for full source-domain hard finality (Circle CCTP,
#     Chainlink CCIP). These transfers are lower-bounded by the finality floor;
#     observed minimum Ethereum-source latencies are 787 s (CCTP) / 809 s (CCIP),
#     just above the 768 s two-epoch bound (Augusto et al. 2025).
#   * "relayer"  -- waits for a fixed *soft*-finality confirmation depth via
#     off-chain relayers/DVNs (LayerZero/Stargate): ~200 s from Ethereum, far
#     below hard finality, so latency is largely finality-INSENSITIVE and the
#     residual is absorbed by the per-(protocol, direction) overhead term.
#   * "intent"   -- an off-chain solver fronts liquidity and settles the user
#     leg almost immediately (Ethereum fulfilment ~8-28 s), decoupling user
#     latency from finality; the finality-scale wait is shifted onto the solver
#     as refund/settlement delay and surfaces as solver-liquidity tail risk
#     (EIP-7683-style intents, Across; Augusto et al. 2026).
SETTLEMENT_CLASS: Mapping[str, str] = {
    "cctp": "finality",
    "ccip": "finality",
    "stargate_oft": "relayer",
    "stargate_bus": "relayer",
    "across": "intent",
}

SETTLEMENT_CLASSES: tuple[str, ...] = ("finality", "relayer", "intent")

# ``stats_pairwise.csv`` refers to protocols by display name; map those to the
# canonical column stems above so all files can be joined on one key.
PROTOCOL_DISPLAY_TO_STEM: Mapping[str, str] = {
    "CCTP": "cctp",
    "CCIP": "ccip",
    "Stargate OFT": "stargate_oft",
    "Stargate Bus": "stargate_bus",
    "Across": "across",
}

# ---------------------------------------------------------------------------
# Corridor directions and quartile fields
# ---------------------------------------------------------------------------
# A corridor is an ordered (source, destination) chain pair. Its direction is
# the (source-layer -> destination-layer) tuple, which is a genuine topological
# covariate: destination inclusion cost differs between L1 and L2 targets, and
# an L2 *source* additionally pays L2-state-publication time before L1 finality.
DIRECTIONS: tuple[str, ...] = ("L1->L1", "L1->L2", "L2->L1", "L2->L2")

# Per-protocol distributional summary fields present in the QoS CSVs.
QUARTILE_FIELDS: tuple[str, ...] = ("n", "Q1", "Q2", "Q3", "IQR")
QUANTILE_TARGETS: tuple[str, ...] = ("Q1", "Q2", "Q3")  # IQR is derived, not a target

# QoS metrics carried by the two wide CSVs (same schema, different unit).
METRICS: tuple[str, ...] = ("latency", "cost")  # latency in seconds, cost in USD

# ---------------------------------------------------------------------------
# Finality floors (the physical lower bounds)
# ---------------------------------------------------------------------------
# Ethereum PoS (Gasper: LMD-GHOST + Casper-FFG) finalises a checkpoint after two
# epochs, and reverting a finalised checkpoint is economically infeasible --
# Casper-FFG accountable safety requires >= 1/3 of staked ETH to be slashed
# (Buterin & Griffith 2017; Buterin et al. 2020, Coq-verified). We take the
# minimum two-epoch time as the finality floor:
#   2 epochs * 32 slots/epoch * 12 s/slot = 768 s (~12.8 min).
# This is a *lower* bound: observed hard-finality medians (~1000-1130 s) exceed
# it because they additionally include attestation and destination-inclusion
# time (absorbed by the model's fitted overhead term), and the observed minimum
# cross-chain latencies (787 s CCTP, 809 s CCIP) sit just above 768 s
# (Augusto et al. 2025), empirically confirming the floor.
ETHEREUM_FINALITY_S: float = 768.0

# Ethereum rollups settle to Ethereum L1, so for cross-domain bridge settlement
# their finality floor is Ethereum's. This grouping is not assumed a priori --
# it is what the data shows: rollup-source hard-finality latencies sit at or
# *above* Ethereum-source latencies (never at the rollups' ~2 s block time),
# because the L2 state must be published to L1 before L1 finality applies. That
# additional L2-publication time is captured by the per-direction overhead term,
# not by the floor.
ETHEREUM_FINALITY_DOMAIN: frozenset[str] = frozenset(
    {"ethereum", "arbitrum", "base", "optimism", "linea", "scroll"}
)

# Independent L1s with their own fast finality (seconds). Values are the public
# nominal finality times; they are small relative to the Ethereum domain, so
# their exact magnitude is not load-bearing for the model (observed CCTP/CCIP
# latencies from these sources, ~56-88 s, are floor + overhead).
#   * Avalanche C-Chain (Snowman++): sub-2 s finality.
#   * BNB Smart Chain: ~3 s blocks; a few-block/fast-finality window (~7.5 s).
INDEPENDENT_FINALITY_S: Mapping[str, float] = {
    "avalanche": 2.0,
    "bnb": 7.5,
}


def finality_floor_seconds(chain: str) -> float:
    """Return the hard-finality lower bound (seconds) for ``chain``'s domain.

    Raises ``KeyError`` for chains whose finality behaviour has not been
    declared, rather than silently guessing -- an explicit failure is safer than
    an unjustified constant sneaking into the model.
    """
    key = chain.strip().lower()
    if key in ETHEREUM_FINALITY_DOMAIN:
        return ETHEREUM_FINALITY_S
    if key in INDEPENDENT_FINALITY_S:
        return INDEPENDENT_FINALITY_S[key]
    raise KeyError(
        f"No finality floor declared for chain {chain!r}. Add it to "
        f"ETHEREUM_FINALITY_DOMAIN or INDEPENDENT_FINALITY_S in config.py."
    )


# Tokens that appear in the CSVs to mean "no value" and must become NaN. The
# '--' token is used in cost_results.csv for CCIP cells that were observed
# (n > 0) but for which a fee could not be computed.
MISSING_TOKENS: tuple[str, ...] = ("--", "", "NA", "N/A", "nan", "NaN", "None", "null")

# Intent-class transfers can settle so fast that the measured latency
# (dst_timestamp - src_timestamp) is slightly negative: an intent solver, having
# monitored the public mempool, can fill and confirm the destination leg *before*
# the source transaction is even included in a block, so the destination
# timestamp precedes the source one (Augusto et al. 2025 observe this directly,
# e.g. a Base fill stamped 7 s before its Arbitrum source). Negative latency
# within this tolerance is an expected artifact of near-instant settlement
# (observed only for Across into Scroll, Q1 = -1 s); anything more negative, or
# any negative for a non-intent class, indicates data corruption and is an error.
LATENCY_NEG_TOLERANCE_S: float = 5.0


# ---------------------------------------------------------------------------
# Filesystem layout
# ---------------------------------------------------------------------------
def _default_root() -> Path:
    """Best-guess repository root for locating ``data/`` and ``results/``.

    Prefers the source-tree layout (repo root two levels above this file, i.e.
    ``src/xbridge_qos/config.py`` -> repo root); if that directory has no
    ``data/`` -- which is the case when the package is pip-installed into
    site-packages or run inside a container -- falls back to the current working
    directory when it contains ``data/``. This lets the CLI find the datasets
    without an explicit ``--data-dir`` whether run from the repo, from an
    installed console script, or from a Docker workdir.
    """
    pkg_root = Path(__file__).resolve().parents[2]
    if (pkg_root / "data").is_dir():
        return pkg_root
    cwd = Path.cwd()
    if (cwd / "data").is_dir():
        return cwd
    return pkg_root


@dataclass(frozen=True)
class Paths:
    """Locations of inputs and outputs.

    Defaults assume the repository layout in the blueprint: datasets in
    ``<root>/data`` and generated artifacts in ``<root>/results``. ``root`` is
    resolved by :func:`_default_root` (source tree first, then the working
    directory), and can be overridden for tests or alternative deployments.
    """

    root: Path = field(default_factory=_default_root)
    data_dirname: str = "data"
    results_dirname: str = "results"

    latency_file: str = "latency_results.csv"
    cost_file: str = "cost_results.csv"
    pairwise_file: str = "stats_pairwise.csv"
    panel_file: str = "Sample_Cleaned.dta"

    @property
    def data_dir(self) -> Path:
        return self.root / self.data_dirname

    @property
    def results_dir(self) -> Path:
        return self.root / self.results_dirname

    @property
    def latency_path(self) -> Path:
        return self.data_dir / self.latency_file

    @property
    def cost_path(self) -> Path:
        return self.data_dir / self.cost_file

    @property
    def pairwise_path(self) -> Path:
        return self.data_dir / self.pairwise_file

    @property
    def panel_path(self) -> Path:
        return self.data_dir / self.panel_file

    def all_input_paths(self) -> dict[str, Path]:
        return {
            "latency": self.latency_path,
            "cost": self.cost_path,
            "pairwise": self.pairwise_path,
            "panel": self.panel_path,
        }


# ---------------------------------------------------------------------------
# Model configuration (FALM)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelConfig:
    """Settings for the Finality-Aware Latency Model.

    Attributes
    ----------
    target_quantiles:
        Which measured quantiles FALM is fit to. We fit the median (Q2) and the
        upper quartile (Q3) as a tail proxy, independently.
    min_samples_fit:
        Cells with fewer than this many underlying transfers are excluded from
        model fitting (they are retained for reporting). CCIP in particular has
        many n in {1, 2, 3} cells whose quartiles are statistically unreliable.
    sample_weight:
        Weighting of cells in the least-squares objective. "sqrt_n" (default)
        gives a robust compromise that upweights well-sampled cells without
        letting the largest-n corridors dominate; "n" is inverse-variance-style;
        "none" is unweighted.
    enforce_finality_floor:
        If True, ``FALM.predict`` clamps finality-class predictions to be at
        least the source finality floor. With ``w_finality_lower_bound >= 1``
        this clamp is redundant (the fit already guarantees it) but is kept as a
        defence-in-depth invariant and is asserted by the test suite.
    w_finality_lower_bound:
        Lower bound on the fitted finality-class sensitivity weight. Fixing it
        at 1.0 encodes the physical fact that a finality-waiting transfer pays at
        least one full source-domain finality period, and thereby guarantees the
        anti-implausible-latency invariant by construction.
    """

    target_quantiles: tuple[str, ...] = ("Q2", "Q3")
    min_samples_fit: int = 30
    sample_weight: str = "sqrt_n"  # one of {"sqrt_n", "n", "none"}
    enforce_finality_floor: bool = True
    w_finality_lower_bound: float = 1.0

    def __post_init__(self) -> None:
        if self.sample_weight not in {"sqrt_n", "n", "none"}:
            raise ValueError(f"Unknown sample_weight scheme: {self.sample_weight!r}")
        for q in self.target_quantiles:
            if q not in QUANTILE_TARGETS:
                raise ValueError(f"target quantile {q!r} not in {QUANTILE_TARGETS}")


# ---------------------------------------------------------------------------
# Experiment configuration (used by selection / evaluation / experiments)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ExperimentConfig:
    """Settings for the SLA / selection / evaluation experiments.

    These are declared here so the whole pipeline is driven by one config object
    and every figure can be regenerated deterministically from it.
    """

    random_seed: int = 42

    # SLA latency targets (seconds) swept when computing coverage curves. The
    # grid spans intent-speed (~10 s) to well beyond Ethereum hard finality
    # (~1 h) so that every settlement regime is crossed.
    sla_latency_grid_s: tuple[float, ...] = (
        10, 30, 60, 120, 300, 600, 900, 1200, 1800, 3600,
    )
    # Optional cost budgets (USD) for cost-constrained selection.
    cost_budget_grid_usd: tuple[float, ...] = (1, 2, 5, 10, 20, 50)

    # Quantile used as the SLA target: Q3 is a conservative tail proxy, so an
    # SLA "p <= T" is checked against the upper quartile rather than the median.
    sla_quantile: str = "Q3"

    # Minimum sample size for a (corridor, protocol) cell to be selectable.
    min_n_for_selection: int = 30

    # Bootstrap iterations for confidence intervals on coverage/fit metrics.
    bootstrap_iters: int = 1000

    # Cross-validation schemes for FALM generalisation:
    #   "loco"  -- leave-one-corridor-out
    #   "loso"  -- leave-one-source-chain-out (the stringent test of the
    #              finality-floor structure across chains)
    cv_schemes: tuple[str, ...] = ("loco", "loso")

    # Demand weighting (from the Price-of-Interoperability panel; Cao et al.
    # 2026). "total_capital_flow" is realised cross-chain transfer volume, the
    # per-chain analogue of their Active Interoperability index -- the direct
    # measure of how much cross-chain demand a chain carries. Robustness
    # alternatives in the same panel: "total_bridge_users" (user count) and
    # "AAI" (the normalised active-interoperability index). "ASI" is *structural*
    # (deployed connectivity, usage-independent) and must NOT be used as demand.
    demand_weight_metric: str = "total_capital_flow"
    demand_agg: str = "median"  # aggregate of the daily series per chain
    demand_date_start: str | None = None  # ISO date; None = full panel
    demand_date_end: str | None = None

    def __post_init__(self) -> None:
        if self.sla_quantile not in QUANTILE_TARGETS:
            raise ValueError(f"sla_quantile {self.sla_quantile!r} invalid")
        if self.demand_agg not in {"median", "mean", "sum"}:
            raise ValueError(f"demand_agg {self.demand_agg!r} invalid")


# Convenient module-level defaults so callers can simply do
# ``from xbridge_qos import config`` and use ``config.PATHS`` etc.
PATHS = Paths()
MODEL = ModelConfig()
EXPERIMENT = ExperimentConfig()


def sample_weights_from_n(n, scheme: str):
    """Map a vector of cell sample sizes ``n`` to least-squares weights.

    Returns weights (not their square roots); callers scale rows by the square
    root when assembling a weighted least-squares problem. Kept here so the
    weighting policy lives with the rest of the configuration.
    """
    n = np.asarray(n, dtype=float)
    if scheme == "none":
        return np.ones_like(n)
    if scheme == "n":
        return n
    if scheme == "sqrt_n":
        return np.sqrt(n)
    raise ValueError(f"Unknown sample_weight scheme: {scheme!r}")


# Chains that appear as bridge corridor endpoints in the QoS data but are absent
# from the demand panel; demand weighting cannot cover corridors touching these,
# and they are handled explicitly (reported unweighted, flagged out of the
# demand-weighted analysis) rather than silently dropped.
PANEL_MISSING_CORRIDOR_CHAINS: tuple[str, ...] = ("bnb", "scroll")
