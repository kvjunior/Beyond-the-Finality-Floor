"""Service-level agreements and what the evidence allows on a corridor.

An SLA here is a latency target checked at a tail quantile: a protocol *meets*
target ``T`` on a corridor when its latency at the SLA quantile is at most
``T``, i.e. at least that share of transfers arrive within ``T``.

A protocol can be chosen on a corridor only if its cell is *selectable*: it is
backed by enough transfers and has the latency and cost quantiles a decision
needs. Every policy sees the same selectable set, so policies differ in their
objective and never in their information.

For a given SLA each corridor is therefore in exactly one of three states,
which this module keeps apart because they mean different things to an
operator:

``no_evidence``
    No protocol is selectable. Nothing can be promised, and nothing can be
    concluded about the protocols either: the limitation is the dataset's.
``infeasible``
    At least one protocol is selectable and none meets the target. This is a
    finding about the service landscape: on the evidence, the target cannot be
    met on this corridor by any measured protocol.
``feasible``
    At least one selectable protocol meets the target.

Only ``infeasible`` is a certificate that an SLA is out of reach. Reporting
``no_evidence`` corridors as infeasible would present a gap in the data as a
property of the protocols.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import Config
from ..data import schema

NO_EVIDENCE = "no_evidence"
INFEASIBLE = "infeasible"
FEASIBLE = "feasible"
FEASIBILITY_STATES: tuple[str, ...] = (NO_EVIDENCE, INFEASIBLE, FEASIBLE)

# A decision is taken per corridor and per window of measurement.
DECISION_KEY: list[str] = ["window", *schema.CORRIDOR_KEY]


def selectable_mask(
    cells: pd.DataFrame, quantile: str, cost_quantile: str, min_n: int
) -> np.ndarray:
    """Cells that may be chosen: enough transfers, latency and cost present.

    ``quantile`` is the latency quantile the SLA is checked at and
    ``cost_quantile`` the cost quantile that is minimised. A table without
    either column has no selectable cell.
    """
    latency = schema.qcol("latency", quantile)
    cost = schema.qcol("cost", cost_quantile)
    if latency not in cells.columns or cost not in cells.columns:
        return np.zeros(len(cells), dtype=bool)
    return (
        (cells[schema.N_COL] >= min_n) & cells[latency].notna() & cells[cost].notna()
    ).to_numpy()


@dataclass(frozen=True)
class SLA:
    """A latency target and the rules under which it is assessed.

    Attributes
    ----------
    latency_target_s:
        The deadline ``T`` in seconds.
    quantile:
        Latency quantile compared with ``T`` (a tail quantile such as ``Q3``).
    cost_quantile:
        Cost quantile minimised by cost-minimising policies and reported.
    min_n:
        Fewest transfers for a cell to be selectable.
    """

    latency_target_s: float
    quantile: str = "Q3"
    cost_quantile: str = "Q2"
    min_n: int = 30

    def __post_init__(self) -> None:
        if not self.latency_target_s >= 0:
            raise ValueError(
                f"latency_target_s must be non-negative, got {self.latency_target_s!r}."
            )
        schema.quantile_level(self.quantile)
        schema.quantile_level(self.cost_quantile)
        if self.min_n < 1:
            raise ValueError(f"min_n must be at least 1, got {self.min_n!r}.")

    @classmethod
    def from_config(
        cls,
        cfg: Config,
        latency_target_s: float,
        quantile: str | None = None,
        min_n: int | None = None,
    ) -> SLA:
        """An SLA using the configured quantiles and threshold unless overridden."""
        return cls(
            latency_target_s=float(latency_target_s),
            quantile=quantile or cfg.selection.sla_quantile,
            cost_quantile=cfg.selection.cost_objective_quantile,
            min_n=cfg.selection.min_n_select if min_n is None else int(min_n),
        )

    @property
    def latency_column(self) -> str:
        return schema.qcol("latency", self.quantile)

    @property
    def cost_column(self) -> str:
        return schema.qcol("cost", self.cost_quantile)

    def selectable(self, cells: pd.DataFrame) -> np.ndarray:
        """Cells that may be chosen under this SLA's rules."""
        return selectable_mask(cells, self.quantile, self.cost_quantile, self.min_n)

    def meets(self, cells: pd.DataFrame) -> np.ndarray:
        """Selectable cells whose latency at the SLA quantile is within the target."""
        ok = self.selectable(cells)
        if not ok.any():
            return ok
        return ok & (cells[self.latency_column] <= self.latency_target_s).to_numpy()


def corridor_feasibility(cells: pd.DataFrame, sla: SLA) -> pd.DataFrame:
    """State of every corridor under ``sla``, independent of any policy.

    One row per (window, corridor) present in ``cells`` -- including corridors
    whose cells are all under-sampled -- with the number of cells, of
    selectable cells and of cells meeting the target, and ``feasibility``, one
    of ``no_evidence``, ``infeasible`` or ``feasible``.
    """
    flags = cells[DECISION_KEY].copy()
    flags["n_cells"] = 1
    flags["n_selectable"] = sla.selectable(cells).astype(int)
    flags["n_feasible"] = sla.meets(cells).astype(int)
    out = flags.groupby(DECISION_KEY, sort=True, as_index=False).sum()
    out["feasibility"] = np.where(
        out["n_feasible"] > 0, FEASIBLE, np.where(out["n_selectable"] > 0, INFEASIBLE, NO_EVIDENCE)
    )
    return out
