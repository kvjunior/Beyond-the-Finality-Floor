"""Time to finality under Gasper, derived from consensus constants alone.

Gasper (Casper FFG layered on LMD-GHOST) divides time into slots of ``s``
seconds and groups ``S`` slots into an epoch of ``E = S * s`` seconds. Finality
is granted to *checkpoints*: the checkpoint of an epoch is the block at its
first slot. Under normal operation the checkpoint of epoch ``e`` is justified
by the votes cast during epoch ``e`` and finalised when the checkpoint of epoch
``e + 1`` is justified with it as source, at the end of epoch ``e + 1``, i.e.
``k * E`` seconds after its own slot with ``k = finality_epochs = 2``
("1-finalisation", which Gasper expects "for the vast majority of time"). A
block is final once the first checkpoint at or after it is final.

For a transaction included at slot index ``j`` (``0 <= j < S``) of an epoch:

* if ``j = 0`` the block *is* its epoch's checkpoint and the wait is ``k * E``;
* otherwise the first checkpoint after it is that of the next epoch, ``S - j``
  slots later, and the wait is ``(S - j) * s + k * E``.

Both cases are one formula,

    W(j) = k * E + ((S - j) mod S) * s,

so the wait takes the ``S`` values ``k * E + m * s`` for ``m = 0, ..., S - 1``.
For Ethereum (``s = 12``, ``S = 32``) these run from 768 s to 1140 s; the
values for ``j >= 1``, 780 s to 1140 s (65 to 95 slots), are the "~65 blocks,
13 to 19 minutes" that Circle documents for hard finality on Ethereum, and the
mean, ``k * E + (S - 1) * s / 2 = 954 s``, is the "~2.5 epochs, ~15 minutes"
it gives as the average.

Users do not time transactions to epoch boundaries, so ``j`` is uniform over the
epoch and the wait is uniform over these ``S`` equally spaced values. Its
``p``-quantile is taken with the midpoint (Hazen) convention for a discrete
uniform distribution,

    F_p = k * E + s * clip(p * S - 1/2, 0, S - 1),

which, whenever ``p * S`` is an integer, is the midpoint of the interval of
values that are all ``p``-quantiles. For Ethereum the quartiles are 858 s,
954 s and 1050 s, the interquartile range is half an epoch (192 s), and
``k * E`` (768 s) is the strict lower bound used for the model's
admissibility guarantee.

Assumptions, stated so they can be challenged: finality is reached at epoch
boundaries with sufficient participation; a missed checkpoint slot (no block at
slot 0) makes the checkpoint an earlier block and does not shorten any wait;
and periods in which the chain fails to finalise lengthen the wait, so every
value here remains a lower bound on the corresponding quantity under degraded
conditions.

References: Ethereum consensus specification (phase0 beacon chain,
``process_justification_and_finalization``); Buterin et al., "Combining GHOST
and Casper", arXiv:2003.03052, Def. 4.9; Circle, "CCTP block confirmations"
and "Exploring confirmation rules for Ethereum" (2024).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GasperParams:
    """Consensus constants of a Gasper chain.

    Attributes
    ----------
    slot_seconds:
        Duration of one slot, in seconds.
    slots_per_epoch:
        Number of slots in an epoch.
    finality_epochs:
        Whole epochs between the checkpoint that first descends from a block
        and the finalisation of that checkpoint (2 for Gasper).
    """

    slot_seconds: float
    slots_per_epoch: int
    finality_epochs: int = 2
    #: Unix time of slot 0, if declared; needed only to place a timestamp in its epoch.
    genesis_time: int | None = None

    def __post_init__(self) -> None:
        if not self.slot_seconds > 0:
            raise ValueError(f"slot_seconds must be positive, got {self.slot_seconds!r}.")
        if isinstance(self.slots_per_epoch, bool) or not isinstance(self.slots_per_epoch, int):
            raise ValueError("slots_per_epoch must be an integer.")
        if self.slots_per_epoch < 1:
            raise ValueError(f"slots_per_epoch must be >= 1, got {self.slots_per_epoch}.")
        if isinstance(self.finality_epochs, bool) or not isinstance(self.finality_epochs, int):
            raise ValueError("finality_epochs must be an integer.")
        if self.finality_epochs < 1:
            raise ValueError(f"finality_epochs must be >= 1, got {self.finality_epochs}.")
        if self.genesis_time is not None and (
            isinstance(self.genesis_time, bool) or not isinstance(self.genesis_time, int)
        ):
            raise ValueError("genesis_time must be an integer Unix time.")

    @property
    def epoch_seconds(self) -> float:
        """Epoch length ``E`` in seconds."""
        return float(self.slot_seconds) * self.slots_per_epoch

    @property
    def min_finality_seconds(self) -> float:
        """Strict lower bound ``k * E`` on the wait from inclusion to finality."""
        return self.finality_epochs * self.epoch_seconds

    @property
    def max_finality_seconds(self) -> float:
        """Largest wait under normal operation, ``k * E + (S - 1) * s``."""
        return self.min_finality_seconds + (self.slots_per_epoch - 1) * float(self.slot_seconds)

    @property
    def mean_finality_seconds(self) -> float:
        """Mean wait, ``k * E + (S - 1) * s / 2``."""
        return 0.5 * (self.min_finality_seconds + self.max_finality_seconds)

    @property
    def iqr_seconds(self) -> float:
        """Interquartile range of the wait under the midpoint convention."""
        return self.quantile_seconds(0.75) - self.quantile_seconds(0.25)

    def quantile_seconds(self, level: float) -> float:
        """``level``-quantile of the wait, in seconds (midpoint convention).

        ``k * E + s * clip(level * S - 1/2, 0, S - 1)``. ``level`` is a
        probability in ``[0, 1]``; ``0`` returns the strict lower bound and
        ``1`` the largest wait under normal operation.
        """
        level = float(level)
        if not 0.0 <= level <= 1.0:
            raise ValueError(f"Quantile level must lie in [0, 1], got {level!r}.")
        position = min(max(level * self.slots_per_epoch - 0.5, 0.0), self.slots_per_epoch - 1.0)
        return self.min_finality_seconds + position * float(self.slot_seconds)

    def slot_in_epoch(self, timestamps):
        """Index within its epoch of the slot containing each Unix timestamp.

        Requires ``genesis_time``. Accepts a scalar or an array of timestamps
        at or after genesis and returns integers in ``[0, slots_per_epoch)``.
        """
        if self.genesis_time is None:
            raise ValueError("genesis_time is not declared for this chain.")
        elapsed = np.asarray(timestamps, dtype=np.int64) - self.genesis_time
        if elapsed.size and elapsed.min() < 0:
            raise ValueError("Timestamps must not precede genesis.")
        slots = np.floor_divide(elapsed, self.slot_seconds).astype(np.int64)
        index = slots % self.slots_per_epoch
        return int(index) if index.ndim == 0 else index

    def wait_from_slot_seconds(self, slot_in_epoch):
        """Slot-exact wait ``W(j) = k * E + ((S - j) mod S) * s`` for slot ``j``.

        Accepts a scalar or an array of slot indices in ``[0, S)`` and returns
        seconds with the same shape. Used to test the epoch-alignment mechanism
        on per-transfer records: over slots ``1, ..., S - 1`` latency should
        fall by one slot duration for each slot later in the epoch that the
        source transaction is included, while slot 0, itself a checkpoint, has
        the shortest wait of all.
        """
        j = np.asarray(slot_in_epoch)
        if not np.issubdtype(j.dtype, np.integer):
            raise ValueError("slot_in_epoch must be integer-valued.")
        if j.size and (j.min() < 0 or j.max() >= self.slots_per_epoch):
            raise ValueError(
                f"slot_in_epoch must lie in [0, {self.slots_per_epoch}), "
                f"got range [{j.min()}, {j.max()}]."
            )
        steps = (self.slots_per_epoch - j) % self.slots_per_epoch
        wait = steps * float(self.slot_seconds) + self.min_finality_seconds
        return float(wait) if wait.ndim == 0 else wait
