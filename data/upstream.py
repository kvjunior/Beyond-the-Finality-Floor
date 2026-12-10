"""The upstream per-transfer schema, and how latency and cost are derived from it.

Per-transfer records come from the XChainDataGen dataset (Augusto et al.,
doi:10.5281/zenodo.15341722). Everything this module states about that dataset
was read from its source code at the revision its authors tagged for the paper,
``v1.0-paper`` (commit ``cc80e0233a1e044c7a861e766d4376bb328d9020``):

* table and column names from ``repository/<bridge>/models.py``;
* the derivation of latency and user cost from ``analysis/generate_csv.ipynb``.

Each protocol of this study is one upstream table of matched cross-chain
transactions, ``<name>_cross_chain_transactions``. Timestamps are Unix seconds
(``BigInteger``); ``*_usd`` columns are floats and may be NULL; chains are
lower-case names such as ``ethereum``. Stargate's bus mode is a table of its
own in which the user's transaction and the bus's are distinct, so its source
columns are prefixed ``user_``.

Derivation, exactly as upstream
-------------------------------
``latency = dst_timestamp - <source timestamp>`` in whole seconds; negative
values are kept (a solver can fill before the source transaction is included).

``user cost`` in US dollars is the fee of the user's source transaction, divided
by the number of transfers that share that transaction, plus what the protocol
itself charges:

==============  ==============================================================
cctp            nothing further
ccip            ``fee_token_amount_usd``
stargate_oft    nothing further
stargate_bus    ``amount_sent_ld_usd - amount_received_ld_usd`` and ``bus_fare_usd``
across          ``input_amount_usd - output_amount_usd``
==============  ==============================================================

A missing protocol charge counts as zero; a missing source fee makes the cost
missing. Cost can be negative.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pandas as pd

UPSTREAM_REPOSITORY = "https://github.com/AndreAugusto11/XChainDataGen"
UPSTREAM_TAG = "v1.0-paper"
UPSTREAM_COMMIT = "cc80e0233a1e044c7a861e766d4376bb328d9020"

# Columns of the derived per-transfer table used by the rest of the pipeline.
TRANSFER_COLUMNS: list[str] = [
    "protocol", "src", "dst", "src_timestamp", "dst_timestamp",
    "latency_s", "cost_usd", "amount_usd",
]  # fmt: skip


@dataclass(frozen=True)
class UpstreamTable:
    """Where one protocol's transfers live upstream and how its cost is formed.

    ``plus`` columns are added to, and ``minus`` columns subtracted from, the
    amortised source fee; a missing value among them counts as zero, except
    that a difference ``plus - minus`` is zero when either side is missing.
    """

    protocol: str
    table: str
    src_chain: str
    dst_chain: str
    src_timestamp: str
    dst_timestamp: str
    src_transaction_hash: str
    src_fee_usd: str
    amount_usd: str
    cost_difference: tuple[str, str] | None = None
    cost_additions: tuple[str, ...] = ()

    @property
    def columns(self) -> list[str]:
        """Upstream columns needed from this table, without duplicates."""
        names = [
            self.src_chain, self.dst_chain, self.src_timestamp, self.dst_timestamp,
            self.src_transaction_hash, self.src_fee_usd, self.amount_usd,
            *(self.cost_difference or ()), *self.cost_additions,
        ]  # fmt: skip
        return list(dict.fromkeys(names))


def _standard(protocol: str, **overrides: object) -> UpstreamTable:
    fields = {
        "protocol": protocol,
        "table": f"{protocol}_cross_chain_transactions",
        "src_chain": "src_blockchain",
        "dst_chain": "dst_blockchain",
        "src_timestamp": "src_timestamp",
        "dst_timestamp": "dst_timestamp",
        "src_transaction_hash": "src_transaction_hash",
        "src_fee_usd": "src_fee_usd",
        "amount_usd": "amount_usd",
    }
    fields.update(overrides)
    return UpstreamTable(**fields)  # type: ignore[arg-type]


UPSTREAM: Mapping[str, UpstreamTable] = MappingProxyType(
    {
        "cctp": _standard("cctp"),
        "ccip": _standard("ccip", cost_additions=("fee_token_amount_usd",)),
        "stargate_oft": _standard("stargate_oft"),
        "stargate_bus": _standard(
            "stargate_bus",
            src_timestamp="user_timestamp",
            src_transaction_hash="user_transaction_hash",
            src_fee_usd="user_fee_usd",
            amount_usd="amount_received_ld_usd",
            cost_difference=("amount_sent_ld_usd", "amount_received_ld_usd"),
            cost_additions=("bus_fare_usd",),
        ),
        "across": _standard(
            "across",
            amount_usd="output_amount_usd",
            cost_difference=("input_amount_usd", "output_amount_usd"),
        ),
    }
)


def compact(chunk: pd.DataFrame, protocol: str) -> pd.DataFrame:
    """Turn a chunk of upstream strings into compact types.

    Chain names are interned, timestamps become integers and dollar amounts
    floats. A transaction hash is replaced by a 64-bit hash of the whole
    string: it is used only to count the transfers that share a transaction,
    for which 64 bits are ample (the chance that two of ten million distinct
    transactions collide is below one in a hundred thousand). Applied chunk by
    chunk while a table is read, this keeps memory far below that of the
    strings.
    """
    spec = UPSTREAM[protocol]
    out = pd.DataFrame(index=chunk.index)
    for column in spec.columns:
        values = chunk[column]
        if column in (spec.src_chain, spec.dst_chain):
            out[column] = values.map(lambda v: sys.intern(str(v).strip().lower()))
        elif column in (spec.src_timestamp, spec.dst_timestamp):
            out[column] = pd.to_numeric(values, errors="raise").astype(np.int64)
        elif column == spec.src_transaction_hash:
            text = values.astype(str).str.strip().str.lower().to_numpy(dtype=object)
            out[column] = pd.util.hash_array(text, categorize=False)
        else:
            out[column] = pd.to_numeric(values, errors="raise").astype(float)
    return out


def derive_transfers(raw: pd.DataFrame, protocol: str) -> pd.DataFrame:
    """Latency and user cost of every transfer of one upstream table.

    ``raw`` holds the whole upstream table of ``protocol`` (at least the
    columns of ``UPSTREAM[protocol].columns``); the whole table is needed
    because a source fee is shared among all transfers of the same transaction.
    Returns the columns of ``TRANSFER_COLUMNS``, one row per input row, in the
    input order.
    """
    try:
        spec = UPSTREAM[protocol]
    except KeyError:
        raise KeyError(f"No upstream table is declared for protocol {protocol!r}.") from None
    missing = [c for c in spec.columns if c not in raw.columns]
    if missing:
        raise KeyError(f"{spec.table}: missing column(s) {missing}.")

    def numeric(column: str) -> pd.Series:
        return pd.to_numeric(raw[column], errors="raise").astype(float)

    sharing = raw.groupby(spec.src_transaction_hash, sort=False)[spec.src_transaction_hash]
    cost = numeric(spec.src_fee_usd) / sharing.transform("size").to_numpy()
    if spec.cost_difference is not None:
        paid, received = spec.cost_difference
        cost = cost + (numeric(paid) - numeric(received)).fillna(0.0)
    for column in spec.cost_additions:
        cost = cost + numeric(column).fillna(0.0)

    src_ts = pd.to_numeric(raw[spec.src_timestamp], errors="raise").astype(np.int64)
    dst_ts = pd.to_numeric(raw[spec.dst_timestamp], errors="raise").astype(np.int64)
    out = pd.DataFrame(
        {
            "protocol": protocol,
            "src": raw[spec.src_chain].astype(str).str.strip().str.lower().to_numpy(),
            "dst": raw[spec.dst_chain].astype(str).str.strip().str.lower().to_numpy(),
            "src_timestamp": src_ts.to_numpy(),
            "dst_timestamp": dst_ts.to_numpy(),
            "latency_s": (dst_ts - src_ts).to_numpy(),
            "cost_usd": cost.to_numpy(),
            "amount_usd": numeric(spec.amount_usd).to_numpy(),
        }
    )
    return out[TRANSFER_COLUMNS]
