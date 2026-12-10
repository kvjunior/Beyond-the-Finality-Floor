"""Importing per-transfer records from the upstream release.

Two routes lead to the same derived table (:mod:`xbridge_qos.data.upstream`),
written per protocol under ``data/interim``:

* **dump files** -- the PostgreSQL dumps of the Zenodo archive, read with
  ``pg_restore`` and without a database server
  (:mod:`xbridge_qos.data.pgcopy`). The files are searched for the tables
  needed, so their names and number do not matter;
* **CSV files** -- one file per upstream table, named ``<table>.csv`` or
  ``<protocol>.csv`` (optionally ``.gz``), with the upstream column names in
  the header. This is what ``\\copy <table> to '<table>.csv' csv header``
  writes from a restored database, and what the upstream notebook
  ``analysis/generate_csv.ipynb`` produces.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import Config
from . import pgcopy
from .aggregate import transfers_path, write_transfers
from .upstream import UPSTREAM, compact, derive_transfers


def _protocols(cfg: Config) -> list[str]:
    undeclared = [p for p in cfg.protocol_order if p not in UPSTREAM]
    if undeclared:
        raise KeyError(f"No upstream table is declared for protocol(s) {undeclared}.")
    return list(cfg.protocol_order)


def import_frame(cfg: Config, protocol: str, raw: pd.DataFrame) -> Path:
    """Derive latency and cost for one upstream table and store the result."""
    return write_transfers(derive_transfers(raw, protocol), transfers_path(cfg, protocol))


def import_from_dumps(cfg: Config, directory: str | Path) -> dict[str, Path]:
    """Import every protocol from the dump files under ``directory``."""
    protocols = _protocols(cfg)
    located = pgcopy.locate_tables(directory, [UPSTREAM[p].table for p in protocols])
    written = {}
    for protocol in protocols:
        spec = UPSTREAM[protocol]
        raw = pgcopy.read_dump_table(
            located[spec.table],
            spec.table,
            spec.columns,
            lambda chunk, p=protocol: compact(chunk, p),
        )
        written[protocol] = import_frame(cfg, protocol, raw)
    return written


def _find_csv(directory: Path, names: list[str]) -> Path | None:
    for name in names:
        for suffix in (".csv", ".csv.gz"):
            candidate = directory / f"{name}{suffix}"
            if candidate.is_file():
                return candidate
    return None


def import_from_csv(cfg: Config, directory: str | Path) -> dict[str, Path]:
    """Import every protocol from CSV exports of the upstream tables."""
    directory = Path(directory)
    protocols = _protocols(cfg)
    files = {p: _find_csv(directory, [UPSTREAM[p].table, p]) for p in protocols}
    missing = [f"{UPSTREAM[p].table}.csv" for p, path in files.items() if path is None]
    if missing:
        raise FileNotFoundError(f"CSV file(s) {missing} not found in {directory}.")
    written = {}
    for protocol in protocols:
        spec = UPSTREAM[protocol]
        header = pd.read_csv(files[protocol], nrows=0).columns
        absent = [c for c in spec.columns if c not in header]
        if absent:
            raise KeyError(f"{files[protocol].name}: missing column(s) {absent}.")
        raw = pd.read_csv(files[protocol], usecols=spec.columns, dtype=str, keep_default_na=False)
        raw = raw.replace({"": None})
        written[protocol] = import_frame(cfg, protocol, compact(raw, protocol))
    return written
