"""Reading PostgreSQL tables without a PostgreSQL server.

The per-transfer dataset is distributed as PostgreSQL dump files. Restoring
them into a server takes tens of gigabytes and a database setup; reading a few
columns of a few tables does not need either. ``pg_restore`` can print a
table's contents from a dump file directly, as a ``COPY ... FROM stdin`` block
in PostgreSQL's text format:

    COPY public.cctp_cross_chain_transactions (id, src_blockchain, ...) FROM stdin;
    1<TAB>ethereum<TAB>...
    \\.

This module parses that stream. One row per line, columns separated by tabs,
``\\N`` for NULL; a tab or newline *inside* a value is written as a backslash
escape, so splitting on tabs is always correct. Only the requested columns are
kept and they are converted in chunks, so memory stays proportional to the
columns asked for rather than to the table.

The same parser reads a plain-SQL dump (which contains the same blocks) and
the output of ``psql -c "\\copy <table> to stdout"``.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path

import pandas as pd

_COPY_HEADER = re.compile(r"^COPY\s+(?:\"?(\w+)\"?\.)?\"?(\w+)\"?\s+\((.*)\)\s+FROM\s+stdin;\s*$")
_TOC_TABLE_DATA = re.compile(r"\bTABLE DATA\s+(\S+)\s+(\S+)\s")
_END_OF_DATA = "\\."
_NULL = "\\N"
_ESCAPES = {
    "\\\\": "\\",
    "\\t": "\t",
    "\\n": "\n",
    "\\r": "\r",
    "\\b": "\b",
    "\\f": "\f",
    "\\v": "\v",
}
_ESCAPE = re.compile(r"\\[\\tnrbfv]")
CHUNK_ROWS = 200_000


class DumpError(RuntimeError):
    """Raised when a dump cannot be read as expected."""


def unescape(value: str) -> str | None:
    """A field of COPY text format as a Python value (``None`` for NULL)."""
    if value == _NULL:
        return None
    if "\\" not in value:
        return value
    return _ESCAPE.sub(lambda match: _ESCAPES[match.group(0)], value)


def parse_copy_header(line: str) -> tuple[str, list[str]] | None:
    """``(table, columns)`` if ``line`` opens a COPY block, else ``None``."""
    match = _COPY_HEADER.match(line.rstrip("\n"))
    if match is None:
        return None
    columns = [c.strip().strip('"') for c in match.group(3).split(",")]
    return match.group(2), columns


Convert = Callable[[pd.DataFrame], pd.DataFrame]


def read_copy_table(
    lines: Iterable[str],
    table: str,
    columns: Sequence[str],
    convert: Convert | None = None,
    chunk_rows: int = CHUNK_ROWS,
) -> pd.DataFrame:
    """The requested columns of ``table`` from a stream of dump text.

    Scans ``lines`` for the COPY block of ``table`` and returns its rows with
    ``columns`` in the order asked, every value a string or ``None``. Rows are
    gathered in chunks of ``chunk_rows``; ``convert``, if given, is applied to
    each chunk as it is completed, which lets a caller turn strings into
    compact types before the next chunk is read. Raises :class:`DumpError` if
    the block is absent, lacks a column, has a malformed row or is not
    terminated.
    """
    iterator = iter(lines)
    positions: list[int] | None = None
    for line in iterator:
        header = parse_copy_header(line) if line.startswith("COPY ") else None
        if header is not None and header[0] == table:
            available = header[1]
            absent = [c for c in columns if c not in available]
            if absent:
                raise DumpError(f"Table {table} has no column(s) {absent}; it has {available}.")
            positions = [available.index(c) for c in columns]
            width = len(available)
            break
    if positions is None:
        raise DumpError(f"No COPY block for table {table} was found.")

    frames: list[pd.DataFrame] = []
    buffer: list[list[str | None]] = []

    def flush() -> None:
        if buffer:
            chunk = pd.DataFrame(buffer, columns=list(columns), dtype=object)
            frames.append(convert(chunk) if convert is not None else chunk)
            buffer.clear()

    for number, line in enumerate(iterator, start=1):
        text = line.rstrip("\n")
        if text == _END_OF_DATA:
            flush()
            if not frames:
                empty = pd.DataFrame(columns=list(columns), dtype=object)
                return convert(empty) if convert is not None else empty
            return pd.concat(frames, ignore_index=True)
        fields = text.split("\t")
        if len(fields) != width:
            raise DumpError(
                f"Table {table}, data row {number}: {len(fields)} field(s), expected {width}."
            )
        buffer.append([unescape(fields[p]) for p in positions])
        if len(buffer) >= chunk_rows:
            flush()
    raise DumpError(f"The COPY block of table {table} is not terminated; the dump is truncated.")


def tables_in_sql(lines: Iterable[str]) -> list[str]:
    """Names of the tables that have a COPY block in a plain-SQL dump."""
    headers = (parse_copy_header(line) for line in lines if line.startswith("COPY "))
    return [header[0] for header in headers if header is not None]


# ---------------------------------------------------------------------------
# Dump files
# ---------------------------------------------------------------------------
def _pg_restore() -> str:
    executable = shutil.which("pg_restore")
    if executable is None:
        raise DumpError(
            "pg_restore was not found. Install the PostgreSQL client tools "
            "(Debian/Ubuntu: postgresql-client; macOS: brew install libpq; "
            "Windows: the PostgreSQL installer, 'Command Line Tools' only)."
        )
    return executable


def is_plain_sql(path: Path) -> bool:
    """Whether a dump is plain SQL (custom-format archives start with ``PGDMP``)."""
    with open(path, "rb") as handle:
        return handle.read(5) != b"PGDMP"


def _open_text(path: Path) -> Iterator[str]:
    with open(path, encoding="utf-8", errors="replace", newline="\n") as handle:
        yield from handle


def tables_in_dump(path: str | Path) -> list[str]:
    """Names of the tables whose data a dump file contains."""
    path = Path(path)
    if is_plain_sql(path):
        return tables_in_sql(_open_text(path))
    listing = subprocess.run(
        [_pg_restore(), "--list", str(path)], capture_output=True, text=True, check=False
    )
    if listing.returncode != 0:
        raise DumpError(f"pg_restore --list failed on {path.name}: {listing.stderr.strip()}")
    return [
        match.group(2)
        for match in map(_TOC_TABLE_DATA.search, listing.stdout.splitlines())
        if match
    ]


def read_dump_table(
    path: str | Path, table: str, columns: Sequence[str], convert: Convert | None = None
) -> pd.DataFrame:
    """The requested columns of one table of a dump file.

    A custom-format archive is streamed through ``pg_restore --data-only``; a
    plain-SQL dump is read directly. Nothing is restored and no server runs.
    Values are strings unless ``convert`` changes them (see
    :func:`read_copy_table`).
    """
    path = Path(path)
    if is_plain_sql(path):
        return read_copy_table(_open_text(path), table, columns, convert)
    command = [_pg_restore(), "--data-only", f"--table={table}", "--file=-", str(path)]
    failure: DumpError | None = None
    frame = pd.DataFrame()
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as process:
        try:
            frame = read_copy_table(process.stdout, table, columns, convert)
        except DumpError as exc:
            failure = exc
        # Read to the end before closing, so that pg_restore is not cut off while
        # it is still writing and its exit status reflects what it actually did.
        for _ in process.stdout:
            pass
        errors = process.stderr.read()
    if process.returncode != 0:
        detail = errors.strip() or str(failure or "no output")
        raise DumpError(f"pg_restore failed on {path.name}: {detail}")
    if failure is not None:
        raise failure
    return frame


def locate_tables(directory: str | Path, tables: Iterable[str]) -> dict[str, Path]:
    """Which dump file under ``directory`` holds each requested table.

    Every ``*.dump`` and ``*.sql`` file is inspected (recursively), so the
    layout of the archive need not be known in advance. Raises
    :class:`DumpError` naming the tables that no file contains, and the tables
    that were found instead.
    """
    directory = Path(directory)
    files = sorted([*directory.rglob("*.dump"), *directory.rglob("*.sql")])
    if not files:
        raise DumpError(f"No .dump or .sql file under {directory}.")
    wanted = list(tables)
    found: dict[str, Path] = {}
    seen: set[str] = set()
    for path in files:
        present = tables_in_dump(path)
        seen.update(present)
        for table in wanted:
            if table in present and table not in found:
                found[table] = path
    absent = [t for t in wanted if t not in found]
    if absent:
        similar = sorted(t for t in seen if t.endswith("cross_chain_transactions"))
        raise DumpError(
            f"Table(s) {absent} not found in {len(files)} dump file(s) under {directory}. "
            f"Cross-chain-transaction tables present: {similar}."
        )
    return found
