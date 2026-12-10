"""Command line: ``xbridge-qos list | validate | data | run E04 | all | verify | report``.

Every table of the study is produced by ``xbridge-qos all``. The seed and all
other settings come from ``configs/``; ``--seed`` overrides the seed for one
run and is recorded in the manifest.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import replace

import pandas as pd

from . import __version__
from .config import ConfigError, load_config
from .data import aggregate, importer, pgcopy
from .data.ingest import load_legacy_cells
from .data.upstream import UPSTREAM, UPSTREAM_COMMIT, UPSTREAM_REPOSITORY, UPSTREAM_TAG
from .experiments.base import Context
from .experiments.registry import EXPERIMENTS, run_experiments
from .manifest import deterministic_digests, differing_outputs
from .reporting.report import build_report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="xbridge-qos", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=f"xbridge-qos {__version__}")
    parser.add_argument("--root", help="repository root (default: located automatically)")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("list", help="list the experiments")
    commands.add_parser("validate", help="load and validate the inputs, then stop")

    def add_run_options(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--results-dir", help="where to write (default: <root>/results)")
        sub.add_argument("--seed", type=int, help="override the configured seed")
        sub.add_argument(
            "--allow-modified-inputs",
            action="store_true",
            help="warn instead of failing when an input does not match its declared digest",
        )

    run = commands.add_parser("run", help="run the named experiments")
    run.add_argument("ids", nargs="+", metavar="ID", help="experiment identifiers, e.g. E04")
    add_run_options(run)
    add_run_options(commands.add_parser("all", help="run every experiment"))

    data = commands.add_parser("data", help="import and build per-transfer tables")
    steps = data.add_subparsers(dest="step", required=True)
    steps.add_parser("schema", help="print the upstream tables and columns that are read")
    bring = steps.add_parser("import", help="derive per-transfer latency and cost")
    source = bring.add_mutually_exclusive_group(required=True)
    source.add_argument("--dump-dir", help="directory holding the PostgreSQL dump files")
    source.add_argument("--csv-dir", help="directory holding CSV exports of the upstream tables")
    steps.add_parser("build", help="build cells, exceedance and epoch-phase tables")
    steps.add_parser("check", help="compare the rebuilt cells with the released aggregates")

    verify = commands.add_parser(
        "verify", help="run experiments twice and check the outputs are byte-identical"
    )
    verify.add_argument("ids", nargs="*", metavar="ID", help="experiments (default: all)")

    report = commands.add_parser("report", help="render numbers, tables and figures from results")
    report.add_argument("--results-dir", help="results to read (default: <root>/results)")
    report.add_argument("--paper-dir", help="manuscript directory (default: <root>/paper)")
    report.add_argument("--response-dir", help="response directory (default: <root>/response)")
    return parser


def _data(cfg, args: argparse.Namespace) -> int:
    """The ``data`` sub-commands."""
    if args.step == "schema":
        print(f"Upstream schema read from {UPSTREAM_REPOSITORY}")
        print(f"at tag {UPSTREAM_TAG} (commit {UPSTREAM_COMMIT}).")
        for protocol in cfg.protocol_order:
            spec = UPSTREAM[protocol]
            print(f"\n{protocol}: table {spec.table}")
            for column in spec.columns:
                print(f"    {column}")
        return 0
    try:
        if args.step == "import":
            if args.dump_dir:
                written = importer.import_from_dumps(cfg, args.dump_dir)
            else:
                written = importer.import_from_csv(cfg, args.csv_dir)
            for protocol, path in written.items():
                print(f"{protocol}: {path}")
            return 0
        if args.step == "build":
            transfers = aggregate.load_transfers(cfg)
            legacy = load_legacy_cells(cfg) if cfg.legacy_path("latency").is_file() else None
            for name, path in aggregate.build_processed(transfers, cfg, legacy).items():
                print(f"{name}: {path}")
            return 0
        # check
        path = cfg.paths.processed_dir / aggregate.LEGACY_CHECK_FILE
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; run 'xbridge-qos data build' first.")
        summary = aggregate.summarise_legacy_check(pd.read_csv(path))
        for key, value in summary.items():
            print(f"{key}: {value}")
        return 0 if summary["reproduced"] else 1
    except (FileNotFoundError, KeyError, pgcopy.DumpError) as exc:
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        print(f"error: {message}", file=sys.stderr)
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns a process exit code."""
    args = _parser().parse_args(argv)
    try:
        cfg = load_config(root=args.root)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.command == "list":
        available = aggregate.has_processed(cfg)
        for experiment in EXPERIMENTS.values():
            answers = ", ".join(experiment.answers)
            waiting = experiment.needs_transfers and not available
            note = (
                "  (needs per-transfer tables: xbridge-qos data import, data build)"
                if waiting
                else ""
            )
            print(f"{experiment.id}  {experiment.name:<24} {experiment.title}  [{answers}]{note}")
        return 0

    if args.command == "data":
        return _data(cfg, args)

    if args.command == "validate":
        try:
            ctx = Context.create(cfg)
        except (ValueError, FileNotFoundError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(ctx.validation.summary())
        for check in ctx.validation.warnings + ctx.validation.notes:
            print(f"  [{check.severity}] {check.name}: {check.detail}")
        return 0

    if args.command == "verify":
        try:
            with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
                runs = [run_experiments(cfg, args.ids or None, d) for d in (first, second)]
        except (KeyError, ValueError, FileNotFoundError) as exc:
            message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
            print(f"error: {message}", file=sys.stderr)
            return 1
        differing = differing_outputs(runs[0].manifest, runs[1].manifest)
        checked = len(deterministic_digests(runs[0].manifest))
        if differing:
            print(
                f"NOT reproducible: {len(differing)} of {checked} output(s) differ:",
                file=sys.stderr,
            )
            for path in differing:
                print(f"  {path}", file=sys.stderr)
            return 1
        print(f"reproducible: {checked} output(s) byte-identical across two runs")
        return 0

    if args.command == "report":
        root = cfg.paths.root
        try:
            built = build_report(
                args.results_dir or cfg.paths.results_dir,
                args.paper_dir or root / "paper",
                args.response_dir or root / "response",
            )
        except FileNotFoundError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(
            f"numbers: {built.numbers}\n{len(built.tables)} table(s), "
            f"{len(built.figures)} figure(s), traceability: {built.traceability[0]}"
        )
        return 0

    if args.seed is not None:
        if args.seed < 0:
            print("error: --seed must be non-negative", file=sys.stderr)
            return 2
        cfg = replace(cfg, seed=args.seed)
    ids = None if args.command == "all" else args.ids
    try:
        result = run_experiments(
            cfg, ids, args.results_dir, strict_checksums=not args.allow_modified_inputs
        )
    except (KeyError, ValueError, FileNotFoundError) as exc:
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        print(f"error: {message}", file=sys.stderr)
        return 1
    count = sum(len(paths) for paths in result.tables.values())
    print(f"{len(result.tables)} experiment(s), {count} table(s) -> {result.results_dir}")
    print(f"manifest: {result.manifest_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through a subprocess
    sys.exit(main())
