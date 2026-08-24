"""Command-line orchestrator and reproducibility manifest.

This is the single entry point that runs the whole study end to end and makes it
reproducible from one command:

    python -m xbridge_qos.experiments all --seed 42

It wires the pipeline together -- load and validate the data, characterise the
QoS landscape, fit FALM, run selection and the full evaluation, and render every
figure and table -- writing all result tables to ``results/tables`` (CSV) and
all figures/LaTeX to ``results/figures``. Finally it emits
``results/run_manifest.json``: the resolved configuration, the SHA-256 of every
input dataset and every output artifact, the package/OS/interpreter versions,
the git commit, the random seed, and the wall-clock time -- everything a
reviewer needs to reproduce, and verify byte-for-byte, every number and figure.
Byte-exact reproduction requires the package versions recorded in the manifest
(the packaging metadata pins lower bounds for portability, not exact versions).

Subcommands
-----------
* ``validate``      -- run the data-integrity checks and write the report.
* ``characterize``  -- write the tidy QoS table and descriptive summaries.
* ``fit``           -- fit FALM, write coefficients, sensitivity, and CV.
* ``select``        -- write Pareto frontiers, the SLA-coverage sweep, and a
                       representative per-corridor selection.
* ``evaluate``      -- run all cross-validation / policy / robustness analyses.
* ``figures``       -- render every figure and LaTeX table.
* ``all``           -- everything above, then write the run manifest.

Common options (``--data-dir``, ``--results-dir``, ``--seed``, ``--n-boot``,
``-v``, ``--no-strict``) go after the subcommand, e.g. ``... all --seed 42``.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import subprocess
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from . import data
from . import selection as sel
from . import evaluation as ev
from . import plots
from .falm import FALM, finality_gap_summary

logger = logging.getLogger("xbridge_qos.experiments")

_REPRESENTATIVE_SLA_S = 300.0


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def _configure_logging(verbosity: int) -> None:
    level = logging.WARNING if verbosity <= 0 else logging.INFO if verbosity == 1 else logging.DEBUG
    logging.basicConfig(
        level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")


def _set_seeds(seed: int) -> None:
    """Seed global RNGs. The library itself is seeded via ExperimentConfig; this
    covers any incidental use of the module-level generators as well."""
    import random

    random.seed(seed)
    np.random.seed(seed)


def _tables_dir(results_dir: Path) -> Path:
    d = results_dir / "tables"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write_table(df: pd.DataFrame, results_dir: Path, name: str) -> Path:
    path = _tables_dir(results_dir) / f"{name}.csv"
    df.to_csv(path, index=False)
    logger.debug("wrote %s (%d rows)", path, len(df))
    return path


def _json_default(o):
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _package_versions(names) -> dict[str, str]:
    from importlib import metadata

    out = {"python": sys.version.split()[0]}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except Exception:  # pragma: no cover - environment dependent
            out[n] = "not-installed"
    return out


def _git_info(root: Path) -> dict[str, object]:
    def _run(cmd):
        return subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, timeout=5)

    try:
        commit = _run(["git", "rev-parse", "HEAD"])
        if commit.returncode != 0:
            return {"commit": None}
        dirty = _run(["git", "status", "--porcelain"])
        return {"commit": commit.stdout.strip(),
                "dirty": bool(dirty.stdout.strip())}
    except Exception:  # pragma: no cover - git may be absent
        return {"commit": None}


def _constants_snapshot() -> dict:
    return {
        "ethereum_finality_s": config.ETHEREUM_FINALITY_S,
        "ethereum_finality_domain": sorted(config.ETHEREUM_FINALITY_DOMAIN),
        "independent_finality_s": dict(config.INDEPENDENT_FINALITY_S),
        "settlement_class": dict(config.SETTLEMENT_CLASS),
        "protocols": list(config.PROTOCOLS),
        "latency_neg_tolerance_s": config.LATENCY_NEG_TOLERANCE_S,
    }


def _hash_outputs(results_dir: Path, exclude=("run_manifest.json",)) -> dict[str, str]:
    out: dict[str, str] = {}
    for f in sorted(results_dir.rglob("*")):
        if f.is_file() and f.name not in exclude:
            out[str(f.relative_to(results_dir))] = data.file_sha256(f)
    return out


# ---------------------------------------------------------------------------
# Path resolution and dataset loading
# ---------------------------------------------------------------------------
def _resolve_paths(args) -> tuple[config.Paths, Path, Path]:
    base = config.Paths()
    data_dir = Path(args.data_dir) if args.data_dir else base.data_dir
    results_dir = Path(args.results_dir) if args.results_dir else base.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    # Point the input Paths at data_dir; outputs are handled via results_dir. The
    # returned ``base.root`` is the code-repo root, used only for git provenance
    # (which is about the code, not the possibly-relocated data directory).
    paths = config.Paths(root=data_dir.parent, data_dirname=data_dir.name)
    return paths, results_dir, base.root


def _load_dataset(paths: config.Paths, strict: bool):
    dataset = data.build_dataset(paths=paths, raise_on_error=False)
    for c in dataset.validation.errors:
        logger.error("validation error [%s]: %s", c.name, c.detail)
    if dataset.validation.errors and strict:
        logger.error("aborting due to validation errors (use --no-strict to override)")
        raise SystemExit(2)
    return dataset


def _log_validation(report) -> None:
    logger.info("validation: %s", report.summary())
    for c in report.checks:
        if not c.passed and c.severity != "info":
            logger.warning("[%s] %s: %s", c.severity, c.name, c.detail)


# ---------------------------------------------------------------------------
# Pipeline stages (shared by the subcommands and by ``all``)
# ---------------------------------------------------------------------------
def stage_validate(dataset, results_dir: Path):
    rep = dataset.validation
    df = pd.DataFrame([{"check": c.name, "passed": c.passed, "severity": c.severity,
                        "detail": c.detail} for c in rep.checks])
    _write_table(df, results_dir, "validation")
    return rep


def stage_characterize(dataset, results_dir: Path) -> None:
    _write_table(dataset.qos, results_dir, "qos_tidy")
    _write_table(dataset.pairwise, results_dir, "pairwise")
    _write_table(dataset.demand_weights, results_dir, "demand_weights")
    _write_table(finality_gap_summary(dataset.qos), results_dir, "finality_gap")
    summary = (dataset.qos.groupby("settlement_class")
               .agg(n_cells=("protocol", "size"),
                    median_latency_Q2_s=("latency_Q2", "median"),
                    median_cost_Q2_usd=("cost_Q2", "median"),
                    total_transfers=("n", "sum"))
               .reset_index())
    _write_table(summary, results_dir, "settlement_class_summary")


def stage_fit(dataset, results_dir: Path, model_cfg: config.ModelConfig,
              exp_cfg: config.ExperimentConfig) -> dict[str, FALM]:
    fit = dataset.fit_frame(model_cfg)
    models: dict[str, FALM] = {}
    sensitivity_rows = []
    for target in model_cfg.target_quantiles:
        model = FALM(model_cfg).fit(fit, "latency", target)
        _write_table(model.coefficients(), results_dir, f"falm_coefficients_{target}")
        models[target] = model
        sensitivity_rows.append({"target": target, **model.finality_sensitivity()})
    _write_table(pd.DataFrame(sensitivity_rows), results_dir, "falm_finality_sensitivity")
    _write_table(ev.falm_cv_table(dataset, n_boot=exp_cfg.bootstrap_iters,
                                  model_cfg=model_cfg, exp_cfg=exp_cfg),
                 results_dir, "falm_cv")
    return models


def stage_select(dataset, results_dir: Path, exp_cfg: config.ExperimentConfig) -> None:
    qos, dw = dataset.qos, dataset.demand_weights
    _write_table(sel.frontier_table(qos), results_dir, "pareto_frontiers")
    coverage = sel.sla_coverage(qos, sel.default_policies(exp_cfg.random_seed),
                                exp_cfg.sla_latency_grid_s, dw)
    _write_table(coverage, results_dir, "sla_coverage_grid")
    sla = sel.SLA(latency_target_s=_REPRESENTATIVE_SLA_S,
                  sla_quantile=exp_cfg.sla_quantile, min_n=exp_cfg.min_n_for_selection)
    decisions = sel.select_all(qos, sla, sel.SlaAwareMinCost())
    _write_table(decisions, results_dir, f"selection_sla_aware_T{int(_REPRESENTATIVE_SLA_S)}")


def stage_evaluate(dataset, results_dir: Path, model_cfg: config.ModelConfig,
                   exp_cfg: config.ExperimentConfig) -> dict[str, pd.DataFrame]:
    results = ev.run_all_evaluations(dataset, model_cfg=model_cfg, exp_cfg=exp_cfg,
                                     n_boot=exp_cfg.bootstrap_iters)
    for name, df in results.items():
        _write_table(df, results_dir, f"eval_{name}")
    return results


def stage_figures(dataset, results_dir: Path, results, model_cfg: config.ModelConfig,
                  exp_cfg: config.ExperimentConfig) -> dict:
    # The SLA-coverage figure (F4) recomputes its coverage grid inside make_all
    # using make_all's own ``n_boot_curves`` (kept modest for figure rendering),
    # independent of ``--n-boot`` which governs the result *tables*. Bootstrap
    # count affects CI-band width only, not the plotted point estimates.
    return plots.make_all(dataset, results=results, outdir=results_dir / "figures",
                          model_cfg=model_cfg, exp_cfg=exp_cfg)


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
def _build_manifest(dataset, paths: config.Paths, root: Path,
                    model_cfg: config.ModelConfig, exp_cfg: config.ExperimentConfig,
                    seed: int, elapsed: float) -> dict:
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "elapsed_seconds": round(elapsed, 2),
        "environment": {
            "platform": platform.platform(),
            "packages": _package_versions(["numpy", "pandas", "scipy", "matplotlib"]),
        },
        "git": _git_info(root),
        "inputs": {
            "data_dir": str(paths.data_dir),
            "files": {name: {"path": str(p), "sha256": dataset.input_sha256[name]}
                      for name, p in paths.all_input_paths().items()},
        },
        "validation": {
            "summary": dataset.validation.summary(),
            "errors": [c.name for c in dataset.validation.errors],
            "warnings": [c.name for c in dataset.validation.warnings],
        },
        "config": {"model": asdict(model_cfg), "experiment": asdict(exp_cfg)},
        "constants": _constants_snapshot(),
    }


def _run_all(dataset, results_dir: Path, root: Path, paths: config.Paths,
             model_cfg: config.ModelConfig, exp_cfg: config.ExperimentConfig,
             seed: int) -> int:
    t0 = time.time()
    logger.info("stage: validate");     _log_validation(stage_validate(dataset, results_dir))
    logger.info("stage: characterize"); stage_characterize(dataset, results_dir)
    logger.info("stage: fit");          stage_fit(dataset, results_dir, model_cfg, exp_cfg)
    logger.info("stage: select");       stage_select(dataset, results_dir, exp_cfg)
    logger.info("stage: evaluate");     results = stage_evaluate(dataset, results_dir, model_cfg, exp_cfg)
    logger.info("stage: figures");      stage_figures(dataset, results_dir, results, model_cfg, exp_cfg)

    elapsed = time.time() - t0
    manifest = _build_manifest(dataset, paths, root, model_cfg, exp_cfg, seed, elapsed)
    # Hash outputs last, then write the manifest (which is itself excluded).
    manifest["outputs"] = _hash_outputs(results_dir)
    (results_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=_json_default))

    _print_summary(results_dir, elapsed)
    return 0


def _print_summary(results_dir: Path, elapsed: float) -> None:
    n_tables = len(list((results_dir / "tables").glob("*.csv"))) if (results_dir / "tables").exists() else 0
    n_figs = len(list((results_dir / "figures").glob("*.pdf"))) if (results_dir / "figures").exists() else 0
    n_tex = len(list((results_dir / "figures").glob("*.tex"))) if (results_dir / "figures").exists() else 0
    print(f"Completed in {elapsed:.1f}s")
    print(f"  tables : {n_tables} CSV  -> {results_dir / 'tables'}")
    print(f"  figures: {n_figs} PDF + {n_tex} TeX -> {results_dir / 'figures'}")
    print(f"  manifest: {results_dir / 'run_manifest.json'}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", type=Path, default=None,
                        help="directory holding the four dataset files (default: <repo>/data)")
    common.add_argument("--results-dir", type=Path, default=None,
                        help="directory for outputs (default: <repo>/results)")
    common.add_argument("--seed", type=int, default=config.EXPERIMENT.random_seed,
                        help="global random seed")
    common.add_argument("--n-boot", type=int, default=config.EXPERIMENT.bootstrap_iters,
                        help="bootstrap iterations for confidence intervals")
    common.add_argument("-v", "--verbose", action="count", default=0,
                        help="-v for INFO, -vv for DEBUG")
    common.add_argument("--no-strict", action="store_true",
                        help="do not abort on data validation errors")

    parser = argparse.ArgumentParser(
        prog="python -m xbridge_qos.experiments",
        description="Reproducible pipeline for finality-aware cross-chain QoS. "
                    "Common options (--seed, --n-boot, --data-dir, --results-dir, -v, "
                    "--no-strict) go after the subcommand.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("validate", "run data-integrity checks"),
        ("characterize", "write tidy QoS table and descriptive summaries"),
        ("fit", "fit FALM; write coefficients, sensitivity, cross-validation"),
        ("select", "write Pareto frontiers, SLA coverage, and a representative selection"),
        ("evaluate", "run all cross-validation / policy / robustness analyses"),
        ("figures", "render all figures and LaTeX tables"),
        ("all", "run the full pipeline and write the reproducibility manifest"),
    ]:
        sub.add_parser(name, parents=[common], help=help_text)
    return parser


def run(args) -> int:
    _configure_logging(args.verbose)
    _set_seeds(args.seed)
    paths, results_dir, root = _resolve_paths(args)
    model_cfg = config.MODEL
    exp_cfg = replace(config.EXPERIMENT, random_seed=args.seed, bootstrap_iters=args.n_boot)
    dataset = _load_dataset(paths, strict=not args.no_strict)

    cmd = args.command
    if cmd == "validate":
        _log_validation(stage_validate(dataset, results_dir))
    elif cmd == "characterize":
        stage_characterize(dataset, results_dir)
    elif cmd == "fit":
        stage_fit(dataset, results_dir, model_cfg, exp_cfg)
    elif cmd == "select":
        stage_select(dataset, results_dir, exp_cfg)
    elif cmd == "evaluate":
        stage_evaluate(dataset, results_dir, model_cfg, exp_cfg)
    elif cmd == "figures":
        results = stage_evaluate(dataset, results_dir, model_cfg, exp_cfg)
        stage_figures(dataset, results_dir, results, model_cfg, exp_cfg)
    elif cmd == "all":
        return _run_all(dataset, results_dir, root, paths, model_cfg, exp_cfg, args.seed)
    else:  # pragma: no cover - argparse enforces the choices
        raise ValueError(f"unknown command {cmd!r}")
    logger.info("done: %s", cmd)
    return 0


def main(argv=None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
