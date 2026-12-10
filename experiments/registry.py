"""The experiments, in order, and the runner that executes them."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from .. import manifest as manifest_module
from ..config import Config
from ..data import aggregate
from ..data.ingest import sha256_file
from . import landscape, modelling, robustness, selection_study, temporal
from .base import Context, Experiment, write_tables

_EXPERIMENTS: tuple[Experiment, ...] = (
    Experiment(
        "E01",
        "landscape",
        "QoS landscape and distance from the finality floor",
        ("R2-M2", "R1-Q1"),
        landscape.landscape,
    ),
    Experiment(
        "E02",
        "floor_distribution",
        "Measured quartiles against the derived floor distribution",
        ("R1-Q2", "R2-M3"),
        landscape.floor_distribution,
    ),
    Experiment(
        "E03",
        "identification",
        "Identifiability and the freely estimated floor coefficients",
        ("R2-M3", "AE"),
        modelling.identification,
    ),
    Experiment(
        "E04",
        "generalisation",
        "Out-of-fold accuracy of the proposed model and structured baselines",
        ("R2-M3", "AE"),
        modelling.generalisation,
    ),
    Experiment(
        "E05",
        "qos_baselines",
        "Out-of-fold accuracy of classical QoS prediction",
        ("R2-M3",),
        modelling.qos_baselines,
    ),
    Experiment(
        "E06",
        "temporal_generalisation",
        "Models fitted on the train window, judged on the test window",
        ("R2-M1a", "R1-Q2", "AE"),
        temporal.temporal_generalisation,
        needs_transfers=True,
    ),
    Experiment(
        "E07",
        "selection_in_sample",
        "Corridor states and policy comparison, as submitted and matched",
        ("R2-M1b", "R2-M1c", "R2-M2", "R1-Q7"),
        selection_study.selection_in_sample,
    ),
    Experiment(
        "E08",
        "selection_out_of_sample",
        "Commitments decided on the train window, judged on the test window",
        ("R2-M1a", "AE"),
        temporal.selection_out_of_sample,
        needs_transfers=True,
    ),
    Experiment(
        "E09",
        "tail_quantiles",
        "Service-level agreements checked at P90, P95 and P99",
        ("R1-Q5", "R1-Q4"),
        temporal.tail_quantiles,
        needs_transfers=True,
    ),
    Experiment(
        "E10",
        "cost_significance",
        "Paired cost comparison with matched always-fastest",
        ("R1-Q8",),
        selection_study.cost_significance,
    ),
    Experiment(
        "E11",
        "sensitivity",
        "Sensitivity to thresholds, weighting, floors and exclusions",
        ("R1-Q2", "R1-Q7", "R1-Q9"),
        robustness.sensitivity,
    ),
    Experiment(
        "E12",
        "intent_class",
        "Predictability of intent latency",
        ("R1-Q3", "AE"),
        modelling.intent_class,
    ),
    Experiment(
        "E13",
        "what_if",
        "Faster finality and loss of a protocol or settlement class",
        ("R1-Q2", "R1-Q4"),
        selection_study.what_if,
    ),
    Experiment(
        "E14",
        "two_hop",
        "Two-hop composition through an intermediate chain",
        ("R1-Q6",),
        selection_study.two_hop,
    ),
    Experiment(
        "E15",
        "scalability",
        "Running time of selection and fitting as the market grows",
        ("R1-Q10",),
        robustness.scalability,
        deterministic=False,
    ),
    Experiment(
        "E16",
        "new_domains",
        "A-priori prediction for source chains outside the submitted study",
        ("R1-Q1", "R2-M3"),
        temporal.new_domains,
        needs_transfers=True,
    ),
    Experiment(
        "E17",
        "epoch_phase",
        "Hard-finality latency against the source slot's position in its epoch",
        ("R1-Q2", "R2-M3"),
        temporal.epoch_phase,
        needs_transfers=True,
    ),
)

EXPERIMENTS: Mapping[str, Experiment] = MappingProxyType({e.id: e for e in _EXPERIMENTS})


@dataclass(frozen=True)
class RunResult:
    """What a run produced."""

    results_dir: Path
    manifest_path: Path
    manifest: dict
    tables: dict[str, list[Path]]


def resolve(ids: Iterable[str] | None, has_transfers: bool = True) -> list[Experiment]:
    """Experiments for the given identifiers, in the order given.

    With ``ids`` of ``None`` every experiment that can run is returned, in
    registry order: those that need per-transfer tables are included only when
    ``has_transfers``. Asking by name for one that cannot run is an error.
    """
    if ids is None:
        return [e for e in _EXPERIMENTS if has_transfers or not e.needs_transfers]
    chosen = []
    for raw in ids:
        key = raw.strip().upper()
        if key not in EXPERIMENTS:
            raise KeyError(f"Unknown experiment {raw!r}; expected one of {list(EXPERIMENTS)}.")
        experiment = EXPERIMENTS[key]
        if experiment.needs_transfers and not has_transfers:
            raise FileNotFoundError(
                f"{key} needs tables built from per-transfer records, which are not present. "
                f"Run 'xbridge-qos data import' and 'xbridge-qos data build' first "
                f"(see docs/PER_TRANSFER_DATA.md)."
            )
        if experiment not in chosen:
            chosen.append(experiment)
    return chosen


def run_experiments(
    cfg: Config,
    ids: Iterable[str] | None = None,
    results_dir: str | Path | None = None,
    strict_checksums: bool = True,
) -> RunResult:
    """Run experiments, write their tables and the run manifest.

    Tables go to ``<results_dir>/tables/<experiment>/<table>.csv`` and the
    manifest to ``<results_dir>/run_manifest.json``. ``results_dir`` defaults
    to ``cfg.paths.results_dir``. Inputs are loaded and validated once; a
    validation error aborts the run before anything is computed. With ``ids``
    of ``None``, experiments that need per-transfer tables run only if those
    tables have been built.
    """
    root = Path(results_dir) if results_dir is not None else cfg.paths.results_dir
    ctx = Context.create(cfg, strict_checksums=strict_checksums)
    experiments = resolve(ids, ctx.has_transfers)

    tables: dict[str, list[Path]] = {}
    outputs: list[tuple[Path, bool]] = []
    for experiment in experiments:
        paths = write_tables(experiment.run(ctx), root / "tables" / experiment.slug)
        tables[experiment.id] = paths
        outputs += [(path, experiment.deterministic) for path in paths]

    described = [
        {
            "id": e.id,
            "name": e.name,
            "title": e.title,
            "answers": list(e.answers),
            "deterministic": e.deterministic,
            "needs_transfers": e.needs_transfers,
            "tables": [p.name for p in tables[e.id]],
        }
        for e in experiments
    ]
    inputs = dict(ctx.legacy.sha256)
    if any(e.needs_transfers for e in experiments):
        for name in (aggregate.CELLS_FILE, aggregate.EXCEEDANCE_FILE, aggregate.EPOCH_PHASE_FILE):
            path = cfg.paths.processed_dir / name
            if path.is_file():
                inputs[f"processed/{name}"] = sha256_file(path)
    manifest = manifest_module.build_manifest(cfg, inputs, ctx.validation, described, outputs, root)
    path = manifest_module.write_manifest(manifest, root)
    return RunResult(results_dir=root, manifest_path=path, manifest=manifest, tables=tables)
