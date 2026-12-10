"""The run manifest: what was run, on what, and what came out.

A manifest records everything needed to check that two runs are the same run:
the package and library versions, the seed, the digests of the configuration
files and of every input, the outcome of data validation, and the digest of
every output table. Outputs that depend on the machine (timings) are listed
with ``deterministic: false`` and are excluded when two manifests are compared.
"""

from __future__ import annotations

import json
import platform
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import yaml

from . import __version__
from .config import Config
from .data.ingest import sha256_file
from .data.validate import ValidationReport

MANIFEST_NAME = "run_manifest.json"


def environment() -> dict[str, str]:
    """Versions of the interpreter and of the libraries that affect results."""
    return {
        "xbridge_qos": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "pyyaml": yaml.__version__,
        "platform": platform.platform(),
        "implementation": sys.implementation.name,
    }


def build_manifest(
    cfg: Config,
    inputs: Mapping[str, str],
    validation: ValidationReport,
    experiments: Iterable[Mapping[str, object]],
    outputs: Iterable[tuple[Path, bool]],
    results_dir: Path,
) -> dict:
    """Assemble the manifest of a run.

    ``inputs`` maps input names to SHA-256 digests; ``experiments`` describes
    the experiments run; ``outputs`` lists ``(path, deterministic)`` for every
    file written under ``results_dir``.
    """
    config_files = sorted(cfg.paths.config_dir.glob("*.yaml"))
    return {
        "environment": environment(),
        "seed": cfg.seed,
        "study_window": cfg.study.label,
        "config_sha256": {p.name: sha256_file(p) for p in config_files},
        "input_sha256": dict(sorted(inputs.items())),
        "validation": {
            "summary": validation.summary(),
            "errors": [c.name for c in validation.errors],
            "warnings": [c.name for c in validation.warnings],
            "notes": [c.name for c in validation.notes],
        },
        "experiments": list(experiments),
        "outputs": [
            {
                "path": path.relative_to(results_dir).as_posix(),
                "sha256": sha256_file(path),
                "deterministic": bool(deterministic),
            }
            for path, deterministic in sorted(outputs, key=lambda item: str(item[0]))
        ],
    }


def write_manifest(manifest: Mapping, results_dir: Path) -> Path:
    """Write the manifest as indented, key-sorted JSON and return its path."""
    path = results_dir / MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def deterministic_digests(manifest: Mapping) -> dict[str, str]:
    """``{path: sha256}`` of the outputs that must be identical across runs."""
    return {o["path"]: o["sha256"] for o in manifest["outputs"] if o["deterministic"]}


def differing_outputs(first: Mapping, second: Mapping) -> list[str]:
    """Deterministic outputs that two manifests do not agree on.

    Lists every path whose digest differs or that only one of the runs wrote;
    an empty list means the two runs are the same run.
    """
    one, two = deterministic_digests(first), deterministic_digests(second)
    return sorted(path for path in set(one) | set(two) if one.get(path) != two.get(path))
