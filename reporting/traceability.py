"""Traceability: from each reviewer comment to the evidence that answers it.

The decision letter contains one editor's summary and the comments of three
reviewers. This module lists every comment once, with a short statement of what
it asks, and derives from the experiment registry which experiments -- and
therefore which result tables -- answer it. Comments answered by something
other than an experiment (data access, reference formatting) and comments whose
experiments have not yet been run because they need per-transfer data are
listed too, so that the table is a complete checklist for the response letter
and nothing is silently missing.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from ..experiments.registry import EXPERIMENTS
from .tables import escape, tabular

# Comment identifier -> what the comment asks, in one line.
COMMENTS: Mapping[str, str] = {
    "AE": "Editor: out-of-sample selection, fair baselines, infeasible corridors, "
    "identifiability, ablation, applicability, intent prediction, data access",
    "R1-Q1": "Only five protocols and one intent instance; other bridge architectures",
    "R1-Q2": "Finality floors treated as static constants",
    "R1-Q3": "Negative R-squared for the intent class under leave-one-source-chain-out",
    "R1-Q4": "No solver-state covariates; tail guarantees under liquidity exhaustion",
    "R1-Q5": "Quartiles only; no P95/P99 tail guarantees",
    "R1-Q6": "Multi-hop composition: formal model and complexity",
    "R1-Q7": "Sensitivity to data exclusions and to the demand panel's coverage",
    "R1-Q8": "Statistical significance of the cost saving",
    "R1-Q9": "Sensitivity to the sample-size weighting",
    "R1-Q10": "Execution time and scalability of the selection engine",
    "R1-Q11": "Reference formatting",
    "R2-M1a": "Selection results are in-sample: evaluate out of sample",
    "R2-M1b": "Baselines forced to commit: give them matched abstention",
    "R2-M1c": "Present the zero-violation property as a design property",
    "R2-M2": "The 'certified infeasible' corridors have no selectable protocol",
    "R2-M3": "Identifiability of the floor term; the ablation is not a QoS predictor",
    "R3": "Underlying data missing from the artifact; panel hard to retrieve",
}

# Comments addressed, wholly or partly, by something other than an experiment.
OTHER_EVIDENCE: Mapping[str, str] = {
    "AE": "scripts and DATA_LICENSES.md for data access",
    "R1-Q1": "configs/protocols.yaml (declared classes, versions and finality policies)",
    "R1-Q2": "xbridge_qos.floors.gasper (the floor as a derived distribution)",
    "R1-Q4": "discussion; solver-state monitoring is outside the measured data",
    "R1-Q11": "manuscript bibliography",
    "R2-M1c": "tests/unit/test_policies.py (zero violations proved for arbitrary inputs)",
    "R3": "DATA_LICENSES.md, pinned input digests in configs/base.yaml, run manifest",
}

# Comments that cannot be closed by code: what the authors still have to do.
AUTHOR_ACTIONS: Mapping[str, str] = {
    "R1-Q11": "standardise the bibliography (identifiers, DOIs, IEEE style)",
    "R3": "confirm the data licences and deposit the artifact under a permanent DOI",
}

COLUMNS: list[str] = [
    "comment",
    "asks",
    "experiments",
    "tables",
    "awaiting_data",
    "other_evidence",
    "author_action",
    "status",
]


def build(results_dir: str | Path | None = None) -> pd.DataFrame:
    """One row per reviewer comment with the evidence that answers it.

    ``tables`` lists the result tables of the answering experiments; with
    ``results_dir`` only those actually present are listed, and
    ``awaiting_data`` names the answering experiments that have not been run
    because they need tables built from per-transfer records. ``status`` is

    * ``needs author action`` when something only the authors can do remains;
    * ``awaiting per-transfer data`` when every answering experiment is still
      to be run and nothing else covers the comment;
    * ``partly answered`` when evidence is available and an answering
      experiment is still to be run;
    * ``answered`` otherwise.

    Without ``results_dir`` nothing is assumed to have been run, so every
    experiment that needs per-transfer tables counts as awaiting data.
    """
    unknown = sorted(
        {a for e in EXPERIMENTS.values() for a in e.answers} - set(COMMENTS)
        | set(OTHER_EVIDENCE) - set(COMMENTS)
        | set(AUTHOR_ACTIONS) - set(COMMENTS)
    )
    if unknown:
        raise KeyError(f"Comment identifier(s) without a description: {unknown}")

    tables_dir = Path(results_dir) / "tables" if results_dir is not None else None
    rows = []
    for comment, asks in COMMENTS.items():
        answering = [e for e in EXPERIMENTS.values() if comment in e.answers]
        tables: list[str] = []
        done, awaiting = [], []
        for experiment in answering:
            directory = tables_dir / experiment.slug if tables_dir is not None else None
            if directory is not None and directory.is_dir():
                tables += [f"{experiment.slug}/{p.name}" for p in sorted(directory.glob("*.csv"))]
                done.append(experiment)
            elif experiment.needs_transfers:
                awaiting.append(experiment)
            else:
                if directory is None:
                    tables.append(f"{experiment.slug}/*")
                done.append(experiment)
        other = OTHER_EVIDENCE.get(comment, "")
        action = AUTHOR_ACTIONS.get(comment, "")
        if action:
            status = "needs author action"
        elif awaiting and not (done or other):
            status = "awaiting per-transfer data"
        elif awaiting:
            status = "partly answered"
        else:
            status = "answered"
        rows.append(
            {
                "comment": comment,
                "asks": asks,
                "experiments": "; ".join(e.id for e in answering),
                "tables": "; ".join(tables),
                "awaiting_data": "; ".join(e.id for e in awaiting),
                "other_evidence": other,
                "author_action": action,
                "status": status,
            }
        )
    return pd.DataFrame(rows, columns=COLUMNS)


def to_latex(table: pd.DataFrame) -> str:
    """The traceability table as a ``tabular`` for the response letter."""
    header = ["Comment", "What it asks", "Experiments", "Awaiting data", "Status"]
    rows = [
        [
            escape(r["comment"]),
            escape(r["asks"]),
            escape(r["experiments"].replace("; ", ", ")),
            escape(r["awaiting_data"].replace("; ", ", ")),
            escape(r["status"]),
        ]
        for r in table.to_dict("records")
    ]
    return tabular(header, rows, "lp{0.48\\linewidth}lll")
