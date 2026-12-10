"""LaTeX tables rendered from the result tables.

Each function returns the body of one table as a ``tabular`` environment in
``booktabs`` style. Captions, labels and floats are left to the manuscript,
which includes a body with ``\\input{auto/tables/<name>}``. A table is produced
only if the results it needs are present, so a partial run yields a partial
set rather than an error.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pandas as pd

MODEL_LABELS: Mapping[str, str] = {
    "falm": "FALM (proposed)",
    "falm_free_weight": "FALM, fitted coefficients",
    "falm_v1": "FALM, class sensitivities",
    "no_floor": "No-floor ablation",
    "protocol_mean": "Protocol mean",
    "family_indicator": "Consensus-family indicator",
    "domain_indicator": "Settlement-domain indicator",
    "chain_effects": "Source-chain effects",
    "upcc": "UPCC",
    "ipcc": "IPCC",
    "uipcc": "UIPCC",
    "pmf": "PMF",
    "bmf": "Biased MF",
    "nimf": "NIMF",
}
POLICY_LABELS: Mapping[str, str] = {
    "sla_aware_min_cost": "SLA-aware min-cost (proposed)",
    "median_only_min_cost": "Median-only min-cost",
    "always_fastest": "Always-fastest",
    "always_cheapest": "Always-cheapest",
    "single_across": "Single protocol (Across)",
    "random": "Random",
    "always_fastest_abstain": "Always-fastest, matched",
    "always_cheapest_abstain": "Always-cheapest, matched",
    "random_abstain": "Random, matched",
}
SCHEME_LABELS: Mapping[str, str] = {
    "cell": "cell",
    "corridor": "corridor",
    "source": "source chain",
    "domain": "settlement domain",
}
CHAIN_LABELS: Mapping[str, str] = {
    "ethereum": "Ethereum", "avalanche": "Avalanche", "bnb": "BNB Smart Chain",
    "arbitrum": "Arbitrum", "base": "Base", "optimism": "Optimism", "linea": "Linea",
    "scroll": "Scroll", "gnosis": "Gnosis", "polygon": "Polygon PoS", "ronin": "Ronin",
}  # fmt: skip
PROTOCOL_NAMES: Mapping[str, str] = {
    "cctp": "CCTP", "ccip": "CCIP", "stargate_oft": "Stargate OFT", "stargate_bus": "Stargate Bus",
    "across": "Across",
}  # fmt: skip
CLASS_LABELS: Mapping[str, str] = {
    "finality": "Hard-finality",
    "relayer": "Bonded-relayer",
    "intent": "Intent",
}

_ESCAPES = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
    "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
}  # fmt: skip


def escape(text: object) -> str:
    """``text`` with LaTeX special characters escaped."""
    return "".join(_ESCAPES.get(ch, ch) for ch in str(text))


def number(value: object, decimals: int = 3) -> str:
    """A number with fixed decimals; an en dash for a missing value.

    A negative sign is typeset in math mode so that it is a minus, not a hyphen.
    """
    if value is None or (isinstance(value, float) and not math.isfinite(value)) or pd.isna(value):
        return "--"
    text = f"{float(value):.{decimals}f}"
    if float(text) == 0:
        text = text.lstrip("-")
    return f"$-${text[1:]}" if text.startswith("-") else text


def tabular(
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    align: str,
    groups: Sequence[tuple[str, int]] | None = None,
) -> str:
    """A ``booktabs`` tabular. Cells must already be LaTeX.

    ``groups`` adds a first header row of ``(label, span)`` pairs with partial
    rules beneath each spanning label; an empty label leaves its columns bare.
    """
    for row in rows:
        if len(row) != len(header):
            raise ValueError(f"Row has {len(row)} cells for {len(header)} columns: {row}")
    lines = [f"\\begin{{tabular}}{{{align}}}", "\\toprule"]
    if groups:
        if sum(span for _, span in groups) != len(header):
            raise ValueError("Column groups do not span the header.")
        cells, rules, start = [], [], 1
        for label, span in groups:
            if label:
                cells.append(f"\\multicolumn{{{span}}}{{c}}{{{label}}}")
                rules.append(f"\\cmidrule(lr){{{start}-{start + span - 1}}}")
            else:
                cells.append(" & ".join([""] * span))
            start += span
        lines.append(" & ".join(cells) + " \\\\")
        lines.append(" ".join(rules))
    lines.append(" & ".join(header) + " \\\\")
    lines.append("\\midrule")
    lines += [" & ".join(row) + " \\\\" for row in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def _read(results_dir: Path, experiment: str, table: str) -> pd.DataFrame | None:
    path = results_dir / "tables" / experiment / f"{table}.csv"
    return pd.read_csv(path) if path.is_file() else None


# ---------------------------------------------------------------------------
# Individual tables
# ---------------------------------------------------------------------------
def class_summary(results_dir: Path) -> str | None:
    """Settlement classes: measured QoS over cells."""
    table = _read(results_dir, "E01_landscape", "class_summary")
    if table is None:
        return None
    header = [
        "Class", "Protocols", "Cells", "$n \\geq 30$", "Transfers",
        "$L_{Q2}$ (s)", "$C_{Q2}$ (\\$)", "Median", "Min",
    ]  # fmt: skip
    rows = [
        [
            CLASS_LABELS.get(r["settlement_class"], escape(r["settlement_class"])),
            ", ".join(
                PROTOCOL_NAMES.get(p.strip(), escape(p.strip()))
                for p in str(r["protocols"]).split(",")
            ),
            str(int(r["n_cells"])),
            str(int(r["n_cells_eligible"])),
            f"{int(r['transfers']):,}".replace(",", "\\,"),
            number(r["median_latency_Q2_s"], 2),
            number(r["median_cost_Q2_usd"], 2),
            number(r["floor_ratio_median"], 3),
            number(r["floor_ratio_min"], 2),
        ]
        for r in table.to_dict("records")
    ]
    groups = [("", 5), ("Measured median", 2), ("Ratio $L_{Q2}/F_{\\min}(s)$", 2)]
    return tabular(header, rows, "llrrrrrrr", groups)


def generalisation(results_dir: Path, target: str = "Q2") -> str | None:
    """Out-of-fold error on hard-finality cells, by model and hold-out scheme."""
    frames = [
        _read(results_dir, "E04_generalisation", "scores"),
        _read(results_dir, "E05_qos_baselines", "scores"),
    ]
    frames = [f for f in frames if f is not None]
    if not frames:
        return None
    scores = pd.concat(frames, ignore_index=True)
    scores = scores[(scores["target"] == target) & (scores["group"] == "finality")]
    schemes = [s for s in SCHEME_LABELS if s in set(scores["scheme"])]
    # The domain hold-out is read on cells whose overhead was seen in training.
    subset = {s: ("overhead_seen" if s == "domain" else "all") for s in schemes}
    indexed = scores.set_index(["model", "scheme", "subset"])
    rows = []
    for model in [m for m in MODEL_LABELS if m in set(scores["model"])]:
        row = [MODEL_LABELS[model]]
        for scheme in schemes:
            entry = indexed.loc[(model, scheme, subset[scheme])]
            row += [number(entry["mae"], 1), number(entry["r2"], 3)]
        rows.append(row)
    header = ["Model", *(["MAE (s)", "$R^2$"] * len(schemes))]
    groups = [("", 1), *((f"Leave one {SCHEME_LABELS[s]} out", 2) for s in schemes)]
    return tabular(header, rows, "l" + "rr" * len(schemes), groups)


def domain_holdout(results_dir: Path, target: str = "Q2") -> str | None:
    """Hard-finality error per held-out settlement domain, with exact tests."""
    folds = _read(results_dir, "E04_generalisation", "folds")
    tests = _read(results_dir, "E04_generalisation", "paired_tests")
    if folds is None or tests is None:
        return None
    folds = folds[
        (folds["target"] == target) & (folds["scheme"] == "domain")
        & (folds["group"] == "finality") & (folds["subset"] == "overhead_seen")
    ]  # fmt: skip
    tests = tests[(tests["target"] == target) & (tests["scheme"] == "domain")]
    held_out = sorted(set(folds["fold"]))
    indexed = folds.set_index(["model", "fold"])
    p_values = tests.set_index(["other", "fold"])["p_value"]
    rows = []
    for model in [m for m in MODEL_LABELS if m in set(folds["model"])]:
        row = [MODEL_LABELS[model]]
        for fold in held_out:
            row.append(number(indexed.loc[(model, fold), "mae"], 1))
            row.append("" if model == "falm" else number(p_values.get((model, fold)), 4))
        rows.append(row)
    counts = {fold: int(indexed.loc[("falm", fold), "n_cells"]) for fold in held_out}
    header = ["Model", *(["MAE (s)", "$p$"] * len(held_out))]
    groups = [
        ("", 1),
        *((f"{CHAIN_LABELS.get(f, escape(f))} held out ($n={counts[f]}$)", 2) for f in held_out),
    ]
    return tabular(header, rows, "l" + "rr" * len(held_out), groups)


def corridor_states(results_dir: Path) -> str | None:
    """Corridors without evidence, infeasible and feasible, by latency target."""
    table = _read(results_dir, "E07_selection_in_sample", "corridor_states")
    if table is None:
        return None
    header = ["Target $T$ (s)", "No evidence", "Infeasible", "Feasible"]
    rows = [
        [
            f"{r['latency_target_s']:g}",
            *(str(int(r[c])) for c in ("no_evidence", "infeasible", "feasible")),
        ]
        for r in table.to_dict("records")
    ]
    return tabular(header, rows, "rrrr")


def policies(results_dir: Path, which: str = "matched") -> str | None:
    """Policy comparison: coverage, violation rate and cost at each target."""
    table = _read(results_dir, "E07_selection_in_sample", f"policies_{which}")
    if table is None:
        return None
    table = table[table["weighting"] == "unweighted"]
    targets = [t for t in (60.0, 300.0, 900.0) if t in set(table["latency_target_s"])]
    indexed = table.set_index(["policy", "latency_target_s"])
    rows = []
    for policy in [p for p in POLICY_LABELS if p in set(table["policy"])]:
        row = [POLICY_LABELS[policy]]
        for target in targets:
            entry = indexed.loc[(policy, target)]
            row += [
                number(entry["served_frac"], 3),
                number(entry["violation_rate"], 3),
                number(entry["mean_cost_served_usd"], 2),
            ]
        rows.append(row)
    header = ["Policy", *(["Served", "Viol.", "Cost (\\$)"] * len(targets))]
    groups = [("", 1), *((f"$T = {t:g}$\\,s", 3) for t in targets)]
    return tabular(header, rows, "l" + "rrr" * len(targets), groups)


def paired_cost(results_dir: Path) -> str | None:
    """Paired cost comparison of the proposed policy with matched always-fastest."""
    table = _read(results_dir, "E10_cost_significance", "paired_cost")
    if table is None:
        return None
    header = [
        "$T$ (s)", "Corridors", "Same cost", "Proposed cheaper", "Baseline cheaper",
        "Saving (\\%)", "Median (\\$)", "H--L (\\$)", "Wilcoxon $p$",
    ]  # fmt: skip
    rows = []
    for r in table.to_dict("records"):
        p = r["wilcoxon_p"]
        rows.append(
            [
                f"{r['latency_target_s']:g}",
                str(int(r["n_pairs"])),
                str(int(r["n_equal"])),
                str(int(r["n_a_cheaper"])),
                str(int(r["n_b_cheaper"])),
                number(100 * r["relative_saving"], 1),
                number(r["median_difference_usd"], 2),
                number(r["hodges_lehmann_usd"], 3),
                "$<0.0001$" if p < 1e-4 else number(p, 4),
            ]
        )
    # Consecutive targets with identical results are merged into one row ("600--3600"), so that the
    # table shows each distinct outcome once.
    merged: list[list[str]] = []
    first_target: list[str] = []
    for row in rows:
        if merged and row[1:] == merged[-1][1:]:
            merged[-1][0] = f"{first_target[-1]}--{row[0]}"
        else:
            merged.append(list(row))
            first_target.append(row[0])
    return tabular(header, merged, "rrrrrrrrr")


def free_weight(results_dir: Path) -> str | None:
    """Freely estimated floor coefficients with refit-bootstrap intervals."""
    table = _read(results_dir, "E03_identification", "free_weight")
    if table is None:
        return None
    names = {"w[finality]": "$w_{\\mathrm{finality}}$", "w[relayer]": "$w_{\\mathrm{relayer}}$"}
    resampling = {"cells": "cells", "clusters:src": "source chains"}
    header = ["Quantile", "Coefficient", "Resampling", "Estimate", "95\\% interval", "Estimable"]
    rows = [
        [
            escape(r["target"]),
            names.get(r["parameter"], escape(r["parameter"])),
            resampling.get(r["resampling"], escape(r["resampling"])),
            number(r["estimate"], 3),
            f"[{number(r['lo'], 3)}, {number(r['hi'], 3)}]",
            f"{100 * r['share_estimated']:.0f}\\%",
        ]
        for r in table.to_dict("records")
    ]
    return tabular(header, rows, "lllrrr")


def floor_sensitivity(results_dir: Path) -> str | None:
    """Hard-finality error of the proposed model under alternative floors."""
    table = _read(results_dir, "E11_sensitivity", "floors")
    if table is None:
        return None
    labels = {
        "declared": "Declared floors",
        "fast_floors_halved": "Fast-finality floors halved",
        "fast_floors_doubled": "Fast-finality floors doubled",
        "ethereum_strict_floor_only": "Ethereum: strict floor $F_0$ only",
        "ethereum_one_epoch_late": "Ethereum: floor one epoch late",
    }
    header = [
        "Floors",
        "Corridor $R^2$",
        "Source $R^2$",
        "Domain MAE (s)",
        "Free $w_{\\mathrm{finality}}$",
    ]
    rows = [
        [
            labels.get(r["floors"], escape(str(r["floors"]).replace("_", " "))),
            number(r["falm.corridor.finality_r2"], 3),
            number(r["falm.source.finality_r2"], 3),
            number(r["falm.domain.finality_mae_s"], 1),
            number(r["free_weight_finality"], 3),
        ]
        for r in table.to_dict("records")
    ]
    return tabular(header, rows, "lrrrr")


TABLES: Mapping[str, Callable[[Path], str | None]] = {
    "class_summary": class_summary,
    "generalisation": generalisation,
    "domain_holdout": domain_holdout,
    "corridor_states": corridor_states,
    "policies_matched": lambda d: policies(d, "matched"),
    "policies_submitted": lambda d: policies(d, "submitted"),
    "paired_cost": paired_cost,
    "free_weight": free_weight,
    "floor_sensitivity": floor_sensitivity,
}


def write_all(results_dir: str | Path, directory: str | Path) -> list[Path]:
    """Render every table whose results are present into ``directory``."""
    results_dir, directory = Path(results_dir), Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, render in TABLES.items():
        body = render(results_dir)
        if body is None:
            continue
        path = directory / f"{name}.tex"
        path.write_text("% Generated by xbridge-qos; do not edit.\n" + body, encoding="utf-8")
        paths.append(path)
    return paths
