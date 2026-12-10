"""Figures rendered from the result tables.

Five figures, each answering one question:

``floor_landscape``   Where does each cell sit relative to its finality floor?
``floor_quartiles``   Do measured quartiles follow the derived floor distribution?
``generalisation``    Which models still predict when less and less was seen?
``coverage``          What can be served at each target, and at what cost?
``corridor_atlas``    For every corridor: what was measured, how well it is predicted,
                      and what the broker decides at each target?

Colours come from the Okabe-Ito palette, which stays distinguishable under the
common forms of colour-vision deficiency, and every series is also told apart
by marker or hatch. Files are vector PDF with fixed metadata, so re-rendering
the same results on the same library versions gives the same bytes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .tables import CLASS_LABELS, MODEL_LABELS, SCHEME_LABELS  # noqa: E402

CLASS_COLOURS: Mapping[str, str] = {
    "finality": "#0072B2",
    "relayer": "#E69F00",
    "intent": "#009E73",
}
CLASS_MARKERS: Mapping[str, str] = {"finality": "o", "relayer": "s", "intent": "^"}
STATE_COLOURS: Mapping[str, str] = {
    "feasible": "#009E73", "infeasible": "#D55E00", "no_evidence": "#999999",
}  # fmt: skip
GENERALISATION_MODELS: tuple[str, ...] = (
    "falm", "falm_v1", "family_indicator", "chain_effects", "no_floor", "uipcc", "nimf",
)  # fmt: skip
_MODEL_COLOURS = ("#0072B2", "#56B4E9", "#E69F00", "#F0E442", "#D55E00", "#CC79A7", "#999999")
_HATCHES = ("", "//", "\\\\", "xx", "..", "++", "oo")

RC = {
    # The font shipped with matplotlib, so that figures do not depend on the fonts
    # or the matplotlib defaults installed on the machine that renders them.
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    # Settings that a local matplotlibrc may change and that alter the PDF
    # (hatch spacing follows the figure resolution), pinned to matplotlib's defaults.
    "figure.dpi": 100.0,
    "savefig.dpi": "figure",
    "text.hinting": "default",
    "hatch.linewidth": 1.0,
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.hashsalt": "xbridge-qos",
}
_PDF_METADATA = {"Creator": "xbridge-qos", "Producer": None, "CreationDate": None}


def _read(results_dir: Path, experiment: str, table: str) -> pd.DataFrame | None:
    path = results_dir / "tables" / experiment / f"{table}.csv"
    return pd.read_csv(path) if path.is_file() else None


def floor_landscape(results_dir: Path) -> plt.Figure | None:
    """Measured median latency of every cell against its strict finality floor."""
    cells = _read(results_dir, "E01_landscape", "floor_distance")
    if cells is None:
        return None
    figure, axis = plt.subplots(figsize=(5.0, 2.8))
    rng = np.random.default_rng(0)  # horizontal jitter only; the floor takes three values
    for klass, group in cells.groupby("settlement_class", sort=False):
        jitter = np.exp(rng.normal(0.0, 0.07, len(group)))
        latency = np.maximum(group["latency_Q2"].to_numpy(dtype=float), 0.5)
        eligible = group["eligible"].to_numpy(dtype=bool)
        x = group["floor_min_s"].to_numpy(dtype=float) * jitter
        common = {"marker": CLASS_MARKERS[klass], "s": 14, "linewidths": 0.6}
        axis.scatter(
            x[eligible], latency[eligible], color=CLASS_COLOURS[klass], alpha=0.75,
            label=CLASS_LABELS[klass], **common,
        )  # fmt: skip
        axis.scatter(
            x[~eligible], latency[~eligible], facecolors="none",
            edgecolors=CLASS_COLOURS[klass], alpha=0.9, **common,
        )  # fmt: skip
    limits = (1.0, 5000.0)
    axis.plot(limits, limits, color="black", linewidth=0.8, linestyle="--", label="latency = floor")
    axis.set(xscale="log", yscale="log", xlim=limits, ylim=(0.4, 6000.0))
    axis.set_xlabel("Strict finality floor of the source domain (s)")
    axis.set_ylabel("Measured median latency (s)")
    axis.legend(
        frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5),
        title="hollow: fewer than\n30 transfers",
    )  # fmt: skip
    figure.tight_layout()
    return figure


def floor_quartiles(results_dir: Path) -> plt.Figure | None:
    """Measured quartiles of hard-finality cells against the floor's quartiles."""
    cells = _read(results_dir, "E02_floor_distribution", "cells")
    if cells is None:
        return None
    cells = cells[cells["source_group"] != "fast_L1"].copy()
    if cells.empty:
        return None
    cells["order"] = cells["source_group"].map({"gasper_L1": 0, "gasper_L2": 1})
    cells = cells.sort_values(["order", "protocol", "latency_Q2"]).reset_index(drop=True)
    position = np.arange(len(cells))
    figure, axis = plt.subplots(figsize=(7.0, 2.6))
    floors = cells.iloc[0][["floor_Q1_s", "floor_Q2_s", "floor_Q3_s"]].to_numpy(dtype=float)
    axis.axhspan(floors[0], floors[2], color="#0072B2", alpha=0.15, label="floor, Q1 to Q3")
    axis.axhline(floors[1], color="#0072B2", linewidth=0.9, label="floor, median")
    for protocol, marker, colour in (("cctp", "o", "#000000"), ("ccip", "D", "#D55E00")):
        part = cells["protocol"] == protocol
        median = cells.loc[part, "latency_Q2"].to_numpy(dtype=float)
        lower = median - cells.loc[part, "latency_Q1"].to_numpy(dtype=float)
        upper = cells.loc[part, "latency_Q3"].to_numpy(dtype=float) - median
        axis.errorbar(
            position[part], median, yerr=[lower, upper], fmt=marker, color=colour,
            markersize=3, linewidth=0.8, capsize=1.5, label=f"{protocol.upper()}, Q1 to Q3",
        )  # fmt: skip
    boundary = int((cells["order"] == 0).sum()) - 0.5
    axis.axvline(boundary, color="grey", linewidth=0.6, linestyle=":")
    top = axis.get_ylim()[1]
    axis.text(boundary - 0.3, top, "Ethereum source", ha="right", va="top", fontsize=7)
    axis.text(boundary + 0.3, top, "rollup source", ha="left", va="top", fontsize=7)
    axis.set_xticks([])
    axis.set_xlabel("Hard-finality cells with at least 30 transfers")
    axis.set_ylabel("Latency (s)")
    axis.legend(frameon=False, ncol=4, loc="lower right")
    figure.tight_layout()
    return figure


def generalisation(results_dir: Path, target: str = "Q2") -> plt.Figure | None:
    """Hard-finality error of each model as the hold-out removes more."""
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
    models = [m for m in GENERALISATION_MODELS if m in set(scores["model"])]
    if not schemes or not models:
        return None
    indexed = scores.set_index(["model", "scheme", "subset"])["mae"]
    figure, axis = plt.subplots(figsize=(7.0, 2.6))
    width = 0.8 / len(models)
    for j, model in enumerate(models):
        heights = [
            indexed.loc[(model, s, "overhead_seen" if s == "domain" else "all")] for s in schemes
        ]
        axis.bar(
            np.arange(len(schemes)) + (j - (len(models) - 1) / 2) * width, heights, width,
            color=_MODEL_COLOURS[j], hatch=_HATCHES[j], edgecolor="black", linewidth=0.4,
            label=MODEL_LABELS[model],
        )  # fmt: skip
    axis.set_yscale("log")
    axis.set_xticks(np.arange(len(schemes)))
    axis.set_xticklabels([f"leave one\n{SCHEME_LABELS[s]} out" for s in schemes])
    axis.set_ylabel("MAE on hard-finality cells (s)")
    axis.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.28))
    figure.tight_layout()
    return figure


def coverage(results_dir: Path) -> plt.Figure | None:
    """Corridor states by target, and the cost of the proposed and matched policies."""
    states = _read(results_dir, "E07_selection_in_sample", "corridor_states")
    matched = _read(results_dir, "E07_selection_in_sample", "policies_matched")
    if states is None or matched is None:
        return None
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.5))
    targets = states["latency_target_s"].to_numpy(dtype=float)
    order = ("feasible", "infeasible", "no_evidence")
    labels = ("feasible", "infeasible (certified)", "no evidence")
    left.stackplot(
        targets, *[states[s].to_numpy(dtype=float) for s in order],
        colors=[STATE_COLOURS[s] for s in order], labels=labels, alpha=0.85, step="post",
    )  # fmt: skip
    left.set(xscale="log", xlabel="Latency target $T$ (s)", ylabel="Corridors")
    left.set_xlim(targets.min(), targets.max())
    left.legend(frameon=False, loc="lower right")

    plain = matched[matched["weighting"] == "unweighted"]
    for policy, label, style, marker in (
        ("sla_aware_min_cost", "SLA-aware min-cost", "-", "o"),
        ("always_fastest_abstain", "always-fastest, matched", "--", "s"),
    ):
        part = plain[plain["policy"] == policy].sort_values("latency_target_s")
        right.plot(
            part["latency_target_s"], part["mean_cost_served_usd"], linestyle=style,
            marker=marker, markersize=3, linewidth=1.0, color="black", label=label,
        )  # fmt: skip
    right.set(
        xscale="log", xlabel="Latency target $T$ (s)", ylabel="Mean cost of served corridors (\\$)"
    )
    right.set_ylim(bottom=0)
    right.legend(frameon=False)
    figure.tight_layout()
    return figure


PROTOCOL_ORDER: tuple[str, ...] = ("cctp", "ccip", "stargate_oft", "stargate_bus", "across")
PROTOCOL_LABELS: Mapping[str, str] = {
    "cctp": "CCTP",
    "ccip": "CCIP",
    "stargate_oft": "Stargate OFT",
    "stargate_bus": "Stargate Bus",
    "across": "Across",
}
# Decision colours: blues for hard-finality, orange and yellow for bonded-relayer, reddish purple
# for intent, so that the class of the chosen protocol can be read without the legend.
PROTOCOL_COLOURS: Mapping[str, str] = {
    "cctp": "#0072B2",
    "ccip": "#56B4E9",
    "stargate_oft": "#E69F00",
    "stargate_bus": "#F0E442",
    "across": "#CC79A7",
}
_CHAIN_ORDER = ("ethereum", "arbitrum", "base", "optimism", "linea", "scroll", "avalanche", "bnb")
_CHAIN_SHORT = {
    "ethereum": "ETH",
    "arbitrum": "ARB",
    "base": "BASE",
    "optimism": "OP",
    "linea": "LIN",
    "scroll": "SCR",
    "avalanche": "AVAX",
    "bnb": "BNB",
    "gnosis": "GNO",
    "polygon": "POL",
    "ronin": "RON",
}
_DIRECTION_COLOURS = {
    "L1->L1": "#3B3B3B",
    "L1->L2": "#7A7A7A",
    "L2->L1": "#B4B4B4",
    "L2->L2": "#E1E1E1",
}
_ATLAS_TARGET = "Q3"
_ATLAS_BASELINE = "nimf"


def _chain_order(chains: set[str], domain_of: Mapping[str, str]) -> list[str]:
    """Chains grouped by settlement domain, each domain's own chain first."""
    known = [c for c in _CHAIN_ORDER if c in chains]
    rest = sorted(
        chains - set(known), key=lambda c: (domain_of.get(c, c), c != domain_of.get(c), c)
    )
    return known + rest


def corridor_atlas(results_dir: Path) -> plt.Figure | None:
    """Every corridor at once: measured tail, prediction error, and the decision at each target.

    Columns are the corridors, grouped by source chain. The first block is the measured upper
    quartile of each protocol; the second the out-of-fold error when the source chain is withheld,
    for FALM and for a classical QoS predictor; the third the decision of the SLA-aware policy at
    each latency target, with the corridors that only a two-hop route can serve marked.
    """
    cells = _read(results_dir, "E01_landscape", "floor_distance")
    decisions = _read(results_dir, "E07_selection_in_sample", "decisions")
    if cells is None or decisions is None or cells.empty or decisions.empty:
        return None
    frames = [
        _read(results_dir, "E04_generalisation", "predictions"),
        _read(results_dir, "E05_qos_baselines", "predictions"),
    ]
    frames = [f for f in frames if f is not None]
    predictions = pd.concat(frames, ignore_index=True) if frames else None
    scores = [
        _read(results_dir, "E04_generalisation", "scores"),
        _read(results_dir, "E05_qos_baselines", "scores"),
    ]
    scores = [f for f in scores if f is not None]
    scores = pd.concat(scores, ignore_index=True) if scores else None
    routes = _read(results_dir, "E14_two_hop", "routes")

    from matplotlib.colors import LogNorm, Normalize
    from matplotlib.patches import Rectangle

    domain_of = dict(zip(cells["src"], cells["settlement_domain"], strict=False))
    chains = set(cells["src"]) | set(cells["dst"]) | set(decisions["src"]) | set(decisions["dst"])
    order = _chain_order(chains, domain_of)
    corridors = [
        (s, d)
        for s in order
        for d in order
        if s != d
        and ((cells["src"] == s) & (cells["dst"] == d)).any()
        or ((decisions["src"] == s) & (decisions["dst"] == d)).any()
    ]
    if not corridors:
        return None
    gap = 0.45
    x_of, x = {}, 0.0
    for i, corridor in enumerate(corridors):
        if i and corridor[0] != corridors[i - 1][0]:
            x += gap
        x_of[corridor] = x
        x += 1.0
    width = x
    protocols = [p for p in PROTOCOL_ORDER if p in set(cells["protocol"])]
    protocols += sorted(set(cells["protocol"]) - set(protocols))
    targets = sorted(int(t) for t in decisions["latency_target_s"].unique())

    def is_l1(chain: str) -> bool:
        return domain_of.get(chain, chain) == chain

    # ---------------------------------------------------------------- row layout (top to bottom)
    rows: list[tuple[str, float]] = []
    y = 0.0
    strip_y = y
    y += 0.55 + 1.55
    heading_a = y - 0.40
    measured_y = {p: y + i for i, p in enumerate(protocols)}
    y += len(protocols) + 1.55
    heading_b = y - 0.40
    error_models = []
    if predictions is not None:
        error_models = [m for m in ("falm", _ATLAS_BASELINE) if m in set(predictions["model"])]
    finality_protocols = [
        p
        for p in protocols
        if (cells.loc[cells["protocol"] == p, "settlement_class"] == "finality").any()
    ]
    error_y: dict[tuple[str, str], float] = {}
    for model in error_models:
        for p in finality_protocols:
            error_y[(model, p)] = y
            y += 1.0
        y += 0.25
    if error_models:
        y += 1.30
    heading_c = y - 0.40
    decision_y = {t: y + i for i, t in enumerate(targets)}
    y += len(targets)
    height_units = y
    del rows

    unit_x, unit_y = 0.0905, 0.102  # inches per corridor column and per row
    left_in, right_in, top_in, bottom_in = 0.86, 0.72, 0.20, 0.56
    fig_w = left_in + width * unit_x + right_in
    fig_h = top_in + height_units * unit_y + bottom_in
    figure = plt.figure(figsize=(fig_w, fig_h))
    axis = figure.add_axes(
        (left_in / fig_w, bottom_in / fig_h, width * unit_x / fig_w, height_units * unit_y / fig_h)
    )
    axis.set_xlim(0, width)
    axis.set_ylim(height_units, 0)
    axis.axis("off")

    def cell(xx: float, yy: float, h: float = 1.0, **kw) -> None:
        axis.add_patch(Rectangle((xx + 0.04, yy + 0.04), 0.92, h - 0.08, **kw))

    # direction strip
    for (s, d), xx in x_of.items():
        direction = f"{'L1' if is_l1(s) else 'L2'}->{'L1' if is_l1(d) else 'L2'}"
        cell(xx, strip_y, 0.55, facecolor=_DIRECTION_COLOURS[direction], linewidth=0)

    # block A: measured upper quartile
    lat_norm = LogNorm(vmin=1.0, vmax=3000.0)
    cmap = plt.get_cmap("cividis")
    column = f"latency_{_ATLAS_TARGET}"
    for row in cells.itertuples(index=False):
        key = (row.src, row.dst)
        if key not in x_of:
            continue
        xx, yy = x_of[key], measured_y[row.protocol]
        value = max(float(getattr(row, column)), 1.0)
        cell(xx, yy, facecolor=cmap(lat_norm(value)), linewidth=0)
        if not bool(row.eligible):
            axis.plot(
                xx + 0.5,
                yy + 0.5,
                marker="o",
                markersize=1.6,
                color="white",
                markeredgecolor="black",
                markeredgewidth=0.3,
            )
    for p in protocols:
        for xx in x_of.values():
            axis.add_patch(
                Rectangle(
                    (xx + 0.04, measured_y[p] + 0.04),
                    0.92,
                    0.92,
                    fill=False,
                    edgecolor="#D9D9D9",
                    linewidth=0.25,
                    zorder=0,
                )
            )

    # block B: error with the source chain withheld
    err_norm = Normalize(vmin=-1200.0, vmax=1200.0)
    err_cmap = plt.get_cmap("RdBu_r")
    mae_text: dict[str, float] = {}
    if error_models:
        part = predictions[
            (predictions["scheme"] == "source")
            & (predictions["target"] == _ATLAS_TARGET)
            & (predictions["settlement_class"] == "finality")
        ]
        for model in error_models:
            for row in part[part["model"] == model].itertuples(index=False):
                key = (row.src, row.dst)
                if key in x_of and (model, row.protocol) in error_y:
                    error = float(row.yhat) - float(row.y)
                    cell(
                        x_of[key],
                        error_y[(model, row.protocol)],
                        facecolor=err_cmap(err_norm(error)),
                        linewidth=0,
                    )
            for p in finality_protocols:
                for xx in x_of.values():
                    axis.add_patch(
                        Rectangle(
                            (xx + 0.04, error_y[(model, p)] + 0.04),
                            0.92,
                            0.92,
                            fill=False,
                            edgecolor="#D9D9D9",
                            linewidth=0.25,
                            zorder=0,
                        )
                    )
            if scores is not None:
                hit = scores[
                    (scores["model"] == model)
                    & (scores["scheme"] == "source")
                    & (scores["target"] == _ATLAS_TARGET)
                    & (scores["group"] == "finality")
                    & (scores["subset"] == "all")
                ]
                if not hit.empty:
                    mae_text[model] = float(hit["mae"].iloc[0])

    # block C: decisions
    newly = set()
    if routes is not None and "gain" in routes:
        served = routes[routes["gain"] == "newly_served"]
        newly = {(int(r.latency_target_s), r.src, r.dst) for r in served.itertuples(index=False)}
    counts: dict[int, dict[str, int]] = {}
    for row in decisions.itertuples(index=False):
        key = (row.src, row.dst)
        if key not in x_of:
            continue
        t = int(row.latency_target_s)
        xx, yy = x_of[key], decision_y[t]
        counts.setdefault(t, {"feasible": 0, "infeasible": 0, "no_evidence": 0})
        counts[t][row.feasibility] = counts[t].get(row.feasibility, 0) + 1
        if row.status == "committed" and isinstance(row.protocol, str):
            cell(xx, yy, facecolor=PROTOCOL_COLOURS.get(row.protocol, "#000000"), linewidth=0)
        elif row.feasibility == "infeasible":
            cell(
                xx,
                yy,
                facecolor="white",
                edgecolor=STATE_COLOURS["infeasible"],
                hatch="//////",
                linewidth=0,
            )
        else:
            cell(xx, yy, facecolor=STATE_COLOURS["no_evidence"], linewidth=0)
        if (t, row.src, row.dst) in newly:
            axis.plot(xx + 0.5, yy + 0.5, marker="D", markersize=1.9, color="black", linewidth=0)

    # ---------------------------------------------------------------- labels
    small, tiny = 6.5, 5.5
    for s in order:
        members = [xx for (src, _), xx in x_of.items() if src == s]
        if not members:
            continue
        centre = (min(members) + max(members) + 1.0) / 2.0
        axis.text(
            centre,
            strip_y - 0.35,
            f"from {_CHAIN_SHORT.get(s, s)}",
            ha="center",
            va="bottom",
            fontsize=small,
            fontweight="bold",
        )
        for (src, dst), xx in x_of.items():
            if src == s:
                axis.text(
                    xx + 0.5,
                    height_units + 0.35,
                    _CHAIN_SHORT.get(dst, dst),
                    rotation=90,
                    ha="center",
                    va="top",
                    fontsize=tiny,
                )
    axis.text(-0.6, strip_y + 0.28, "direction", ha="right", va="center", fontsize=small)
    for p in protocols:
        axis.text(
            -0.6,
            measured_y[p] + 0.5,
            PROTOCOL_LABELS.get(p, p),
            ha="right",
            va="center",
            fontsize=small,
        )
    for (model, p), yy in error_y.items():
        name = MODEL_LABELS.get(model, model).replace(" (proposed)", "")
        label = f"{name}, {PROTOCOL_LABELS.get(p, p)}"
        axis.text(-0.6, yy + 0.5, label, ha="right", va="center", fontsize=small)
    for t, yy in decision_y.items():
        axis.text(
            -0.6,
            yy + 0.5,
            f"$T$ = {t:,} s".replace(",", " "),
            ha="right",
            va="center",
            fontsize=small,
        )

    def heading(yy: float, text: str) -> None:
        axis.text(-0.6 - 9.0, yy, text, ha="left", va="bottom", fontsize=small)

    heading(heading_a, r"$\bf(a)$ Measured upper quartile $L_c(Q3)$ of every cell")
    if error_y:
        names = [MODEL_LABELS.get(m, m).replace(" (proposed)", "") for m in error_models]
        maes = ", ".join(
            f"{n} {mae_text[m]:.0f} s"
            for n, m in zip(names, error_models, strict=True)
            if m in mae_text
        )
        heading(
            heading_b,
            r"$\bf(b)$ Error of the predicted upper quartile when the source chain is withheld"
            + (f" (hard-finality cells; MAE: {maes})" if maes else ""),
        )
    heading(
        heading_c,
        r"$\bf(c)$ Decision of the SLA-aware policy at each latency target $T$ (SLA at Q3);"
        " right: corridors feasible (F), infeasible (I), without evidence (N)",
    )

    # right margin: corridor states per target
    header_y = decision_y[targets[0]] - 0.15
    for j, (state, glyph) in enumerate(
        (("feasible", "F"), ("infeasible", "I"), ("no_evidence", "N"))
    ):
        axis.text(
            width + 1.3 + j * 2.6,
            header_y,
            glyph,
            ha="center",
            va="bottom",
            fontsize=small,
            fontweight="bold",
            color=STATE_COLOURS[state],
        )
        for t, yy in decision_y.items():
            axis.text(
                width + 1.3 + j * 2.6,
                yy + 0.5,
                str(counts.get(t, {}).get(state, 0)),
                ha="center",
                va="center",
                fontsize=small,
            )

    # colour bars
    from matplotlib.cm import ScalarMappable

    y_a0 = measured_y[protocols[0]]

    def bar_axes(y0: float, y1: float) -> plt.Axes:
        x0 = (left_in + width * unit_x + 0.10) / fig_w
        b0 = (bottom_in + (height_units - y1) * unit_y) / fig_h
        return figure.add_axes((x0, b0, 0.07 / fig_w, (y1 - y0) * unit_y / fig_h))

    bar = figure.colorbar(ScalarMappable(lat_norm, cmap), cax=bar_axes(y_a0, y_a0 + len(protocols)))
    bar.set_ticks([1, 10, 100, 1000])
    bar.set_ticklabels(["1 s", "10 s", "100 s", "1000 s"])
    bar.ax.tick_params(labelsize=tiny, length=2, width=0.4)
    bar.outline.set_linewidth(0.4)
    if error_y:
        y0, y1 = min(error_y.values()), max(error_y.values()) + 1
        ebar = figure.colorbar(
            ScalarMappable(err_norm, err_cmap), cax=bar_axes(y0, y1), extend="both", extendfrac=0.08
        )
        ebar.set_ticks([-1000, 0, 1000])
        ebar.set_ticklabels(["−1000 s", "0", "+1000 s"])
        ebar.ax.tick_params(labelsize=tiny, length=2, width=0.4)
        ebar.outline.set_linewidth(0.4)

    # legend
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor=PROTOCOL_COLOURS[p], label=PROTOCOL_LABELS[p])
        for p in PROTOCOL_ORDER
        if p in PROTOCOL_COLOURS
    ]
    handles += [
        Patch(
            facecolor="white",
            edgecolor=STATE_COLOURS["infeasible"],
            hatch="//////",
            linewidth=0,
            label="infeasible",
        ),
        Patch(facecolor=STATE_COLOURS["no_evidence"], label="no evidence"),
        Line2D(
            [],
            [],
            marker="D",
            markersize=2.5,
            color="black",
            linewidth=0,
            label="served by a two-hop route",
        ),
        Line2D(
            [],
            [],
            marker="o",
            markersize=2.5,
            color="white",
            markeredgecolor="black",
            markeredgewidth=0.4,
            linewidth=0,
            label="fewer than 30 transfers",
        ),
    ]
    handles += [
        Patch(facecolor=c, label=k.replace("->", "→")) for k, c in _DIRECTION_COLOURS.items()
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=7,
        frameon=False,
        fontsize=small,
        bbox_to_anchor=(0.5, 0.0),
        handlelength=1.1,
        handleheight=0.9,
        columnspacing=0.9,
        handletextpad=0.4,
    )
    return figure


FIGURES: Mapping[str, Callable[[Path], plt.Figure | None]] = {
    "floor_landscape": floor_landscape,
    "floor_quartiles": floor_quartiles,
    "generalisation": generalisation,
    "coverage": coverage,
    "corridor_atlas": corridor_atlas,
}


def write_all(results_dir: str | Path, directory: str | Path) -> list[Path]:
    """Render every figure whose results are present into ``directory`` as PDF."""
    results_dir, directory = Path(results_dir), Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    with plt.rc_context(RC):
        for name, render in FIGURES.items():
            figure = render(results_dir)
            if figure is None:
                continue
            path = directory / f"{name}.pdf"
            figure.savefig(path, metadata=_PDF_METADATA)
            plt.close(figure)
            paths.append(path)
    return paths
