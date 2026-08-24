"""Publication figures and LaTeX tables (the presentation layer).

Every figure is rendered from the result tables produced by
:mod:`xbridge_qos.evaluation` (and the tidy QoS table from
:mod:`xbridge_qos.data`), using matplotlib only -- no seaborn -- so output is
byte-reproducible across machines. The style is fixed once in :func:`set_style`;
a single colourblind-safe palette (Okabe-Ito) is shared across figures so a
protocol or settlement class has the same colour everywhere. PDFs are written
with Type-42 (TrueType) fonts because several venues, including IEEE, reject the
Type-3 fonts matplotlib emits by default.

Figures
-------
* **F1** QoS landscape heatmap -- median latency by source chain x protocol,
  making the source-domain asymmetry visible at a glance.
* **F2** Latency vs. finality floor -- the thesis figure: hard-finality bridges
  sit on/above the floor, intent bridges far below it.
* **F3** Cost-latency Pareto frontiers for representative corridors.
* **F4** SLA-coverage and violation curves for every policy, with bootstrap CI
  bands, unweighted and demand-weighted.
* **F5** Robustness -- the single-slot-finality counterfactual and per-protocol
  outages.
* **F6** FALM predicted vs. measured latency (median and tail).

Tables
------
* **T1** FALM cross-validation (FALM vs. the no-floor ablation).
* **T2** Policy comparison at representative SLAs.

The entry point is :func:`make_all`, which regenerates every figure and table
into ``results/figures``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")  # headless, deterministic
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

from . import config  # noqa: E402
from . import selection as sel  # noqa: E402
from . import evaluation as ev  # noqa: E402
from .falm import FALM  # noqa: E402

# --- shared palette (Okabe-Ito, colourblind-safe) --------------------------
_OI = {
    "blue": "#0072B2", "sky": "#56B4E9", "green": "#009E73", "orange": "#E69F00",
    "vermillion": "#D55E00", "purple": "#CC79A7", "yellow": "#F0E442", "black": "#000000",
}

CLASS_COLOR = {"finality": _OI["blue"], "relayer": _OI["orange"], "intent": _OI["green"]}
CLASS_LABEL = {"finality": "Hard-finality", "relayer": "Bonded-relayer", "intent": "Intent"}

PROTOCOL_COLOR = {
    "cctp": _OI["blue"], "ccip": _OI["sky"], "stargate_oft": _OI["orange"],
    "stargate_bus": _OI["vermillion"], "across": _OI["green"],
}
PROTOCOL_MARKER = {"cctp": "o", "ccip": "s", "stargate_oft": "^", "stargate_bus": "v", "across": "D"}
PROTOCOL_LABEL = {
    "cctp": "CCTP", "ccip": "CCIP", "stargate_oft": "Stargate OFT",
    "stargate_bus": "Stargate Bus", "across": "Across",
}

POLICY_STYLE = {
    "sla_aware_min_cost": (_OI["blue"], "-", "o", "SLA-aware (proposed)"),
    "median_only_min_cost": (_OI["purple"], "--", "s", "Median-only"),
    "always_cheapest": (_OI["orange"], "-.", "^", "Always-cheapest"),
    "always_fastest": (_OI["green"], ":", "v", "Always-fastest"),
    "single_across": (_OI["vermillion"], "--", "D", "Single: Across"),
    "random": ("0.45", ":", "x", "Random"),
}

FIGURE_FILENAMES = {
    "F1": "F1_qos_heatmap.pdf", "F2": "F2_finality_floor.pdf", "F3": "F3_pareto.pdf",
    "F4": "F4_sla_coverage.pdf", "F5": "F5_robustness.pdf", "F6": "F6_falm_fit.pdf",
    "T1": "T1_falm_cv.tex", "T2": "T2_policies.tex",
}

# One high-volume, non-degenerate corridor per direction, so F3 shows a genuine
# cost-latency frontier in all four panels and spans the full topology
# (L1->L1, L1->L2, L2->L1, L2->L2). ``base -> ethereum`` also makes the
# rollup-source penalty visible: its hard-finality latency reaches ~1440 s
# (L2 state must be published to L1 before L1 finality), above Ethereum-source.
_REPRESENTATIVE_CORRIDORS = [
    ("ethereum -> base", "L1->L2"),
    ("ethereum -> bnb", "L1->L1"),
    ("base -> ethereum", "L2->L1"),
    ("arbitrum -> optimism", "L2->L2"),
]

# Display order for Ethereum-domain source chains in F1 (membership itself comes
# from ``config.ETHEREUM_FINALITY_DOMAIN``; this only fixes the row order).
_DOMAIN_DISPLAY_ORDER = ("ethereum", "arbitrum", "base", "optimism", "linea", "scroll")


# ---------------------------------------------------------------------------
# Style and small helpers
# ---------------------------------------------------------------------------
def set_style() -> None:
    """Apply the fixed publication style. Idempotent; call before plotting."""
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.format": "pdf",
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,          # embed TrueType, not Type-3
        "font.family": "serif", "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.linewidth": 0.8, "lines.linewidth": 1.4, "lines.markersize": 5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
        "legend.frameon": False, "figure.autolayout": False,
    })


def _save(fig: plt.Figure, path: str | Path | None) -> plt.Figure:
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Strip the embedded creation date so identical inputs yield
        # byte-identical PDFs (reproducibility). The only other metadata
        # matplotlib writes is the Producer string, which is version-pinned.
        fig.savefig(path, metadata={"CreationDate": None})
    return fig


def _text_color(norm_value: float) -> str:
    """Readable annotation colour over a heatmap cell (white on dark)."""
    return "white" if norm_value > 0.55 else "black"


def _ordered_sources(qos: pd.DataFrame) -> list[str]:
    """Ethereum-domain sources first (in a fixed display order), then independent L1s.

    Domain membership is taken from :data:`config.ETHEREUM_FINALITY_DOMAIN` -- the
    single source of truth -- so a chain can never be mis-grouped;
    ``_DOMAIN_DISPLAY_ORDER`` only fixes the order in which domain chains appear,
    with any domain chain not listed there appended after the listed ones.
    """
    present = list(dict.fromkeys(qos["src"]))
    dom = (
        [c for c in _DOMAIN_DISPLAY_ORDER if c in present and c in config.ETHEREUM_FINALITY_DOMAIN]
        + [c for c in present
           if c in config.ETHEREUM_FINALITY_DOMAIN and c not in _DOMAIN_DISPLAY_ORDER]
    )
    ind = [c for c in present if c not in config.ETHEREUM_FINALITY_DOMAIN]
    return dom + ind


# ---------------------------------------------------------------------------
# F1 -- QoS landscape heatmap
# ---------------------------------------------------------------------------
def fig_qos_heatmap(dataset, metric: str = "latency", path: str | Path | None = None) -> plt.Figure:
    """Median metric by source chain x protocol, log-scaled colour."""
    set_style()
    qos = dataset.qos
    col = f"{metric}_Q2"
    grid = (qos.groupby(["src", "protocol"])[col].median()
            .unstack("protocol")
            .reindex(index=_ordered_sources(qos), columns=list(config.PROTOCOLS)))
    arr = grid.to_numpy(dtype=float)
    data = np.ma.masked_invalid(arr)

    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    vmin = max(float(np.nanmin(arr)), 0.5)
    vmax = float(np.nanmax(arr))
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad("0.85")
    norm = LogNorm(vmin=vmin, vmax=vmax)
    im = ax.imshow(data, cmap=cmap, norm=norm, aspect="auto")

    ax.set_xticks(range(len(config.PROTOCOLS)))
    ax.set_xticklabels([PROTOCOL_LABEL[p] for p in config.PROTOCOLS], rotation=30, ha="right")
    ax.set_yticks(range(len(grid.index)))
    ax.set_yticklabels(grid.index)

    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v = arr[i, j]
            if np.isnan(v):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=6.5, color="0.5")
            else:
                label = f"{v:.0f}" if v < 1000 else f"{v/1000:.1f}k"
                ax.text(j, i, label, ha="center", va="center", fontsize=7,
                        color=_text_color(norm(v)))

    # separate the Ethereum finality domain from independent L1s
    n_dom = sum(s in config.ETHEREUM_FINALITY_DOMAIN for s in grid.index)
    if 0 < n_dom < len(grid.index):
        ax.axhline(n_dom - 0.5, color="black", lw=1.1)
        ax.text(len(config.PROTOCOLS) - 0.4, (n_dom - 1) / 2, "Ethereum\nfinality domain",
                va="center", ha="left", fontsize=6.5, color="0.3", rotation=0)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(f"median {metric} (s), log scale" if metric == "latency"
                   else f"median {metric} (USD), log scale")
    ax.set_title("Cross-chain QoS landscape by source chain and protocol")
    ax.set_xlabel("protocol")
    ax.set_ylabel("source chain")
    return _save(fig, path)


# ---------------------------------------------------------------------------
# F2 -- Latency vs. finality floor (the thesis figure)
# ---------------------------------------------------------------------------
def fig_finality_floor(dataset, falm_model: FALM | None = None,
                       path: str | Path | None = None) -> plt.Figure:
    """Observed median latency against the source finality floor, by class.

    The thesis figure: hard-finality bridges sit on or above the floor; intent
    bridges beat it because a solver fronts liquidity, trading deterministic
    finality-latency for solver-liquidity tail risk. The fitted FALM
    finality-sensitivity ``w`` per class is shown in the legend.
    """
    set_style()
    qos = dataset.qos[dataset.qos["latency_Q2"].notna()].copy()
    if falm_model is None:
        falm_model = FALM().fit(dataset.fit_frame(), "latency", "Q2")
    w = falm_model.finality_sensitivity()

    # small per-class multiplicative offset on the (log) x-axis for visual
    # separation only -- the floor itself is domain-quantised.
    offset = {"finality": 1.0, "relayer": 1.20, "intent": 0.83}

    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    lo, hi = 1.0, 2500.0
    ax.plot([lo, hi], [lo, hi], color="0.4", ls="--", lw=1.0, zorder=1)
    ax.text(hi * 0.9, hi * 0.9, "latency = finality floor", rotation=45,
            rotation_mode="anchor", ha="right", va="bottom", fontsize=7, color="0.4")
    ax.text(1.3, 1500, "pay finality\n(on/above line)", fontsize=7, color="0.35")
    ax.text(130, 1.6, "beat the floor\n(solver-fronted)", fontsize=7, color="0.35")

    for cls in config.SETTLEMENT_CLASSES:
        sub = qos[qos["settlement_class"] == cls]
        if sub.empty:
            continue
        x = sub["finality_floor_s"].to_numpy(dtype=float) * offset[cls]
        y = sub["latency_Q2"].to_numpy(dtype=float)
        size = 25 + 12 * np.log10(np.clip(sub["n"].to_numpy(dtype=float), 1, None))
        ax.scatter(x, y, s=size, c=CLASS_COLOR[cls], marker="o", alpha=0.75,
                   edgecolors="white", linewidths=0.4, zorder=3,
                   label=f"{CLASS_LABEL[cls]} ($w$={w.get(cls, float('nan')):.2f})")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(0.4, 3000)
    ax.set_xlabel("source finality floor (s, log scale)")
    ax.set_ylabel("observed median latency (s, log scale)")
    ax.set_title("Latency is governed by the source finality floor")
    ax.legend(title="settlement class (FALM finality-sensitivity $w$)",
              loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3,
              fontsize=7.5, title_fontsize=8)
    return _save(fig, path)


# ---------------------------------------------------------------------------
# F3 -- Cost-latency Pareto frontiers
# ---------------------------------------------------------------------------
def fig_pareto(dataset, corridors: Sequence[tuple[str, str]] | None = None,
               path: str | Path | None = None) -> plt.Figure:
    """Cost vs. latency per protocol, with the Pareto frontier, for four corridors.

    The default corridors span all four topology directions (one each); on each,
    the SLA-aware policy would pick the cheapest point on the drawn frontier that
    also meets the latency target.
    """
    set_style()
    corridors = list(corridors or _REPRESENTATIVE_CORRIDORS)
    qos = dataset.qos
    # constrained_layout spaces the 2x2 panels so the top row's x-axis labels do
    # not collide with the bottom row's titles (these panels do not share an x
    # axis, unlike F4).
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), constrained_layout=True)
    for ax, (route, direction) in zip(axes.ravel(), corridors):
        cells = qos[(qos["route"] == route) & (qos["direction"] == direction)]
        pts = cells.dropna(subset=["latency_Q2", "cost_Q2"])
        for _, r in pts.iterrows():
            p = r["protocol"]
            ax.scatter(r["latency_Q2"], r["cost_Q2"], c=PROTOCOL_COLOR[p],
                       marker=PROTOCOL_MARKER[p], s=55, edgecolors="white", linewidths=0.5,
                       zorder=3)
            ax.annotate(PROTOCOL_LABEL[p], (r["latency_Q2"], r["cost_Q2"]),
                        textcoords="offset points", xytext=(5, 3), fontsize=6.5, color="0.3")
        fr = sel.pareto_frontier(cells).sort_values("latency_Q2")
        if len(fr) >= 2:
            ax.plot(fr["latency_Q2"], fr["cost_Q2"], color="0.35", lw=1.1, ls="-",
                    marker=None, zorder=2, label="Pareto frontier")
        ax.set_xscale("log")
        ax.set_title(f"{route}  ({direction})", fontsize=8)
        ax.set_xlabel("median latency (s, log)")
        ax.set_ylabel("median cost (USD)")
        if len(fr) >= 2:
            ax.legend(loc="best", fontsize=7)
    fig.suptitle("Cost-latency trade-off and Pareto frontier by corridor", y=0.995)
    return _save(fig, path)


# ---------------------------------------------------------------------------
# F4 -- SLA coverage and violation curves
# ---------------------------------------------------------------------------
def fig_sla_coverage(coverage_grid: pd.DataFrame, path: str | Path | None = None) -> plt.Figure:
    """Served fraction (with CI bands) and violation rate vs. SLA target."""
    set_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.2), sharex=True)
    weightings = ["unweighted", "demand"]

    for col, weighting in enumerate(weightings):
        wdf = coverage_grid[coverage_grid["weighting"] == weighting]
        ax_served, ax_viol = axes[0, col], axes[1, col]

        # coverable ceiling (policy-independent) from the proposed policy
        ceil = (wdf[wdf["policy"] == "sla_aware_min_cost"]
                .sort_values("latency_target_s"))
        ax_served.plot(ceil["latency_target_s"], ceil["coverable_frac"], color="black",
                       ls=(0, (1, 1)), lw=1.0, label="Coverable (ceiling)")

        for name, (color, lsty, mk, label) in POLICY_STYLE.items():
            g = wdf[wdf["policy"] == name].sort_values("latency_target_s")
            if g.empty:
                continue
            ax_served.plot(g["latency_target_s"], g["served_frac"], color=color, ls=lsty,
                           marker=mk, ms=3.5, label=label)
            if {"served_frac_lo", "served_frac_hi"}.issubset(g.columns):
                ax_served.fill_between(g["latency_target_s"], g["served_frac_lo"],
                                       g["served_frac_hi"], color=color, alpha=0.12, linewidth=0)
            ax_viol.plot(g["latency_target_s"], g["violation_rate"], color=color, ls=lsty,
                         marker=mk, ms=3.5)

        ax_served.set_xscale("log")
        ax_served.set_ylim(-0.03, 1.03)
        ax_viol.set_ylim(-0.03, 1.03)
        ax_served.set_title(f"{'Unweighted' if weighting == 'unweighted' else 'Demand-weighted'}")
        ax_viol.set_xlabel("SLA latency target $T$ (s, log)")
        if col == 0:
            ax_served.set_ylabel("served within SLA")
            ax_viol.set_ylabel("tail-violation rate")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06),
               fontsize=7.5)
    fig.suptitle("SLA coverage and tail-violation by selection policy", y=1.10)
    return _save(fig, path)


# ---------------------------------------------------------------------------
# F5 -- Robustness (single-slot finality + protocol outage)
# ---------------------------------------------------------------------------
def fig_robustness(ssf_df: pd.DataFrame, outage_df: pd.DataFrame,
                   path: str | Path | None = None) -> plt.Figure:
    """Two robustness panels: finality upgrade counterfactual and outages."""
    set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.6))

    # (a) single-slot finality
    sq = ssf_df[(ssf_df["weighting"] == "unweighted") & (ssf_df["scenario"] == "status_quo")]
    sq = sq.sort_values("latency_target_s")
    ssf_scen = [s for s in ssf_df["scenario"].unique() if s != "status_quo"][0]
    ssf = ssf_df[(ssf_df["weighting"] == "unweighted") & (ssf_df["scenario"] == ssf_scen)]
    ssf = ssf.sort_values("latency_target_s")
    ax1.plot(sq["latency_target_s"], sq["coverable_frac"], color=_OI["blue"], marker="o",
             ms=3.5, label="Status quo")
    ax1.plot(ssf["latency_target_s"], ssf["coverable_frac"], color=_OI["vermillion"],
             marker="s", ms=3.5, ls="--", label="Single-slot finality")
    ax1.fill_between(sq["latency_target_s"], sq["coverable_frac"], ssf["coverable_frac"],
                     color=_OI["vermillion"], alpha=0.12, linewidth=0)
    ax1.set_xscale("log")
    ax1.set_ylim(-0.03, 1.03)
    ax1.set_xlabel("SLA latency target $T$ (s, log)")
    ax1.set_ylabel("coverable fraction")
    ax1.set_title("(a) Ethereum finality upgrade")
    ax1.legend(loc="lower right", fontsize=7.5)

    # (b) protocol outage
    ou = outage_df[outage_df["weighting"] == "unweighted"]
    for removed in ("none",) + config.PROTOCOLS:
        g = ou[ou["removed_protocol"] == removed].sort_values("latency_target_s")
        if g.empty:
            continue
        if removed == "none":
            ax2.plot(g["latency_target_s"], g["coverable_frac"], color="black", lw=1.6,
                     label="All protocols")
        else:
            ax2.plot(g["latency_target_s"], g["coverable_frac"], color=PROTOCOL_COLOR[removed],
                     ls="--", marker=PROTOCOL_MARKER[removed], ms=3.5,
                     label=f"$-$ {PROTOCOL_LABEL[removed]}")
    ax2.set_xscale("log")
    ax2.set_ylim(-0.03, 1.03)
    ax2.set_xlabel("SLA latency target $T$ (s, log)")
    ax2.set_ylabel("coverable fraction")
    ax2.set_title("(b) Protocol outage")
    ax2.legend(loc="lower right", fontsize=6.8, ncol=1)

    fig.suptitle("Robustness of SLA coverage", y=1.02)
    return _save(fig, path)


# ---------------------------------------------------------------------------
# F6 -- FALM predicted vs. measured
# ---------------------------------------------------------------------------
def fig_falm_fit(dataset, path: str | Path | None = None) -> plt.Figure:
    """Predicted vs. measured latency for the median (Q2) and tail (Q3)."""
    set_style()
    fit = dataset.fit_frame()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.8))
    for ax, target in zip(axes, ("Q2", "Q3")):
        model = FALM().fit(fit, "latency", target)
        y = fit[f"latency_{target}"].to_numpy(dtype=float)
        yhat = model.predict(fit)
        m = np.isfinite(y)
        for cls in config.SETTLEMENT_CLASSES:
            sel_mask = m & (fit["settlement_class"].to_numpy() == cls)
            ax.scatter(y[sel_mask], yhat[sel_mask], c=CLASS_COLOR[cls], marker="o", s=22,
                       alpha=0.7, edgecolors="white", linewidths=0.3, label=CLASS_LABEL[cls])
        lim = [0.5, max(np.nanmax(y), np.nanmax(yhat)) * 1.3]
        ax.plot(lim, lim, color="0.4", ls="--", lw=1.0)
        w = model.finality_sensitivity()
        sc = model.score(fit)["overall"]
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel(f"measured latency {target} (s, log)")
        ax.set_ylabel("FALM prediction (s, log)")
        ax.set_title(f"{target}: $R^2$={sc['r2']:.3f}, $w_{{fin}}$={w.get('finality', float('nan')):.2f}")
        if target == "Q2":
            ax.legend(loc="upper left", fontsize=7.5)
    fig.suptitle("FALM predicted vs. measured latency", y=1.02)
    return _save(fig, path)


# ---------------------------------------------------------------------------
# LaTeX tables
# ---------------------------------------------------------------------------
def _fmt(x: float, prec: int = 1) -> str:
    return "--" if (x is None or (isinstance(x, float) and not np.isfinite(x))) else f"{x:.{prec}f}"


def _fmt_ci(point: float, lo: float, hi: float, prec: int = 1) -> str:
    if not np.isfinite(point):
        return "--"
    if np.isfinite(lo) and np.isfinite(hi):
        return f"{point:.{prec}f} ({lo:.{prec}f}--{hi:.{prec}f})"
    return f"{point:.{prec}f}"


def _write_latex(body: str, path: str | Path | None) -> str:
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    return body


def latex_cv_table(cv_df: pd.DataFrame, target: str = "Q2",
                   path: str | Path | None = None) -> str:
    """Booktabs table of FALM vs. no-floor CV error (MAE, R^2) per class."""
    df = cv_df[cv_df["target"] == target]

    def cell(model, scheme, cls, metric):
        r = df[(df["model"] == model) & (df["scheme"] == scheme)
               & (df["settlement_class"] == cls) & (df["metric"] == metric)]
        if r.empty:
            return "--"
        r = r.iloc[0]
        prec = 3 if metric == "r2" else 1
        return _fmt_ci(r["value"], r["ci_lo"], r["ci_hi"], prec)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{FALM cross-validation error (latency {target}). "
        r"MAE in seconds; 95\% bootstrap CI in parentheses. "
        r"``No-floor'' is FALM with the finality-floor term removed.}",
        r"\label{tab:falm_cv}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"& & \multicolumn{2}{c}{FALM} & \multicolumn{2}{c}{No-floor} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r"Scheme & Class & MAE (s) & $R^2$ & MAE (s) & $R^2$ \\",
        r"\midrule",
    ]
    scheme_label = {"loco": "LOCO", "loso": "LOSO"}
    for scheme in ("loco", "loso"):
        if scheme not in set(df["scheme"]):
            continue
        for k, cls in enumerate(("overall",) + config.SETTLEMENT_CLASSES):
            name = scheme_label.get(scheme, scheme) if k == 0 else ""
            lines.append(
                f"{name} & {CLASS_LABEL.get(cls, cls.capitalize())} & "
                f"{cell('falm', scheme, cls, 'mae')} & {cell('falm', scheme, cls, 'r2')} & "
                f"{cell('no_floor', scheme, cls, 'mae')} & {cell('no_floor', scheme, cls, 'r2')} \\\\"
            )
        lines.append(r"\midrule" if scheme == "loco" else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table}", ""]
    return _write_latex("\n".join(lines), path)


def latex_policy_table(policies_df: pd.DataFrame, weighting: str = "unweighted",
                       targets_s: Sequence[float] = (60.0, 300.0, 900.0),
                       path: str | Path | None = None) -> str:
    """Booktabs table of policy coverage/violation/cost at representative SLAs."""
    df = policies_df[policies_df["weighting"] == weighting]
    col_spec = "l" + "rrr" * len(targets_s)
    header_groups = " ".join(
        rf"& \multicolumn{{3}}{{c}}{{$T={int(t)}$\,s}}" for t in targets_s)
    cmid = "".join(
        rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(targets_s)))
    sub = "Policy " + " ".join(["& Cov. & Viol. & Cost"] * len(targets_s)) + r" \\"

    lines = [
        r"\begin{table}[t]", r"\centering",
        rf"\caption{{Selection-policy comparison ({weighting}). "
        r"Cov.\ = served fraction, Viol.\ = tail-violation rate, "
        r"Cost = mean cost of served corridors (USD).}",
        r"\label{tab:policies}",
        rf"\begin{{tabular}}{{{col_spec}}}", r"\toprule",
        header_groups + r" \\", cmid, sub, r"\midrule",
    ]
    for name, (_c, _l, _m, label) in POLICY_STYLE.items():
        cells = []
        for t in targets_s:
            r = df[(df["policy"] == name) & (df["latency_target_s"] == float(t))]
            if r.empty:
                cells += ["--", "--", "--"]
                continue
            r = r.iloc[0]
            cells += [_fmt(r["served_frac"], 2), _fmt(r["violation_rate"], 2),
                      _fmt(r["mean_cost_served_usd"], 2)]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return _write_latex("\n".join(lines), path)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def make_all(
    dataset,
    results: Mapping[str, pd.DataFrame] | None = None,
    outdir: str | Path | None = None,
    n_boot_curves: int = 300,
    exp_cfg: config.ExperimentConfig = config.EXPERIMENT,
    model_cfg: config.ModelConfig = config.MODEL,
) -> dict[str, Path]:
    """Regenerate every figure and table into ``outdir`` (default results/figures).

    ``results`` may be a precomputed :func:`evaluation.run_all_evaluations` dict;
    if omitted it is computed here. The SLA-coverage figure needs the full SLA
    grid, so it is (re)computed with ``n_boot_curves`` bootstrap iterations.
    """
    set_style()
    outdir = Path(outdir) if outdir is not None else (config.PATHS.results_dir / "figures")
    outdir.mkdir(parents=True, exist_ok=True)

    if results is None:
        results = ev.run_all_evaluations(dataset, model_cfg=model_cfg, exp_cfg=exp_cfg)
    coverage_grid = ev.evaluate_policies(
        dataset, targets_s=exp_cfg.sla_latency_grid_s, n_boot=n_boot_curves,
        model_cfg=model_cfg, exp_cfg=exp_cfg)

    falm_q2 = FALM(model_cfg).fit(dataset.fit_frame(model_cfg), "latency", "Q2")

    paths: dict[str, Path] = {}
    figs = {
        "F1": lambda p: fig_qos_heatmap(dataset, path=p),
        "F2": lambda p: fig_finality_floor(dataset, falm_model=falm_q2, path=p),
        "F3": lambda p: fig_pareto(dataset, path=p),
        "F4": lambda p: fig_sla_coverage(coverage_grid, path=p),
        "F5": lambda p: fig_robustness(results["single_slot_finality"],
                                       results["protocol_outage"], path=p),
        "F6": lambda p: fig_falm_fit(dataset, path=p),
    }
    for key, fn in figs.items():
        p = outdir / FIGURE_FILENAMES[key]
        fn(p)
        plt.close("all")
        paths[key] = p

    latex_cv_table(results["falm_cv"], path=outdir / FIGURE_FILENAMES["T1"])
    latex_policy_table(results["policies"], path=outdir / FIGURE_FILENAMES["T2"])
    paths["T1"] = outdir / FIGURE_FILENAMES["T1"]
    paths["T2"] = outdir / FIGURE_FILENAMES["T2"]
    return paths
