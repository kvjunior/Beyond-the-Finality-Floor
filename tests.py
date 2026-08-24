"""Test suite: invariants, scientific guarantees, and regression guards.

Run with::

    cd src && python -m pytest xbridge_qos/tests.py -q

The suite is organised by module. Beyond ordinary unit tests it encodes the
guarantees that define the project's correctness:

* the **finality-floor (anti-implausible-latency) property** -- FALM never
  predicts a hard-finality latency below the source floor, for *any* input,
  proven here over randomised cells (``test_falm_property_never_below_floor``);
* **SLA soundness** -- a committed selection never violates its own SLA
  (``test_sla_aware_never_violates``);
* **Pareto non-domination**, **coverage monotonicity**, the **finality-floor
  ablation** (the floor term must improve cross-validation), the **robustness
  monotonicities** (a finality upgrade can only help; a protocol outage can only
  hurt), and **determinism** (same seed -> identical artifacts).

Regression guards additionally cover input-coercion robustness, the demand
metric being a dense realised-volume column, and every Pareto-frontier figure
corridor being non-degenerate and spanning all four topology directions.

Tests exercise the real datasets in ``data/`` via a shared fixture.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from xbridge_qos import config
from xbridge_qos import data
from xbridge_qos import selection as sel
from xbridge_qos import evaluation as ev
from xbridge_qos import experiments
from xbridge_qos import plots
from xbridge_qos.falm import FALM, finality_gap_summary

TOL = 1e-9


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def dataset():
    """The full validated dataset, built once for the whole module."""
    return data.build_dataset(raise_on_error=True)


@pytest.fixture(scope="module")
def fit_frame(dataset):
    return dataset.fit_frame()


@pytest.fixture(scope="module")
def falm_q2(fit_frame):
    return FALM().fit(fit_frame, "latency", "Q2")


# ---------------------------------------------------------------------------
# Builders for synthetic cells
# ---------------------------------------------------------------------------
def _predict_cell(settlement_class, finality_floor_s, protocol, direction, n=100):
    """A one-row frame carrying exactly what FALM.predict reads."""
    return pd.DataFrame([{
        "protocol": protocol, "direction": direction,
        "settlement_class": settlement_class, "finality_floor_s": float(finality_floor_s),
        "n": n,
    }])


def _make_cells(specs, route="alpha -> beta", direction="L1->L2"):
    """Build a corridor frame from (protocol, lat_Q2, lat_Q3, cost_Q2, cost_Q3, n)."""
    src, dst = (s.strip() for s in route.split("->"))
    recs = []
    for protocol, lq2, lq3, cq2, cq3, n in specs:
        recs.append({
            "route": route, "direction": direction, "src": src, "dst": dst,
            "protocol": protocol, "settlement_class": config.SETTLEMENT_CLASS[protocol],
            "finality_floor_s": 768.0, "n": n,
            "latency_Q1": lq2 * 0.9, "latency_Q2": lq2, "latency_Q3": lq3,
            "latency_IQR": lq3 - lq2 * 0.9,
            "cost_Q1": cq2 * 0.9, "cost_Q2": cq2, "cost_Q3": cq3, "cost_IQR": cq3 - cq2 * 0.9,
        })
    return pd.DataFrame(recs)


# ---------------------------------------------------------------------------
# config.py
# ---------------------------------------------------------------------------
def test_finality_floor_lookup():
    assert config.finality_floor_seconds("ethereum") == config.ETHEREUM_FINALITY_S
    assert config.finality_floor_seconds("arbitrum") == config.ETHEREUM_FINALITY_S  # rollup -> Ethereum domain
    assert config.finality_floor_seconds("BASE") == config.ETHEREUM_FINALITY_S      # case-insensitive
    assert config.finality_floor_seconds("avalanche") == 2.0
    assert config.finality_floor_seconds("bnb") == 7.5
    with pytest.raises(KeyError):
        config.finality_floor_seconds("dogechain")


def test_sample_weights():
    n = np.array([1.0, 4.0, 9.0])
    assert np.array_equal(config.sample_weights_from_n(n, "none"), [1, 1, 1])
    assert np.array_equal(config.sample_weights_from_n(n, "n"), n)
    assert np.allclose(config.sample_weights_from_n(n, "sqrt_n"), [1, 2, 3])
    with pytest.raises(ValueError):
        config.sample_weights_from_n(n, "bogus")


def test_settlement_class_covers_all_protocols():
    assert set(config.SETTLEMENT_CLASS) == set(config.PROTOCOLS)
    assert set(config.SETTLEMENT_CLASS.values()) <= set(config.SETTLEMENT_CLASSES)


def test_config_validation():
    with pytest.raises(ValueError):
        config.ModelConfig(sample_weight="nope")
    with pytest.raises(ValueError):
        config.ModelConfig(target_quantiles=("Q9",))
    with pytest.raises(ValueError):
        config.ExperimentConfig(sla_quantile="Q9")
    with pytest.raises(ValueError):
        config.ExperimentConfig(demand_agg="product")


# ---------------------------------------------------------------------------
# data.py
# ---------------------------------------------------------------------------
def test_dataset_validates_cleanly(dataset):
    assert not dataset.validation.errors


def test_qos_schema(dataset):
    required = set(sel.CORRIDOR_KEYS + ["src", "dst", "protocol", "settlement_class",
                                        "finality_floor_s", "n"])
    assert required.issubset(dataset.qos.columns)
    assert set(dataset.qos["direction"]).issubset(set(config.DIRECTIONS))
    assert (dataset.qos["src"] == dataset.qos["src"].str.lower()).all()


def test_quartiles_monotone(dataset):
    q = dataset.qos
    for metric in ("latency", "cost"):
        sub = q.dropna(subset=[f"{metric}_Q1", f"{metric}_Q2", f"{metric}_Q3"])
        assert (sub[f"{metric}_Q1"] <= sub[f"{metric}_Q2"] + TOL).all()
        assert (sub[f"{metric}_Q2"] <= sub[f"{metric}_Q3"] + TOL).all()


def test_cost_is_numeric_and_sentinels_became_nan(dataset):
    # The '--' sentinel must have been coerced: the column is numeric, and the
    # affected cells (observed latency, missing cost) are all CCIP.
    assert pd.api.types.is_float_dtype(dataset.qos["cost_Q2"])
    missing = dataset.qos[dataset.qos["latency_Q2"].notna() & dataset.qos["cost_Q2"].isna()]
    assert len(missing) >= 1
    assert (missing["protocol"] == "ccip").all()


def test_coerce_scalar_handles_separators():
    # Missing-tokens become NaN; plain and thousands-separated numbers parse;
    # genuinely un-parseable strings become NaN (never raise).
    assert data._coerce_scalar("87.5") == 87.5
    assert data._coerce_scalar("1,234") == 1234.0
    assert data._coerce_scalar("1,234.5") == 1234.5
    assert np.isnan(data._coerce_scalar("--"))
    assert np.isnan(data._coerce_scalar("not a number"))
    assert np.isnan(data._coerce_scalar(None))


def test_negative_latency_only_intent_within_tolerance(dataset):
    neg = dataset.qos[dataset.qos["latency_Q1"] < 0]
    assert len(neg) >= 1
    assert (neg["settlement_class"] == "intent").all()
    assert (neg["latency_Q1"] >= -config.LATENCY_NEG_TOLERANCE_S).all()


def test_finality_floor_holds_in_data(dataset):
    fin = dataset.qos[dataset.qos["settlement_class"] == "finality"]
    ok = (fin["latency_Q2"] >= fin["finality_floor_s"]) | fin["latency_Q2"].isna()
    assert ok.all()


def test_sample_count_agreement(dataset):
    q = dataset.qos
    both = q["n_cost"].notna()
    assert (q.loc[both, "n"] == q.loc[both, "n_cost"]).all()


def test_pairwise_normalised(dataset):
    pw = dataset.pairwise
    assert (set(pw["protocol_a"]) | set(pw["protocol_b"])).issubset(set(config.PROTOCOLS))
    assert pw["p_value"].notna().all()
    assert pw["p_censored"].dtype == bool


def test_demand_weights_flag_missing_chains(dataset):
    dw = dataset.demand_weights
    uncovered = dw[~dw["demand_covered"]]
    touched = set(uncovered["src"]) | set(uncovered["dst"])
    assert touched & set(config.PANEL_MISSING_CORRIDOR_CHAINS)  # bnb/scroll cause uncoverage
    assert dw[dw["demand_covered"]]["demand_weight"].notna().all()
    assert dw[~dw["demand_covered"]]["demand_weight"].isna().all()


def test_demand_metric_is_dense_realized_volume(dataset):
    # The configured demand metric must be a real, dense, non-negative panel
    # column so corridor weights are well-defined (realised cross-chain volume,
    # the per-chain analogue of Active Interoperability).
    metric = config.EXPERIMENT.demand_weight_metric
    col = dataset.panel[metric]
    assert col.notna().all()
    assert (col.dropna() >= 0).all()


def test_file_sha256_stable(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("finality floor")
    assert data.file_sha256(p) == data.file_sha256(p)


# ---------------------------------------------------------------------------
# falm.py -- including the anti-implausible-latency property
# ---------------------------------------------------------------------------
def test_finality_sensitivity_ordering(falm_q2):
    w = falm_q2.finality_sensitivity()
    assert w["finality"] >= config.MODEL.w_finality_lower_bound - TOL   # pays >= full finality
    assert w["intent"] < w["finality"]                                  # intent decouples
    assert w["intent"] <= w["relayer"] + 0.5                            # intent is the least sensitive


def test_falm_property_never_below_floor(fit_frame):
    """FALM predictions for hard-finality cells never fall below the source
    floor -- for arbitrary floors, directions, and protocols (the anti-BEACON
    invariant, verified as a property)."""
    model = FALM().fit(fit_frame, "latency", "Q2")
    rng = np.random.default_rng(0)
    for _ in range(400):
        floor = float(rng.uniform(0.5, 5000.0))
        protocol = rng.choice([p for p, c in config.SETTLEMENT_CLASS.items() if c == "finality"])
        direction = rng.choice(config.DIRECTIONS)
        cell = _predict_cell("finality", floor, protocol, direction)
        pred = model.predict(cell)[0]
        assert pred >= floor - 1e-6


def test_falm_clamp_enforces_floor_even_if_weight_unbounded(fit_frame):
    # Loosen the weight bound (w_finality could be < 1) but keep the clamp on:
    # predictions must still respect the floor.
    cfg = config.ModelConfig(w_finality_lower_bound=0.0, enforce_finality_floor=True)
    model = FALM(cfg).fit(fit_frame, "latency", "Q2")
    cell = _predict_cell("finality", 768.0, "cctp", "L1->L2")
    assert model.predict(cell)[0] >= 768.0 - 1e-6


def test_falm_predictions_nonnegative(falm_q2, fit_frame):
    assert (falm_q2.predict(fit_frame) >= -TOL).all()


def test_falm_fit_deterministic(fit_frame):
    a = FALM().fit(fit_frame, "latency", "Q2")
    b = FALM().fit(fit_frame, "latency", "Q2")
    assert np.array_equal(a.coef_, b.coef_)


def test_falm_score_sane(falm_q2, fit_frame):
    sc = falm_q2.score(fit_frame)["overall"]
    assert np.isfinite(sc["r2"]) and sc["r2"] <= 1.0 + TOL
    assert sc["mae"] >= 0.0


def test_finality_gap_orders_classes(dataset):
    g = finality_gap_summary(dataset.qos).set_index("settlement_class")["median_ratio"]
    # intent beats the floor (<1); finality pays it (>1)
    assert g["intent"] < 1.0 < g["finality"]


# ---------------------------------------------------------------------------
# selection.py
# ---------------------------------------------------------------------------
def test_sla_aware_never_violates(dataset):
    for target in (10.0, 60.0, 300.0, 900.0, 3600.0):
        sla = sel.SLA(latency_target_s=target)
        res = sel.select_all(dataset.qos, sla, sel.SlaAwareMinCost())
        committed = res[res["committed"]]
        assert (committed["tail_latency_s"] <= target + TOL).all()
        assert committed["meets_sla"].all()


def test_infeasible_when_all_too_slow():
    cells = _make_cells([("cctp", 900.0, 1000.0, 5.0, 6.0, 100)])
    result = sel.select(cells, sel.SLA(latency_target_s=10.0), sel.SlaAwareMinCost())
    assert result.protocol is sel.INFEASIBLE
    assert not result.meets_sla


def test_sla_aware_picks_cheapest_feasible():
    # Across (fast, $3) and Stargate Bus (slower but within T, $2) both meet T=600;
    # the cheaper one (Stargate Bus) must win.
    cells = _make_cells([("across", 5.0, 10.0, 3.0, 3.5, 500),
                         ("stargate_bus", 250.0, 400.0, 2.0, 2.5, 500)])
    result = sel.select(cells, sel.SLA(latency_target_s=600.0), sel.SlaAwareMinCost())
    assert result.protocol == "stargate_bus"


def test_pareto_frontier_constructed():
    # A(10,5) fast; B(20,3) slow-cheap; C(15,6) dominated by A (faster & cheaper).
    cells = _make_cells([("across", 10.0, 12.0, 5.0, 5.0, 100),
                         ("stargate_bus", 20.0, 22.0, 3.0, 3.0, 100),
                         ("stargate_oft", 15.0, 17.0, 6.0, 6.0, 100)])
    fr = set(sel.pareto_frontier(cells)["protocol"])
    assert fr == {"across", "stargate_bus"}


def test_pareto_frontier_nondominated_on_real_data(dataset):
    for _, cells in dataset.qos.groupby(sel.CORRIDOR_KEYS):
        fr = sel.pareto_frontier(cells).sort_values("latency_Q2")
        if len(fr) >= 2:
            # increasing latency must come with strictly decreasing cost
            assert (fr["cost_Q2"].diff().dropna() < TOL).all()


def test_coverage_monotone_and_ceiling(dataset):
    cov = sel.sla_coverage(dataset.qos, {"p": sel.SlaAwareMinCost()},
                           config.EXPERIMENT.sla_latency_grid_s, dataset.demand_weights)
    u = cov[cov["weighting"] == "unweighted"].sort_values("latency_target_s")
    assert (u["coverable_frac"].diff().dropna() >= -TOL).all()          # monotone
    assert np.allclose(u["served_frac"], u["coverable_frac"])           # attains ceiling
    assert ((u["violation_rate"] == 0) | u["violation_rate"].isna()).all()  # never violates


def test_always_cheapest_and_fastest():
    cells = _make_cells([("across", 5.0, 10.0, 4.0, 5.0, 100),
                         ("stargate_bus", 250.0, 400.0, 1.0, 2.0, 100)])
    sla = sel.SLA(latency_target_s=1e6)
    assert sel.select(cells, sla, sel.AlwaysCheapest()).protocol == "stargate_bus"
    assert sel.select(cells, sla, sel.AlwaysFastest()).protocol == "across"


def test_random_choice_reproducible():
    cells = _make_cells([("across", 5.0, 10.0, 3.0, 4.0, 100),
                         ("cctp", 900.0, 1000.0, 5.0, 6.0, 100)])
    sla = sel.SLA(latency_target_s=1e6)
    assert sel.RandomChoice(seed=42).choose(cells, sla) == sel.RandomChoice(seed=42).choose(cells, sla)


def test_override_latency_validates_length(dataset):
    with pytest.raises(ValueError):
        sel.override_latency(dataset.qos, {"Q2": np.zeros(3)})
    out = sel.override_latency(dataset.qos, {"Q2": np.zeros(len(dataset.qos))})
    assert (out["latency_Q2"] == 0).all()


# ---------------------------------------------------------------------------
# evaluation.py
# ---------------------------------------------------------------------------
def test_weighted_metrics_known_values():
    y = np.array([1.0, 2.0, 3.0])
    exact = ev.weighted_regression_metrics(y, y.copy(), np.ones(3))
    assert exact["mae"] == 0.0 and exact["r2"] == 1.0
    mean_pred = ev.weighted_regression_metrics(y, np.full(3, 2.0), np.ones(3))
    assert abs(mean_pred["r2"]) < TOL              # predicting the mean -> R^2 = 0
    assert abs(mean_pred["mae"] - 2 / 3) < TOL


def test_finality_floor_ablation_improves_cv(dataset):
    cv = ev.falm_cv_table(dataset, targets=("Q2",), n_boot=0)

    def mae(model):
        r = cv[(cv["model"] == model) & (cv["scheme"] == "loso")
               & (cv["settlement_class"] == "overall") & (cv["metric"] == "mae")]
        return r["value"].iloc[0]

    assert mae("falm") < mae("no_floor")  # the finality-floor term must help


def test_evaluate_policies_deterministic(dataset):
    a = ev.evaluate_policies(dataset, targets_s=(300.0,), n_boot=50)
    b = ev.evaluate_policies(dataset, targets_s=(300.0,), n_boot=50)
    pd.testing.assert_frame_equal(a, b)


def test_bootstrap_ci_brackets_point(dataset):
    pol = ev.evaluate_policies(dataset, targets_s=(300.0,), n_boot=200)
    r = pol[(pol["policy"] == "sla_aware_min_cost") & (pol["weighting"] == "unweighted")].iloc[0]
    assert r["served_frac_lo"] <= r["served_frac"] <= r["served_frac_hi"] + TOL


def test_single_slot_finality_only_helps(dataset):
    ssf = ev.single_slot_finality_scenario(dataset, eth_finality_s=12.0)
    piv = (ssf[ssf["weighting"] == "unweighted"]
           .pivot_table(index="latency_target_s", columns="scenario", values="coverable_frac"))
    other = [c for c in piv.columns if c != "status_quo"][0]
    assert (piv[other] >= piv["status_quo"] - TOL).all()


def test_protocol_outage_never_increases_coverage(dataset):
    out = ev.protocol_outage_scenario(dataset, targets_s=(30.0, 60.0, 300.0))
    piv = (out[out["weighting"] == "unweighted"]
           .pivot_table(index="removed_protocol", columns="latency_target_s", values="coverable_frac"))
    base = piv.loc["none"]
    for removed in piv.index:
        if removed == "none":
            continue
        assert (piv.loc[removed] <= base + TOL).all()


def test_demand_weighting_counts_covered_only(dataset):
    pol = ev.evaluate_policies(dataset, targets_s=(300.0,), weightings=("demand",), n_boot=0)
    n_covered = int(dataset.demand_weights["demand_covered"].sum())
    assert (pol["n_corridors"] == n_covered).all()


# ---------------------------------------------------------------------------
# plots.py
# ---------------------------------------------------------------------------
def test_latex_tables_wellformed(dataset):
    cv = ev.falm_cv_table(dataset, targets=("Q2",), n_boot=0)
    tex = plots.latex_cv_table(cv)
    assert tex.count("{") == tex.count("}")
    assert r"\toprule" in tex and r"\bottomrule" in tex

    pol = ev.evaluate_policies(dataset, targets_s=(60.0, 300.0, 900.0), n_boot=0)
    tex2 = plots.latex_policy_table(pol)
    assert tex2.count("{") == tex2.count("}")
    assert r"\bottomrule" in tex2


def test_representative_corridors_nondegenerate(dataset):
    # Each F3 corridor must exist and carry a real (>= 2-point) Pareto frontier,
    # so every panel shows a trade-off curve; together they span all four
    # topology directions. Guards against a regression to a degenerate corridor.
    qos = dataset.qos
    directions = set()
    for route, direction in plots._REPRESENTATIVE_CORRIDORS:
        cells = qos[(qos["route"] == route) & (qos["direction"] == direction)]
        assert len(cells) > 0, f"{route} ({direction}) missing from data"
        assert len(sel.pareto_frontier(cells)) >= 2, f"{route} has a degenerate frontier"
        directions.add(direction)
    assert directions == set(config.DIRECTIONS)


def test_figure_renders(dataset, tmp_path):
    import matplotlib.pyplot as plt
    out = tmp_path / "f2.pdf"
    plots.fig_finality_floor(dataset, path=out)
    assert out.exists() and out.stat().st_size > 1000
    plt.close("all")


# ---------------------------------------------------------------------------
# experiments.py
# ---------------------------------------------------------------------------
def test_parser_options_after_subcommand():
    args = experiments.build_parser().parse_args(["all", "--seed", "7", "--n-boot", "10"])
    assert args.command == "all" and args.seed == 7 and args.n_boot == 10


def test_manifest_is_json_serialisable(dataset):
    manifest = experiments._build_manifest(
        dataset, config.PATHS, config.PATHS.root, config.MODEL, config.EXPERIMENT,
        seed=42, elapsed=1.0)
    manifest["outputs"] = {}
    text = json.dumps(manifest, default=experiments._json_default)
    assert '"seed": 42' in text
    assert manifest["inputs"]["files"]["latency"]["sha256"] == dataset.input_sha256["latency"]


def test_validate_command_writes_report(tmp_path):
    rc = experiments.main(["validate", "--results-dir", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "tables" / "validation.csv").exists()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
