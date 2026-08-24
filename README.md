# Beyond the Finality Floor

**QoS-Aware Bridge Selection and SLA Provisioning for Cross-Chain Interoperability Services**

Artifact for the manuscript submitted to *IEEE Transactions on Network and Service Management*.
Anonymized mirror: <https://anonymous.4open.science/r/Beyond-the-Finality-Floor.md>

---

## Summary

Cross-chain bridge latency is not a network property. It is governed by the **settlement
structure** of the source chain and lower-bounded by the hard-finality latency of that chain's
settlement *domain* — 768 s for Ethereum and for every rollup that settles to it, against
single-digit seconds for independent fast-finality L1s. Only intent bridges finish below that
bound, and they do so by moving the finality-scale wait from the user onto a solver.

This repository contains the complete pipeline behind every number, table and figure in the
paper. One seeded command reproduces the entire result set:

```bash
xbridge-qos all --seed 42
```

The pipeline is **deterministic**: two runs with the same seed on the same input files produce
byte-identical artifacts, verified across independent machines and enforced by an executable
test.

---

## What the pipeline does

| Stage | What it produces |
| --- | --- |
| `validate` | 15 data-integrity checks, including the finality-floor invariant |
| `characterize` | Tidy QoS table, per-settlement-class summaries, finality-gap ratios |
| `fit` | FALM coefficients (Q2, Q3), finality sensitivities, cross-validation |
| `select` | Pareto frontiers, SLA coverage grid, representative selection at *T* = 300 s |
| `evaluate` | Cross-validation, floor ablation, policy comparison, robustness scenarios |
| `figures` | All figures and LaTeX tables |
| `all` | The full pipeline plus the reproducibility manifest |

---

## Repository layout

```
.
├── src/xbridge_qos/
│   ├── __init__.py
│   ├── config.py          # settlement classes, finality floors, model/experiment config
│   ├── data.py            # loading, schema validation, tidying, demand weighting
│   ├── falm.py            # the Finality-Aware Latency Model (bounded-variable least squares)
│   ├── selection.py       # SLA-aware selection, Pareto frontiers, coverage
│   ├── evaluation.py      # cross-validation, ablation, policies, robustness, bootstrap
│   ├── plots.py           # figures and LaTeX tables
│   ├── experiments.py     # CLI and pipeline orchestration; writes the manifest
│   └── tests.py           # 45 executable checks
├── data/                  # the four input files (see "Data provenance" below)
├── requirements.txt
└── pyproject.toml
```

If your checkout keeps the modules flat rather than under `src/`, the code still runs — use
`--data-dir` and `--results-dir` to point the pipeline at the right locations.

---

## Requirements

Python ≥ 3.10 with `numpy`, `pandas`, `scipy` and `matplotlib`. No GPU, no network access, no
database. The reference run completes in **≈ 104 s on four cores**.

The declared dependency floors are deliberately broad (`numpy>=1.24`, `pandas>=2.0`,
`scipy>=1.10`, `matplotlib>=3.7`). For **byte-identical** reproduction, pin to the exact versions
recorded in `results/run_manifest.json`; the reference environment is:

```
Python 3.12.3 · numpy 2.4.4 · pandas 3.0.2 · scipy 1.17.1 · matplotlib 3.10.8
```

Point estimates (coefficients, MAE, R², coverage, cost) are fixed by the data and the estimator
and do not move with library patch versions. Only the last digits of bootstrap confidence
intervals can shift if a different BLAS build changes floating-point summation order.

---

## Installation and quickstart

```bash
# 1. install
python -m venv .venv && source .venv/bin/activate
pip install .                      # or: pip install -r requirements.txt

# 2. reproduce everything
xbridge-qos all --seed 42

# 3. run the test suite
python -m pytest src/xbridge_qos/tests.py -q      # expect: 45 passed
```

Without installing, the pipeline is also runnable as a module:

```bash
python -m xbridge_qos.experiments all --seed 42
```

### Command-line options

Common options go **after** the subcommand:

| Option | Meaning |
| --- | --- |
| `--seed N` | Random seed (default 42; all reported results use 42) |
| `--n-boot N` | Bootstrap iterations (default 1000) |
| `--data-dir PATH` | Directory holding the four input files |
| `--results-dir PATH` | Output directory (default `results/`) |
| `-v`, `-vv` | Increase log verbosity |
| `--no-strict` | Downgrade validation errors to warnings |

---

## Outputs

A full run writes **27 artifacts** to `results/`:

- **19 tables** (`results/tables/*.csv`) — every number reported in the paper
- **6 figures + 2 LaTeX tables** (`results/figures/`)
- **`results/run_manifest.json`** — resolved configuration, SHA-256 of every input and output,
  package/interpreter/OS versions, seed, and elapsed time

### Paper → artifact map

| Paper item | Artifact |
| --- | --- |
| Table II (datasets, inventory, validation) | `tables/validation.csv`, `run_manifest.json` |
| Table III (settlement classes) | `tables/settlement_class_summary.csv`, `tables/finality_gap.csv` |
| Table IV (FALM coefficients) | `tables/falm_coefficients_Q2.csv`, `tables/falm_coefficients_Q3.csv`, `tables/falm_finality_sensitivity.csv` |
| Table V (cross-validation + ablation) | `tables/eval_falm_cv.csv`, `tables/falm_cv.csv`, `figures/T1_falm_cv.tex` |
| Table VI (policy comparison) | `tables/eval_policies.csv`, `figures/T2_policies.tex` |
| Table VII (robustness synthesis) | `tables/eval_single_slot_finality.csv`, `tables/eval_protocol_outage.csv`, `tables/eval_tail_vs_median.csv` |
| Finality floor (Fig. 1) | `figures/F2_finality_floor.pdf` · `tables/qos_tidy.csv` |
| QoS landscape (Fig. 3) | `figures/F1_qos_heatmap.pdf` · `tables/qos_tidy.csv` |
| FALM fit (Fig. 4) | `figures/F6_falm_fit.pdf` |
| SLA coverage sweep (Fig. 5) | `figures/F4_sla_coverage.pdf` · `tables/sla_coverage_grid.csv` |
| Pareto frontiers / selection | `tables/pareto_frontiers.csv`, `tables/selection_sla_aware_T300.csv`, `figures/F3_pareto.pdf` |
| Robustness | `figures/F5_robustness.pdf` |

Figure numbering differs between the pipeline and the manuscript: the pipeline emits its own
stable filenames (`F1`–`F6`), while the manuscript renders publication-format versions of the
same underlying tables. **The tables are the authoritative record** — every figure is derived
from them, so any figure can be regenerated or re-styled without touching the results.

---

## Reproducibility guarantees

The test suite encodes the guarantees claimed in the paper, not merely the code's behaviour:

1. **Physical admissibility** — FALM never predicts a hard-finality latency below the source
   floor, verified over randomized inputs rather than only on the training distribution.
2. **SLA soundness** — a committed selection never violates its own target.
3. **Pareto non-domination** — the reported frontiers contain no dominated point.
4. **Ablation improvement** — FALM beats the no-floor variant on the hard-finality class.
5. **Monotonicity** — a finality upgrade cannot reduce coverage; an outage cannot increase it.
6. **Determinism** — repeated runs at the same seed are byte-identical.

`run_manifest.json` records the SHA-256 of all four inputs and all 27 outputs, so a reviewer can
verify an independent run against a reference run without re-reading any code.

---

## Data provenance and integrity

Four released files are consumed as-is and hash-verified at every run:

| File | Contents | SHA-256 (first 8) |
| --- | --- | --- |
| `latency_results.csv` | per-cell latency quartiles and sample counts | `cebb9182` |
| `cost_results.csv` | per-cell cost quartiles | `2d48cf9c` |
| `stats_pairwise.csv` | pairwise protocol comparisons computed upstream | `314fa468` |
| `Sample_Cleaned.dta` | chain-day interoperability panel (demand weighting) | `9734d213` |

Parsing yields **194 cells** over **56 directed corridors**, spanning **8 source chains** and
**5 protocols**, backed by **10,388,644 transfers**.

Latency and cost quartiles are aggregated from the per-transfer traces of the **XChainDataGen**
dataset (Zenodo `10.5281/zenodo.15341722`, CC BY-NC-ND 4.0). The demand panel follows the
chain-day interoperability panel of Cao et al. (POMACS 2026); demand weights use realized
cross-chain capital flow (`total_capital_flow`), taken as the geometric mean of the two
endpoints' flow.

> **Note on redistribution.** The upstream trace dataset is licensed CC BY-NC-ND 4.0. Confirm
> that redistributing these aggregated derivatives is compatible with that licence, and with your
> venue's artifact policy, before the repository is made public.

### Validation: 15 checks, 0 errors, 3 warnings

The three warnings are surfaced deliberately rather than handled silently:

- **18 low-*n* cells** (< 30 transfers, all CCIP) are excluded from *fitting* but retained for
  reporting — which is why the hard-finality class has 60 descriptive cells and 42 fit-eligible
  ones.
- **5 CCIP cells** have observed latency but no computable cost.
- **BNB Chain and Scroll** are absent from the demand panel, so the 26 corridors touching them
  appear in unweighted analyses only (30 of 56 corridors are demand-covered).

A fourth, informational condition: three intent-class quartiles are marginally negative within a
−5 s tolerance. A solver monitoring the public mempool can fill the destination leg before the
source transaction is included in a block, so the destination timestamp can precede the source
one. This is a timestamp-granularity artifact of near-instant settlement, not corrupt data.

---

## Key results at a glance

All values below come from `xbridge-qos all --seed 42`.

**Finality sensitivity** `w` (multiples of the source-domain floor):

| Quantile | Hard-finality | Bonded-relayer | Intent |
| --- | --- | --- | --- |
| Q2 (median) | 1.3165 | 0.0798 | 0.0032 |
| Q3 (tail) | 1.4412 | 0.0879 | 0.0078 |

**Cross-validation and the floor ablation** (latency Q2, R²):

| Scheme | Class | FALM | No-floor |
| --- | --- | --- | --- |
| LOCO | overall | 0.966 | 0.837 |
| LOSO | overall | 0.946 | 0.684 |
| LOSO | **hard-finality** | **0.822** | **−0.474** |

Removing the finality term drives held-out hard-finality accuracy *below the sample mean*. That
contrast, not the aggregate figure, is the paper's falsification of the network-latency account.

**SLA-aware selection**: zero tail-violations at every target from 10 s to 3600 s; 92.9 % of
corridors served (98.2 % demand-weighted) at *T* ≥ 300 s, at \$0.58 per served corridor against
\$1.09 for latency-greedy selection (−46.5 %); four corridors certified infeasible at
*T* = 300 s.

**An asymmetry we report rather than hide**: under LOSO the intent class has slightly negative R²
for *both* models (−0.140 for FALM, −0.406 for the ablation) at MAEs of 3.8 s and 4.1 s. With 30
cells whose latencies span a few seconds there is almost no cross-chain variance for any model to
explain, so R² is an unstable summary at that scale while absolute errors stay small. The model
is decisively best where its mechanism applies and honestly limited where it does not.

---

## Scope of the claims

The evidence is historical and aggregated to per-cell quartiles over a finite corridor set. The
claims concern **predictability and selection quality on that evidence**, not a deployed system
competing with production routers on live traffic. SLA statements are quartile statements — that
at least about three quarters of transfers arrive within *T* — and are not full-distribution
guarantees; deeper tail quantiles would require the underlying per-transfer traces. The finality
floors are declared constants with public sources, not fitted quantities.

---

## Citation

```bibtex
@article{beyondfinalityfloor,
  title   = {Beyond the Finality Floor: {QoS}-Aware Bridge Selection and {SLA}
             Provisioning for Cross-Chain Interoperability Services},
  journal = {IEEE Transactions on Network and Service Management},
  note    = {Under review; author information withheld for the anonymized artifact},
  year    = {2026}
}
```

## License

To be added before de-anonymization. Note that the input datasets are third-party and carry their
own terms (see *Data provenance* above); the licence chosen for this code should not be read as
extending to them.
