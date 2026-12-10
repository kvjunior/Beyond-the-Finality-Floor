"""Paired comparison of two policies on the corridors both serve.

When two policies serve the same corridors, the question is whether one pays
less than the other *on those corridors*. The comparison is paired by corridor
and reported with three complementary pieces:

* counts -- on how many corridors the two policies pay the same, and on how
  many each is cheaper. A mean saving can come from a minority of corridors,
  and the counts show it;
* effect sizes -- the mean and median difference and the Hodges-Lehmann
  estimate (the median of all pairwise averages of the differences), a robust
  estimate of the typical difference;
* tests -- the Wilcoxon signed-rank test, which is the conventional choice,
  and an exact sign-flip test, which makes no distributional assumption.
  Both ignore corridors with a zero difference, since those say nothing about
  direction; the number that remains is reported.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..data import schema
from ..selection.coverage import MET
from ..validation.inference import sign_flip_test


def hodges_lehmann(differences: np.ndarray) -> float:
    """Median of the Walsh averages ``(d_i + d_j) / 2`` over all ``i <= j``."""
    d = np.asarray(differences, dtype=float).ravel()
    if d.size == 0:
        return float("nan")
    i, j = np.triu_indices(d.size)
    return float(np.median((d[i] + d[j]) / 2.0))


def paired_differences(
    outcomes_a: pd.DataFrame, outcomes_b: pd.DataFrame, column: str = "realised_cost_usd"
) -> pd.DataFrame:
    """Per-corridor difference ``b - a`` of ``column`` on corridors both policies met.

    The two tables must describe the same latency target. Returns the corridor
    key, the two values and ``difference``, sorted by corridor.
    """
    targets = set(outcomes_a["latency_target_s"]) | set(outcomes_b["latency_target_s"])
    if len(targets) != 1:
        raise ValueError(f"Outcomes must share one latency target, got {sorted(targets)}.")
    key = ["window", *schema.CORRIDOR_KEY]
    a = outcomes_a.loc[outcomes_a["outcome"] == MET, [*key, column]]
    b = outcomes_b.loc[outcomes_b["outcome"] == MET, [*key, column]]
    both = a.merge(b, on=key, suffixes=("_a", "_b"), validate="one_to_one")
    both = both.dropna(subset=[f"{column}_a", f"{column}_b"])
    both["difference"] = both[f"{column}_b"] - both[f"{column}_a"]
    return both.sort_values(key).reset_index(drop=True)


def compare_costs(outcomes_a: pd.DataFrame, outcomes_b: pd.DataFrame) -> dict[str, float | int]:
    """Is policy ``a`` cheaper than policy ``b`` where both meet the target?

    Differences are ``cost_b - cost_a``, so a positive value is a saving by
    ``a``. Returns the counts, effect sizes and p-values described in the
    module docstring. ``relative_saving`` is the saving of ``a`` as a share of
    what ``b`` pays in total. With no informative corridor the p-values are 1.
    """
    paired = paired_differences(outcomes_a, outcomes_b)
    d = paired["difference"].to_numpy(dtype=float)
    cost_b = float(paired["realised_cost_usd_b"].sum())
    result: dict[str, float | int] = {
        "n_pairs": int(d.size),
        "n_equal": int((d == 0).sum()),
        "n_a_cheaper": int((d > 0).sum()),
        "n_b_cheaper": int((d < 0).sum()),
        "mean_difference_usd": float(d.mean()) if d.size else float("nan"),
        "median_difference_usd": float(np.median(d)) if d.size else float("nan"),
        "hodges_lehmann_usd": hodges_lehmann(d),
        "relative_saving": float(d.sum() / cost_b) if cost_b > 0 else float("nan"),
    }
    informative = d[d != 0]
    if informative.size == 0:
        return {**result, "wilcoxon_p": 1.0, "sign_flip_p": 1.0, "sign_flip_exact": True}
    wilcoxon = stats.wilcoxon(informative, alternative="two-sided", zero_method="wilcox")
    flip = sign_flip_test(informative)
    return {
        **result,
        "wilcoxon_p": float(wilcoxon.pvalue),
        "sign_flip_p": float(flip["p_value"]),
        "sign_flip_exact": bool(flip["exact"]),
    }
