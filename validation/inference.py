"""Uncertainty: bootstrap intervals and an exact paired test.

Two tools, for two situations.

:func:`bootstrap_ci` gives percentile intervals for any statistic of a table of
predictions by resampling its rows, or whole clusters of rows. It quantifies
how much a pooled metric depends on the particular cells that happened to be
observed. It conditions on the fitted models: a held-out prediction is
resampled, not refitted. With ``cluster`` set to the source chain it respects
the dependence between cells that share a chain, at the price of few clusters;
both versions are reported so the reader can see the difference.

:func:`sign_flip_test` is for folds too small for a bootstrap to mean anything
(the domain hold-out has 8 and 12 cells). It tests whether one model's
absolute errors are systematically smaller than another's on the same cells,
by asking how often the observed mean difference would arise if each cell's
difference were equally likely to have either sign. With ``n`` cells there are
``2**n`` sign assignments, all of which are enumerated when feasible, so the
p-value is exact and carries no distributional assumption. Its resolution is
limited by the fold: with 8 cells the smallest attainable two-sided p-value is
``2 / 256``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd

# Largest number of non-zero differences for which all sign patterns are enumerated.
EXACT_LIMIT = 20
_CHUNK = 1 << 14


def bootstrap_ci(
    frame: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], Mapping[str, float]],
    n_boot: int,
    seed: int,
    level: float = 0.95,
    cluster: str | None = None,
) -> pd.DataFrame:
    """Percentile bootstrap intervals for a statistic of ``frame``.

    ``statistic`` maps a table to named numbers; all of them are computed on
    the same resamples. Returns one row per name with ``point`` (on the full
    table), ``lo`` and ``hi``. With ``cluster`` the distinct values of that
    column are resampled and all their rows taken together; otherwise rows are
    resampled individually. ``n_boot = 0`` returns the point estimates with
    NaN bounds. Resamples on which a statistic is NaN are ignored for it.
    """
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie in (0, 1).")
    if n_boot < 0:
        raise ValueError("n_boot must be non-negative.")
    if len(frame) == 0:
        raise ValueError("Cannot bootstrap an empty table.")
    point = {k: float(v) for k, v in statistic(frame).items()}
    names = list(point)
    draws = np.full((n_boot, len(names)), np.nan)

    rng = np.random.default_rng(seed)
    n = len(frame)
    if cluster is None:
        for b in range(n_boot):
            result = statistic(frame.iloc[rng.integers(0, n, n)])
            draws[b] = [float(result.get(k, np.nan)) for k in names]
    else:
        if cluster not in frame.columns:
            raise KeyError(f"No column {cluster!r} to cluster on.")
        groups = [np.flatnonzero(m) for _, m in _cluster_masks(frame[cluster])]
        for b in range(n_boot):
            chosen = rng.integers(0, len(groups), len(groups))
            index = np.concatenate([groups[g] for g in chosen])
            result = statistic(frame.iloc[index])
            draws[b] = [float(result.get(k, np.nan)) for k in names]

    tail = 100.0 * (1.0 - level) / 2.0
    rows = []
    for j, name in enumerate(names):
        column = draws[:, j]
        if n_boot == 0 or np.all(np.isnan(column)):
            lo = hi = float("nan")
        else:
            lo, hi = (float(v) for v in np.nanpercentile(column, [tail, 100.0 - tail]))
        rows.append({"statistic": name, "point": point[name], "lo": lo, "hi": hi})
    return pd.DataFrame(rows, columns=["statistic", "point", "lo", "hi"])


def _cluster_masks(labels: pd.Series) -> list[tuple[object, np.ndarray]]:
    values = labels.to_numpy(dtype=object)
    return [(label, values == label) for label in sorted(set(values))]


def sign_flip_test(
    differences: np.ndarray, n_draws: int = 100_000, seed: int = 0
) -> dict[str, float | int | bool]:
    """Two-sided paired sign-flip test that the mean difference is zero.

    ``differences`` are per-cell paired differences, e.g. the absolute error of
    model A minus that of model B on the same cells. Under the null hypothesis
    each difference is symmetric about zero, so its sign is arbitrary. The
    p-value is the share of sign assignments whose absolute mean is at least
    the observed one. Zero differences carry no information about direction and
    are dropped before enumeration. All ``2**m`` assignments of the ``m``
    non-zero differences are enumerated when ``m <= EXACT_LIMIT``; otherwise
    ``n_draws`` random assignments are used and the p-value includes the
    observed assignment, so it is never zero.

    Returns ``mean`` (of all differences), ``p_value``, ``n`` (cells),
    ``n_nonzero`` and ``exact``.
    """
    d = np.asarray(differences, dtype=float).ravel()
    if d.size == 0:
        raise ValueError("At least one difference is required.")
    if np.isnan(d).any():
        raise ValueError("Differences must not contain NaN.")
    nonzero = d[d != 0]
    m = int(nonzero.size)
    result = {"mean": float(d.mean()), "n": int(d.size), "n_nonzero": m}
    if m == 0:
        return {**result, "p_value": 1.0, "exact": True}

    observed = abs(nonzero.sum())
    # Compare with a relative tolerance so that sums equal up to rounding count as ties.
    threshold = observed * (1.0 - 1e-12)
    if m <= EXACT_LIMIT:
        total = 1 << m
        bits = np.arange(m)
        count = 0
        for start in range(0, total, _CHUNK):
            codes = np.arange(start, min(start + _CHUNK, total))
            signs = 1.0 - 2.0 * ((codes[:, None] >> bits) & 1)
            count += int((np.abs(signs @ nonzero) >= threshold).sum())
        return {**result, "p_value": count / total, "exact": True}

    rng = np.random.default_rng(seed)
    count = 0
    remaining = int(n_draws)
    while remaining > 0:
        size = min(_CHUNK, remaining)
        signs = rng.choice((-1.0, 1.0), size=(size, m))
        count += int((np.abs(signs @ nonzero) >= threshold).sum())
        remaining -= size
    return {**result, "p_value": (count + 1) / (int(n_draws) + 1), "exact": False}
