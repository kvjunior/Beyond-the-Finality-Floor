"""Classical QoS prediction by collaborative filtering.

QoS prediction in services computing treats the quality a *user* observes when
invoking a *service* as an entry of a sparse user-by-service matrix and fills
the missing entries from the observed ones. The mapping to this study is
direct: a corridor plays the user (the vantage point from which a service is
invoked), a protocol plays the service, and the entry is the target latency
quantile of that (corridor, protocol) cell.

The standard methods a services-computing reader would reach for first are
implemented as published:

* ``upcc``, ``ipcc`` and ``uipcc`` -- the neighbourhood methods of WSRec
  (Zheng, Ma, Lyu and King, IEEE TSC 4(2), 2011): Pearson correlation over
  co-observed entries with significance weighting
  ``Sim' = 2 |I_a & I_u| / (|I_a| + |I_u|) * Sim`` (Eq. 3), the enhanced top-k
  that keeps only positively correlated neighbours (Eqs. 5-6, ``k = 10``),
  mean-centred similarity-weighted prediction (Eqs. 7-8), the confidence
  weights ``con_u`` and ``con_i`` (Eqs. 9-10), their combination with the
  parameter ``lambda`` (Eqs. 11-13) and the user-mean / item-mean fallback
  (Eq. 16). ``lambda`` is selected on the training cells by leave-one-entry-out
  over the grid 0, 0.1, ..., 1, as the original selects it per data set;
* ``pmf`` -- probabilistic matrix factorisation (Salakhutdinov and Mnih, NIPS
  2007): the MAP estimate of a low-rank model with Gaussian priors on the
  factors, i.e. squared error with L2 penalties on both factor matrices;
* ``bmf`` -- biased matrix factorisation (Koren, Bell and Volinsky, IEEE
  Computer 42(8), 2009, Eq. 4): global mean, corridor and protocol biases and a
  low-rank interaction;
* ``nimf`` -- neighbourhood-integrated matrix factorisation (Zheng, Ma, Lyu and
  King, IEEE TSC 6(3), 2013): each entry is factorised as
  ``alpha * U_i . V_j + (1 - alpha) * sum_k S_ik U_k . V_j`` over the top-k
  positively correlated users, with normalised similarities ``S_ik``
  (Eqs. 2, 4, 5; ``alpha = 0.4``, ``k = 10``).

The factorisation models are fitted by alternating least squares, each step
solved exactly, from a seeded start, so every fit is reproducible; PMF and NIMF
share the rank and penalty of BMF. Departures from the original settings, all
forced by the shape of the data: the rank (2) is below the published
dimensionality (10) because a corridor has at most five protocols; values are
centred on their training mean before factorising (PMF and NIMF) instead of
being rescaled to a rating range, because latencies have no natural range.

All models are given two advantages. They work on ``log(1 + latency)``,
because latencies span four orders of magnitude and the raw scale would let a
few slow cells dominate; and they are scored in the leave-one-cell-out scheme,
the matrix-completion setting they were designed for, in addition to the
schemes that hold out whole corridors, chains or domains.

By construction these methods use only observed latencies and the identity of
the corridor and protocol. For a corridor absent from training they have no
row to draw on and fall back to what the method itself provides for an unknown
user (the protocol mean, or for PMF and NIMF the global mean); that is the
classical cold-start limitation, not an implementation choice.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import Config
from ..data import schema
from ..floors.declared import FloorRegistry
from . import base

TRANSFORMS: tuple[str, ...] = ("log1p", "none")
NEIGHBOURHOOD_MODES: tuple[str, ...] = ("user", "item", "hybrid")


def _forward(values: np.ndarray, transform: str) -> np.ndarray:
    # Intent latencies can be marginally negative; they are floored at zero.
    return np.log1p(np.maximum(values, 0.0)) if transform == "log1p" else values


def _inverse(values: np.ndarray, transform: str) -> np.ndarray:
    return np.expm1(values) if transform == "log1p" else values


@dataclass
class _Matrix:
    """The observed corridor-by-protocol matrix of a training set."""

    corridors: dict[tuple[str, str], int]
    protocols: dict[str, int]
    values: np.ndarray  # (corridors, protocols), NaN where unobserved
    observed: np.ndarray  # boolean mask

    @classmethod
    def from_cells(cls, cells: pd.DataFrame, y: np.ndarray) -> _Matrix:
        pairs = list(zip(cells["src"], cells["dst"], strict=True))
        corridors = {pair: i for i, pair in enumerate(sorted(set(pairs)))}
        protocols = {p: i for i, p in enumerate(sorted(set(cells["protocol"])))}
        values = np.full((len(corridors), len(protocols)), np.nan)
        for pair, protocol, value in zip(pairs, cells["protocol"], y, strict=True):
            row, column = corridors[pair], protocols[protocol]
            if not np.isnan(values[row, column]):
                raise ValueError(
                    f"More than one training cell for {schema.route_label(*pair)} [{protocol}]; "
                    f"collaborative models need one window of cells."
                )
            values[row, column] = value
        return cls(corridors, protocols, values, ~np.isnan(values))

    def locate(self, cells: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Row and column index of each cell, ``-1`` where unseen in training."""
        rows = np.array(
            [self.corridors.get(pair, -1) for pair in zip(cells["src"], cells["dst"], strict=True)]
        )
        columns = np.array([self.protocols.get(p, -1) for p in cells["protocol"]])
        return rows, columns


def _row_means(values: np.ndarray, observed: np.ndarray) -> np.ndarray:
    counts = observed.sum(axis=1)
    totals = np.where(observed, values, 0.0).sum(axis=1)
    return np.divide(totals, counts, out=np.full(len(counts), np.nan), where=counts > 0)


def _pearson_to(values: np.ndarray, observed: np.ndarray, means: np.ndarray, u: int) -> tuple:
    """Pearson correlation of row ``u`` with every row, over co-observed columns.

    Deviations are taken from each row's mean over all its observed entries
    (WSRec Eq. 1). Returns the correlations, the significance-weighted
    correlations (WSRec Eq. 3) and the number of co-observed columns. Pairs
    with fewer than two co-observed columns, or with no variation over them,
    get a similarity of zero, as does ``u`` itself.
    """
    mask = observed.astype(float)
    deviation = np.where(observed, values - means[:, None], 0.0)
    common = mask @ mask[u]
    numerator = deviation @ deviation[u]
    left = (deviation**2) @ mask[u]  # each row's squares over the columns it shares with u
    right = mask @ (deviation[u] ** 2)  # u's squares over the columns each row shares with u
    denominator = np.sqrt(left * right)
    valid = (common >= 2) & (denominator > 0)
    similarity = np.divide(numerator, denominator, out=np.zeros(len(values)), where=valid)
    similarity = np.clip(similarity, -1.0, 1.0)
    similarity[u] = 0.0
    counts = mask.sum(axis=1)
    significance = np.divide(
        2.0 * common, counts + counts[u], out=np.zeros(len(values)), where=(counts + counts[u]) > 0
    )
    return similarity, significance * similarity, common


def _neighbours(similarity: np.ndarray, candidates: np.ndarray, top_k: int) -> np.ndarray:
    """Indices of the top-k positively similar candidates (WSRec Eqs. 5-6).

    Ties are broken by index, so the selection is deterministic.
    """
    index = np.flatnonzero(candidates & (similarity > 0))
    return index[np.argsort(-similarity[index], kind="stable")][:top_k]


@dataclass(frozen=True)
class _Side:
    """Prediction and confidence of one side (user- or item-based) of WSRec."""

    value: float
    confidence: float


def _one_side(values: np.ndarray, observed: np.ndarray, u: int, i: int, top_k: int) -> _Side | None:
    """User-based prediction of entry ``(u, i)`` (WSRec Eqs. 7 and 9).

    The item-based side is the same computation on the transposed matrix.
    Returns ``None`` when the row has no observed entry or no usable neighbour.
    """
    means = _row_means(values, observed)
    if np.isnan(means[u]):
        return None
    _, weighted, _ = _pearson_to(values, observed, means, u)
    order = _neighbours(weighted, observed[:, i], top_k)
    if order.size == 0:
        return None
    weights = weighted[order]
    shares = weights / weights.sum()
    shift = float((shares * (values[order, i] - means[order])).sum())
    return _Side(float(means[u] + shift), float((shares * weights).sum()))


LAMBDA_GRID: tuple[float, ...] = tuple(round(0.1 * k, 1) for k in range(11))


@dataclass
class NeighbourhoodCF(base.LatencyModel):
    """WSRec neighbourhood collaborative filtering: UPCC, IPCC or UIPCC.

    ``lam`` is WSRec's lambda; ``None`` selects it from ``LAMBDA_GRID`` by
    leave-one-entry-out on the training cells (hybrid mode only).
    """

    cfg: Config
    mode: str = "hybrid"
    top_k: int = 10
    lam: float | None = None
    transform: str = "log1p"

    target_: str | None = None
    matrix_: _Matrix | None = None
    lam_: float = float("nan")
    user_mean_: np.ndarray = field(default_factory=lambda: np.empty(0))
    item_mean_: np.ndarray = field(default_factory=lambda: np.empty(0))
    global_mean_: float = float("nan")

    def __post_init__(self) -> None:
        if self.mode not in NEIGHBOURHOOD_MODES:
            raise ValueError(f"mode must be one of {NEIGHBOURHOOD_MODES}, got {self.mode!r}.")
        if self.transform not in TRANSFORMS:
            raise ValueError(f"transform must be one of {TRANSFORMS}, got {self.transform!r}.")
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if self.lam is not None and not 0.0 <= self.lam <= 1.0:
            raise ValueError("lam must lie in [0, 1].")
        self.name = {"user": "upcc", "item": "ipcc", "hybrid": "uipcc"}[self.mode]

    # ---- the WSRec prediction rule ---------------------------------------
    def _sides(self, values: np.ndarray, observed: np.ndarray, u: int, i: int) -> tuple:
        user = _one_side(values, observed, u, i, self.top_k) if self.mode != "item" else None
        item = _one_side(values.T, observed.T, i, u, self.top_k) if self.mode != "user" else None
        return user, item

    def _combine(
        self, user: _Side | None, item: _Side | None, umean: float, imean: float, lam: float
    ) -> float:
        """WSRec Eqs. 11-16 given both sides, one side or neither."""
        if user is not None and item is not None:
            # Both confidences are positive (neighbours have positive similarity),
            # so the denominator is positive for every lambda in [0, 1].
            a, b = user.confidence * lam, item.confidence * (1.0 - lam)
            return (a * user.value + b * item.value) / (a + b)
        if user is not None:
            return user.value
        if item is not None:
            return item.value
        # Neither side has a neighbour (Eq. 16): user mean and item mean.
        known = {"u": not np.isnan(umean), "i": not np.isnan(imean)}
        if known["u"] and known["i"]:
            share = {"user": 1.0, "item": 0.0, "hybrid": lam}[self.mode]
            return share * umean + (1.0 - share) * imean
        if known["u"]:
            return umean
        if known["i"]:
            return imean
        return self.global_mean_

    def _select_lambda(self, values: np.ndarray, observed: np.ndarray) -> float:
        """Lambda with the smallest leave-one-entry-out MAE on the training matrix."""
        rows, columns = np.nonzero(observed)
        predictions = np.empty((len(rows), len(LAMBDA_GRID)))
        for n, (u, i) in enumerate(zip(rows, columns, strict=True)):
            hidden = observed.copy()
            hidden[u, i] = False
            user, item = self._sides(values, hidden, u, i)
            umean = _row_means(values[u : u + 1], hidden[u : u + 1])[0]
            imean = _row_means(values.T[i : i + 1], hidden.T[i : i + 1])[0]
            for g, lam in enumerate(LAMBDA_GRID):
                predictions[n, g] = self._combine(user, item, umean, imean, lam)
        errors = np.abs(predictions - values[rows, columns][:, None]).mean(axis=0)
        return float(LAMBDA_GRID[int(np.argmin(errors))])  # first minimum: deterministic

    # ---- interface -----------------------------------------------------------
    def fit(self, cells: pd.DataFrame, target: str) -> NeighbourhoodCF:
        y = _forward(self._target_values(cells, target), self.transform)
        matrix = _Matrix.from_cells(cells, y)
        self.matrix_ = matrix
        self.user_mean_ = _row_means(matrix.values, matrix.observed)
        self.item_mean_ = _row_means(matrix.values.T, matrix.observed.T)
        self.global_mean_ = float(y.mean())
        if self.mode != "hybrid":
            self.lam_ = float("nan")
        elif self.lam is not None:
            self.lam_ = float(self.lam)
        else:
            self.lam_ = self._select_lambda(matrix.values, matrix.observed)
        self.target_ = target
        return self

    def _predict_one(self, u: int, i: int) -> float:
        m = self.matrix_
        umean = self.user_mean_[u] if u >= 0 else float("nan")
        imean = self.item_mean_[i] if i >= 0 else float("nan")
        user = item = None
        if u >= 0 and i >= 0:
            user, item = self._sides(m.values, m.observed, u, i)
        return self._combine(user, item, umean, imean, self.lam_)

    def predict(self, cells: pd.DataFrame) -> np.ndarray:
        self._require_fitted()
        rows, columns = self.matrix_.locate(cells)
        out = np.array(
            [self._predict_one(int(u), int(i)) for u, i in zip(rows, columns, strict=True)]
        )
        return _inverse(out, self.transform)

    def parameters(self) -> pd.DataFrame:
        self._require_fitted()
        if self.mode != "hybrid":
            return super().parameters()
        status = base.FIXED if self.lam is not None else base.ESTIMATED
        return pd.DataFrame(
            [{"parameter": "lambda", "kind": "hyperparameter", "value": self.lam_,
              "status": status}],
            columns=base.PARAMETER_COLUMNS,
        )  # fmt: skip


def _ridge_rows(design: np.ndarray, target: np.ndarray, observed: np.ndarray, reg: float):
    """Row-wise ridge solutions ``argmin_x ||t_r - D x||^2 + reg ||x||^2`` over observed entries."""
    rank = design.shape[1]
    out = np.zeros((target.shape[0], rank))
    ridge = reg * np.eye(rank)
    for r in range(target.shape[0]):
        d = design[observed[r]]
        out[r] = np.linalg.solve(d.T @ d + ridge, d.T @ target[r, observed[r]])
    return out


@dataclass
class MatrixFactorization(base.LatencyModel):
    """Low-rank factorisation fitted by alternating least squares.

    ``biased=True`` is Koren et al.'s biased model ``mean + corridor bias +
    protocol bias + corridor factor . protocol factor`` (``bmf``);
    ``biased=False`` is PMF, ``mean + corridor factor . protocol factor``
    (``pmf``), the mean being a fixed centring. ``reg`` is the L2 penalty on
    biases and factors. Factors start from a seeded draw, so the fit is
    reproducible. A corridor or protocol unseen in training contributes no bias
    and no interaction.
    """

    cfg: Config
    biased: bool = True
    rank: int = 2
    reg: float = 0.1
    iterations: int = 100
    transform: str = "log1p"

    target_: str | None = None
    matrix_: _Matrix | None = None
    mean_: float = float("nan")
    user_bias_: np.ndarray = field(default_factory=lambda: np.empty(0))
    item_bias_: np.ndarray = field(default_factory=lambda: np.empty(0))
    user_factors_: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    item_factors_: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))

    def __post_init__(self) -> None:
        if self.transform not in TRANSFORMS:
            raise ValueError(f"transform must be one of {TRANSFORMS}, got {self.transform!r}.")
        if self.rank < 1 or self.iterations < 1:
            raise ValueError("rank and iterations must be at least 1.")
        if not self.reg > 0:
            raise ValueError("reg must be positive.")
        self.name = "bmf" if self.biased else "pmf"

    def fit(self, cells: pd.DataFrame, target: str) -> MatrixFactorization:
        y = _forward(self._target_values(cells, target), self.transform)
        matrix = _Matrix.from_cells(cells, y)
        observed, values = matrix.observed, matrix.values
        n_users, n_items = values.shape
        mean = float(y.mean())

        rng = np.random.default_rng(self.cfg.seed)
        P = rng.normal(0.0, 0.1, size=(n_users, self.rank))
        Q = rng.normal(0.0, 0.1, size=(n_items, self.rank))
        bu, bi = np.zeros(n_users), np.zeros(n_items)

        def residual(without: np.ndarray) -> np.ndarray:
            """Observed residuals with one component left out; zero elsewhere."""
            return np.where(observed, values - mean - without, 0.0)

        for _ in range(self.iterations):
            if self.biased:
                bu = residual(bi[None, :] + P @ Q.T).sum(axis=1) / (observed.sum(axis=1) + self.reg)
                bi = residual(bu[:, None] + P @ Q.T).sum(axis=0) / (observed.sum(axis=0) + self.reg)
            target_matrix = residual(bu[:, None] + bi[None, :])
            P = _ridge_rows(Q, target_matrix, observed, self.reg)
            Q = _ridge_rows(P, target_matrix.T, observed.T, self.reg)

        self.matrix_, self.mean_ = matrix, mean
        self.user_bias_, self.item_bias_ = bu, bi
        self.user_factors_, self.item_factors_ = P, Q
        self.target_ = target
        return self

    def predict(self, cells: pd.DataFrame) -> np.ndarray:
        self._require_fitted()
        rows, columns = self.matrix_.locate(cells)
        out = np.full(len(cells), self.mean_)
        known_user, known_item = rows >= 0, columns >= 0
        out[known_user] += self.user_bias_[rows[known_user]]
        out[known_item] += self.item_bias_[columns[known_item]]
        both = known_user & known_item
        out[both] += np.einsum(
            "ij,ij->i", self.user_factors_[rows[both]], self.item_factors_[columns[both]]
        )
        return _inverse(out, self.transform)


@dataclass
class NeighbourhoodMF(base.LatencyModel):
    """NIMF: matrix factorisation with each user blended with its neighbours.

    The model is ``X = A U V^T`` with ``A = alpha I + (1 - alpha) S``, where row
    ``i`` of ``S`` holds the normalised positive Pearson similarities of user
    ``i`` to its top-k neighbours (NIMF Eqs. 2 and 5). The objective is NIMF's
    Eq. 4: squared error on observed entries plus ``reg`` times the squared
    Frobenius norms of ``U`` and ``V``. Each alternating step is solved
    exactly: ``V`` by row-wise ridge regression on the effective user factors
    ``A U``, and ``U`` by one ridge regression on ``vec(U)``, since every
    observed entry is linear in it.
    """

    cfg: Config
    alpha: float = 0.4
    top_k: int = 10
    rank: int = 2
    reg: float = 0.1
    iterations: int = 100
    transform: str = "log1p"

    target_: str | None = None
    matrix_: _Matrix | None = None
    mean_: float = float("nan")
    blend_: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    user_factors_: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    item_factors_: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))

    def __post_init__(self) -> None:
        if self.transform not in TRANSFORMS:
            raise ValueError(f"transform must be one of {TRANSFORMS}, got {self.transform!r}.")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must lie in [0, 1].")
        if self.top_k < 1 or self.rank < 1 or self.iterations < 1:
            raise ValueError("top_k, rank and iterations must be at least 1.")
        if not self.reg > 0:
            raise ValueError("reg must be positive.")
        self.name = "nimf"

    def _blend(self, values: np.ndarray, observed: np.ndarray) -> np.ndarray:
        n_users = values.shape[0]
        means = _row_means(values, observed)
        S = np.zeros((n_users, n_users))
        for i in range(n_users):  # every training row has an observed entry
            similarity, _, _ = _pearson_to(values, observed, means, i)
            order = _neighbours(similarity, np.ones(n_users, dtype=bool), self.top_k)
            if order.size:
                S[i, order] = similarity[order] / similarity[order].sum()
        # A user without a neighbour keeps its own factor alone.
        alone = S.sum(axis=1) == 0
        A = self.alpha * np.eye(n_users) + (1.0 - self.alpha) * S
        A[alone] = np.eye(n_users)[alone]
        return A

    def fit(self, cells: pd.DataFrame, target: str) -> NeighbourhoodMF:
        y = _forward(self._target_values(cells, target), self.transform)
        matrix = _Matrix.from_cells(cells, y)
        observed, values = matrix.observed, matrix.values
        n_users, n_items = values.shape
        mean = float(y.mean())
        centred = np.where(observed, values - mean, 0.0)
        A = self._blend(values, observed)

        rng = np.random.default_rng(self.cfg.seed)
        U = rng.normal(0.0, 0.1, size=(n_users, self.rank))
        V = rng.normal(0.0, 0.1, size=(n_items, self.rank))
        rows, columns = np.nonzero(observed)
        target_values = centred[rows, columns]
        ridge = self.reg * np.eye(n_users * self.rank)
        for _ in range(self.iterations):
            V = _ridge_rows(A @ U, centred.T, observed.T, self.reg)
            # Entry (i, j) = sum_k A_ik U_k . V_j = kron(A_i, V_j) . vec(U).
            design = np.einsum("nk,nr->nkr", A[rows], V[columns]).reshape(len(rows), -1)
            U = np.linalg.solve(design.T @ design + ridge, design.T @ target_values).reshape(
                n_users, self.rank
            )

        self.matrix_, self.mean_, self.blend_ = matrix, mean, A
        self.user_factors_, self.item_factors_ = U, V
        self.target_ = target
        return self

    def predict(self, cells: pd.DataFrame) -> np.ndarray:
        self._require_fitted()
        rows, columns = self.matrix_.locate(cells)
        out = np.full(len(cells), self.mean_)
        both = (rows >= 0) & (columns >= 0)
        effective = self.blend_ @ self.user_factors_
        out[both] += np.einsum("ij,ij->i", effective[rows[both]], self.item_factors_[columns[both]])
        return _inverse(out, self.transform)


def upcc(cfg: Config, registry: FloorRegistry | None = None) -> NeighbourhoodCF:
    """User-based (corridor-based) neighbourhood collaborative filtering (WSRec UPCC)."""
    del registry  # uses no floor
    return NeighbourhoodCF(cfg, mode="user")


def ipcc(cfg: Config, registry: FloorRegistry | None = None) -> NeighbourhoodCF:
    """Item-based (protocol-based) neighbourhood collaborative filtering (WSRec IPCC)."""
    del registry
    return NeighbourhoodCF(cfg, mode="item")


def uipcc(cfg: Config, registry: FloorRegistry | None = None) -> NeighbourhoodCF:
    """WSRec hybrid of UPCC and IPCC with confidence weights and tuned lambda."""
    del registry
    return NeighbourhoodCF(cfg, mode="hybrid")


def pmf(cfg: Config, registry: FloorRegistry | None = None) -> MatrixFactorization:
    """Probabilistic matrix factorisation (Salakhutdinov and Mnih, 2007)."""
    del registry
    return MatrixFactorization(cfg, biased=False)


def bmf(cfg: Config, registry: FloorRegistry | None = None) -> MatrixFactorization:
    """Biased matrix factorisation (Koren, Bell and Volinsky, 2009)."""
    del registry
    return MatrixFactorization(cfg, biased=True)


def nimf(cfg: Config, registry: FloorRegistry | None = None) -> NeighbourhoodMF:
    """Neighbourhood-integrated matrix factorisation (Zheng et al., 2013)."""
    del registry
    return NeighbourhoodMF(cfg)
