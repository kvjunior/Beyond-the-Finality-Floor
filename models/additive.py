"""Additive latency models fitted by bounded least squares.

One engine implements the proposed model, the model of the submitted
manuscript, its ablation and the structured baselines, so that they differ only
in the terms they contain and are otherwise fitted, weighted and scored in
exactly the same way. A model predicts the target latency quantile of a cell as
a sum of up to four kinds of term:

``offset``
    The finality floor at the target quantile, entering with a coefficient of
    exactly one for the listed settlement classes. Nothing is fitted: the term
    is a physical constant derived from consensus parameters.
``intercepts``
    One non-negative constant per (protocol, direction) present in the
    training cells: protocol processing, destination inclusion and, for L2
    sources, state publication to L1. Always present.
``sensitivities``
    For a settlement class, a fitted coefficient multiplying a floor. Used
    where the dependence of latency on the floor is to be *estimated*.
``group effects``
    For a settlement class, one free constant per level of a grouping column
    (consensus family, settlement domain or source chain). These let a baseline
    know *which* group a cell belongs to without being told any physical
    magnitude.

Terms the training cells cannot determine
-----------------------------------------
A sensitivity or a group effect may be a linear combination of other columns
of the design, in which case no data can pin its value down. With
``drop_unidentified`` (the default) such terms are found by a deterministic
rank test, removed before fitting and reported in :meth:`parameters` with
status ``not_identified`` or ``absorbed``; the fit is unchanged and the model
simply declines to extrapolate something it could not estimate. Without it the
term is kept and whatever the solver returns is reported as
``solver_dependent``, which reproduces the submitted model.

At prediction time a (protocol, direction) pair that was not in the training
cells contributes no intercept, and a group level that was never seen receives
the training-weighted mean effect of its class, the usual cold-start rule.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from ..config import Config
from ..data import schema
from ..floors.declared import FloorRegistry
from . import base
from .identifiability import analyse_design, independent_columns

# Column added for baselines that group chains by consensus family: "gasper"
# for chains settling to a Gasper domain, "nominal" for fast-finality chains.
FAMILY_COL = "finality_family"
EFFECT_GROUPS: tuple[str, ...] = (FAMILY_COL, schema.DOMAIN_COL, "src")
FLOOR_KINDS: tuple[str, ...] = ("min", "quantile")
INTERCEPT_ORDERS: tuple[str, ...] = ("canonical", "appearance")

# A coefficient within this distance of its lower bound is reported as at_bound.
_BOUND_TOL = 1e-9


@dataclass(frozen=True)
class Sensitivity:
    """A fitted floor coefficient for one settlement class.

    ``floor`` selects the floor it multiplies: ``"min"`` is the strict lower
    bound of the source domain and ``"quantile"`` the floor at the target
    quantile. ``lower`` is the coefficient's lower bound.
    """

    klass: str
    floor: str = "min"
    lower: float = 0.0

    def __post_init__(self) -> None:
        if self.floor not in FLOOR_KINDS:
            raise ValueError(f"floor must be one of {FLOOR_KINDS}, got {self.floor!r}.")
        if not self.lower >= 0:
            raise ValueError(f"lower bound must be non-negative, got {self.lower!r}.")


@dataclass(frozen=True)
class AdditiveSpec:
    """Which terms an additive model contains (see the module docstring)."""

    name: str
    offset_classes: tuple[str, ...] = ()
    sensitivities: tuple[Sensitivity, ...] = ()
    effect_classes: tuple[str, ...] = ()
    effect_group: str | None = None
    drop_unidentified: bool = True
    # Classes whose predictions are raised to the strict floor if below it.
    clamp_classes: tuple[str, ...] = ()
    # Column order of the intercepts: "canonical" (protocol, then direction) or
    # "appearance" (first occurrence in the training cells, as in version 1).
    intercept_order: str = "canonical"

    def __post_init__(self) -> None:
        fitted = [s.klass for s in self.sensitivities]
        if len(set(fitted)) != len(fitted):
            raise ValueError(f"{self.name}: a class has more than one sensitivity.")
        both = sorted(set(fitted) & set(self.offset_classes))
        if both:
            raise ValueError(f"{self.name}: {both} have both an offset and a sensitivity.")
        if bool(self.effect_classes) != (self.effect_group is not None):
            raise ValueError(f"{self.name}: effect_classes and effect_group go together.")
        if self.effect_group is not None and self.effect_group not in EFFECT_GROUPS:
            raise ValueError(f"{self.name}: effect_group must be one of {EFFECT_GROUPS}.")
        if self.intercept_order not in INTERCEPT_ORDERS:
            raise ValueError(f"{self.name}: intercept_order must be one of {INTERCEPT_ORDERS}.")


def _intercept_name(protocol: str, direction: str) -> str:
    return f"c[{protocol}|{direction}]"


def _sensitivity_name(klass: str) -> str:
    return f"w[{klass}]"


def _effect_name(klass: str, level: str) -> str:
    return f"e[{klass}|{level}]"


@dataclass
class _Design:
    """Columns of a design matrix, by kind, for one set of cells."""

    intercept_keys: list[tuple[str, str]]
    intercepts: np.ndarray  # (rows, len(intercept_keys))
    sensitivities: list[Sensitivity]
    sensitivity_columns: np.ndarray  # (rows, len(sensitivities))
    effect_keys: list[tuple[str, str]]
    effects: np.ndarray  # (rows, len(effect_keys))
    offset: np.ndarray  # (rows,)

    @property
    def names(self) -> list[str]:
        return (
            [_sensitivity_name(s.klass) for s in self.sensitivities]
            + [_intercept_name(p, d) for p, d in self.intercept_keys]
            + [_effect_name(k, lv) for k, lv in self.effect_keys]
        )

    @property
    def matrix(self) -> np.ndarray:
        return np.hstack([self.sensitivity_columns, self.intercepts, self.effects])


@dataclass
class AdditiveModel(base.LatencyModel):
    """An additive latency model defined by an :class:`AdditiveSpec`."""

    spec: AdditiveSpec
    cfg: Config
    registry: FloorRegistry

    # Learned state.
    target_: str | None = None
    intercepts_: dict[tuple[str, str], float] = field(default_factory=dict)
    sensitivities_: dict[str, tuple[Sensitivity, float]] = field(default_factory=dict)
    effects_: dict[tuple[str, str], float] = field(default_factory=dict)
    cold_start_: dict[str, float] = field(default_factory=dict)
    status_: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.name = self.spec.name
        classes = set(self.cfg.class_order)
        named = (
            set(self.spec.offset_classes)
            | {s.klass for s in self.spec.sensitivities}
            | set(self.spec.effect_classes)
            | set(self.spec.clamp_classes)
        )
        unknown = sorted(named - classes)
        if unknown:
            raise ValueError(f"{self.spec.name}: unknown settlement class(es) {unknown}.")

    # ---- design ----------------------------------------------------------
    def _annotate(
        self, cells: pd.DataFrame, target: str, registry: FloorRegistry | None
    ) -> pd.DataFrame:
        for column in ("src", "protocol", "direction", "settlement_class"):
            if column not in cells.columns:
                raise schema.SchemaError(f"Cell table has no column {column!r}.")
        used = registry or self.registry
        frame = used.annotate(cells, quantiles=(target,))
        if self.spec.effect_group == FAMILY_COL:
            family = {c: "gasper" if used.is_gasper(c) else "nominal" for c in set(frame["src"])}
            frame[FAMILY_COL] = frame["src"].map(family)
        return frame

    def _floor(self, frame: pd.DataFrame, kind: str, target: str) -> np.ndarray:
        column = schema.FLOOR_MIN_COL if kind == "min" else schema.floor_col(target)
        return frame[column].to_numpy(dtype=float)

    def _offset(self, frame: pd.DataFrame, target: str) -> np.ndarray:
        klass = frame["settlement_class"].to_numpy(dtype=object)
        in_offset = np.isin(klass, list(self.spec.offset_classes))
        return np.where(in_offset, self._floor(frame, "quantile", target), 0.0)

    def _intercept_keys(self, frame: pd.DataFrame) -> list[tuple[str, str]]:
        pairs = list(
            frame[["protocol", "direction"]].drop_duplicates().itertuples(index=False, name=None)
        )
        if self.spec.intercept_order == "appearance":
            return pairs
        protocol_rank = {p: i for i, p in enumerate(self.cfg.protocol_order)}
        direction_rank = {d: i for i, d in enumerate(schema.DIRECTIONS)}
        return sorted(pairs, key=lambda key: (protocol_rank[key[0]], direction_rank[key[1]]))

    def _design(self, frame: pd.DataFrame, target: str) -> _Design:
        """Full candidate design for ``frame`` (before removing any term)."""
        rows = len(frame)
        protocol = frame["protocol"].to_numpy(dtype=object)
        direction = frame["direction"].to_numpy(dtype=object)
        klass = frame["settlement_class"].to_numpy(dtype=object)

        intercept_keys = self._intercept_keys(frame)
        intercepts = np.zeros((rows, len(intercept_keys)))
        for j, (p, d) in enumerate(intercept_keys):
            intercepts[:, j] = (protocol == p) & (direction == d)

        sensitivities = [s for s in self.spec.sensitivities if (klass == s.klass).any()]
        sensitivity_columns = np.zeros((rows, len(sensitivities)))
        for j, s in enumerate(sensitivities):
            sensitivity_columns[:, j] = np.where(
                klass == s.klass, self._floor(frame, s.floor, target), 0.0
            )

        effect_keys: list[tuple[str, str]] = []
        effect_columns: list[np.ndarray] = []
        if self.spec.effect_group is not None:
            group = frame[self.spec.effect_group].to_numpy(dtype=object)
            for k in self.spec.effect_classes:
                for level in sorted(set(group[klass == k])):
                    effect_keys.append((k, level))
                    effect_columns.append(((klass == k) & (group == level)).astype(float))
        effects = np.column_stack(effect_columns) if effect_columns else np.zeros((rows, 0))

        return _Design(
            intercept_keys=intercept_keys,
            intercepts=intercepts,
            sensitivities=sensitivities,
            sensitivity_columns=sensitivity_columns,
            effect_keys=effect_keys,
            effects=effects,
            offset=self._offset(frame, target),
        )

    def design_matrix(self, cells: pd.DataFrame, target: str) -> tuple[np.ndarray, list[str]]:
        """The full candidate design and its column names, for diagnostics.

        This is the design *before* any unidentified term is removed, i.e. what
        the specification asks the data to determine.
        """
        design = self._design(self._annotate(cells, target, None), target)
        return design.matrix, design.names

    # ---- fitting ---------------------------------------------------------
    def fit(self, cells: pd.DataFrame, target: str) -> AdditiveModel:
        y = self._target_values(cells, target)
        frame = self._annotate(cells, target, None)
        design = self._design(frame, target)

        n_sens, n_int = len(design.sensitivities), len(design.intercept_keys)
        candidates = np.hstack([design.sensitivity_columns, design.effects])
        if self.spec.drop_unidentified:
            keep = independent_columns(design.intercepts, candidates)
        else:
            keep = np.ones(candidates.shape[1], dtype=bool)
        keep_sens, keep_eff = keep[:n_sens], keep[n_sens:]

        # Column order: sensitivities, intercepts, effects (as in version 1).
        X = np.hstack(
            [
                design.sensitivity_columns[:, keep_sens],
                design.intercepts,
                design.effects[:, keep_eff],
            ]
        )
        kept_sens = [s for s, k in zip(design.sensitivities, keep_sens, strict=True) if k]
        kept_eff = [e for e, k in zip(design.effect_keys, keep_eff, strict=True) if k]
        names = (
            [_sensitivity_name(s.klass) for s in kept_sens]
            + [_intercept_name(p, d) for p, d in design.intercept_keys]
            + [_effect_name(k, lv) for k, lv in kept_eff]
        )
        lower = np.concatenate(
            [[s.lower for s in kept_sens], np.zeros(n_int), np.full(len(kept_eff), -np.inf)]
        )
        upper = np.full(X.shape[1], np.inf)

        weights = base.sample_weights(frame[schema.N_COL], self.cfg.model.sample_weight)
        root = np.sqrt(weights)
        result = lsq_linear(
            X * root[:, None],
            (y - design.offset) * root,
            bounds=(lower, upper),
            method="bvls",
            max_iter=10_000,
        )
        if not result.success:
            raise RuntimeError(f"{self.spec.name}: least-squares solver failed ({result.message}).")
        coef = np.asarray(result.x, dtype=float)

        # -- statuses ------------------------------------------------------
        status: dict[str, str] = {}
        solver_dependent: set[str] = set()
        if not self.spec.drop_unidentified:
            solver_dependent = set(analyse_design(X, names).not_identified)
        for j, name in enumerate(names):
            if name in solver_dependent:
                status[name] = base.SOLVER_DEPENDENT
            elif np.isfinite(lower[j]) and coef[j] - lower[j] <= _BOUND_TOL:
                status[name] = base.AT_BOUND
            else:
                status[name] = base.ESTIMATED
        for s, k in zip(design.sensitivities, keep_sens, strict=True):
            if not k:
                status[_sensitivity_name(s.klass)] = base.NOT_IDENTIFIED
        for (klass_name, level), k in zip(design.effect_keys, keep_eff, strict=True):
            if not k:
                status[_effect_name(klass_name, level)] = base.ABSORBED

        # -- store ---------------------------------------------------------
        a, b = len(kept_sens), len(kept_sens) + n_int
        self.target_ = target
        self.sensitivities_ = {
            s.klass: (s, float(v)) for s, v in zip(kept_sens, coef[:a], strict=True)
        }
        self.intercepts_ = {
            key: float(v) for key, v in zip(design.intercept_keys, coef[a:b], strict=True)
        }
        self.effects_ = dict.fromkeys(design.effect_keys, 0.0)
        self.effects_.update({key: float(v) for key, v in zip(kept_eff, coef[b:], strict=True)})
        self.status_ = status
        self.cold_start_ = self._cold_start(frame, weights)
        return self

    def _cold_start(self, frame: pd.DataFrame, weights: np.ndarray) -> dict[str, float]:
        """Training-weighted mean group effect per class, for unseen levels."""
        if self.spec.effect_group is None:
            return {}
        klass = frame["settlement_class"].to_numpy(dtype=object)
        group = frame[self.spec.effect_group].to_numpy(dtype=object)
        out: dict[str, float] = {}
        for k in self.spec.effect_classes:
            rows = klass == k
            if not rows.any():
                out[k] = 0.0
                continue
            values = np.array([self.effects_[(k, level)] for level in group[rows]])
            out[k] = float(np.average(values, weights=weights[rows]))
        return out

    # ---- prediction ------------------------------------------------------
    def predict(self, cells: pd.DataFrame, registry: FloorRegistry | None = None) -> np.ndarray:
        """Predicted target quantile (s) per row.

        ``registry`` substitutes other floors for those the model was fitted
        with, leaving every coefficient unchanged. This is how a counterfactual
        such as single-slot finality is evaluated.
        """
        target = self._require_fitted()
        frame = self._annotate(cells, target, registry)
        klass = frame["settlement_class"].to_numpy(dtype=object)
        protocol = frame["protocol"].to_numpy(dtype=object)
        direction = frame["direction"].to_numpy(dtype=object)

        yhat = self._offset(frame, target)
        yhat = yhat + np.array(
            [self.intercepts_.get(key, 0.0) for key in zip(protocol, direction, strict=True)]
        )
        for k, (s, value) in self.sensitivities_.items():
            yhat = yhat + np.where(klass == k, value * self._floor(frame, s.floor, target), 0.0)
        if self.spec.effect_group is not None:
            group = frame[self.spec.effect_group].to_numpy(dtype=object)
            effect = np.zeros(len(frame))
            for i, (k, level) in enumerate(zip(klass, group, strict=True)):
                if k in self.cold_start_:
                    effect[i] = self.effects_.get((k, level), self.cold_start_[k])
            yhat = yhat + effect

        if self.spec.clamp_classes:
            clamp = np.isin(klass, list(self.spec.clamp_classes))
            floor_min = frame[schema.FLOOR_MIN_COL].to_numpy(dtype=float)
            yhat = np.where(clamp, np.maximum(yhat, floor_min), yhat)
        return np.maximum(yhat, 0.0)

    # ---- reporting -------------------------------------------------------
    def parameters(self) -> pd.DataFrame:
        """Every parameter of the model with its value and status.

        Offsets appear as sensitivities with value 1 and status ``fixed``.
        Removed terms appear with value 0 and status ``not_identified`` or
        ``absorbed``.
        """
        self._require_fitted()
        rows: list[dict] = []
        for k in self.cfg.class_order:
            name = _sensitivity_name(k)
            if k in self.spec.offset_classes:
                rows.append(
                    {"parameter": name, "kind": "sensitivity", "value": 1.0, "status": base.FIXED}
                )
            elif k in self.sensitivities_:
                rows.append(
                    {
                        "parameter": name,
                        "kind": "sensitivity",
                        "value": self.sensitivities_[k][1],
                        "status": self.status_[name],
                    }
                )
            elif name in self.status_:  # asked for, but removed as unidentified
                rows.append(
                    {
                        "parameter": name,
                        "kind": "sensitivity",
                        "value": 0.0,
                        "status": self.status_[name],
                    }
                )
        protocol_rank = {p: i for i, p in enumerate(self.cfg.protocol_order)}
        direction_rank = {d: i for i, d in enumerate(schema.DIRECTIONS)}
        ordered = sorted(
            self.intercepts_, key=lambda key: (protocol_rank[key[0]], direction_rank[key[1]])
        )
        for p, d in ordered:
            name = _intercept_name(p, d)
            rows.append(
                {
                    "parameter": name,
                    "kind": "intercept",
                    "value": self.intercepts_[(p, d)],
                    "status": self.status_[name],
                }
            )
        for k, level in sorted(self.effects_):
            name = _effect_name(k, level)
            rows.append(
                {
                    "parameter": name,
                    "kind": "effect",
                    "value": self.effects_[(k, level)],
                    "status": self.status_[name],
                }
            )
        return pd.DataFrame(rows, columns=base.PARAMETER_COLUMNS)

    def sensitivity(self) -> Mapping[str, float]:
        """Floor coefficient per class: fitted, fixed at 1, or 0 when removed/absent."""
        self._require_fitted()
        out: dict[str, float] = {}
        for k in self.cfg.class_order:
            if k in self.spec.offset_classes:
                out[k] = 1.0
            elif k in self.sensitivities_:
                out[k] = self.sensitivities_[k][1]
            else:
                out[k] = 0.0
        return out
