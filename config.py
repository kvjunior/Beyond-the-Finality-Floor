"""Typed, strictly validated configuration.

The three files in ``configs/`` are the single source of truth for the study:

* ``base.yaml``      -- settings: seed, thresholds, grids, input hashes;
* ``floors.yaml``    -- consensus constants and the chain registry from which
  finality floors are derived;
* ``protocols.yaml`` -- protocols, their settlement classes and the finality
  policies their documentation declares.

:func:`load_config` parses them into one immutable :class:`Config`. Parsing is
strict: a missing key, a value of the wrong type, an unknown key or an
inconsistent cross-reference (a rollup whose settlement domain is undeclared, a
protocol with an unknown settlement class, ...) raises :class:`ConfigError`
naming the file and key, so a typo cannot silently change a result.

The configuration is passed explicitly to the functions that need it. There is
no module-level default instance: nothing is read at import time and no setting
is bound into a function signature.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

from .data import schema
from .floors.gasper import GasperParams

# Environment variable that overrides the repository root.
ROOT_ENV_VAR = "XBRIDGE_QOS_ROOT"

SUPPORTED_SCHEMA_VERSION = 1

# Allowed values of enumerated settings.
SAMPLE_WEIGHT_SCHEMES: tuple[str, ...] = ("none", "log_n", "sqrt_n", "n")
DEMAND_AGGREGATES: tuple[str, ...] = ("median", "mean", "sum")
ROLLUP_TYPES: tuple[str, ...] = ("optimistic", "zk")
FINALITY_RULES: tuple[str, ...] = (
    "hard_finality",  # wait for consensus finality of the source chain
    "l1_batch_finality",  # rollup: batch posted to L1, then L1 finality
    "finality_tag",  # the chain's `finalized` tag, as the vendor defines it
    "block_depth",  # a fixed number of confirmations
)
POLICY_STATUSES: tuple[str, ...] = ("current_docs", "archived_2024")
LEGACY_INPUT_NAMES: tuple[str, ...] = ("latency", "cost", "pairwise", "panel")

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MISSING: Any = object()


class ConfigError(ValueError):
    """Raised when the configuration is missing, malformed or inconsistent."""


# ---------------------------------------------------------------------------
# Typed configuration objects
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Paths:
    """Filesystem layout, all derived from the repository root."""

    root: Path
    config_dir: Path

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def legacy_dir(self) -> Path:
        """The four aggregated files used by the submitted manuscript."""
        return self.data_dir / "legacy"

    @property
    def raw_dir(self) -> Path:
        """Per-transfer release, fetched by DOI (never redistributed)."""
        return self.data_dir / "raw"

    @property
    def external_dir(self) -> Path:
        return self.data_dir / "external"

    @property
    def interim_dir(self) -> Path:
        return self.data_dir / "interim"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"


@dataclass(frozen=True)
class Window:
    """A closed calendar interval, as ISO dates."""

    start: str
    end: str

    @property
    def label(self) -> str:
        """Value of the ``window`` column for cells measured over this interval."""
        return f"{self.start}/{self.end}"


@dataclass(frozen=True)
class InputFile:
    name: str
    file: str
    sha256: str


@dataclass(frozen=True)
class ModelSettings:
    target_quantiles: tuple[str, ...]
    min_n_fit: int
    sample_weight: str


@dataclass(frozen=True)
class SelectionSettings:
    sla_quantile: str
    cost_objective_quantile: str
    min_n_select: int
    sla_latency_grid_s: tuple[float, ...]


@dataclass(frozen=True)
class BootstrapSettings:
    iterations: int
    ci_level: float


@dataclass(frozen=True)
class ValidationSettings:
    latency_neg_tolerance_s: float
    iqr_abs_tolerance: float


@dataclass(frozen=True)
class DemandSettings:
    metric: str
    aggregate: str
    window: Window


@dataclass(frozen=True)
class TransferSettings:
    """Temporal split of the per-transfer records."""

    train: Window
    test: Window


@dataclass(frozen=True)
class SensitivitySettings:
    min_n_grid: tuple[int, ...]
    sample_weights: tuple[str, ...]


@dataclass(frozen=True)
class ChainSpec:
    """A chain and the settlement domain whose consensus finalises it."""

    name: str
    layer: str
    settlement_domain: str
    rollup_type: str | None = None


@dataclass(frozen=True)
class SettlementClass:
    name: str
    label: str
    finality_wait: str


@dataclass(frozen=True)
class DocumentationRef:
    key: str
    url: str
    accessed: str


@dataclass(frozen=True)
class DeclaredFinality:
    """What a protocol's documentation says it waits for on one source chain."""

    chain: str
    rule: str
    documented: str
    ref: str
    status: str


@dataclass(frozen=True)
class ProtocolSpec:
    stem: str
    display_name: str
    settlement_class: str
    operator: str
    version: str
    architecture: str
    upstream_name: str | None
    declared_finality: Mapping[str, DeclaredFinality]


@dataclass(frozen=True)
class Config:
    """The complete, validated configuration of a run."""

    paths: Paths
    seed: int
    study: Window
    legacy_inputs: Mapping[str, InputFile]
    tail_quantiles: tuple[str, ...]
    model: ModelSettings
    selection: SelectionSettings
    bootstrap: BootstrapSettings
    validation: ValidationSettings
    demand: DemandSettings
    transfers: TransferSettings
    sensitivity: SensitivitySettings
    chains: Mapping[str, ChainSpec]
    gasper: Mapping[str, GasperParams]
    nominal_finality_s: Mapping[str, float]
    consensus_sources: Mapping[str, str]
    settlement_classes: Mapping[str, SettlementClass]
    documentation: Mapping[str, DocumentationRef]
    protocols: Mapping[str, ProtocolSpec]

    # ---- protocols -------------------------------------------------------
    @property
    def protocol_order(self) -> tuple[str, ...]:
        """Protocol stems in canonical order (the order of ``protocols.yaml``)."""
        return tuple(self.protocols)

    @property
    def class_order(self) -> tuple[str, ...]:
        """Settlement classes in canonical order."""
        return tuple(self.settlement_classes)

    @property
    def display_to_stem(self) -> Mapping[str, str]:
        """Display name -> stem, for files that name protocols by display name."""
        return MappingProxyType({p.display_name: p.stem for p in self.protocols.values()})

    def protocol(self, stem: str) -> ProtocolSpec:
        try:
            return self.protocols[stem]
        except KeyError:
            raise KeyError(
                f"Protocol {stem!r} is not declared in configs/protocols.yaml "
                f"(declared: {list(self.protocols)})."
            ) from None

    def settlement_class_of(self, stem: str) -> str:
        return self.protocol(stem).settlement_class

    # ---- chains ----------------------------------------------------------
    def chain(self, name: str) -> ChainSpec:
        try:
            return self.chains[name]
        except KeyError:
            raise KeyError(
                f"Chain {name!r} is not declared in configs/floors.yaml "
                f"(declared: {list(self.chains)}). Declare its layer and settlement "
                f"domain there; a floor is never guessed."
            ) from None

    def direction(self, src: str, dst: str) -> str:
        """Topology direction of the corridor ``src -> dst``, e.g. ``L2->L1``."""
        return schema.direction_label(self.chain(src).layer, self.chain(dst).layer)

    # ---- inputs ----------------------------------------------------------
    def legacy_path(self, name: str) -> Path:
        """Path of one of the legacy input files (``latency``, ``cost``, ...)."""
        try:
            entry = self.legacy_inputs[name]
        except KeyError:
            raise KeyError(
                f"Unknown legacy input {name!r}; expected one of {list(self.legacy_inputs)}."
            ) from None
        return self.paths.legacy_dir / entry.file


# ---------------------------------------------------------------------------
# Strict YAML access
# ---------------------------------------------------------------------------
class _Section:
    """A YAML mapping read key by key; unknown keys are reported by ``finish``."""

    def __init__(self, raw: Any, where: str) -> None:
        if not isinstance(raw, Mapping):
            raise ConfigError(f"{where}: expected a mapping, got {type(raw).__name__}.")
        for key in raw:
            if not isinstance(key, str):
                raise ConfigError(f"{where}: keys must be strings, got {key!r}.")
        self._raw = dict(raw)
        self._where = where
        self._seen: set[str] = set()

    def has(self, key: str) -> bool:
        """Whether ``key`` is present (does not mark it as read)."""
        return key in self._raw

    def _get(self, key: str, default: Any = _MISSING) -> Any:
        self._seen.add(key)
        if key in self._raw:
            return self._raw[key]
        if default is _MISSING:
            raise ConfigError(f"{self._where}: missing required key {key!r}.")
        return default

    def _fail(self, key: str, expected: str, value: Any) -> ConfigError:
        return ConfigError(f"{self._where}.{key}: expected {expected}, got {value!r}.")

    def text(self, key: str, default: Any = _MISSING) -> Any:
        value = self._get(key, default)
        if value is default and default is not _MISSING:
            return value
        if not isinstance(value, str) or not value.strip():
            raise self._fail(key, "a non-empty string", value)
        return value.strip()

    def integer(self, key: str) -> int:
        value = self._get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise self._fail(key, "an integer", value)
        return value

    def number(self, key: str) -> float:
        value = self._get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise self._fail(key, "a finite number", value)
        return float(value)

    def _list(self, key: str) -> list[Any]:
        value = self._get(key)
        if not isinstance(value, list) or not value:
            raise self._fail(key, "a non-empty list", value)
        return value

    def texts(self, key: str) -> tuple[str, ...]:
        items = self._list(key)
        if not all(isinstance(v, str) and v.strip() for v in items):
            raise self._fail(key, "a list of non-empty strings", items)
        return tuple(v.strip() for v in items)

    def integers(self, key: str) -> tuple[int, ...]:
        items = self._list(key)
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in items):
            raise self._fail(key, "a list of integers", items)
        return tuple(items)

    def numbers(self, key: str) -> tuple[float, ...]:
        items = self._list(key)
        if not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            for v in items
        ):
            raise self._fail(key, "a list of finite numbers", items)
        return tuple(float(v) for v in items)

    def iso_date(self, key: str) -> str:
        value = self._get(key)
        if isinstance(value, datetime):
            raise self._fail(key, "a calendar date (YYYY-MM-DD)", value)
        if isinstance(value, date):
            return value.isoformat()
        # The pattern is checked first: ``date.fromisoformat`` alone accepts
        # other ISO 8601 forms on recent Python versions.
        if isinstance(value, str) and _DATE_RE.match(value.strip()):
            try:
                return date.fromisoformat(value.strip()).isoformat()
            except ValueError:
                pass
        raise self._fail(key, "a calendar date (YYYY-MM-DD)", value)

    def child(self, key: str) -> _Section:
        return _Section(self._get(key), f"{self._where}.{key}")

    def children(self, key: str) -> dict[str, _Section]:
        """A mapping of named sub-sections, in file order."""
        raw = self._get(key)
        if not isinstance(raw, Mapping) or not raw:
            raise self._fail(key, "a non-empty mapping", raw)
        return {
            str(name): _Section(value, f"{self._where}.{key}.{name}") for name, value in raw.items()
        }

    def finish(self) -> None:
        unknown = sorted(set(self._raw) - self._seen)
        if unknown:
            raise ConfigError(f"{self._where}: unknown key(s) {unknown}.")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _one_of(value: str, allowed: tuple[str, ...], where: str) -> str:
    _require(value in allowed, f"{where}: {value!r} is not one of {list(allowed)}.")
    return value


def _quantile(label: str, where: str) -> str:
    _require(
        label in schema.QUANTILE_LEVELS,
        f"{where}: {label!r} is not a quantile label ({sorted(schema.QUANTILE_LEVELS)}).",
    )
    return label


def _name(value: str, where: str) -> str:
    _require(
        bool(_NAME_RE.match(value)),
        f"{where}: {value!r} must be lower-case letters, digits or underscores, "
        f"starting with a letter.",
    )
    return value


def _read_yaml(path: Path) -> _Section:
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        try:
            raw = yaml.safe_load(handle)
        except yaml.YAMLError as exc:
            raise ConfigError(f"{path.name}: invalid YAML ({exc}).") from exc
    section = _Section(raw, path.name)
    version = section.integer("schema_version")
    _require(
        version == SUPPORTED_SCHEMA_VERSION,
        f"{path.name}: schema_version {version} is not supported "
        f"(expected {SUPPORTED_SCHEMA_VERSION}).",
    )
    return section


# ---------------------------------------------------------------------------
# Section parsers
# ---------------------------------------------------------------------------
def _parse_window(section: _Section, where: str) -> Window:
    start = section.iso_date("window_start")
    end = section.iso_date("window_end")
    _require(start <= end, f"{where}: window_start {start} is after window_end {end}.")
    return Window(start=start, end=end)


def _parse_base(section: _Section) -> dict[str, Any]:
    where = "base.yaml"
    seed = section.integer("seed")
    _require(seed >= 0, f"{where}.seed: must be non-negative, got {seed}.")

    study_s = section.child("study")
    study = _parse_window(study_s, f"{where}.study")
    study_s.finish()

    # -- legacy inputs -------------------------------------------------------
    legacy: dict[str, InputFile] = {}
    legacy_sections = section.children("legacy_inputs")
    _require(
        set(legacy_sections) == set(LEGACY_INPUT_NAMES),
        f"{where}.legacy_inputs: expected exactly {list(LEGACY_INPUT_NAMES)}, "
        f"got {list(legacy_sections)}.",
    )
    for name in LEGACY_INPUT_NAMES:
        s = legacy_sections[name]
        file = s.text("file")
        _require(
            Path(file).name == file,
            f"{where}.legacy_inputs.{name}.file: must be a bare file name, got {file!r}.",
        )
        digest = s.text("sha256").lower()
        _require(
            bool(_SHA256_RE.match(digest)),
            f"{where}.legacy_inputs.{name}.sha256: not a SHA-256 hex digest.",
        )
        s.finish()
        legacy[name] = InputFile(name=name, file=file, sha256=digest)

    # -- quantiles -----------------------------------------------------------
    tail = section.texts("tail_quantiles")
    for label in tail:
        _quantile(label, f"{where}.tail_quantiles")
        _require(
            label not in schema.BASE_QUANTILES,
            f"{where}.tail_quantiles: {label!r} is a base quantile, present in every cell table.",
        )
    _require(len(set(tail)) == len(tail), f"{where}.tail_quantiles: duplicate labels.")
    known = schema.BASE_QUANTILES + tail

    def known_quantile(label: str, key: str) -> str:
        _quantile(label, key)
        _require(
            label in known,
            f"{key}: {label!r} is neither a base quantile nor listed in tail_quantiles.",
        )
        return label

    # -- model ---------------------------------------------------------------
    model_s = section.child("model")
    targets = model_s.texts("target_quantiles")
    for label in targets:
        known_quantile(label, f"{where}.model.target_quantiles")
    _require(len(set(targets)) == len(targets), f"{where}.model.target_quantiles: duplicates.")
    min_n_fit = model_s.integer("min_n_fit")
    _require(min_n_fit >= 1, f"{where}.model.min_n_fit: must be >= 1.")
    weight = _one_of(
        model_s.text("sample_weight"), SAMPLE_WEIGHT_SCHEMES, f"{where}.model.sample_weight"
    )
    model_s.finish()

    # -- selection -----------------------------------------------------------
    sel_s = section.child("selection")
    sla_quantile = known_quantile(sel_s.text("sla_quantile"), f"{where}.selection.sla_quantile")
    cost_quantile = known_quantile(
        sel_s.text("cost_objective_quantile"), f"{where}.selection.cost_objective_quantile"
    )
    min_n_select = sel_s.integer("min_n_select")
    _require(min_n_select >= 1, f"{where}.selection.min_n_select: must be >= 1.")
    grid = sel_s.numbers("sla_latency_grid_s")
    _require(
        all(t > 0 for t in grid) and all(a < b for a, b in zip(grid, grid[1:], strict=False)),
        f"{where}.selection.sla_latency_grid_s: must be positive and strictly increasing.",
    )
    sel_s.finish()

    # -- bootstrap -----------------------------------------------------------
    boot_s = section.child("bootstrap")
    iterations = boot_s.integer("iterations")
    _require(iterations >= 0, f"{where}.bootstrap.iterations: must be >= 0.")
    ci_level = boot_s.number("ci_level")
    _require(0.0 < ci_level < 1.0, f"{where}.bootstrap.ci_level: must lie in (0, 1).")
    boot_s.finish()

    # -- validation ----------------------------------------------------------
    val_s = section.child("validation")
    neg_tol = val_s.number("latency_neg_tolerance_s")
    _require(neg_tol >= 0, f"{where}.validation.latency_neg_tolerance_s: must be >= 0.")
    iqr_tol = val_s.number("iqr_abs_tolerance")
    _require(iqr_tol >= 0, f"{where}.validation.iqr_abs_tolerance: must be >= 0.")
    val_s.finish()

    # -- demand --------------------------------------------------------------
    dem_s = section.child("demand")
    metric = dem_s.text("metric")
    aggregate = _one_of(dem_s.text("aggregate"), DEMAND_AGGREGATES, f"{where}.demand.aggregate")
    demand_window = _parse_window(dem_s, f"{where}.demand")
    dem_s.finish()

    # -- transfers -----------------------------------------------------------
    tr_s = section.child("transfers")
    split = {}
    for part in ("train", "test"):
        part_s = tr_s.child(part)
        split[part] = _parse_window(part_s, f"{where}.transfers.{part}")
        part_s.finish()
        _require(
            study.start <= split[part].start and split[part].end <= study.end,
            f"{where}.transfers.{part}: must lie within the study window {study.label}.",
        )
    tr_s.finish()
    _require(
        split["train"].end < split["test"].start,
        f"{where}.transfers: train must end before test starts.",
    )

    # -- sensitivity ---------------------------------------------------------
    sens_s = section.child("sensitivity")
    min_n_grid = sens_s.integers("min_n_grid")
    _require(
        all(n >= 1 for n in min_n_grid)
        and all(a < b for a, b in zip(min_n_grid, min_n_grid[1:], strict=False)),
        f"{where}.sensitivity.min_n_grid: must be >= 1 and strictly increasing.",
    )
    weights = sens_s.texts("sample_weights")
    for scheme in weights:
        _one_of(scheme, SAMPLE_WEIGHT_SCHEMES, f"{where}.sensitivity.sample_weights")
    _require(len(set(weights)) == len(weights), f"{where}.sensitivity.sample_weights: duplicates.")
    sens_s.finish()

    section.finish()
    return {
        "seed": seed,
        "study": study,
        "legacy_inputs": MappingProxyType(legacy),
        "tail_quantiles": tail,
        "model": ModelSettings(targets, min_n_fit, weight),
        "selection": SelectionSettings(sla_quantile, cost_quantile, min_n_select, grid),
        "bootstrap": BootstrapSettings(iterations, ci_level),
        "validation": ValidationSettings(neg_tol, iqr_tol),
        "demand": DemandSettings(metric, aggregate, demand_window),
        "transfers": TransferSettings(split["train"], split["test"]),
        "sensitivity": SensitivitySettings(min_n_grid, weights),
    }


def _parse_floors(section: _Section) -> dict[str, Any]:
    where = "floors.yaml"
    consensus = section.child("consensus")

    gasper: dict[str, GasperParams] = {}
    sources: dict[str, str] = {}
    for name, s in consensus.children("gasper").items():
        _name(name, f"{where}.consensus.gasper")
        slot = s.number("slot_seconds")
        slots = s.integer("slots_per_epoch")
        epochs = s.integer("finality_epochs")
        genesis = s.integer("genesis_time") if s.has("genesis_time") else None
        sources[name] = s.text("source")
        s.finish()
        try:
            gasper[name] = GasperParams(slot, slots, epochs, genesis)
        except ValueError as exc:
            raise ConfigError(f"{where}.consensus.gasper.{name}: {exc}") from exc

    nominal: dict[str, float] = {}
    for name, s in consensus.children("nominal").items():
        _name(name, f"{where}.consensus.nominal")
        _require(
            name not in gasper,
            f"{where}.consensus: {name!r} is declared under both gasper and nominal.",
        )
        seconds = s.number("finality_seconds")
        _require(seconds > 0, f"{where}.consensus.nominal.{name}.finality_seconds: must be > 0.")
        sources[name] = s.text("source")
        s.finish()
        nominal[name] = seconds
    consensus.finish()

    chains: dict[str, ChainSpec] = {}
    for name, s in section.children("chains").items():
        _name(name, f"{where}.chains")
        layer = _one_of(s.text("layer"), schema.LAYERS, f"{where}.chains.{name}.layer")
        domain = s.text("settlement_domain")
        rollup = s.text("rollup_type", default=None)
        s.finish()
        chains[name] = ChainSpec(name, layer, domain, rollup)

    domains = set(gasper) | set(nominal)
    for name, spec in chains.items():
        here = f"{where}.chains.{name}"
        _require(
            spec.settlement_domain in chains,
            f"{here}.settlement_domain: {spec.settlement_domain!r} is not a declared chain.",
        )
        _require(
            spec.settlement_domain in domains,
            f"{here}.settlement_domain: no consensus constants declared for "
            f"{spec.settlement_domain!r}.",
        )
        if spec.layer == "L1":
            _require(
                spec.settlement_domain == name,
                f"{here}: an L1 is its own settlement domain.",
            )
            _require(spec.rollup_type is None, f"{here}: rollup_type applies to L2 chains only.")
        else:
            _require(
                spec.settlement_domain != name and chains[spec.settlement_domain].layer == "L1",
                f"{here}: an L2 must settle to a declared L1.",
            )
            _require(spec.rollup_type is not None, f"{here}: an L2 must declare rollup_type.")
            _one_of(spec.rollup_type, ROLLUP_TYPES, f"{here}.rollup_type")
    for name in sorted(domains):
        _require(
            name in chains and chains[name].layer == "L1",
            f"{where}.consensus: {name!r} has consensus constants but is not a declared L1 chain.",
        )

    section.finish()
    return {
        "chains": MappingProxyType(chains),
        "gasper": MappingProxyType(gasper),
        "nominal_finality_s": MappingProxyType(nominal),
        "consensus_sources": MappingProxyType(sources),
    }


def _parse_protocols(section: _Section, chains: Mapping[str, ChainSpec]) -> dict[str, Any]:
    where = "protocols.yaml"

    classes: dict[str, SettlementClass] = {}
    for name, s in section.children("settlement_classes").items():
        _name(name, f"{where}.settlement_classes")
        classes[name] = SettlementClass(name, s.text("label"), s.text("finality_wait"))
        s.finish()

    documentation: dict[str, DocumentationRef] = {}
    for key, s in section.children("documentation").items():
        _name(key, f"{where}.documentation")
        url = s.text("url")
        _require(
            url.startswith(("https://", "http://")),
            f"{where}.documentation.{key}.url: must be an http(s) URL.",
        )
        documentation[key] = DocumentationRef(key, url, s.iso_date("accessed"))
        s.finish()

    protocols: dict[str, ProtocolSpec] = {}
    for stem, s in section.children("protocols").items():
        here = f"{where}.protocols.{stem}"
        _name(stem, f"{where}.protocols")
        display = s.text("display_name")
        klass = s.text("settlement_class")
        _require(
            klass in classes,
            f"{here}.settlement_class: {klass!r} is not one of {list(classes)}.",
        )
        operator = s.text("operator")
        version = s.text("version")
        architecture = s.text("architecture")
        upstream = s.text("upstream_name", default=None)

        declared: dict[str, DeclaredFinality] = {}
        if s.has("declared_finality"):
            for chain, d in s.children("declared_finality").items():
                there = f"{here}.declared_finality.{chain}"
                _require(chain in chains, f"{there}: {chain!r} is not a declared chain.")
                rule = _one_of(d.text("rule"), FINALITY_RULES, f"{there}.rule")
                documented = d.text("documented")
                ref = d.text("ref")
                _require(
                    ref in documentation,
                    f"{there}.ref: {ref!r} is not listed under documentation.",
                )
                status = _one_of(d.text("status"), POLICY_STATUSES, f"{there}.status")
                d.finish()
                declared[chain] = DeclaredFinality(chain, rule, documented, ref, status)
        s.finish()
        protocols[stem] = ProtocolSpec(
            stem=stem,
            display_name=display,
            settlement_class=klass,
            operator=operator,
            version=version,
            architecture=architecture,
            upstream_name=upstream,
            declared_finality=MappingProxyType(declared),
        )

    displays = [p.display_name for p in protocols.values()]
    _require(
        len(set(displays)) == len(displays),
        f"{where}.protocols: display names must be unique, got {displays}.",
    )
    unused = sorted(set(classes) - {p.settlement_class for p in protocols.values()})
    _require(not unused, f"{where}.settlement_classes: no protocol belongs to {unused}.")

    section.finish()
    return {
        "settlement_classes": MappingProxyType(classes),
        "documentation": MappingProxyType(documentation),
        "protocols": MappingProxyType(protocols),
    }


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------
def resolve_root(root: str | Path | None = None) -> Path:
    """Locate the repository root, i.e. the directory that contains ``configs/``.

    Resolution order: the ``root`` argument; the ``XBRIDGE_QOS_ROOT``
    environment variable; the source tree this file lives in; the current
    working directory. The first two are taken as given and must contain
    ``configs/``; the last two are tried in turn. Failing all, the function
    raises rather than fall back to a guess.
    """
    explicit = root if root is not None else os.environ.get(ROOT_ENV_VAR)
    if explicit:
        candidate = Path(explicit).expanduser().resolve()
        if not (candidate / "configs").is_dir():
            raise ConfigError(f"No configs/ directory under the given root: {candidate}")
        return candidate

    source_tree = Path(__file__).resolve().parents[2]
    for candidate in (source_tree, Path.cwd().resolve()):
        if (candidate / "configs").is_dir():
            return candidate
    raise ConfigError(
        "Cannot locate the repository root (a directory containing configs/). "
        f"Run from the repository, or set {ROOT_ENV_VAR}."
    )


def load_config(root: str | Path | None = None, config_dir: str | Path | None = None) -> Config:
    """Parse and validate ``configs/*.yaml`` into an immutable :class:`Config`.

    Parameters
    ----------
    root:
        Repository root; resolved by :func:`resolve_root` when omitted.
    config_dir:
        Directory holding the three YAML files; ``<root>/configs`` when omitted.
        Overriding it lets a test or a sensitivity run use modified settings
        while reading data from the same repository.
    """
    root_path = resolve_root(root)
    cfg_dir = Path(config_dir).expanduser().resolve() if config_dir else root_path / "configs"

    floors = _parse_floors(_read_yaml(cfg_dir / "floors.yaml"))
    protocols = _parse_protocols(_read_yaml(cfg_dir / "protocols.yaml"), floors["chains"])
    base = _parse_base(_read_yaml(cfg_dir / "base.yaml"))

    return Config(paths=Paths(root=root_path, config_dir=cfg_dir), **base, **floors, **protocols)
