"""Simulation-only multi-UPS surge, battery-runtime, and dual-circuit rack rebalancer.

``plan_rebalance`` proposes which power cords to move between UPS units so that a rack
survives every load bursting to peak at once. It is deterministic arithmetic over explicit
inputs: it reads no clock, opens no socket, and never talks to a UPS, PDU, or host.

Every hard check is made at simultaneous peak draw, in integer microwatts, so results do not
depend on floating-point summation order:

- UPS output ``<= rated_watts * max_utilization``.
- Peukert runtime at idle and at surge ``>= min_runtime_sec``. At surge the blind telemetry
  window (``polling_lag_sec``) must also fit on the battery before that floor is reached.
- Circuit draw ``<= breaker_amps * nec_continuous_factor * min(nominal, measured voltage)``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import MISSING, asdict, dataclass, fields
from enum import StrEnum
from typing import Any, Final

from grid.model import GridValueError, require_finite

DEFAULT_MAX_TELEMETRY_AGE_SEC: Final[float] = 120.0
DEFAULT_NODE_BUDGET: Final[int] = 200_000
MAX_FUTURE_SKEW_SEC: Final[float] = 5.0
MAX_MOVABLE_LOADS: Final[int] = 256

_MICROWATTS: Final[int] = 1_000_000
_UNLIMITED_W: Final[float] = 1e12
_UNLIMITED_UW: Final[int] = 10**18
_MAX_WATTS: Final[float] = 1e7
_MAX_SECONDS: Final[float] = 1e7
_ORDERING_STATE_BUDGET: Final[int] = 2_000
# Lead-acid Wh ratings are quoted at the 20-hour discharge rate.
_RATED_DISCHARGE_HOURS: Final[float] = 20.0


class MoveMode(StrEnum):
    """How a load can be re-fed, from least to most disruptive."""

    LIVE_REDUNDANT_PSU = "live_redundant_psu"
    COLD_DRAIN = "cold_drain"
    COORDINATED_RING_DRAIN = "coordinated_ring_drain"


class ConstraintKind(StrEnum):
    """Constraint families reported in violations and bottlenecks."""

    CIRCUIT_CEILING = "circuit_ceiling"
    UPS_RATED_CEILING = "ups_rated_ceiling"
    BATTERY_RUNTIME_FLOOR = "battery_runtime_floor"
    SURGE_LAG_FLOOR = "surge_lag_floor"
    REDUNDANT_PSU_COLOCATED = "redundant_psu_colocated"


class RebalanceStatus(StrEnum):
    """What the solver established about the returned plan."""

    OPTIMAL = "optimal"
    FEASIBLE_NOT_PROVEN_OPTIMAL = "feasible_not_proven_optimal"
    INFEASIBLE = "infeasible"
    UNDETERMINED = "undetermined"


def _finite(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    try:
        return require_finite(value, name, min_value=min_value, max_value=max_value)
    except OverflowError as exc:
        raise GridValueError(f"{name} is too large to represent") from exc


def _positive(value: Any, name: str, *, max_value: float) -> float:
    result = _finite(value, name, max_value=max_value)
    if result <= 0.0:
        raise GridValueError(f"{name} must be > 0, got {result}")
    return result


def _identifier(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise GridValueError(f"{name} must be a string, got {type(value).__name__}")
    if not value or value != value.strip() or not value.isprintable():
        raise GridValueError(f"{name} must be a non-empty printable string without outer spaces")
    return value


def _optional_identifier(value: Any, name: str) -> str | None:
    return None if value is None else _identifier(value, name)


def _from_mapping[T](cls: Callable[..., T], raw: Any, label: str) -> T:
    """Build a validated dataclass, rejecting unknown and missing keys."""
    if not isinstance(raw, dict):
        raise GridValueError(f"{label} must be a JSON object")
    specs = fields(cls)  # type: ignore[arg-type]
    unknown = sorted(str(key) for key in raw if key not in {spec.name for spec in specs})
    if unknown:
        raise GridValueError(f"{label}: unknown field(s): {', '.join(unknown)}")
    missing = [spec.name for spec in specs if spec.default is MISSING and spec.name not in raw]
    if missing:
        raise GridValueError(f"{label}: missing required field(s): {', '.join(missing)}")
    try:
        return cls(**raw)
    except GridValueError as exc:
        raise GridValueError(f"{label}: {exc}") from exc


def _to_uw(watts: float) -> int:
    return round(min(watts, _UNLIMITED_W) * _MICROWATTS)


def _to_w(microwatts: int) -> float:
    return microwatts / _MICROWATTS


def _json_number(value: float) -> float | None:
    """Round for output; an unloaded UPS has unbounded runtime, which JSON cannot express."""
    return round(value, 3) if math.isfinite(value) else None


@dataclass(frozen=True, slots=True)
class CircuitSpec:
    """Branch circuit with a continuous-load ceiling that derates under voltage sag."""

    circuit_id: str
    breaker_amps: float
    nominal_voltage_v: float
    nec_continuous_factor: float = 0.80
    measured_voltage_v: float | None = None

    def __post_init__(self) -> None:
        put = object.__setattr__
        _identifier(self.circuit_id, "circuit_id")
        put(self, "breaker_amps", _positive(self.breaker_amps, "breaker_amps", max_value=1e4))
        put(
            self,
            "nominal_voltage_v",
            _positive(self.nominal_voltage_v, "nominal_voltage_v", max_value=1e3),
        )
        put(
            self,
            "nec_continuous_factor",
            _positive(self.nec_continuous_factor, "nec_continuous_factor", max_value=1.0),
        )
        if self.measured_voltage_v is not None:
            put(
                self,
                "measured_voltage_v",
                _positive(self.measured_voltage_v, "measured_voltage_v", max_value=1e3),
            )
        if self.continuous_limit_w < 1.0:
            raise GridValueError(f"circuit {self.circuit_id!r}: continuous limit is below 1 W")

    @property
    def effective_voltage_v(self) -> float:
        """Voltage used for the ceiling; a high reading never raises it above nominal."""
        if self.measured_voltage_v is None:
            return self.nominal_voltage_v
        return min(self.nominal_voltage_v, self.measured_voltage_v)

    @property
    def continuous_limit_w(self) -> float:
        """Continuous watts permitted at the effective voltage."""
        return self.breaker_amps * self.nec_continuous_factor * self.effective_voltage_v


@dataclass(frozen=True, slots=True)
class UpsUnit:
    """UPS rating and battery model.

    Supply a measured ``ref_load_w``/``ref_runtime_sec`` point, ``battery_capacity_wh``, or
    both. The measured point defines the Peukert curve when present. Capacity alone is read as
    a 20-hour rating; whenever capacity is given, runtime never exceeds ``capacity / load``.
    """

    ups_id: str
    circuit_id: str
    rated_watts: float
    max_utilization: float = 0.80
    min_runtime_sec: float = 300.0
    battery_capacity_wh: float | None = None
    ref_load_w: float | None = None
    ref_runtime_sec: float | None = None
    peukert_k: float = 1.15
    polling_lag_sec: float = 15.0
    fixed_overhead_w: float = 0.0

    def __post_init__(self) -> None:
        put = object.__setattr__
        _identifier(self.ups_id, "ups_id")
        _identifier(self.circuit_id, "circuit_id")
        for name, low, high in (
            ("rated_watts", 1.0, _MAX_WATTS),
            ("min_runtime_sec", 0.0, _MAX_SECONDS),
            ("peukert_k", 1.0, 2.0),
            ("polling_lag_sec", 0.0, _MAX_SECONDS),
            ("fixed_overhead_w", 0.0, _MAX_WATTS),
        ):
            put(self, name, _finite(getattr(self, name), name, min_value=low, max_value=high))
        put(
            self,
            "max_utilization",
            _positive(self.max_utilization, "max_utilization", max_value=1.0),
        )
        for name, high in (
            ("battery_capacity_wh", _MAX_WATTS),
            ("ref_load_w", _MAX_WATTS),
            ("ref_runtime_sec", _MAX_SECONDS),
        ):
            if getattr(self, name) is not None:
                put(self, name, _positive(getattr(self, name), name, max_value=high))
        if (self.ref_load_w is None) != (self.ref_runtime_sec is None):
            raise GridValueError(
                f"UPS {self.ups_id!r}: ref_load_w and ref_runtime_sec must be given together"
            )
        ref_load, ref_runtime = self._reference_point()
        capacity = self.battery_capacity_wh
        if capacity is not None and ref_load * ref_runtime / 3600.0 > capacity * (1.0 + 1e-9):
            raise GridValueError(
                f"UPS {self.ups_id!r}: reference runtime needs more energy than battery_capacity_wh"
            )

    def _reference_point(self) -> tuple[float, float]:
        if self.ref_load_w is not None and self.ref_runtime_sec is not None:
            return self.ref_load_w, self.ref_runtime_sec
        if self.battery_capacity_wh is None:
            raise GridValueError(
                f"UPS {self.ups_id!r}: battery_capacity_wh or ref_load_w/ref_runtime_sec is "
                "required to bound runtime"
            )
        return self.battery_capacity_wh / _RATED_DISCHARGE_HOURS, _RATED_DISCHARGE_HOURS * 3600.0

    @property
    def usable_watts(self) -> float:
        """Output ceiling; never above ``rated_watts`` because ``max_utilization <= 1``."""
        return self.rated_watts * self.max_utilization

    def runtime_sec(self, load_w: float) -> float:
        """Projected runtime ``ref_rt * (ref_P / P) ** peukert_k``; infinite at zero load."""
        load = _finite(load_w, "load_w", min_value=0.0)
        if load == 0.0:
            return math.inf
        ref_load, ref_runtime = self._reference_point()
        try:
            runtime: float = ref_runtime * (ref_load / load) ** self.peukert_k
        except OverflowError:
            runtime = math.inf
        if self.battery_capacity_wh is not None:
            runtime = min(runtime, self.battery_capacity_wh * 3600.0 / load)
        return runtime

    def max_load_for_runtime(self, runtime_sec: float) -> float:
        """Largest load that still runs for ``runtime_sec``; infinite when no time is needed."""
        target = _finite(runtime_sec, "runtime_sec", min_value=0.0)
        if target == 0.0:
            return math.inf
        ref_load, ref_runtime = self._reference_point()
        try:
            load: float = ref_load * (ref_runtime / target) ** (1.0 / self.peukert_k)
        except OverflowError:
            load = math.inf
        if self.battery_capacity_wh is not None:
            load = min(load, self.battery_capacity_wh * 3600.0 / target)
        return load


@dataclass(frozen=True, slots=True)
class MovableLoad:
    """One power cord. Two cords sharing ``redundant_psu_pair_id`` feed the same host."""

    load_id: str
    current_ups_id: str
    idle_watts: float
    peak_watts: float
    redundant_psu_pair_id: str | None = None
    ring_group: str | None = None
    movable: bool = True

    def __post_init__(self) -> None:
        put = object.__setattr__
        _identifier(self.load_id, "load_id")
        _identifier(self.current_ups_id, "current_ups_id")
        _optional_identifier(self.redundant_psu_pair_id, "redundant_psu_pair_id")
        _optional_identifier(self.ring_group, "ring_group")
        for name in ("idle_watts", "peak_watts"):
            put(self, name, _finite(getattr(self, name), name, min_value=0.0, max_value=_MAX_WATTS))
        if self.peak_watts < self.idle_watts:
            raise GridValueError(f"load {self.load_id!r}: peak_watts must be >= idle_watts")
        if not isinstance(self.movable, bool):
            raise GridValueError(f"movable must be a boolean, got {type(self.movable).__name__}")

    @property
    def move_mode(self) -> MoveMode:
        """A redundant cord moves live; the host stays up on its other PSU."""
        if self.redundant_psu_pair_id is not None:
            return MoveMode.LIVE_REDUNDANT_PSU
        if self.ring_group is not None:
            return MoveMode.COORDINATED_RING_DRAIN
        return MoveMode.COLD_DRAIN


@dataclass(frozen=True, slots=True)
class RackTopology:
    """Validated solver input as stored in a topology JSON file."""

    topology_id: str
    circuits: tuple[CircuitSpec, ...]
    ups_units: tuple[UpsUnit, ...]
    loads: tuple[MovableLoad, ...]
    captured_at_epoch: float | None = None
    max_telemetry_age_sec: float = DEFAULT_MAX_TELEMETRY_AGE_SEC

    def __post_init__(self) -> None:
        put = object.__setattr__
        _identifier(self.topology_id, "topology_id")
        for name in ("circuits", "ups_units", "loads"):
            put(self, name, tuple(getattr(self, name)))
        if self.captured_at_epoch is not None:
            put(
                self,
                "captured_at_epoch",
                _finite(self.captured_at_epoch, "captured_at_epoch", min_value=0.0),
            )
        put(
            self,
            "max_telemetry_age_sec",
            _finite(self.max_telemetry_age_sec, "max_telemetry_age_sec", min_value=0.0),
        )
        _validate_references(self.circuits, self.ups_units, self.loads)

    @classmethod
    def from_dict(cls, raw: Any) -> RackTopology:
        """Parse a decoded JSON object, rejecting unknown or missing fields."""
        if not isinstance(raw, dict):
            raise GridValueError("topology must be a JSON object")
        parsed = dict(raw)
        builders: tuple[tuple[str, Callable[..., Any]], ...] = (
            ("circuits", CircuitSpec),
            ("ups_units", UpsUnit),
            ("loads", MovableLoad),
        )
        for key, item_cls in builders:
            if key not in parsed:
                continue
            if not isinstance(parsed[key], list):
                raise GridValueError(f"topology.{key} must be a JSON array")
            parsed[key] = tuple(
                _from_mapping(item_cls, item, f"{key}[{idx}]")
                for idx, item in enumerate(parsed[key])
            )
        return _from_mapping(cls, parsed, "topology")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in ("circuits", "ups_units", "loads"):
            payload[key] = list(payload[key])
        return payload

    def telemetry_age_sec(self, now_epoch: float) -> float | None:
        """Age of the captured readings, or None for an undated planning document."""
        if self.captured_at_epoch is None:
            return None
        return _finite(now_epoch, "now_epoch", min_value=0.0) - self.captured_at_epoch


@dataclass(frozen=True, slots=True)
class ConstraintViolation:
    """One breached constraint. ``unit`` is ``W``, ``s``, or ``cords``."""

    kind: ConstraintKind
    entity_id: str
    observed: float
    limit: float
    unit: str
    hard: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "entity_id": self.entity_id,
            "observed": _json_number(self.observed),
            "limit": _json_number(self.limit),
            "unit": self.unit,
            "hard": self.hard,
        }


@dataclass(frozen=True, slots=True)
class Bottleneck:
    """A constraint family whose relaxation, with any ``joint_with``, restores feasibility.

    ``demand_w`` above ``limit_w`` means the rack is short of that resource outright. Otherwise
    capacity exists but pinned loads or load sizes prevent using it. ``witnesses`` are the
    breaches left in the fewest-moves placement found once the family is relaxed.
    """

    constraint: ConstraintKind
    joint_with: tuple[ConstraintKind, ...]
    demand_w: float
    limit_w: float
    witnesses: tuple[ConstraintViolation, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "constraint": self.constraint.value,
            "joint_with": [kind.value for kind in self.joint_with],
            "demand_w": _json_number(self.demand_w),
            "limit_w": _json_number(self.limit_w),
            "witnesses": [item.to_dict() for item in self.witnesses],
        }


@dataclass(frozen=True, slots=True)
class MoveAction:
    """One step of the ordered plan. ``coordinate_with`` lists the load's other ring members."""

    step: int
    load_id: str
    from_ups_id: str
    to_ups_id: str
    move_mode: MoveMode
    ring_group: str | None = None
    coordinate_with: tuple[str, ...] = ()
    transient_safe: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "load_id": self.load_id,
            "from_ups_id": self.from_ups_id,
            "to_ups_id": self.to_ups_id,
            "move_mode": self.move_mode.value,
            "ring_group": self.ring_group,
            "coordinate_with": list(self.coordinate_with),
            "transient_safe": self.transient_safe,
        }


@dataclass(frozen=True, slots=True)
class UpsLoadState:
    """UPS projection for one placement.

    ``blind_burst_w`` is the step from idle to simultaneous peak that telemetry cannot see for
    ``polling_lag_sec``. The surge-lag margins are what is left after that step: watts to the
    tightest UPS limit, and seconds beyond ``polling_lag_sec + min_runtime_sec``.
    """

    idle_w: float
    peak_w: float
    peak_utilization_pct: float
    runtime_idle_sec: float
    runtime_surge_sec: float
    blind_burst_w: float
    surge_lag_margin_w: float
    surge_lag_margin_sec: float

    def to_dict(self) -> dict[str, Any]:
        return {spec.name: _json_number(getattr(self, spec.name)) for spec in fields(self)}


@dataclass(frozen=True, slots=True)
class CircuitLoadState:
    """Circuit projection for one placement; percentages are of the derated NEC limit."""

    idle_w: float
    peak_w: float
    idle_utilization_pct: float
    peak_utilization_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {spec.name: _json_number(getattr(self, spec.name)) for spec in fields(self)}


@dataclass(frozen=True, slots=True)
class UpsProjection:
    """Before/after view of one UPS."""

    ups_id: str
    circuit_id: str
    usable_watts: float
    before: UpsLoadState
    after: UpsLoadState

    def to_dict(self) -> dict[str, Any]:
        return {
            "ups_id": self.ups_id,
            "circuit_id": self.circuit_id,
            "usable_watts": _json_number(self.usable_watts),
            "before": self.before.to_dict(),
            "after": self.after.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class CircuitProjection:
    """Before/after view of one branch circuit."""

    circuit_id: str
    effective_voltage_v: float
    continuous_limit_w: float
    before: CircuitLoadState
    after: CircuitLoadState

    def to_dict(self) -> dict[str, Any]:
        return {
            "circuit_id": self.circuit_id,
            "effective_voltage_v": _json_number(self.effective_voltage_v),
            "continuous_limit_w": _json_number(self.continuous_limit_w),
            "before": self.before.to_dict(),
            "after": self.after.to_dict(),
        }


@dataclass(frozen=True, slots=True, order=True)
class RebalanceObjective:
    """Lexicographic objective: earlier fields dominate, and lower is better."""

    colocated_pairs: int
    move_count: int
    disruptive_moves: int
    max_ups_utilization: float
    max_circuit_utilization: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "colocated_pairs": self.colocated_pairs,
            "move_count": self.move_count,
            "disruptive_moves": self.disruptive_moves,
            "max_ups_utilization": round(self.max_ups_utilization, 6),
            "max_circuit_utilization": round(self.max_circuit_utilization, 6),
        }


@dataclass(frozen=True, slots=True)
class RebalancePlan:
    """Solver result. When ``feasible`` is False there are no moves and after equals before."""

    feasible: bool
    status: RebalanceStatus
    moves: tuple[MoveAction, ...]
    ups: tuple[UpsProjection, ...]
    circuits: tuple[CircuitProjection, ...]
    violations_before: tuple[ConstraintViolation, ...]
    violations_after: tuple[ConstraintViolation, ...]
    bottlenecks: tuple[Bottleneck, ...]
    warnings: tuple[str, ...]
    objective_score: RebalanceObjective | None
    nodes_explored: int

    def to_dict(self) -> dict[str, Any]:
        score = self.objective_score
        return {
            "feasible": self.feasible,
            "status": self.status.value,
            "moves": [item.to_dict() for item in self.moves],
            "ups": [item.to_dict() for item in self.ups],
            "circuits": [item.to_dict() for item in self.circuits],
            "violations_before": [item.to_dict() for item in self.violations_before],
            "violations_after": [item.to_dict() for item in self.violations_after],
            "bottlenecks": [item.to_dict() for item in self.bottlenecks],
            "warnings": list(self.warnings),
            "objective_score": None if score is None else score.to_dict(),
            "nodes_explored": self.nodes_explored,
        }


def _reject_duplicates(ids: Iterable[str], label: str) -> None:
    seen: set[str] = set()
    for item in ids:
        if item in seen:
            raise GridValueError(f"duplicate {label}: {item!r}")
        seen.add(item)


def _validate_references(
    circuits: Sequence[CircuitSpec],
    ups_units: Sequence[UpsUnit],
    loads: Sequence[MovableLoad],
) -> None:
    for items, item_cls in ((circuits, CircuitSpec), (ups_units, UpsUnit), (loads, MovableLoad)):
        for item in items:
            if not isinstance(item, item_cls):
                raise GridValueError(
                    f"expected {item_cls.__name__} entries, got {type(item).__name__}"
                )
    if not circuits or not ups_units:
        raise GridValueError("at least one circuit and one UPS are required")
    if sum(load.movable for load in loads) > MAX_MOVABLE_LOADS:
        raise GridValueError(f"at most {MAX_MOVABLE_LOADS} movable loads are supported")
    _reject_duplicates((c.circuit_id for c in circuits), "circuit_id")
    _reject_duplicates((u.ups_id for u in ups_units), "ups_id")
    _reject_duplicates((ld.load_id for ld in loads), "load_id")
    circuit_ids = {c.circuit_id for c in circuits}
    ups_ids = {u.ups_id for u in ups_units}
    for unit in ups_units:
        if unit.circuit_id not in circuit_ids:
            raise GridValueError(f"UPS {unit.ups_id!r}: unknown circuit_id {unit.circuit_id!r}")
    pair_sizes: dict[str, int] = {}
    for load in loads:
        if load.current_ups_id not in ups_ids:
            raise GridValueError(
                f"load {load.load_id!r}: unknown current_ups_id {load.current_ups_id!r}"
            )
        if load.redundant_psu_pair_id is not None:
            pair_sizes[load.redundant_psu_pair_id] = (
                pair_sizes.get(load.redundant_psu_pair_id, 0) + 1
            )
    for pair_id, size in sorted(pair_sizes.items()):
        if size != 2:
            raise GridValueError(
                f"redundant_psu_pair_id {pair_id!r} must name exactly 2 loads, found {size}"
            )


class _Rack:
    """Index-based integer-microwatt view of the inputs, independent of input order."""

    def __init__(
        self,
        circuits: Sequence[CircuitSpec],
        ups_units: Sequence[UpsUnit],
        loads: Sequence[MovableLoad],
    ) -> None:
        self.circuits = sorted(circuits, key=lambda c: c.circuit_id)
        self.units = sorted(ups_units, key=lambda u: u.ups_id)
        # Movable loads first, largest first: this is also the branching order.
        self.loads = sorted(loads, key=lambda ld: (not ld.movable, -ld.peak_watts, ld.load_id))
        self.movable_count = sum(ld.movable for ld in loads)

        circuit_index = {c.circuit_id: idx for idx, c in enumerate(self.circuits)}
        ups_index = {u.ups_id: idx for idx, u in enumerate(self.units)}
        self.ups_circuit = [circuit_index[u.circuit_id] for u in self.units]
        self.origin = [ups_index[ld.current_ups_id] for ld in self.loads]
        self.idle = [_to_uw(ld.idle_watts) for ld in self.loads]
        self.peak = [_to_uw(ld.peak_watts) for ld in self.loads]
        self.overhead = [_to_uw(u.fixed_overhead_w) for u in self.units]
        self.rated = [_to_uw(u.rated_watts) for u in self.units]
        self.disruptive = [ld.move_mode != MoveMode.LIVE_REDUNDANT_PSU for ld in self.loads]

        self.circuit_cap = [_to_uw(c.continuous_limit_w) for c in self.circuits]
        self.util_cap = [_to_uw(u.usable_watts) for u in self.units]
        self.floor_cap = [_to_uw(u.max_load_for_runtime(u.min_runtime_sec)) for u in self.units]
        self.surge_cap = [
            _to_uw(u.max_load_for_runtime(u.min_runtime_sec + u.polling_lag_sec))
            for u in self.units
        ]

        by_pair: dict[str, list[int]] = {}
        for idx, load in enumerate(self.loads):
            if load.redundant_psu_pair_id is not None:
                by_pair.setdefault(load.redundant_psu_pair_id, []).append(idx)
        self.pairs = [(name, by_pair[name][0], by_pair[name][1]) for name in sorted(by_pair)]
        self.partner: list[int | None] = [None] * len(self.loads)
        for _, left, right in self.pairs:
            self.partner[left], self.partner[right] = right, left

    def ups_totals(self, placement: Sequence[int], watts: Sequence[int]) -> list[int]:
        totals = list(self.overhead)
        for idx, ups in enumerate(placement):
            totals[ups] += watts[idx]
        return totals

    def circuit_totals(self, ups_totals: Sequence[int]) -> list[int]:
        totals = [0] * len(self.circuits)
        for ups, value in enumerate(ups_totals):
            totals[self.ups_circuit[ups]] += value
        return totals

    def objective(
        self, placement: Sequence[int], ups_peak: Sequence[int], circuit_peak: Sequence[int]
    ) -> RebalanceObjective:
        moved = [idx for idx, ups in enumerate(placement) if ups != self.origin[idx]]
        return RebalanceObjective(
            colocated_pairs=sum(placement[a] == placement[b] for _, a, b in self.pairs),
            move_count=len(moved),
            disruptive_moves=sum(self.disruptive[idx] for idx in moved),
            max_ups_utilization=max(p / r for p, r in zip(ups_peak, self.rated, strict=True)),
            max_circuit_utilization=max(
                p / c for p, c in zip(circuit_peak, self.circuit_cap, strict=True)
            ),
        )

    def violations(self, placement: Sequence[int]) -> tuple[ConstraintViolation, ...]:
        """Check every constraint from scratch, independent of solver bookkeeping."""
        out: list[ConstraintViolation] = []
        idle = self.ups_totals(placement, self.idle)
        peak = self.ups_totals(placement, self.peak)
        for idx, total in enumerate(self.circuit_totals(peak)):
            if total > self.circuit_cap[idx]:
                circuit = self.circuits[idx]
                out.append(
                    ConstraintViolation(
                        ConstraintKind.CIRCUIT_CEILING,
                        circuit.circuit_id,
                        _to_w(total),
                        circuit.continuous_limit_w,
                        "W",
                    )
                )
        for idx, unit in enumerate(self.units):
            worst = max(idle[idx], peak[idx])
            if worst > self.util_cap[idx]:
                out.append(
                    ConstraintViolation(
                        ConstraintKind.UPS_RATED_CEILING,
                        unit.ups_id,
                        _to_w(worst),
                        unit.usable_watts,
                        "W",
                    )
                )
            if worst > self.surge_cap[idx]:
                below_floor = worst > self.floor_cap[idx]
                out.append(
                    ConstraintViolation(
                        ConstraintKind.BATTERY_RUNTIME_FLOOR
                        if below_floor
                        else ConstraintKind.SURGE_LAG_FLOOR,
                        unit.ups_id,
                        unit.runtime_sec(_to_w(worst)),
                        unit.min_runtime_sec + (0.0 if below_floor else unit.polling_lag_sec),
                        "s",
                    )
                )
        for name, left, right in self.pairs:
            if placement[left] == placement[right]:
                out.append(
                    ConstraintViolation(
                        ConstraintKind.REDUNDANT_PSU_COLOCATED, name, 2.0, 1.0, "cords", hard=False
                    )
                )
        return tuple(out)

    def ups_states(self, placement: Sequence[int]) -> list[UpsLoadState]:
        out: list[UpsLoadState] = []
        idle = self.ups_totals(placement, self.idle)
        peak = self.ups_totals(placement, self.peak)
        for idx, unit in enumerate(self.units):
            surge_runtime = unit.runtime_sec(_to_w(peak[idx]))
            out.append(
                UpsLoadState(
                    idle_w=_to_w(idle[idx]),
                    peak_w=_to_w(peak[idx]),
                    peak_utilization_pct=100.0 * peak[idx] / self.rated[idx],
                    runtime_idle_sec=unit.runtime_sec(_to_w(idle[idx])),
                    runtime_surge_sec=surge_runtime,
                    blind_burst_w=_to_w(peak[idx] - idle[idx]),
                    surge_lag_margin_w=_to_w(
                        min(self.util_cap[idx], self.surge_cap[idx]) - peak[idx]
                    ),
                    surge_lag_margin_sec=surge_runtime
                    - unit.polling_lag_sec
                    - unit.min_runtime_sec,
                )
            )
        return out

    def circuit_states(self, placement: Sequence[int]) -> list[CircuitLoadState]:
        idle = self.circuit_totals(self.ups_totals(placement, self.idle))
        peak = self.circuit_totals(self.ups_totals(placement, self.peak))
        return [
            CircuitLoadState(
                idle_w=_to_w(idle[idx]),
                peak_w=_to_w(peak[idx]),
                idle_utilization_pct=100.0 * idle[idx] / cap,
                peak_utilization_pct=100.0 * peak[idx] / cap,
            )
            for idx, cap in enumerate(self.circuit_cap)
        ]


_RELAXABLE: Final[tuple[ConstraintKind, ...]] = (
    ConstraintKind.CIRCUIT_CEILING,
    ConstraintKind.UPS_RATED_CEILING,
    ConstraintKind.BATTERY_RUNTIME_FLOOR,
)


class _Search:
    """Greedy incumbent plus depth-first branch and bound over cord placements.

    Because idle never exceeds peak and runtime falls as load rises, all per-UPS constraints
    collapse into one peak-watt cap. Relaxed constraint families simply drop out of the caps.
    """

    def __init__(
        self, rack: _Rack, node_budget: int, relaxed: frozenset[ConstraintKind] = frozenset()
    ) -> None:
        self.rack = rack
        self.node_budget = node_budget
        self.nodes = 0
        self.exhausted = False
        self.best: RebalanceObjective | None = None
        self.best_placement: tuple[int, ...] | None = None

        unlimited = [_UNLIMITED_UW] * len(rack.units)
        util = unlimited if ConstraintKind.UPS_RATED_CEILING in relaxed else rack.util_cap
        surge = unlimited if ConstraintKind.BATTERY_RUNTIME_FLOOR in relaxed else rack.surge_cap
        self.ups_cap = [min(a, b) for a, b in zip(util, surge, strict=True)]
        self.circuit_cap = (
            [_UNLIMITED_UW] * len(rack.circuits)
            if ConstraintKind.CIRCUIT_CEILING in relaxed
            else rack.circuit_cap
        )
        # Caps a tying solution must respect to beat the incumbent's utilization.
        self.tight_ups_cap = self.ups_cap

        # ``committed`` holds decided loads only; ``projected`` leaves undecided loads in place.
        self.placement = list(rack.origin)
        self.projected = rack.ups_totals(rack.origin, rack.peak)
        self.projected_circuit = rack.circuit_totals(self.projected)
        self.committed = list(self.projected)
        for idx in range(rack.movable_count):
            self.committed[rack.origin[idx]] -= rack.peak[idx]
        self.committed_circuit = rack.circuit_totals(self.committed)
        self.moves = 0
        self.disruptive_moves = 0

        self.undecided_peak = [0] * (rack.movable_count + 1)
        for idx in reversed(range(rack.movable_count)):
            self.undecided_peak[idx] = self.undecided_peak[idx + 1] + rack.peak[idx]
        self.movable_on_ups: list[list[int]] = [[] for _ in rack.units]
        self.movable_on_circuit: list[list[int]] = [[] for _ in rack.circuits]
        for idx in range(rack.movable_count):
            self.movable_on_ups[rack.origin[idx]].append(idx)
            self.movable_on_circuit[rack.ups_circuit[rack.origin[idx]]].append(idx)
        # Swapping two interchangeable loads yields an equal-cost plan, so explore one order.
        self.same_as_previous = [
            idx > 0
            and rack.partner[idx] is None
            and rack.partner[idx - 1] is None
            and rack.peak[idx] == rack.peak[idx - 1]
            and rack.origin[idx] == rack.origin[idx - 1]
            for idx in range(rack.movable_count)
        ]

    def run(self) -> None:
        self._greedy()
        self._branch(0)

    def _record(
        self, placement: Sequence[int], ups_peak: Sequence[int], circuit_peak: Sequence[int]
    ) -> None:
        score = self.rack.objective(placement, ups_peak, circuit_peak)
        if self.best is not None and score >= self.best:
            return
        self.best = score
        self.best_placement = tuple(placement)
        self.tight_ups_cap = [
            min(cap, math.ceil(score.max_ups_utilization * rated) + 1)
            for cap, rated in zip(self.ups_cap, self.rack.rated, strict=True)
        ]

    def _greedy(self) -> None:
        """Take the best single reassignment until none improves, for a starting incumbent."""
        rack = self.rack
        placement = list(rack.origin)
        ups_peak = list(self.projected)
        circuit_peak = list(self.projected_circuit)

        def shift(idx: int, target: int) -> None:
            source, watts = placement[idx], rack.peak[idx]
            ups_peak[source] -= watts
            circuit_peak[rack.ups_circuit[source]] -= watts
            ups_peak[target] += watts
            circuit_peak[rack.ups_circuit[target]] += watts
            placement[idx] = target

        def score() -> tuple[int, RebalanceObjective]:
            over_ups = sum(max(0, p - c) for p, c in zip(ups_peak, self.ups_cap, strict=True))
            over_circuit = sum(
                max(0, p - c) for p, c in zip(circuit_peak, self.circuit_cap, strict=True)
            )
            return over_ups + over_circuit, rack.objective(placement, ups_peak, circuit_peak)

        current = score()
        for _ in range(2 * rack.movable_count):
            choice: tuple[int, int] | None = None
            for idx in range(rack.movable_count):
                source = placement[idx]
                for target in range(len(rack.units)):
                    if target == source:
                        continue
                    shift(idx, target)
                    candidate = score()
                    shift(idx, source)
                    if candidate < current:
                        current, choice = candidate, (idx, target)
            if choice is None:
                break
            shift(*choice)
        if current[0] == 0:
            self._record(placement, ups_peak, circuit_peak)

    def _moves_needed(self, depth: int, ups_cap: Sequence[int]) -> int | None:
        """Lower bound on further moves, or None when no completion can fit."""
        peak = self.rack.peak

        def relief(excess: int, candidates: Sequence[int]) -> int | None:
            count = 0
            for idx in candidates:  # Largest first, so the count is a true minimum.
                if excess <= 0:
                    break
                if idx >= depth:
                    excess -= peak[idx]
                    count += 1
            return count if excess <= 0 else None

        from_ups = 0
        free = [0] * len(self.circuit_cap)
        for ups, cap in enumerate(ups_cap):
            free[self.rack.ups_circuit[ups]] += cap - self.committed[ups]
            if self.projected[ups] > cap:
                needed = relief(self.projected[ups] - cap, self.movable_on_ups[ups])
                if needed is None:
                    return None
                from_ups += needed
        from_circuits = 0
        capacity = 0
        for circuit, cap in enumerate(self.circuit_cap):
            capacity += min(free[circuit], cap - self.committed_circuit[circuit])
            if self.projected_circuit[circuit] > cap:
                needed = relief(
                    self.projected_circuit[circuit] - cap, self.movable_on_circuit[circuit]
                )
                if needed is None:
                    return None
                from_circuits += needed
        if capacity < self.undecided_peak[depth]:
            return None
        return max(from_ups, from_circuits)

    def _colocated(self, depth: int) -> tuple[int, int]:
        """Count pairs certain to share a UPS, and pairs sharing one that can still split."""
        limit = self.rack.movable_count
        certain = splittable = 0
        for _, left, right in self.rack.pairs:
            if self.placement[left] == self.placement[right]:
                if depth <= left < limit or depth <= right < limit:
                    splittable += 1
                else:
                    certain += 1
        return certain, splittable

    def _pruned(self, depth: int) -> bool:
        needed = self._moves_needed(depth, self.ups_cap)
        if needed is None:
            return True
        if self.best is None:
            return False
        certain, splittable = self._colocated(depth)
        if certain == self.best.colocated_pairs:
            # Beating the incumbent now means splitting every remaining pair, one move each.
            needed = max(needed, splittable)
        bound = (certain, self.moves + needed, self.disruptive_moves)
        best = (self.best.colocated_pairs, self.best.move_count, self.best.disruptive_moves)
        if bound != best:
            return bound > best
        tight = self._moves_needed(depth, self.tight_ups_cap)
        return tight is None or self.moves + tight > self.best.move_count

    def _place(self, idx: int, target: int, sign: int) -> None:
        """Commit (+1) or undo (-1) putting load ``idx`` on ``target``."""
        rack = self.rack
        origin, watts = rack.origin[idx], sign * rack.peak[idx]
        self.committed[target] += watts
        self.committed_circuit[rack.ups_circuit[target]] += watts
        if target != origin:
            self.projected[origin] -= watts
            self.projected_circuit[rack.ups_circuit[origin]] -= watts
            self.projected[target] += watts
            self.projected_circuit[rack.ups_circuit[target]] += watts
            self.moves += sign
            self.disruptive_moves += sign * rack.disruptive[idx]
        self.placement[idx] = target if sign > 0 else origin

    def _fits(self) -> bool:
        return all(p <= c for p, c in zip(self.projected, self.ups_cap, strict=True)) and all(
            p <= c for p, c in zip(self.projected_circuit, self.circuit_cap, strict=True)
        )

    def _branch(self, depth: int) -> None:
        if self.nodes >= self.node_budget:
            self.exhausted = True
            return
        self.nodes += 1
        if self._pruned(depth):
            return
        # Leaving every undecided load in place is always a candidate completion.
        if self._fits():
            self._record(self.placement, self.projected, self.projected_circuit)
        if depth == self.rack.movable_count:
            return
        origin = self.rack.origin[depth]
        targets = [origin, *(ups for ups in range(len(self.rack.units)) if ups != origin)]
        for target in targets:
            if self.same_as_previous[depth] and target < self.placement[depth - 1]:
                continue
            self._place(depth, target, 1)
            self._branch(depth + 1)
            self._place(depth, target, -1)
            if self.exhausted:
                return


def _diagnose(rack: _Rack, node_budget: int) -> tuple[tuple[Bottleneck, ...], int, bool]:
    """Find the smallest sets of constraint families whose removal restores feasibility."""
    demand = _to_w(sum(rack.overhead) + sum(rack.peak))
    limits = {
        ConstraintKind.CIRCUIT_CEILING: rack.circuit_cap,
        ConstraintKind.UPS_RATED_CEILING: rack.util_cap,
        ConstraintKind.BATTERY_RUNTIME_FLOOR: rack.surge_cap,
    }
    nodes = 0
    complete = True
    for size in range(1, len(_RELAXABLE) + 1):
        found: list[Bottleneck] = []
        for families in itertools.combinations(_RELAXABLE, size):
            search = _Search(rack, node_budget, frozenset(families))
            search.run()
            nodes += search.nodes
            if search.best_placement is None:
                complete = complete and not search.exhausted
                continue
            remaining = [v for v in rack.violations(search.best_placement) if v.hard]
            for family in families:
                kinds = {family}
                if family == ConstraintKind.BATTERY_RUNTIME_FLOOR:
                    kinds.add(ConstraintKind.SURGE_LAG_FLOOR)
                found.append(
                    Bottleneck(
                        constraint=family,
                        joint_with=tuple(other for other in families if other != family),
                        demand_w=demand,
                        limit_w=math.inf
                        if _UNLIMITED_UW in limits[family]
                        else _to_w(sum(limits[family])),
                        witnesses=tuple(v for v in remaining if v.kind in kinds),
                    )
                )
        if found:
            return tuple(found), nodes, complete
    return (), nodes, complete


def _order_moves(rack: _Rack, final: Sequence[int]) -> list[tuple[int, bool, bool]]:
    """Order moves so each step is safe; returns ``(load, destination_ok, failover_ok)``."""
    mode_rank = {mode: rank for rank, mode in enumerate(MoveMode)}
    moving = sorted(
        (idx for idx in range(rack.movable_count) if final[idx] != rack.origin[idx]),
        key=lambda idx: (mode_rank[rack.loads[idx].move_mode], idx),
    )

    def check(done: frozenset[int], idx: int) -> tuple[bool, bool]:
        placement = [final[k] if k in done else origin for k, origin in enumerate(rack.origin)]
        peaks = rack.ups_totals(placement, rack.peak)
        circuit_peaks = rack.circuit_totals(peaks)
        source, watts = placement[idx], rack.peak[idx]

        def accepts(ups: int, cap: int) -> bool:
            if ups == source:
                return True
            circuit = rack.ups_circuit[ups]
            return peaks[ups] + watts <= cap and (
                circuit == rack.ups_circuit[source]
                or circuit_peaks[circuit] + watts <= rack.circuit_cap[circuit]
            )

        target = final[idx]
        destination_ok = accepts(target, min(rack.util_cap[target], rack.surge_cap[target]))
        partner = rack.partner[idx]
        # While a redundant cord is unplugged its partner briefly carries the whole host.
        failover_ok = partner is None or accepts(placement[partner], rack.rated[placement[partner]])
        return destination_ok, failover_ok

    def search(need_failover: bool) -> list[int] | None:
        stack: list[list[int]] = [[]]
        seen: set[frozenset[int]] = set()
        while stack and len(seen) < _ORDERING_STATE_BUDGET:
            sequence = stack.pop()
            done = frozenset(sequence)
            if done in seen:
                continue
            seen.add(done)
            if len(sequence) == len(moving):
                return sequence
            for idx in reversed(moving):
                if idx in done:
                    continue
                destination_ok, failover_ok = check(done, idx)
                if destination_ok and (failover_ok or not need_failover):
                    stack.append([*sequence, idx])
        return None

    order = search(need_failover=True)
    if order is None:
        order = search(need_failover=False)
    if order is None:
        order = moving
    return [(idx, *check(frozenset(order[:step]), idx)) for step, idx in enumerate(order)]


def _build_moves(rack: _Rack, final: Sequence[int]) -> tuple[list[MoveAction], list[str]]:
    actions: list[MoveAction] = []
    warnings: list[str] = []
    for step, (idx, destination_ok, failover_ok) in enumerate(_order_moves(rack, final), start=1):
        load = rack.loads[idx]
        mode = load.move_mode
        peers: tuple[str, ...] = ()
        if mode == MoveMode.COORDINATED_RING_DRAIN:
            peers = tuple(
                sorted(
                    other.load_id
                    for other in rack.loads
                    if other.ring_group == load.ring_group and other.load_id != load.load_id
                )
            )
        target = rack.units[final[idx]].ups_id
        if not destination_ok:
            warnings.append(
                f"transient_overload: step {step} ({load.load_id}) overloads {target} or its "
                "circuit until later steps finish; shed load before starting"
            )
        if not failover_ok:
            warnings.append(
                f"transient_failover: step {step} ({load.load_id}) shifts the whole host onto its "
                "other PSU, whose UPS or circuit cannot carry it at peak; reduce load first"
            )
        actions.append(
            MoveAction(
                step=step,
                load_id=load.load_id,
                from_ups_id=load.current_ups_id,
                to_ups_id=target,
                move_mode=mode,
                ring_group=load.ring_group,
                coordinate_with=peers,
                transient_safe=destination_ok and failover_ok,
            )
        )
    return actions, warnings


def _freshness_warnings(
    circuits: Sequence[CircuitSpec], telemetry_age_sec: float | None, max_age_sec: float
) -> list[str]:
    max_age = _finite(max_age_sec, "max_telemetry_age_sec", min_value=0.0)
    if telemetry_age_sec is None:
        if any(c.measured_voltage_v is not None for c in circuits):
            return ["undated_voltage: measured_voltage_v has no capture time; freshness unchecked"]
        return []
    age = _finite(telemetry_age_sec, "telemetry_age_sec")
    if age > max_age:
        raise GridValueError(f"telemetry is stale: age {age:.1f} s exceeds {max_age:.1f} s")
    if age < -MAX_FUTURE_SKEW_SEC:
        raise GridValueError(f"telemetry is dated {-age:.1f} s in the future")
    return []


def _project(
    rack: _Rack, final: Sequence[int]
) -> tuple[tuple[UpsProjection, ...], tuple[CircuitProjection, ...]]:
    ups = tuple(
        UpsProjection(unit.ups_id, unit.circuit_id, unit.usable_watts, before, after)
        for unit, before, after in zip(
            rack.units, rack.ups_states(rack.origin), rack.ups_states(final), strict=True
        )
    )
    circuits = tuple(
        CircuitProjection(
            circuit.circuit_id,
            circuit.effective_voltage_v,
            circuit.continuous_limit_w,
            before,
            after,
        )
        for circuit, before, after in zip(
            rack.circuits, rack.circuit_states(rack.origin), rack.circuit_states(final), strict=True
        )
    )
    return ups, circuits


def plan_rebalance(
    circuits: Sequence[CircuitSpec],
    ups_units: Sequence[UpsUnit],
    loads: Sequence[MovableLoad],
    *,
    telemetry_age_sec: float | None = None,
    max_telemetry_age_sec: float = DEFAULT_MAX_TELEMETRY_AGE_SEC,
    node_budget: int = DEFAULT_NODE_BUDGET,
) -> RebalancePlan:
    """Return the best cord placement that satisfies every hard constraint.

    Plans are ranked by :class:`RebalanceObjective`: fewest co-located redundant pairs, fewest
    moves, fewest moves needing downtime, then lowest peak UPS and circuit utilization. Results
    depend only on the inputs, not their order.

    ``node_budget`` bounds each branch-and-bound pass. If it runs out, ``status`` says that the
    plan is not proven optimal, or that feasibility is undetermined (``feasible=False``).

    Raises ``GridValueError`` for malformed input and for telemetry older than
    ``max_telemetry_age_sec`` or dated in the future.
    """
    if isinstance(node_budget, bool) or not isinstance(node_budget, int) or node_budget < 1:
        raise GridValueError("node_budget must be a positive integer")
    _validate_references(circuits, ups_units, loads)
    warnings = _freshness_warnings(circuits, telemetry_age_sec, max_telemetry_age_sec)

    rack = _Rack(circuits, ups_units, loads)
    search = _Search(rack, node_budget)
    search.run()
    nodes = search.nodes
    violations_before = rack.violations(rack.origin)

    if search.best_placement is None:
        bottlenecks: tuple[Bottleneck, ...] = ()
        if search.exhausted:
            status = RebalanceStatus.UNDETERMINED
            warnings.append("search_budget_exhausted: feasibility was neither found nor excluded")
        else:
            status = RebalanceStatus.INFEASIBLE
            bottlenecks, extra_nodes, complete = _diagnose(rack, node_budget)
            nodes += extra_nodes
            if not complete:
                warnings.append("search_budget_exhausted: bottleneck diagnosis may be incomplete")
        ups, circuit_views = _project(rack, rack.origin)
        return RebalancePlan(
            feasible=False,
            status=status,
            moves=(),
            ups=ups,
            circuits=circuit_views,
            violations_before=violations_before,
            violations_after=violations_before,
            bottlenecks=bottlenecks,
            warnings=tuple(warnings),
            objective_score=None,
            nodes_explored=nodes,
        )

    final = search.best_placement
    violations_after = rack.violations(final)
    if any(item.hard for item in violations_after):
        raise GridValueError("internal check failed: solver returned an unsafe placement")
    moves, move_warnings = _build_moves(rack, final)
    warnings.extend(move_warnings)
    warnings.extend(
        f"redundancy_warning: both cords of {item.entity_id} share one UPS; that UPS is a single "
        "point of failure"
        for item in violations_after
    )
    ups, circuit_views = _project(rack, final)
    return RebalancePlan(
        feasible=True,
        status=RebalanceStatus.FEASIBLE_NOT_PROVEN_OPTIMAL
        if search.exhausted
        else RebalanceStatus.OPTIMAL,
        moves=tuple(moves),
        ups=ups,
        circuits=circuit_views,
        violations_before=violations_before,
        violations_after=violations_after,
        bottlenecks=(),
        warnings=tuple(warnings),
        objective_score=search.best,
        nodes_explored=nodes,
    )


__all__ = [
    "DEFAULT_MAX_TELEMETRY_AGE_SEC",
    "DEFAULT_NODE_BUDGET",
    "MAX_FUTURE_SKEW_SEC",
    "MAX_MOVABLE_LOADS",
    "Bottleneck",
    "CircuitLoadState",
    "CircuitProjection",
    "CircuitSpec",
    "ConstraintKind",
    "ConstraintViolation",
    "MovableLoad",
    "MoveAction",
    "MoveMode",
    "RackTopology",
    "RebalanceObjective",
    "RebalancePlan",
    "RebalanceStatus",
    "UpsLoadState",
    "UpsProjection",
    "UpsUnit",
    "plan_rebalance",
]
