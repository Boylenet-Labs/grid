"""Simulation-only RAPL PL1/PL2 transient-surge and circuit-headroom co-optimizer.

This module models heterogeneous compute hosts with rated TDP, uncapped BIOS PL1/PL2
transient burst draw, PSU AC conversion efficiency, monotonic concave V/f throughput
curves, and thermal-throttle ceilings (``T_junction`` knee when package power exceeds
``cooler_dissipation_w``).

It evaluates both steady-state PL1 and simultaneous transient PL2 bursts against:

- Per-UPS continuous (default 80%) and transient surge (default 90%) ceilings as well as
  rated inverter output, explicitly flagging uninstrumented UPS banks as ``UNKNOWN``
  unless bounded by an explicit simulation parameter.
- Branch-circuit NEC 80% continuous limits (e.g., 15 A = 1,440 W; 20 A = 1,920 W at 120 V,
  derated on voltage sag) and breaker trip ceilings (1,800 W / 2,400 W).

Strictly simulation-only: pure standard-library arithmetic over explicit inputs with zero
sysfs/MSR/RAPL writes, zero network calls, and zero live hardware actuation.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import MISSING, asdict, dataclass, field, fields
from decimal import Context, Decimal
from enum import StrEnum
from typing import Any, Final

from grid.model import GridValueError, require_finite

_MICROWATTS: Final[int] = 1_000_000
_DEC_PREC: Final[int] = 80
_MAX_WATTS: Final[float] = 1e7
_MIN_RATED_WATTS: Final[float] = 1.0
_MIN_POWER_W: Final[float] = 1e-3
_MIN_EFFICIENCY: Final[float] = 1e-3
_STRICT_MATCH_TOL_W: Final[float] = 1e-12
_NEAR_LINEAR_EPS: Final[float] = 1e-9
_MAX_AMPS: Final[float] = 1e4
_MAX_VOLTS: Final[float] = 1e3
_MAX_HOSTS: Final[int] = 512
_BISECTION_STEPS: Final[int] = 96
_UPS_PARETO_STATE_LIMIT: Final[int] = 50_000
_CIRCUIT_PARETO_STATE_LIMIT: Final[int] = 100_000


class UpsTelemetryMode(StrEnum):
    """Whether a UPS bank has direct telemetry or is uninstrumented."""

    INSTRUMENTED = "instrumented"
    UNINSTRUMENTED = "uninstrumented"


class HeadroomStatus(StrEnum):
    """Tri-state headroom outcome for a UPS bank or branch circuit."""

    OK = "ok"
    BREACH = "breach"
    UNKNOWN = "unknown"


class RaplViolationKind(StrEnum):
    """Constraint families reported during RAPL envelope audits."""

    THERMAL_THROTTLE_PL1 = "thermal_throttle_pl1"
    THERMAL_THROTTLE_PL2 = "thermal_throttle_pl2"
    UPS_CONTINUOUS_CEILING = "ups_continuous_ceiling"
    UPS_SURGE_CEILING = "ups_surge_ceiling"
    UPS_RATED_OVERLOAD = "ups_rated_overload"
    UPS_TELEMETRY_UNKNOWN = "ups_telemetry_unknown"
    CIRCUIT_NEC_CONTINUOUS_CEILING = "circuit_nec_continuous_ceiling"
    CIRCUIT_NEC_SURGE_CEILING = "circuit_nec_surge_ceiling"
    CIRCUIT_BREAKER_TRIP_CEILING = "circuit_breaker_trip_ceiling"
    CIRCUIT_TELEMETRY_UNKNOWN = "circuit_telemetry_unknown"


class RaplPlanStatus(StrEnum):
    """Outcome established by ``optimize_fleet_rapl_caps``."""

    OPTIMAL = "optimal"
    INFEASIBLE = "infeasible"
    UNKNOWN_TELEMETRY = "unknown_telemetry"


def _finite(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if type(value) not in (int, float):
        raise GridValueError(f"{name} must be an int or float, got {type(value).__name__}")
    try:
        return require_finite(value, name, min_value=min_value, max_value=max_value)
    except OverflowError as exc:
        raise GridValueError(f"{name} is too large to represent") from exc


def _positive(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    result = _finite(value, name, min_value=min_value, max_value=max_value)
    if result <= 0.0:
        raise GridValueError(f"{name} must be > 0, got {result}")
    return result


def _strict_unit_open(value: Any, name: str) -> float:
    result = _finite(value, name)
    if not (0.0 < result < 1.0):
        raise GridValueError(f"{name} must be strictly between 0 and 1, got {result}")
    return result


def _identifier(value: Any, name: str) -> str:
    if type(value) is not str:
        raise GridValueError(f"{name} must be a string, got {type(value).__name__}")
    if not value or value != value.strip() or not value.isprintable():
        raise GridValueError(f"{name} must be a non-empty printable string without outer spaces")
    return value


def _require_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise GridValueError(f"{name} must be a boolean, got {type(value).__name__}")
    return value


def _require_exact_tuple[T](value: Any, item_cls: type[T], label: str) -> tuple[T, ...]:
    """Require an exact built-in tuple whose elements are exact instances of ``item_cls``."""
    if type(value) is not tuple:
        raise GridValueError(f"{label} must be an exact tuple, got {type(value).__name__}")
    for item in value:
        if type(item) is not item_cls:
            raise GridValueError(
                f"{label} entries must be exact {item_cls.__name__}, got {type(item).__name__}"
            )
    return value


def _parse_telemetry_mode(value: Any, ups_id: str) -> UpsTelemetryMode:
    if type(value) is UpsTelemetryMode:
        return value
    if type(value) is str:
        try:
            return UpsTelemetryMode(value)
        except ValueError as exc:
            raise GridValueError(f"UPS {ups_id!r}: invalid telemetry_mode {value!r}") from exc
    raise GridValueError(
        f"UPS {ups_id!r}: telemetry_mode must be UpsTelemetryMode or str, "
        f"got {type(value).__name__}"
    )


def _enforce_simulation_boundary(
    *,
    simulation_only: Any,
    live_actuator_writes: Any,
    live_clearance_granted: Any,
    speculative_credit_w: Any,
) -> None:
    """Fail closed if any simulation-only safety boundary field is tampered with."""
    if simulation_only is not True:
        raise GridValueError(f"simulation_only must be strictly True, got {simulation_only!r}")
    if type(live_actuator_writes) is not int or live_actuator_writes != 0:
        raise GridValueError(
            f"live_actuator_writes must be strictly int 0, got {live_actuator_writes!r}"
        )
    if live_clearance_granted is not False:
        raise GridValueError(
            f"live_clearance_granted must be strictly False, got {live_clearance_granted!r}"
        )
    credit = _finite(speculative_credit_w, "speculative_credit_w")
    if credit != 0.0:
        raise GridValueError(f"speculative_credit_w must be strictly 0.0, got {credit!r}")


def _dec(value: float | Decimal) -> Decimal:
    return value if isinstance(value, Decimal) else Decimal(str(value))


def _dec_mul(*factors: float | Decimal) -> Decimal:
    ctx = Context(prec=_DEC_PREC)
    acc = Decimal(1)
    for factor in factors:
        acc = ctx.multiply(acc, _dec(factor))
    return acc


def _dec_to_float_floor(value: Decimal) -> float:
    """Return the largest binary64 float <= exact Decimal value (for non-negative limits)."""
    result = float(value)
    if result > 0.0 and _dec(result) > value:
        result = math.nextafter(result, 0.0)
    return result


def _to_w(microwatts: int) -> float:
    return microwatts / _MICROWATTS


def _to_uw_ceil(watts: float | Decimal) -> int:
    """Conservatively round a non-negative wattage UP to integer microwatts."""
    num, den = _dec(watts).as_integer_ratio()
    return (num * _MICROWATTS + den - 1) // den


def _to_uw_floor(watts: float | Decimal) -> int:
    """Conservatively round a non-negative ceiling/limit DOWN to integer microwatts."""
    num, den = _dec(watts).as_integer_ratio()
    return (num * _MICROWATTS) // den


def _div_uw_ceil(microwatts: int, efficiency: float) -> int:
    """Conservatively compute ceil(microwatts / efficiency) using exact Decimal."""
    eff_n, eff_d = _dec(efficiency).as_integer_ratio()
    return (microwatts * eff_d + eff_n - 1) // eff_n


def _host_wall_uw_ceil(host: HostRaplSpec, pkg_w: float) -> int:
    """Conservatively compute ceil((idle_wall_w + pkg_w / psu_efficiency) * 1e6)."""
    idle_n, idle_d = _dec(host.idle_wall_w).as_integer_ratio()
    pkg_n, pkg_d = _dec(pkg_w).as_integer_ratio()
    eff_n, eff_d = _dec(host.psu_efficiency).as_integer_ratio()
    num = (idle_n * pkg_d * eff_n + pkg_n * eff_d * idle_d) * _MICROWATTS
    den = idle_d * pkg_d * eff_n
    return (num + den - 1) // den


def _ups_baseline_uw_ceil(ups: RaplUpsSpec) -> int:
    """Conservatively compute ceil((fixed_overhead_w + assumed_bounded_load_w) * 1e6)."""
    if ups.assumed_bounded_load_w is None:
        return _to_uw_ceil(ups.fixed_overhead_w)
    a_n, a_d = _dec(ups.fixed_overhead_w).as_integer_ratio()
    b_n, b_d = _dec(ups.assumed_bounded_load_w).as_integer_ratio()
    num = (a_n * b_d + b_n * a_d) * _MICROWATTS
    den = a_d * b_d
    return (num + den - 1) // den


def _dec_sum(values: Iterable[float]) -> Decimal:
    """Compute an exact high-precision Decimal sum over finite floats."""
    dec_ctx = Context(prec=_DEC_PREC)
    total = Decimal(0)
    for val in values:
        total = dec_ctx.add(total, _dec(val))
    return total


def _verify_headroom(
    entity_label: str,
    field_name: str,
    reported_w: float,
    limit_w: float,
    load_w: float,
) -> None:
    """Verify reported headroom matches limit - load tightly without sign reversal."""
    dec_ctx = Context(prec=_DEC_PREC)
    dec_expected = dec_ctx.subtract(_dec(limit_w), _dec(load_w))
    expected_w = limit_w - load_w
    expected_uw_w = _to_w(_to_uw_floor(limit_w) - _to_uw_ceil(load_w))
    tol = max(_STRICT_MATCH_TOL_W, 4.0 * math.ulp(max(abs(limit_w), abs(load_w))))
    matches = (
        reported_w in (expected_w, expected_uw_w)
        or abs(reported_w - expected_w) <= tol
        or abs(reported_w - expected_uw_w) <= tol
        or dec_ctx.abs(dec_ctx.subtract(_dec(reported_w), dec_expected)) <= _dec(tol)
    )
    if not matches:
        raise GridValueError(
            f"{entity_label}: {field_name} ({reported_w}) conflicts with "
            f"limit - load ({expected_w})"
        )
    if (expected_w < 0.0 or expected_uw_w < 0.0 or dec_expected < 0) and reported_w >= 0.0:
        raise GridValueError(
            f"{entity_label}: {field_name} ({reported_w}) cannot be non-negative "
            f"when actual headroom is negative ({expected_w})"
        )
    if expected_w >= 0.0 and expected_uw_w >= 0.0 and dec_expected >= 0 and reported_w < 0.0:
        raise GridValueError(
            f"{entity_label}: {field_name} ({reported_w}) cannot be negative "
            f"when actual headroom is non-negative ({expected_w})"
        )


def _from_mapping[T](cls: Callable[..., T], raw: Any, label: str) -> T:
    """Build a validated dataclass, rejecting unknown and missing keys."""
    if not isinstance(raw, dict):
        raise GridValueError(f"{label} must be a JSON object")
    specs = fields(cls)  # type: ignore[arg-type]
    valid_names = {spec.name for spec in specs}
    unknown = sorted(str(key) for key in raw if key not in valid_names)
    if unknown:
        raise GridValueError(f"{label}: unknown field(s): {', '.join(unknown)}")
    missing = [spec.name for spec in specs if spec.default is MISSING and spec.name not in raw]
    if missing:
        raise GridValueError(f"{label}: missing required field(s): {', '.join(missing)}")
    try:
        return cls(**raw)
    except GridValueError as exc:
        raise GridValueError(f"{label}: {exc}") from exc


def _reject_duplicates(ids: Iterable[str], label: str) -> None:
    seen: set[str] = set()
    for item in ids:
        if item in seen:
            raise GridValueError(f"duplicate {label}: {item!r}")
        seen.add(item)


@dataclass(frozen=True, slots=True)
class RaplCircuitSpec:
    """Wall branch circuit with NEC 80% continuous and breaker trip ceilings."""

    circuit_id: str
    breaker_amps: float
    nominal_voltage_v: float = 120.0
    nec_continuous_factor: float = 0.80
    measured_voltage_v: float | None = None
    background_wall_w: float = 0.0

    def __post_init__(self) -> None:
        put = object.__setattr__
        _identifier(self.circuit_id, "circuit_id")
        put(self, "breaker_amps", _positive(self.breaker_amps, "breaker_amps", max_value=_MAX_AMPS))
        put(
            self,
            "nominal_voltage_v",
            _positive(self.nominal_voltage_v, "nominal_voltage_v", max_value=_MAX_VOLTS),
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
                _positive(self.measured_voltage_v, "measured_voltage_v", max_value=_MAX_VOLTS),
            )
        put(
            self,
            "background_wall_w",
            _finite(
                self.background_wall_w, "background_wall_w", min_value=0.0, max_value=_MAX_WATTS
            ),
        )
        if self.continuous_limit_w < 1.0:
            raise GridValueError(f"circuit {self.circuit_id!r}: continuous limit is below 1 W")

    @property
    def effective_voltage_v(self) -> float:
        """Effective voltage; brownout sag derates limits while high voltage never inflates them."""
        if self.measured_voltage_v is None:
            return self.nominal_voltage_v
        return min(self.nominal_voltage_v, self.measured_voltage_v)

    def _continuous_limit_dec(self) -> Decimal:
        return _dec_mul(self.breaker_amps, self.nec_continuous_factor, self.effective_voltage_v)

    def _breaker_trip_dec(self) -> Decimal:
        return _dec_mul(self.breaker_amps, self.effective_voltage_v)

    def _continuous_limit_uw(self) -> int:
        return _to_uw_floor(self._continuous_limit_dec())

    def _breaker_trip_uw(self) -> int:
        return _to_uw_floor(self._breaker_trip_dec())

    @property
    def continuous_limit_w(self) -> float:
        """NEC continuous load limit (15 A -> 1,440 W; 20 A -> 1,920 W at 120 V, 80%)."""
        return _dec_to_float_floor(self._continuous_limit_dec())

    @property
    def breaker_trip_w(self) -> float:
        """Nominal thermal/magnetic breaker trip rating (15 A -> 1,800 W; 20 A -> 2,400 W)."""
        return _dec_to_float_floor(self._breaker_trip_dec())


@dataclass(frozen=True, slots=True)
class RaplUpsSpec:
    """UPS output envelope with explicit telemetry-boundedness tracking.

    When ``telemetry_mode`` is ``UpsTelemetryMode.UNINSTRUMENTED``, headroom is flagged
    ``UNKNOWN`` unless both ``rated_watts`` and an explicit ``assumed_bounded_load_w``
    simulation bound are supplied.
    """

    ups_id: str
    circuit_id: str
    rated_watts: float | None = None
    continuous_max_utilization: float = 0.80
    surge_max_utilization: float = 0.90
    fixed_overhead_w: float = 0.0
    ups_efficiency: float = 1.0
    telemetry_mode: UpsTelemetryMode = UpsTelemetryMode.INSTRUMENTED
    assumed_bounded_load_w: float | None = None

    def __post_init__(self) -> None:
        put = object.__setattr__
        _identifier(self.ups_id, "ups_id")
        _identifier(self.circuit_id, "circuit_id")
        mode = _parse_telemetry_mode(self.telemetry_mode, self.ups_id)
        put(self, "telemetry_mode", mode)

        put(
            self,
            "continuous_max_utilization",
            _positive(self.continuous_max_utilization, "continuous_max_utilization", max_value=1.0),
        )
        put(
            self,
            "surge_max_utilization",
            _positive(self.surge_max_utilization, "surge_max_utilization", max_value=1.0),
        )
        if self.surge_max_utilization < self.continuous_max_utilization:
            raise GridValueError(
                f"UPS {self.ups_id!r}: surge_max_utilization ({self.surge_max_utilization}) "
                f"must be >= continuous_max_utilization ({self.continuous_max_utilization})"
            )
        put(
            self,
            "fixed_overhead_w",
            _finite(self.fixed_overhead_w, "fixed_overhead_w", min_value=0.0, max_value=_MAX_WATTS),
        )
        put(
            self,
            "ups_efficiency",
            _finite(
                self.ups_efficiency,
                "ups_efficiency",
                min_value=_MIN_EFFICIENCY,
                max_value=1.0,
            ),
        )
        if self.rated_watts is not None:
            put(
                self,
                "rated_watts",
                _finite(
                    self.rated_watts,
                    "rated_watts",
                    min_value=_MIN_RATED_WATTS,
                    max_value=_MAX_WATTS,
                ),
            )
        if self.assumed_bounded_load_w is not None:
            put(
                self,
                "assumed_bounded_load_w",
                _finite(
                    self.assumed_bounded_load_w,
                    "assumed_bounded_load_w",
                    min_value=0.0,
                    max_value=_MAX_WATTS,
                ),
            )

        if mode == UpsTelemetryMode.INSTRUMENTED:
            if self.rated_watts is None:
                raise GridValueError(
                    f"UPS {self.ups_id!r}: instrumented UPS requires rated_watts > 0"
                )
            if self.assumed_bounded_load_w is not None:
                raise GridValueError(
                    f"UPS {self.ups_id!r}: assumed_bounded_load_w is only valid for "
                    "uninstrumented UPS banks"
                )
        elif self.assumed_bounded_load_w is not None and self.rated_watts is None:
            raise GridValueError(
                f"UPS {self.ups_id!r}: assumed_bounded_load_w requires rated_watts > 0"
            )

    @property
    def has_bounded_telemetry(self) -> bool:
        """True when both rated capacity and unmodeled load are known or explicitly bounded."""
        if self.telemetry_mode == UpsTelemetryMode.INSTRUMENTED:
            return self.rated_watts is not None
        return self.rated_watts is not None and self.assumed_bounded_load_w is not None

    @property
    def telemetry_bounded_by_simulation(self) -> bool:
        """True when an uninstrumented UPS uses an explicit bounded simulation parameter."""
        return self.telemetry_mode == UpsTelemetryMode.UNINSTRUMENTED and self.has_bounded_telemetry

    def _continuous_limit_dec(self) -> Decimal | None:
        if self.rated_watts is None:
            return None
        return _dec_mul(self.rated_watts, self.continuous_max_utilization)

    def _surge_limit_dec(self) -> Decimal | None:
        if self.rated_watts is None:
            return None
        return _dec_mul(self.rated_watts, self.surge_max_utilization)

    def _continuous_limit_uw(self) -> int | None:
        dec = self._continuous_limit_dec()
        return None if dec is None else _to_uw_floor(dec)

    def _surge_limit_uw(self) -> int | None:
        dec = self._surge_limit_dec()
        return None if dec is None else _to_uw_floor(dec)

    @property
    def continuous_limit_w(self) -> float | None:
        """Safe continuous output ceiling (default 80% of rated watts)."""
        dec = self._continuous_limit_dec()
        return None if dec is None else _dec_to_float_floor(dec)

    @property
    def surge_limit_w(self) -> float | None:
        """Safe transient surge output ceiling (default 90% of rated watts)."""
        dec = self._surge_limit_dec()
        return None if dec is None else _dec_to_float_floor(dec)

    @property
    def baseline_load_w(self) -> float:
        """Known fixed overhead plus any explicit uninstrumented simulation load bound."""
        if self.assumed_bounded_load_w is None:
            return self.fixed_overhead_w
        ctx = Context(prec=_DEC_PREC)
        return float(ctx.add(_dec(self.fixed_overhead_w), _dec(self.assumed_bounded_load_w)))


@dataclass(frozen=True, slots=True)
class HostRaplSpec:
    """Heterogeneous host power, V/f throughput, and thermal-throttle specification.

    Wall draw follows ``wall_w = idle_wall_w + pkg_w / psu_efficiency``.
    Throughput follows the monotonic concave V/f curve
    ``(min(cap_w, uncapped_pl1_w, cooler_w) / uncapped_pl1_w) ** vf_exponent``
    with a ``T_junction`` thermal-throttle knee whenever package power exceeds
    ``effective_cooler_dissipation_w``.
    """

    host_id: str
    ups_id: str
    rated_tdp_w: float
    uncapped_pl1_w: float
    uncapped_pl2_w: float
    idle_wall_w: float
    psu_efficiency: float = 0.88
    cooler_dissipation_w: float | None = None
    min_pl1_w: float | None = None
    vf_exponent: float = 0.45
    throughput_weight: float = 1.0
    t_ambient_c: float = 25.0
    t_junction_max_c: float = 100.0

    def __post_init__(self) -> None:
        put = object.__setattr__
        _identifier(self.host_id, "host_id")
        _identifier(self.ups_id, "ups_id")
        put(
            self,
            "rated_tdp_w",
            _finite(self.rated_tdp_w, "rated_tdp_w", min_value=_MIN_POWER_W, max_value=_MAX_WATTS),
        )
        put(
            self,
            "uncapped_pl1_w",
            _finite(
                self.uncapped_pl1_w,
                "uncapped_pl1_w",
                min_value=_MIN_POWER_W,
                max_value=_MAX_WATTS,
            ),
        )
        put(
            self,
            "uncapped_pl2_w",
            _finite(
                self.uncapped_pl2_w,
                "uncapped_pl2_w",
                min_value=_MIN_POWER_W,
                max_value=_MAX_WATTS,
            ),
        )
        if self.uncapped_pl2_w < self.uncapped_pl1_w:
            raise GridValueError(
                f"host {self.host_id!r}: uncapped_pl2_w ({self.uncapped_pl2_w}) "
                f"must be >= uncapped_pl1_w ({self.uncapped_pl1_w})"
            )
        put(self, "idle_wall_w", _positive(self.idle_wall_w, "idle_wall_w", max_value=_MAX_WATTS))
        put(
            self,
            "psu_efficiency",
            _finite(
                self.psu_efficiency,
                "psu_efficiency",
                min_value=_MIN_EFFICIENCY,
                max_value=1.0,
            ),
        )
        if self.cooler_dissipation_w is not None:
            put(
                self,
                "cooler_dissipation_w",
                _finite(
                    self.cooler_dissipation_w,
                    "cooler_dissipation_w",
                    min_value=_MIN_POWER_W,
                    max_value=_MAX_WATTS,
                ),
            )
        if self.min_pl1_w is not None:
            min_pl1 = _finite(
                self.min_pl1_w,
                "min_pl1_w",
                min_value=_MIN_POWER_W,
                max_value=_MAX_WATTS,
            )
            if min_pl1 > self.uncapped_pl1_w:
                raise GridValueError(
                    f"host {self.host_id!r}: min_pl1_w ({min_pl1}) "
                    f"must be <= uncapped_pl1_w ({self.uncapped_pl1_w})"
                )
            put(self, "min_pl1_w", min_pl1)
        put(self, "vf_exponent", _strict_unit_open(self.vf_exponent, "vf_exponent"))
        put(
            self,
            "throughput_weight",
            _positive(self.throughput_weight, "throughput_weight", max_value=_MAX_WATTS),
        )
        put(
            self,
            "t_ambient_c",
            _finite(self.t_ambient_c, "t_ambient_c", min_value=-40.0, max_value=100.0),
        )
        put(
            self,
            "t_junction_max_c",
            _finite(self.t_junction_max_c, "t_junction_max_c", min_value=0.0, max_value=150.0),
        )
        if self.t_junction_max_c <= self.t_ambient_c:
            raise GridValueError(
                f"host {self.host_id!r}: t_junction_max_c ({self.t_junction_max_c}) "
                f"must be > t_ambient_c ({self.t_ambient_c})"
            )

    @property
    def effective_cooler_dissipation_w(self) -> float:
        """Thermal-throttle knee wattage; defaults conservatively to ``rated_tdp_w``."""
        if self.cooler_dissipation_w is not None:
            return self.cooler_dissipation_w
        return self.rated_tdp_w

    @property
    def effective_min_pl1_w(self) -> float:
        """Minimum usable PL1 cap; defaults to 40% of rated TDP (clamped to ``uncapped_pl1_w``)."""
        if self.min_pl1_w is not None:
            return self.min_pl1_w
        return min(self.uncapped_pl1_w, max(1.0, 0.40 * self.rated_tdp_w))

    @property
    def thermal_resistance_c_per_w(self) -> float:
        """Effective junction-to-ambient thermal resistance at the cooler knee (deg C / W)."""
        return (self.t_junction_max_c - self.t_ambient_c) / self.effective_cooler_dissipation_w

    def wall_power_w(self, pkg_w: float) -> float:
        """AC wall power ``idle_wall_w + pkg_w / psu_efficiency``."""
        pkg = _finite(pkg_w, "pkg_w", min_value=0.0, max_value=_MAX_WATTS)
        ctx = Context(prec=_DEC_PREC)
        return float(
            ctx.add(_dec(self.idle_wall_w), ctx.divide(_dec(pkg), _dec(self.psu_efficiency)))
        )

    def perf_fraction(self, cap_w: float) -> float:
        """Monotonic concave V/f throughput fraction in ``(0, 1]`` with thermal-throttle knee."""
        cap = _positive(cap_w, "cap_w", max_value=_MAX_WATTS)
        deliverable = min(cap, self.uncapped_pl1_w, self.effective_cooler_dissipation_w)
        ratio = deliverable / self.uncapped_pl1_w
        return float(ratio**self.vf_exponent)

    def effective_throughput(self, cap_w: float) -> float:
        """Weighted effective compute throughput at package cap ``cap_w``."""
        return self.throughput_weight * self.perf_fraction(cap_w)

    def unclamped_junction_temp_c(self, pkg_w: float) -> float:
        """Projected silicon junction temperature before TCC/PROCHOT clamping."""
        pkg = _finite(pkg_w, "pkg_w", min_value=0.0, max_value=_MAX_WATTS)
        return self.t_ambient_c + pkg * self.thermal_resistance_c_per_w

    def junction_temp_c(self, pkg_w: float) -> float:
        """Steady/burst junction temperature clamped at ``t_junction_max_c``."""
        return min(self.t_junction_max_c, self.unclamped_junction_temp_c(pkg_w))

    def is_thermally_throttled(self, pkg_w: float) -> bool:
        """True when package power exceeds the ``T_junction`` cooler dissipation knee."""
        pkg = _finite(pkg_w, "pkg_w", min_value=0.0, max_value=_MAX_WATTS)
        return pkg > self.effective_cooler_dissipation_w


@dataclass(frozen=True, slots=True)
class HostRaplCap:
    """Explicit simulated PL1/PL2 package power cap pair for one host."""

    host_id: str
    pl1_w: float
    pl2_w: float

    def __post_init__(self) -> None:
        put = object.__setattr__
        _identifier(self.host_id, "host_id")
        put(
            self,
            "pl1_w",
            _finite(self.pl1_w, "pl1_w", min_value=_MIN_POWER_W, max_value=_MAX_WATTS),
        )
        put(
            self,
            "pl2_w",
            _finite(self.pl2_w, "pl2_w", min_value=_MIN_POWER_W, max_value=_MAX_WATTS),
        )
        if self.pl2_w < self.pl1_w:
            raise GridValueError(
                f"cap for host {self.host_id!r}: pl2_w ({self.pl2_w}) "
                f"must be >= pl1_w ({self.pl1_w})"
            )


@dataclass(frozen=True, slots=True)
class RaplFleetSpec:
    """Validated fleet input as stored in a RAPL envelope JSON file."""

    fleet_id: str
    circuits: tuple[RaplCircuitSpec, ...]
    ups_units: tuple[RaplUpsSpec, ...]
    hosts: tuple[HostRaplSpec, ...]

    def __post_init__(self) -> None:
        _identifier(self.fleet_id, "fleet_id")
        _require_exact_tuple(self.circuits, RaplCircuitSpec, "fleet.circuits")
        _require_exact_tuple(self.ups_units, RaplUpsSpec, "fleet.ups_units")
        _require_exact_tuple(self.hosts, HostRaplSpec, "fleet.hosts")
        _validate_fleet_references(self.circuits, self.ups_units, self.hosts)

    @classmethod
    def from_dict(cls, raw: Any) -> RaplFleetSpec:
        """Parse a decoded JSON object, rejecting unknown or missing fields."""
        if not isinstance(raw, dict):
            raise GridValueError("fleet specification must be a JSON object")
        parsed = dict(raw)
        builders: tuple[tuple[str, Callable[..., Any]], ...] = (
            ("circuits", RaplCircuitSpec),
            ("ups_units", RaplUpsSpec),
            ("hosts", HostRaplSpec),
        )
        for key, item_cls in builders:
            if key not in parsed:
                continue
            if not isinstance(parsed[key], list):
                raise GridValueError(f"fleet.{key} must be a JSON array")
            parsed[key] = tuple(
                _from_mapping(item_cls, item, f"{key}[{idx}]")
                for idx, item in enumerate(parsed[key])
            )
        return _from_mapping(cls, parsed, "fleet")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["circuits"] = list(payload["circuits"])
        payload["ups_units"] = [
            {**entry, "telemetry_mode": entry["telemetry_mode"].value}
            for entry in payload["ups_units"]
        ]
        payload["hosts"] = list(payload["hosts"])
        return payload


@dataclass(frozen=True, slots=True)
class RaplViolation:
    """One breached thermal, electrical, or telemetry-boundedness constraint."""

    kind: RaplViolationKind
    entity_id: str
    observed: float | None
    limit: float | None
    unit: str
    message: str

    def __post_init__(self) -> None:
        put = object.__setattr__
        if type(self.kind) is not RaplViolationKind:
            raise GridValueError(
                f"violation.kind must be RaplViolationKind, got {type(self.kind).__name__}"
            )
        _identifier(self.entity_id, "violation.entity_id")
        if self.observed is not None:
            put(self, "observed", _finite(self.observed, "violation.observed"))
        if self.limit is not None:
            put(self, "limit", _finite(self.limit, "violation.limit"))
        _identifier(self.unit, "violation.unit")
        _identifier(self.message, "violation.message")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "entity_id": self.entity_id,
            "observed": self.observed,
            "limit": self.limit,
            "unit": self.unit,
            "message": self.message,
        }


@dataclass(frozen=True, slots=True)
class HostEnvelopeStatus:
    """Evaluated steady-state PL1 and burst PL2 posture for one host."""

    host_id: str
    ups_id: str
    circuit_id: str
    pl1_w: float
    pl2_w: float
    steady_wall_w: float
    surge_wall_w: float
    perf_fraction: float
    effective_throughput: float
    cooler_dissipation_w: float
    steady_junction_temp_c: float
    surge_junction_temp_c: float
    thermal_throttled: bool
    _host_spec: HostRaplSpec | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        put = object.__setattr__
        _identifier(self.host_id, "host_id")
        _identifier(self.ups_id, "ups_id")
        _identifier(self.circuit_id, "circuit_id")
        put(
            self,
            "pl1_w",
            _finite(self.pl1_w, "pl1_w", min_value=_MIN_POWER_W, max_value=_MAX_WATTS),
        )
        put(
            self,
            "pl2_w",
            _finite(self.pl2_w, "pl2_w", min_value=_MIN_POWER_W, max_value=_MAX_WATTS),
        )
        if self.pl2_w < self.pl1_w:
            raise GridValueError(f"host {self.host_id!r}: pl2_w must be >= pl1_w")
        put(self, "steady_wall_w", _positive(self.steady_wall_w, "steady_wall_w"))
        put(self, "surge_wall_w", _positive(self.surge_wall_w, "surge_wall_w"))
        if self.surge_wall_w < self.steady_wall_w:
            raise GridValueError(f"host {self.host_id!r}: surge_wall_w must be >= steady_wall_w")
        if self.steady_wall_w <= self.pl1_w:
            raise GridValueError(
                f"host {self.host_id!r}: steady_wall_w ({self.steady_wall_w}) must exceed "
                f"pl1_w ({self.pl1_w})"
            )
        if self.surge_wall_w <= self.pl2_w:
            raise GridValueError(
                f"host {self.host_id!r}: surge_wall_w ({self.surge_wall_w}) must exceed "
                f"pl2_w ({self.pl2_w})"
            )
        dec_ctx = Context(prec=_DEC_PREC)
        if self.pl2_w == self.pl1_w and self.surge_wall_w != self.steady_wall_w:
            raise GridValueError(
                f"host {self.host_id!r}: surge_wall_w ({self.surge_wall_w}) must equal "
                f"steady_wall_w ({self.steady_wall_w}) when pl2_w == pl1_w"
            )
        if _to_uw_ceil(self.surge_wall_w) - _to_uw_ceil(self.steady_wall_w) < _to_uw_floor(
            dec_ctx.subtract(_dec(self.pl2_w), _dec(self.pl1_w))
        ):
            raise GridValueError(
                f"host {self.host_id!r}: wall power increase ({self.surge_wall_w} - "
                f"{self.steady_wall_w}) cannot be less than package delta "
                f"({self.pl2_w} - {self.pl1_w})"
            )
        put(self, "perf_fraction", _positive(self.perf_fraction, "perf_fraction", max_value=1.0))
        put(
            self,
            "effective_throughput",
            _positive(self.effective_throughput, "effective_throughput", max_value=_MAX_WATTS),
        )
        put(
            self,
            "cooler_dissipation_w",
            _finite(
                self.cooler_dissipation_w,
                "cooler_dissipation_w",
                min_value=_MIN_POWER_W,
                max_value=_MAX_WATTS,
            ),
        )
        put(
            self,
            "steady_junction_temp_c",
            _finite(self.steady_junction_temp_c, "steady_junction_temp_c"),
        )
        put(
            self,
            "surge_junction_temp_c",
            _finite(self.surge_junction_temp_c, "surge_junction_temp_c"),
        )
        if self.surge_junction_temp_c < self.steady_junction_temp_c:
            raise GridValueError(
                f"host {self.host_id!r}: surge_junction_temp_c must be >= steady_junction_temp_c"
            )
        if self.pl2_w == self.pl1_w and self.surge_junction_temp_c != self.steady_junction_temp_c:
            raise GridValueError(
                f"host {self.host_id!r}: surge_junction_temp_c must equal "
                "steady_junction_temp_c when pl2_w == pl1_w"
            )
        _require_bool(self.thermal_throttled, "thermal_throttled")
        expected_throttled = (
            self.pl1_w > self.cooler_dissipation_w or self.pl2_w > self.cooler_dissipation_w
        )
        if self.thermal_throttled != expected_throttled:
            raise GridValueError(
                f"host {self.host_id!r}: thermal_throttled ({self.thermal_throttled}) "
                f"conflicts with PL1/PL2 vs cooler_dissipation_w"
            )
        if self._host_spec is not None:
            if type(self._host_spec) is not HostRaplSpec:
                raise GridValueError(
                    f"host {self.host_id!r}: _host_spec must be HostRaplSpec, "
                    f"got {type(self._host_spec).__name__}"
                )
            spec = self._host_spec
            if self.host_id != spec.host_id or self.ups_id != spec.ups_id:
                raise GridValueError(
                    f"host {self.host_id!r}: status identity conflicts with HostRaplSpec"
                )
            if self.pl1_w > spec.uncapped_pl1_w or self.pl2_w > spec.uncapped_pl2_w:
                raise GridValueError(
                    f"host {self.host_id!r}: PL1/PL2 cap exceeds HostRaplSpec uncapped limit"
                )
            if self.cooler_dissipation_w != spec.effective_cooler_dissipation_w:
                raise GridValueError(
                    f"host {self.host_id!r}: cooler_dissipation_w conflicts with HostRaplSpec"
                )
            expected_steady_w = _to_w(_host_wall_uw_ceil(spec, self.pl1_w))
            expected_surge_w = _to_w(_host_wall_uw_ceil(spec, self.pl2_w))
            if self.steady_wall_w != expected_steady_w:
                raise GridValueError(
                    f"host {self.host_id!r}: steady_wall_w ({self.steady_wall_w}) conflicts "
                    f"with exact wall draw for pl1_w={self.pl1_w} ({expected_steady_w})"
                )
            if self.surge_wall_w != expected_surge_w:
                raise GridValueError(
                    f"host {self.host_id!r}: surge_wall_w ({self.surge_wall_w}) conflicts "
                    f"with exact wall draw for pl2_w={self.pl2_w} ({expected_surge_w})"
                )
            if self.perf_fraction != spec.perf_fraction(self.pl1_w):
                raise GridValueError(
                    f"host {self.host_id!r}: perf_fraction conflicts with HostRaplSpec at pl1_w"
                )
            if self.effective_throughput != spec.effective_throughput(self.pl1_w):
                raise GridValueError(
                    f"host {self.host_id!r}: effective_throughput conflicts with "
                    "HostRaplSpec at pl1_w"
                )
            if self.steady_junction_temp_c != spec.junction_temp_c(self.pl1_w):
                raise GridValueError(
                    f"host {self.host_id!r}: steady_junction_temp_c conflicts with "
                    "HostRaplSpec at pl1_w"
                )
            if self.surge_junction_temp_c != spec.junction_temp_c(self.pl2_w):
                raise GridValueError(
                    f"host {self.host_id!r}: surge_junction_temp_c conflicts with "
                    "HostRaplSpec at pl2_w"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "host_id": self.host_id,
            "ups_id": self.ups_id,
            "circuit_id": self.circuit_id,
            "pl1_w": self.pl1_w,
            "pl2_w": self.pl2_w,
            "steady_wall_w": self.steady_wall_w,
            "surge_wall_w": self.surge_wall_w,
            "perf_fraction": self.perf_fraction,
            "effective_throughput": self.effective_throughput,
            "cooler_dissipation_w": self.cooler_dissipation_w,
            "steady_junction_temp_c": self.steady_junction_temp_c,
            "surge_junction_temp_c": self.surge_junction_temp_c,
            "thermal_throttled": self.thermal_throttled,
        }


@dataclass(frozen=True, slots=True)
class UpsEnvelopeStatus:
    """Evaluated steady-state and transient-surge posture for one UPS bank."""

    ups_id: str
    circuit_id: str
    telemetry_mode: UpsTelemetryMode
    has_bounded_telemetry: bool
    telemetry_bounded_by_simulation: bool
    headroom_status: HeadroomStatus
    rated_watts: float | None
    continuous_limit_w: float | None
    surge_limit_w: float | None
    steady_output_w: float | None
    surge_output_w: float | None
    continuous_headroom_w: float | None
    surge_headroom_w: float | None
    steady_utilization_pct: float | None
    surge_utilization_pct: float | None
    _ups_spec: RaplUpsSpec | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        put = object.__setattr__
        _identifier(self.ups_id, "ups_id")
        _identifier(self.circuit_id, "circuit_id")
        if type(self.telemetry_mode) is not UpsTelemetryMode:
            raise GridValueError("telemetry_mode must be UpsTelemetryMode")
        _require_bool(self.has_bounded_telemetry, "has_bounded_telemetry")
        _require_bool(self.telemetry_bounded_by_simulation, "telemetry_bounded_by_simulation")
        if type(self.headroom_status) is not HeadroomStatus:
            raise GridValueError("headroom_status must be HeadroomStatus")
        spec: RaplUpsSpec | None = self._ups_spec
        if spec is not None:
            if type(spec) is not RaplUpsSpec:
                raise GridValueError(
                    f"UPS {self.ups_id!r}: _ups_spec must be RaplUpsSpec, got {type(spec).__name__}"
                )
            if (
                self.ups_id != spec.ups_id
                or self.circuit_id != spec.circuit_id
                or self.telemetry_mode != spec.telemetry_mode
                or self.has_bounded_telemetry != spec.has_bounded_telemetry
                or self.telemetry_bounded_by_simulation != spec.telemetry_bounded_by_simulation
            ):
                raise GridValueError(
                    f"UPS {self.ups_id!r}: status metadata conflicts with RaplUpsSpec"
                )

        rated_w: float | None = None
        cont_limit_w: float | None = None
        surge_limit_w: float | None = None
        if self.rated_watts is not None:
            rated_w = _finite(
                self.rated_watts,
                "rated_watts",
                min_value=_MIN_RATED_WATTS,
                max_value=_MAX_WATTS,
            )
            put(self, "rated_watts", rated_w)
        if self.continuous_limit_w is not None:
            cont_limit_w = _positive(
                self.continuous_limit_w, "continuous_limit_w", max_value=_MAX_WATTS
            )
            put(self, "continuous_limit_w", cont_limit_w)
        if self.surge_limit_w is not None:
            surge_limit_w = _positive(self.surge_limit_w, "surge_limit_w", max_value=_MAX_WATTS)
            put(self, "surge_limit_w", surge_limit_w)
        if (rated_w is None) != (cont_limit_w is None) or (rated_w is None) != (
            surge_limit_w is None
        ):
            raise GridValueError(
                f"UPS {self.ups_id!r}: rated_watts, continuous_limit_w, and surge_limit_w "
                "must either all be set or all be None"
            )
        if (
            rated_w is not None
            and cont_limit_w is not None
            and surge_limit_w is not None
            and (surge_limit_w < cont_limit_w or surge_limit_w > rated_w)
        ):
            raise GridValueError(
                f"UPS {self.ups_id!r}: limit ordering violated "
                "(continuous_limit_w <= surge_limit_w <= rated_watts required)"
            )

        if not self.has_bounded_telemetry:
            if self.telemetry_mode != UpsTelemetryMode.UNINSTRUMENTED:
                raise GridValueError(
                    f"UPS {self.ups_id!r}: instrumented UPS must have has_bounded_telemetry=True"
                )
            if self.telemetry_bounded_by_simulation is not False:
                raise GridValueError(
                    f"UPS {self.ups_id!r}: unknown-telemetry UPS cannot set "
                    "telemetry_bounded_by_simulation=True"
                )
            if self.headroom_status != HeadroomStatus.UNKNOWN:
                raise GridValueError(
                    f"UPS {self.ups_id!r}: uninstrumented UPS without bound must have "
                    "headroom_status=UNKNOWN"
                )
            if (
                self.continuous_headroom_w is not None
                or self.surge_headroom_w is not None
                or self.steady_output_w is not None
                or self.surge_output_w is not None
                or self.steady_utilization_pct is not None
                or self.surge_utilization_pct is not None
            ):
                raise GridValueError(
                    f"UPS {self.ups_id!r}: unknown-telemetry UPS cannot report numeric "
                    "load, headroom, or utilization"
                )
            if spec is not None and (
                rated_w != spec.rated_watts
                or cont_limit_w != spec.continuous_limit_w
                or surge_limit_w != spec.surge_limit_w
            ):
                raise GridValueError(
                    f"UPS {self.ups_id!r}: unbounded UPS limits conflict with RaplUpsSpec"
                )
            return

        expected_sim_bound = self.telemetry_mode == UpsTelemetryMode.UNINSTRUMENTED
        if self.telemetry_bounded_by_simulation != expected_sim_bound:
            raise GridValueError(
                f"UPS {self.ups_id!r}: telemetry_bounded_by_simulation "
                f"({self.telemetry_bounded_by_simulation}) conflicts with "
                f"telemetry_mode={self.telemetry_mode.value}"
            )
        if (
            rated_w is None
            or cont_limit_w is None
            or surge_limit_w is None
            or self.steady_output_w is None
            or self.surge_output_w is None
            or self.continuous_headroom_w is None
            or self.surge_headroom_w is None
            or self.steady_utilization_pct is None
            or self.surge_utilization_pct is None
        ):
            raise GridValueError(
                f"UPS {self.ups_id!r}: bounded UPS status requires all numeric fields"
            )
        steady_w = _finite(self.steady_output_w, "steady_output_w", min_value=0.0)
        surge_w = _finite(self.surge_output_w, "surge_output_w", min_value=0.0)
        if surge_w < steady_w:
            raise GridValueError(f"UPS {self.ups_id!r}: surge_output_w must be >= steady_output_w")
        cont_headroom_w = _finite(self.continuous_headroom_w, "continuous_headroom_w")
        surge_headroom_w = _finite(self.surge_headroom_w, "surge_headroom_w")
        _verify_headroom(
            f"UPS {self.ups_id!r}",
            "continuous_headroom_w",
            cont_headroom_w,
            cont_limit_w,
            steady_w,
        )
        _verify_headroom(
            f"UPS {self.ups_id!r}",
            "surge_headroom_w",
            surge_headroom_w,
            surge_limit_w,
            surge_w,
        )
        steady_util = _finite(self.steady_utilization_pct, "steady_utilization_pct", min_value=0.0)
        surge_util = _finite(self.surge_utilization_pct, "surge_utilization_pct", min_value=0.0)
        put(self, "steady_output_w", steady_w)
        put(self, "surge_output_w", surge_w)
        put(self, "continuous_headroom_w", cont_headroom_w)
        put(self, "surge_headroom_w", surge_headroom_w)
        put(self, "steady_utilization_pct", steady_util)
        put(self, "surge_utilization_pct", surge_util)

        breached = (
            _to_uw_ceil(steady_w) > _to_uw_floor(cont_limit_w)
            or _dec(steady_w) > _dec(cont_limit_w)
            or _to_uw_ceil(surge_w) > _to_uw_floor(surge_limit_w)
            or _dec(surge_w) > _dec(surge_limit_w)
            or _to_uw_ceil(surge_w) > _to_uw_floor(rated_w)
            or _dec(surge_w) > _dec(rated_w)
        )
        if spec is not None:
            spec_rated_w = spec.rated_watts
            spec_cont_uw = spec._continuous_limit_uw()
            spec_surge_uw = spec._surge_limit_uw()
            spec_cont_dec = spec._continuous_limit_dec()
            spec_surge_dec = spec._surge_limit_dec()
            if (
                spec_rated_w is None
                or spec_cont_uw is None
                or spec_surge_uw is None
                or spec_cont_dec is None
                or spec_surge_dec is None
                or spec.continuous_limit_w is None
                or spec.surge_limit_w is None
            ):
                raise GridValueError(f"UPS {self.ups_id!r}: bounded RaplUpsSpec missing limits")
            spec_rated_uw = _to_uw_floor(spec_rated_w)
            exp_rated_w = _to_w(spec_rated_uw)
            exp_cont_w = _to_w(spec_cont_uw) if spec_cont_uw > 0 else spec.continuous_limit_w
            exp_surge_w = _to_w(spec_surge_uw) if spec_surge_uw > 0 else spec.surge_limit_w
            if rated_w != exp_rated_w or cont_limit_w != exp_cont_w or surge_limit_w != exp_surge_w:
                raise GridValueError(
                    f"UPS {self.ups_id!r}: reported limits conflict with RaplUpsSpec"
                )
            base_uw = _ups_baseline_uw_ceil(spec)
            steady_uw = _to_uw_ceil(steady_w)
            surge_uw = _to_uw_ceil(surge_w)
            if steady_uw < base_uw or surge_uw < base_uw:
                raise GridValueError(
                    f"UPS {self.ups_id!r}: reported output is below RaplUpsSpec baseline load"
                )
            if steady_w <= 1e9:
                if steady_w != _to_w(steady_uw):
                    raise GridValueError(
                        f"UPS {self.ups_id!r}: steady_output_w is not on exact microwatt grid"
                    )
                if cont_headroom_w != _to_w(spec_cont_uw - steady_uw):
                    raise GridValueError(
                        f"UPS {self.ups_id!r}: continuous_headroom_w conflicts with exact limit"
                    )
                if steady_util != 100.0 * steady_uw / spec_rated_uw:
                    raise GridValueError(
                        f"UPS {self.ups_id!r}: steady_utilization_pct conflicts with RaplUpsSpec"
                    )
            if surge_w <= 1e9:
                if surge_w != _to_w(surge_uw):
                    raise GridValueError(
                        f"UPS {self.ups_id!r}: surge_output_w is not on exact microwatt grid"
                    )
                if surge_headroom_w != _to_w(spec_surge_uw - surge_uw):
                    raise GridValueError(
                        f"UPS {self.ups_id!r}: surge_headroom_w conflicts with exact limit"
                    )
                if surge_util != 100.0 * surge_uw / spec_rated_uw:
                    raise GridValueError(
                        f"UPS {self.ups_id!r}: surge_utilization_pct conflicts with RaplUpsSpec"
                    )
            breached = (
                breached
                or steady_uw > spec_cont_uw
                or _dec(steady_w) > spec_cont_dec
                or surge_uw > spec_surge_uw
                or _dec(surge_w) > spec_surge_dec
                or surge_uw > spec_rated_uw
                or _dec(surge_w) > _dec(spec_rated_w)
            )
        expected = HeadroomStatus.BREACH if breached else HeadroomStatus.OK
        if self.headroom_status != expected:
            raise GridValueError(
                f"UPS {self.ups_id!r}: headroom_status ({self.headroom_status.value}) "
                f"conflicts with evaluated load vs limits ({expected.value})"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ups_id": self.ups_id,
            "circuit_id": self.circuit_id,
            "telemetry_mode": self.telemetry_mode.value,
            "has_bounded_telemetry": self.has_bounded_telemetry,
            "telemetry_bounded_by_simulation": self.telemetry_bounded_by_simulation,
            "headroom_status": self.headroom_status.value,
            "rated_watts": self.rated_watts,
            "continuous_limit_w": self.continuous_limit_w,
            "surge_limit_w": self.surge_limit_w,
            "steady_output_w": self.steady_output_w,
            "surge_output_w": self.surge_output_w,
            "continuous_headroom_w": self.continuous_headroom_w,
            "surge_headroom_w": self.surge_headroom_w,
            "steady_utilization_pct": self.steady_utilization_pct,
            "surge_utilization_pct": self.surge_utilization_pct,
        }


@dataclass(frozen=True, slots=True)
class CircuitEnvelopeStatus:
    """Evaluated steady-state and transient-surge posture for one wall branch circuit."""

    circuit_id: str
    effective_voltage_v: float
    continuous_limit_w: float
    breaker_trip_w: float
    has_bounded_telemetry: bool
    headroom_status: HeadroomStatus
    steady_wall_w: float | None
    surge_wall_w: float | None
    continuous_headroom_w: float | None
    surge_nec_headroom_w: float | None
    breaker_trip_headroom_w: float | None
    steady_nec_utilization_pct: float | None
    surge_nec_utilization_pct: float | None
    surge_trip_utilization_pct: float | None
    _circuit_spec: RaplCircuitSpec | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        put = object.__setattr__
        _identifier(self.circuit_id, "circuit_id")
        eff_v = _positive(self.effective_voltage_v, "effective_voltage_v", max_value=_MAX_VOLTS)
        cont_limit_w = _finite(
            self.continuous_limit_w,
            "continuous_limit_w",
            min_value=_MIN_RATED_WATTS,
            max_value=_MAX_WATTS,
        )
        trip_limit_w = _finite(
            self.breaker_trip_w,
            "breaker_trip_w",
            min_value=_MIN_RATED_WATTS,
            max_value=_MAX_WATTS,
        )
        if trip_limit_w < cont_limit_w:
            raise GridValueError(
                f"circuit {self.circuit_id!r}: breaker_trip_w ({trip_limit_w}) "
                f"must be >= continuous_limit_w ({cont_limit_w})"
            )
        put(self, "effective_voltage_v", eff_v)
        put(self, "continuous_limit_w", cont_limit_w)
        put(self, "breaker_trip_w", trip_limit_w)
        _require_bool(self.has_bounded_telemetry, "has_bounded_telemetry")
        if type(self.headroom_status) is not HeadroomStatus:
            raise GridValueError("headroom_status must be HeadroomStatus")
        spec: RaplCircuitSpec | None = self._circuit_spec
        if spec is not None:
            if type(spec) is not RaplCircuitSpec:
                raise GridValueError(
                    f"circuit {self.circuit_id!r}: _circuit_spec must be RaplCircuitSpec, "
                    f"got {type(spec).__name__}"
                )
            if self.circuit_id != spec.circuit_id or eff_v != spec.effective_voltage_v:
                raise GridValueError(
                    f"circuit {self.circuit_id!r}: status metadata conflicts with RaplCircuitSpec"
                )

        if not self.has_bounded_telemetry:
            if self.headroom_status != HeadroomStatus.UNKNOWN:
                raise GridValueError(
                    f"circuit {self.circuit_id!r}: circuit with uninstrumented UPS must have "
                    "headroom_status=UNKNOWN"
                )
            if (
                self.steady_wall_w is not None
                or self.surge_wall_w is not None
                or self.continuous_headroom_w is not None
                or self.surge_nec_headroom_w is not None
                or self.breaker_trip_headroom_w is not None
                or self.steady_nec_utilization_pct is not None
                or self.surge_nec_utilization_pct is not None
                or self.surge_trip_utilization_pct is not None
            ):
                raise GridValueError(
                    f"circuit {self.circuit_id!r}: unknown-telemetry circuit cannot report "
                    "numeric load, headroom, or utilization"
                )
            if spec is not None and (
                cont_limit_w != spec.continuous_limit_w or trip_limit_w != spec.breaker_trip_w
            ):
                raise GridValueError(
                    f"circuit {self.circuit_id!r}: unbounded limits conflict with RaplCircuitSpec"
                )
            return

        if (
            self.steady_wall_w is None
            or self.surge_wall_w is None
            or self.continuous_headroom_w is None
            or self.surge_nec_headroom_w is None
            or self.breaker_trip_headroom_w is None
            or self.steady_nec_utilization_pct is None
            or self.surge_nec_utilization_pct is None
            or self.surge_trip_utilization_pct is None
        ):
            raise GridValueError(
                f"circuit {self.circuit_id!r}: bounded circuit status requires all numeric fields"
            )
        steady_w = _finite(self.steady_wall_w, "steady_wall_w", min_value=0.0)
        surge_w = _finite(self.surge_wall_w, "surge_wall_w", min_value=0.0)
        if surge_w < steady_w:
            raise GridValueError(
                f"circuit {self.circuit_id!r}: surge_wall_w must be >= steady_wall_w"
            )
        cont_headroom_w = _finite(self.continuous_headroom_w, "continuous_headroom_w")
        surge_nec_headroom_w = _finite(self.surge_nec_headroom_w, "surge_nec_headroom_w")
        breaker_trip_headroom_w = _finite(self.breaker_trip_headroom_w, "breaker_trip_headroom_w")
        _verify_headroom(
            f"circuit {self.circuit_id!r}",
            "continuous_headroom_w",
            cont_headroom_w,
            cont_limit_w,
            steady_w,
        )
        _verify_headroom(
            f"circuit {self.circuit_id!r}",
            "surge_nec_headroom_w",
            surge_nec_headroom_w,
            cont_limit_w,
            surge_w,
        )
        _verify_headroom(
            f"circuit {self.circuit_id!r}",
            "breaker_trip_headroom_w",
            breaker_trip_headroom_w,
            trip_limit_w,
            surge_w,
        )
        steady_nec_util = _finite(
            self.steady_nec_utilization_pct, "steady_nec_utilization_pct", min_value=0.0
        )
        surge_nec_util = _finite(
            self.surge_nec_utilization_pct, "surge_nec_utilization_pct", min_value=0.0
        )
        surge_trip_util = _finite(
            self.surge_trip_utilization_pct, "surge_trip_utilization_pct", min_value=0.0
        )
        put(self, "steady_wall_w", steady_w)
        put(self, "surge_wall_w", surge_w)
        put(self, "continuous_headroom_w", cont_headroom_w)
        put(self, "surge_nec_headroom_w", surge_nec_headroom_w)
        put(self, "breaker_trip_headroom_w", breaker_trip_headroom_w)
        put(self, "steady_nec_utilization_pct", steady_nec_util)
        put(self, "surge_nec_utilization_pct", surge_nec_util)
        put(self, "surge_trip_utilization_pct", surge_trip_util)

        breached = (
            _to_uw_ceil(steady_w) > _to_uw_floor(cont_limit_w)
            or _dec(steady_w) > _dec(cont_limit_w)
            or _to_uw_ceil(surge_w) > _to_uw_floor(cont_limit_w)
            or _dec(surge_w) > _dec(cont_limit_w)
            or _to_uw_ceil(surge_w) > _to_uw_floor(trip_limit_w)
            or _dec(surge_w) > _dec(trip_limit_w)
        )
        if spec is not None:
            spec_cont_uw = spec._continuous_limit_uw()
            spec_trip_uw = spec._breaker_trip_uw()
            if cont_limit_w != _to_w(spec_cont_uw) or trip_limit_w != _to_w(spec_trip_uw):
                raise GridValueError(
                    f"circuit {self.circuit_id!r}: reported limits conflict with RaplCircuitSpec"
                )
            bg_uw = _to_uw_ceil(spec.background_wall_w)
            c_steady_uw = _to_uw_ceil(steady_w)
            c_surge_uw = _to_uw_ceil(surge_w)
            if c_steady_uw < bg_uw or c_surge_uw < bg_uw:
                raise GridValueError(
                    f"circuit {self.circuit_id!r}: wall draw is below background_wall_w"
                )
            if steady_w <= 1e9:
                if steady_w != _to_w(c_steady_uw):
                    raise GridValueError(
                        f"circuit {self.circuit_id!r}: steady_wall_w not on exact microwatt grid"
                    )
                if cont_headroom_w != _to_w(spec_cont_uw - c_steady_uw):
                    raise GridValueError(
                        f"circuit {self.circuit_id!r}: continuous_headroom_w conflicts with limit"
                    )
                if steady_nec_util != 100.0 * c_steady_uw / spec_cont_uw:
                    raise GridValueError(
                        f"circuit {self.circuit_id!r}: steady_nec_utilization_pct conflicts"
                    )
            if surge_w <= 1e9:
                if surge_w != _to_w(c_surge_uw):
                    raise GridValueError(
                        f"circuit {self.circuit_id!r}: surge_wall_w not on exact microwatt grid"
                    )
                if surge_nec_headroom_w != _to_w(spec_cont_uw - c_surge_uw):
                    raise GridValueError(
                        f"circuit {self.circuit_id!r}: surge_nec_headroom_w conflicts with limit"
                    )
                if breaker_trip_headroom_w != _to_w(spec_trip_uw - c_surge_uw):
                    raise GridValueError(
                        f"circuit {self.circuit_id!r}: breaker_trip_headroom_w conflicts with limit"
                    )
                if surge_nec_util != 100.0 * c_surge_uw / spec_cont_uw:
                    raise GridValueError(
                        f"circuit {self.circuit_id!r}: surge_nec_utilization_pct conflicts"
                    )
                if surge_trip_util != 100.0 * c_surge_uw / spec_trip_uw:
                    raise GridValueError(
                        f"circuit {self.circuit_id!r}: surge_trip_utilization_pct conflicts"
                    )
            breached = (
                breached
                or c_steady_uw > spec_cont_uw
                or _dec(steady_w) > spec._continuous_limit_dec()
                or c_surge_uw > spec_cont_uw
                or _dec(surge_w) > spec._continuous_limit_dec()
                or c_surge_uw > spec_trip_uw
                or _dec(surge_w) > spec._breaker_trip_dec()
            )
        expected = HeadroomStatus.BREACH if breached else HeadroomStatus.OK
        if self.headroom_status != expected:
            raise GridValueError(
                f"circuit {self.circuit_id!r}: headroom_status ({self.headroom_status.value}) "
                f"conflicts with evaluated wall load vs limits ({expected.value})"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "circuit_id": self.circuit_id,
            "effective_voltage_v": self.effective_voltage_v,
            "continuous_limit_w": self.continuous_limit_w,
            "breaker_trip_w": self.breaker_trip_w,
            "has_bounded_telemetry": self.has_bounded_telemetry,
            "headroom_status": self.headroom_status.value,
            "steady_wall_w": self.steady_wall_w,
            "surge_wall_w": self.surge_wall_w,
            "continuous_headroom_w": self.continuous_headroom_w,
            "surge_nec_headroom_w": self.surge_nec_headroom_w,
            "breaker_trip_headroom_w": self.breaker_trip_headroom_w,
            "steady_nec_utilization_pct": self.steady_nec_utilization_pct,
            "surge_nec_utilization_pct": self.surge_nec_utilization_pct,
            "surge_trip_utilization_pct": self.surge_trip_utilization_pct,
        }


@dataclass(frozen=True, slots=True)
class FleetEnvelopeAudit:
    """Immutable, self-consistent simulation-only RAPL envelope audit."""

    feasible: bool
    hosts: tuple[HostEnvelopeStatus, ...]
    ups_units: tuple[UpsEnvelopeStatus, ...]
    circuits: tuple[CircuitEnvelopeStatus, ...]
    violations: tuple[RaplViolation, ...]
    warnings: tuple[str, ...]
    total_steady_wall_w: float | None
    total_surge_wall_w: float | None
    aggregate_effective_throughput: float
    simulation_only: bool = True
    live_actuator_writes: int = 0
    live_clearance_granted: bool = False
    speculative_credit_w: float = 0.0
    _specs: (
        tuple[
            tuple[RaplCircuitSpec, ...],
            tuple[RaplUpsSpec, ...],
            tuple[HostRaplSpec, ...],
        ]
        | None
    ) = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        put = object.__setattr__
        _enforce_simulation_boundary(
            simulation_only=self.simulation_only,
            live_actuator_writes=self.live_actuator_writes,
            live_clearance_granted=self.live_clearance_granted,
            speculative_credit_w=self.speculative_credit_w,
        )
        put(self, "speculative_credit_w", 0.0)
        _require_bool(self.feasible, "feasible")
        _require_exact_tuple(self.hosts, HostEnvelopeStatus, "audit.hosts")
        _require_exact_tuple(self.ups_units, UpsEnvelopeStatus, "audit.ups_units")
        _require_exact_tuple(self.circuits, CircuitEnvelopeStatus, "audit.circuits")
        _require_exact_tuple(self.violations, RaplViolation, "audit.violations")
        _require_exact_tuple(self.warnings, str, "audit.warnings")

        if not self.circuits or not self.ups_units:
            raise GridValueError("inconsistent audit: at least one circuit and one UPS required")
        _reject_duplicates((c.circuit_id for c in self.circuits), "audit circuit_id")
        _reject_duplicates((u.ups_id for u in self.ups_units), "audit ups_id")
        _reject_duplicates((h.host_id for h in self.hosts), "audit host_id")

        circuit_by_id = {c.circuit_id: c for c in self.circuits}
        ups_by_id = {u.ups_id: u for u in self.ups_units}
        ups_by_circuit: dict[str, list[UpsEnvelopeStatus]] = {
            c.circuit_id: [] for c in self.circuits
        }
        hosts_by_ups: dict[str, list[HostEnvelopeStatus]] = {u.ups_id: [] for u in self.ups_units}
        for ups in self.ups_units:
            if ups.circuit_id not in circuit_by_id:
                raise GridValueError(
                    f"inconsistent audit: UPS {ups.ups_id!r} references missing "
                    f"circuit_id {ups.circuit_id!r}"
                )
            ups_by_circuit[ups.circuit_id].append(ups)
            parent_circuit = circuit_by_id[ups.circuit_id]
            if not ups.has_bounded_telemetry and parent_circuit.has_bounded_telemetry:
                raise GridValueError(
                    f"inconsistent audit: circuit {parent_circuit.circuit_id!r} claims bounded "
                    f"telemetry while attached UPS {ups.ups_id!r} is unbounded"
                )
        for host in self.hosts:
            if host.ups_id not in ups_by_id:
                raise GridValueError(
                    f"inconsistent audit: host {host.host_id!r} references missing "
                    f"ups_id {host.ups_id!r}"
                )
            expected_cid = ups_by_id[host.ups_id].circuit_id
            if host.circuit_id != expected_cid:
                raise GridValueError(
                    f"inconsistent audit: host {host.host_id!r} circuit_id {host.circuit_id!r} "
                    f"conflicts with UPS circuit_id {expected_cid!r}"
                )
            hosts_by_ups[host.ups_id].append(host)

        dec_ctx = Context(prec=_DEC_PREC)
        for ups in self.ups_units:
            if (
                ups.has_bounded_telemetry
                and ups.steady_output_w is not None
                and ups.surge_output_w is not None
            ):
                ups_hosts = hosts_by_ups[ups.ups_id]
                host_steady_dec = _dec_sum(h.steady_wall_w for h in ups_hosts)
                host_surge_dec = _dec_sum(h.surge_wall_w for h in ups_hosts)
                steady_tol = (
                    Decimal(0)
                    if ups.steady_output_w <= 1e9
                    else _dec(4.0 * math.ulp(ups.steady_output_w))
                )
                surge_tol = (
                    Decimal(0)
                    if ups.surge_output_w <= 1e9
                    else _dec(4.0 * math.ulp(ups.surge_output_w))
                )
                if dec_ctx.subtract(host_steady_dec, _dec(ups.steady_output_w)) > steady_tol:
                    raise GridValueError(
                        f"inconsistent audit: UPS {ups.ups_id!r} steady_output_w "
                        f"({ups.steady_output_w}) is below attached host steady sum "
                        f"({float(host_steady_dec)})"
                    )
                if dec_ctx.subtract(host_surge_dec, _dec(ups.surge_output_w)) > surge_tol:
                    raise GridValueError(
                        f"inconsistent audit: UPS {ups.ups_id!r} surge_output_w "
                        f"({ups.surge_output_w}) is below attached host surge sum "
                        f"({float(host_surge_dec)})"
                    )

        for circuit in self.circuits:
            if (
                circuit.has_bounded_telemetry
                and circuit.steady_wall_w is not None
                and circuit.surge_wall_w is not None
            ):
                circuit_ups = ups_by_circuit[circuit.circuit_id]
                ups_steady_vals = [
                    u.steady_output_w for u in circuit_ups if u.steady_output_w is not None
                ]
                ups_surge_vals = [
                    u.surge_output_w for u in circuit_ups if u.surge_output_w is not None
                ]
                ups_steady_dec = _dec_sum(ups_steady_vals)
                ups_surge_dec = _dec_sum(ups_surge_vals)
                c_steady_tol = (
                    Decimal(0)
                    if circuit.steady_wall_w <= 1e9
                    else _dec(4.0 * math.ulp(circuit.steady_wall_w))
                )
                c_surge_tol = (
                    Decimal(0)
                    if circuit.surge_wall_w <= 1e9
                    else _dec(4.0 * math.ulp(circuit.surge_wall_w))
                )
                if dec_ctx.subtract(ups_steady_dec, _dec(circuit.steady_wall_w)) > c_steady_tol:
                    raise GridValueError(
                        f"inconsistent audit: circuit {circuit.circuit_id!r} steady_wall_w "
                        f"({circuit.steady_wall_w}) is below attached UPS steady sum "
                        f"({float(ups_steady_dec)})"
                    )
                if dec_ctx.subtract(ups_surge_dec, _dec(circuit.surge_wall_w)) > c_surge_tol:
                    raise GridValueError(
                        f"inconsistent audit: circuit {circuit.circuit_id!r} surge_wall_w "
                        f"({circuit.surge_wall_w}) is below attached UPS surge sum "
                        f"({float(ups_surge_dec)})"
                    )

        valid_entity_ids = (
            {h.host_id for h in self.hosts} | set(ups_by_id) | set(circuit_by_id) | {"fleet"}
        )
        for violation in self.violations:
            if violation.entity_id not in valid_entity_ids:
                raise GridValueError(
                    f"inconsistent audit: violation entity_id {violation.entity_id!r} "
                    "does not match any host, UPS, circuit, or 'fleet'"
                )

        put(
            self,
            "aggregate_effective_throughput",
            _finite(
                self.aggregate_effective_throughput, "aggregate_effective_throughput", min_value=0.0
            ),
        )
        expected_tp_dec = _dec_sum(h.effective_throughput for h in self.hosts)
        expected_tp = float(expected_tp_dec)
        if len(self.hosts) == 0:
            if self.aggregate_effective_throughput != 0.0:
                raise GridValueError(
                    "inconsistent audit: aggregate_effective_throughput must be 0.0 with no hosts"
                )
        elif len(self.hosts) == 1:
            if self.aggregate_effective_throughput != self.hosts[0].effective_throughput:
                raise GridValueError(
                    "inconsistent audit: aggregate_effective_throughput conflicts with "
                    "host throughput"
                )
        else:
            tp_tol_dec = _dec(max(_STRICT_MATCH_TOL_W, 4.0 * math.ulp(expected_tp)))
            if (
                dec_ctx.abs(
                    dec_ctx.subtract(_dec(self.aggregate_effective_throughput), expected_tp_dec)
                )
                > tp_tol_dec
            ):
                raise GridValueError(
                    "inconsistent audit: aggregate_effective_throughput conflicts with "
                    "host throughputs"
                )
        if self.total_steady_wall_w is not None:
            put(
                self,
                "total_steady_wall_w",
                _finite(self.total_steady_wall_w, "total_steady_wall_w", min_value=0.0),
            )
        if self.total_surge_wall_w is not None:
            put(
                self,
                "total_surge_wall_w",
                _finite(self.total_surge_wall_w, "total_surge_wall_w", min_value=0.0),
            )

        all_bounded = all(c.has_bounded_telemetry for c in self.circuits) and all(
            u.has_bounded_telemetry for u in self.ups_units
        )
        if not all_bounded:
            if self.total_steady_wall_w is not None or self.total_surge_wall_w is not None:
                raise GridValueError(
                    "inconsistent audit: total wall power must be None when telemetry is UNKNOWN"
                )
        else:
            if self.total_steady_wall_w is None or self.total_surge_wall_w is None:
                raise GridValueError(
                    "inconsistent audit: bounded audit requires total_steady_wall_w and "
                    "total_surge_wall_w"
                )
            if self.total_surge_wall_w < self.total_steady_wall_w:
                raise GridValueError(
                    "inconsistent audit: total_surge_wall_w must be >= total_steady_wall_w"
                )
            c_steady_vals = [c.steady_wall_w for c in self.circuits if c.steady_wall_w is not None]
            c_surge_vals = [c.surge_wall_w for c in self.circuits if c.surge_wall_w is not None]
            expected_steady = _dec_sum(c_steady_vals)
            expected_surge = _dec_sum(c_surge_vals)
            total_steady_tol = (
                Decimal(0)
                if self.total_steady_wall_w <= 1e9
                else _dec(4.0 * math.ulp(self.total_steady_wall_w))
            )
            total_surge_tol = (
                Decimal(0)
                if self.total_surge_wall_w <= 1e9
                else _dec(4.0 * math.ulp(self.total_surge_wall_w))
            )
            if (
                dec_ctx.abs(dec_ctx.subtract(_dec(self.total_steady_wall_w), expected_steady))
                > total_steady_tol
            ):
                raise GridValueError(
                    "inconsistent audit: total_steady_wall_w conflicts with circuit steady loads"
                )
            if (
                dec_ctx.abs(dec_ctx.subtract(_dec(self.total_surge_wall_w), expected_surge))
                > total_surge_tol
            ):
                raise GridValueError(
                    "inconsistent audit: total_surge_wall_w conflicts with circuit surge loads"
                )

        has_entity_failure = (
            any(host.thermal_throttled for host in self.hosts)
            or any(ups.headroom_status != HeadroomStatus.OK for ups in self.ups_units)
            or any(circuit.headroom_status != HeadroomStatus.OK for circuit in self.circuits)
        )
        if self.feasible != (len(self.violations) == 0):
            raise GridValueError(
                f"inconsistent audit: feasible={self.feasible} with "
                f"{len(self.violations)} violation(s)"
            )
        if self.feasible and has_entity_failure:
            raise GridValueError(
                "inconsistent audit: feasible=True while one or more hosts/UPS/circuits failed"
            )
        if has_entity_failure and not self.violations:
            raise GridValueError(
                "inconsistent audit: entity breach/unknown status present with empty violations"
            )

        if self._specs is None:
            if (
                any(h._host_spec is not None for h in self.hosts)
                or any(u._ups_spec is not None for u in self.ups_units)
                or any(c._circuit_spec is not None for c in self.circuits)
            ):
                raise GridValueError(
                    "inconsistent audit: audit specs missing while entity specs are attached"
                )
        else:
            _validate_audit_against_specs(
                self,
                self._specs,
                require_entity_specs=True,
                is_before_audit=False,
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "simulation_only": self.simulation_only,
            "live_actuator_writes": self.live_actuator_writes,
            "live_clearance_granted": self.live_clearance_granted,
            "speculative_credit_w": self.speculative_credit_w,
            "feasible": self.feasible,
            "total_steady_wall_w": self.total_steady_wall_w,
            "total_surge_wall_w": self.total_surge_wall_w,
            "aggregate_effective_throughput": self.aggregate_effective_throughput,
            "hosts": [item.to_dict() for item in self.hosts],
            "ups_units": [item.to_dict() for item in self.ups_units],
            "circuits": [item.to_dict() for item in self.circuits],
            "violations": [item.to_dict() for item in self.violations],
            "warnings": list(self.warnings),
        }


def _validate_specs_tuple(
    specs: Any,
    label: str,
) -> tuple[tuple[RaplCircuitSpec, ...], tuple[RaplUpsSpec, ...], tuple[HostRaplSpec, ...]]:
    """Validate structure, element types, and referential integrity of attached fleet specs."""
    if type(specs) is not tuple or len(specs) != 3:
        raise GridValueError(f"{label}: _specs must be a 3-tuple of spec tuples")
    raw_circuits, raw_ups, raw_hosts = specs
    spec_circuits = _require_exact_tuple(raw_circuits, RaplCircuitSpec, f"{label}._specs[0]")
    spec_ups = _require_exact_tuple(raw_ups, RaplUpsSpec, f"{label}._specs[1]")
    spec_hosts = _require_exact_tuple(raw_hosts, HostRaplSpec, f"{label}._specs[2]")
    _validate_fleet_references(spec_circuits, spec_ups, spec_hosts)
    return spec_circuits, spec_ups, spec_hosts


def _validate_audit_against_specs(
    audit: FleetEnvelopeAudit,
    specs: Any,
    *,
    require_entity_specs: bool,
    is_before_audit: bool = False,
    enforce_min_pl1: bool = False,
) -> None:
    """Verify every host, UPS, circuit, total, throughput, and violation against fleet specs."""
    spec_circuits, spec_ups, spec_hosts = _validate_specs_tuple(specs, "inconsistent audit")
    if (
        len(spec_circuits) != len(audit.circuits)
        or len(spec_ups) != len(audit.ups_units)
        or len(spec_hosts) != len(audit.hosts)
    ):
        raise GridValueError("inconsistent audit: entity counts do not match attached fleet specs")

    spec_ups_by_id = {su.ups_id: su for su in spec_ups}
    hosts_by_ups: dict[str, list[HostEnvelopeStatus]] = {u.ups_id: [] for u in audit.ups_units}
    for host in audit.hosts:
        hosts_by_ups[host.ups_id].append(host)

    expected_violations: list[tuple[RaplViolationKind, str, float | None, float | None]] = []
    spec_host_steady_uw: dict[str, int] = {}
    spec_host_surge_uw: dict[str, int] = {}
    exact_host_tps: list[float] = []

    for host, sh in zip(audit.hosts, spec_hosts, strict=True):
        if require_entity_specs:
            if host._host_spec != sh or host.host_id != sh.host_id:
                raise GridValueError(
                    f"inconsistent audit: host {host.host_id!r} spec conflicts with fleet specs"
                )
        else:
            if host._host_spec not in (None, sh):
                raise GridValueError(
                    f"inconsistent audit: host {host.host_id!r} spec conflicts with fleet specs"
                )
            if (
                host.host_id != sh.host_id
                or host.ups_id != sh.ups_id
                or host.circuit_id != spec_ups_by_id[sh.ups_id].circuit_id
            ):
                raise GridValueError(
                    f"inconsistent audit: host {host.host_id!r} identity conflicts with fleet specs"
                )

        if host.cooler_dissipation_w != sh.effective_cooler_dissipation_w:
            raise GridValueError(
                f"inconsistent audit: host {host.host_id!r} cooler_dissipation_w conflicts "
                "with fleet specs"
            )

        if is_before_audit:
            if host.pl1_w != sh.uncapped_pl1_w or host.pl2_w != sh.uncapped_pl2_w:
                raise GridValueError(
                    f"inconsistent audit: audit_before host {host.host_id!r} caps conflict with "
                    "uncapped HostRaplSpec limits"
                )
            eval_pl1_w = sh.uncapped_pl1_w
            eval_pl2_w = sh.uncapped_pl2_w
        else:
            if enforce_min_pl1 and host.pl1_w < sh.effective_min_pl1_w:
                raise GridValueError(
                    f"inconsistent audit: host {host.host_id!r} pl1_w ({host.pl1_w}) is below "
                    f"HostRaplSpec effective_min_pl1_w ({sh.effective_min_pl1_w})"
                )
            if (
                host.pl1_w > sh.uncapped_pl1_w
                or host.pl2_w < host.pl1_w
                or host.pl2_w > sh.uncapped_pl2_w
            ):
                raise GridValueError(
                    f"inconsistent audit: host {host.host_id!r} caps exceed uncapped HostRaplSpec"
                )
            eval_pl1_w = host.pl1_w
            eval_pl2_w = host.pl2_w

        steady_uw = _host_wall_uw_ceil(sh, eval_pl1_w)
        surge_uw = _host_wall_uw_ceil(sh, eval_pl2_w)
        exp_throttled = sh.is_thermally_throttled(eval_pl1_w) or sh.is_thermally_throttled(
            eval_pl2_w
        )
        if (
            host.steady_wall_w != _to_w(steady_uw)
            or host.surge_wall_w != _to_w(surge_uw)
            or host.perf_fraction != sh.perf_fraction(eval_pl1_w)
            or host.effective_throughput != sh.effective_throughput(eval_pl1_w)
            or host.steady_junction_temp_c != sh.junction_temp_c(eval_pl1_w)
            or host.surge_junction_temp_c != sh.junction_temp_c(eval_pl2_w)
            or host.thermal_throttled != exp_throttled
        ):
            raise GridValueError(
                f"inconsistent audit: host {host.host_id!r} metrics conflict with fleet specs"
            )
        spec_host_steady_uw[host.host_id] = steady_uw
        spec_host_surge_uw[host.host_id] = surge_uw
        exact_host_tps.append(sh.effective_throughput(eval_pl1_w))

        cooler_w = sh.effective_cooler_dissipation_w
        if sh.is_thermally_throttled(eval_pl1_w):
            expected_violations.append(
                (RaplViolationKind.THERMAL_THROTTLE_PL1, host.host_id, eval_pl1_w, cooler_w)
            )
        if sh.is_thermally_throttled(eval_pl2_w):
            expected_violations.append(
                (RaplViolationKind.THERMAL_THROTTLE_PL2, host.host_id, eval_pl2_w, cooler_w)
            )

    spec_ups_steady_uw: dict[str, int] = {}
    spec_ups_surge_uw: dict[str, int] = {}
    spec_ups_by_circuit: dict[str, list[RaplUpsSpec]] = {sc.circuit_id: [] for sc in spec_circuits}
    for ups, su in zip(audit.ups_units, spec_ups, strict=True):
        if require_entity_specs:
            if ups._ups_spec != su or ups.ups_id != su.ups_id:
                raise GridValueError(
                    f"inconsistent audit: UPS {ups.ups_id!r} spec conflicts with fleet specs"
                )
        else:
            if ups._ups_spec not in (None, su):
                raise GridValueError(
                    f"inconsistent audit: UPS {ups.ups_id!r} spec conflicts with fleet specs"
                )
            if (
                ups.ups_id != su.ups_id
                or ups.circuit_id != su.circuit_id
                or ups.telemetry_mode != su.telemetry_mode
                or ups.has_bounded_telemetry != su.has_bounded_telemetry
                or ups.telemetry_bounded_by_simulation != su.telemetry_bounded_by_simulation
            ):
                raise GridValueError(
                    f"inconsistent audit: UPS {ups.ups_id!r} metadata conflicts with fleet specs"
                )
        if su.circuit_id not in spec_ups_by_circuit:
            raise GridValueError(
                f"inconsistent audit: UPS {ups.ups_id!r} references missing circuit spec"
            )
        spec_ups_by_circuit[su.circuit_id].append(su)
        if not su.has_bounded_telemetry:
            if (
                ups.rated_watts != su.rated_watts
                or ups.continuous_limit_w != su.continuous_limit_w
                or ups.surge_limit_w != su.surge_limit_w
            ):
                raise GridValueError(
                    f"inconsistent audit: unbounded UPS {ups.ups_id!r} limits conflict with specs"
                )
            expected_violations.append(
                (RaplViolationKind.UPS_TELEMETRY_UNKNOWN, ups.ups_id, None, su.rated_watts)
            )
            continue
        base_uw = _ups_baseline_uw_ceil(su)
        exp_steady_uw = base_uw + sum(
            spec_host_steady_uw[h.host_id] for h in hosts_by_ups[su.ups_id]
        )
        exp_surge_uw = base_uw + sum(spec_host_surge_uw[h.host_id] for h in hosts_by_ups[su.ups_id])
        spec_ups_steady_uw[su.ups_id] = exp_steady_uw
        spec_ups_surge_uw[su.ups_id] = exp_surge_uw
        su_cont_uw = su._continuous_limit_uw()
        su_surge_uw = su._surge_limit_uw()
        if (
            su.rated_watts is None
            or su.continuous_limit_w is None
            or su.surge_limit_w is None
            or su_cont_uw is None
            or su_surge_uw is None
        ):
            raise GridValueError(f"inconsistent audit: bounded UPS {su.ups_id!r} no limits")
        su_rated_uw = _to_uw_floor(su.rated_watts)
        su_rated_w = _to_w(su_rated_uw)
        su_cont_w = _to_w(su_cont_uw) if su_cont_uw > 0 else su.continuous_limit_w
        su_surge_w = _to_w(su_surge_uw) if su_surge_uw > 0 else su.surge_limit_w
        exp_steady_w = _to_w(exp_steady_uw)
        exp_surge_w = _to_w(exp_surge_uw)
        if (
            ups.rated_watts != su_rated_w
            or ups.continuous_limit_w != su_cont_w
            or ups.surge_limit_w != su_surge_w
            or ups.steady_output_w != exp_steady_w
            or ups.surge_output_w != exp_surge_w
            or ups.continuous_headroom_w != _to_w(su_cont_uw - exp_steady_uw)
            or ups.surge_headroom_w != _to_w(su_surge_uw - exp_surge_uw)
            or ups.steady_utilization_pct != 100.0 * exp_steady_uw / su_rated_uw
            or ups.surge_utilization_pct != 100.0 * exp_surge_uw / su_rated_uw
        ):
            raise GridValueError(
                f"inconsistent audit: UPS {ups.ups_id!r} metrics conflict with "
                "exact recomputed host loads"
            )
        exp_ups_breached = (
            exp_steady_uw > su_cont_uw or exp_surge_uw > su_surge_uw or exp_surge_uw > su_rated_uw
        )
        exp_ups_status = HeadroomStatus.BREACH if exp_ups_breached else HeadroomStatus.OK
        if ups.headroom_status != exp_ups_status:
            raise GridValueError(
                f"inconsistent audit: UPS {ups.ups_id!r} headroom_status conflicts with fleet specs"
            )
        if exp_steady_uw > su_cont_uw:
            expected_violations.append(
                (
                    RaplViolationKind.UPS_CONTINUOUS_CEILING,
                    ups.ups_id,
                    exp_steady_w,
                    su_cont_w,
                )
            )
        if exp_surge_uw > su_surge_uw:
            expected_violations.append(
                (
                    RaplViolationKind.UPS_SURGE_CEILING,
                    ups.ups_id,
                    exp_surge_w,
                    su_surge_w,
                )
            )
        if exp_surge_uw > su_rated_uw:
            expected_violations.append(
                (
                    RaplViolationKind.UPS_RATED_OVERLOAD,
                    ups.ups_id,
                    exp_surge_w,
                    su_rated_w,
                )
            )

    exp_fleet_steady_uw = 0
    exp_fleet_surge_uw = 0
    for circuit, sc in zip(audit.circuits, spec_circuits, strict=True):
        if require_entity_specs:
            if circuit._circuit_spec != sc or circuit.circuit_id != sc.circuit_id:
                raise GridValueError(
                    f"inconsistent audit: circuit {circuit.circuit_id!r} spec conflicts "
                    "with fleet specs"
                )
        else:
            if circuit._circuit_spec not in (None, sc):
                raise GridValueError(
                    f"inconsistent audit: circuit {circuit.circuit_id!r} spec conflicts "
                    "with fleet specs"
                )
            if (
                circuit.circuit_id != sc.circuit_id
                or circuit.effective_voltage_v != sc.effective_voltage_v
            ):
                raise GridValueError(
                    f"inconsistent audit: circuit {circuit.circuit_id!r} metadata conflicts "
                    "with fleet specs"
                )
        attached_su = spec_ups_by_circuit[sc.circuit_id]
        if any(not su.has_bounded_telemetry for su in attached_su):
            if circuit.has_bounded_telemetry:
                raise GridValueError(
                    f"inconsistent audit: circuit {circuit.circuit_id!r} must be unbounded"
                )
            if (
                circuit.continuous_limit_w != sc.continuous_limit_w
                or circuit.breaker_trip_w != sc.breaker_trip_w
            ):
                raise GridValueError(
                    f"inconsistent audit: unbounded circuit {circuit.circuit_id!r} limits conflict"
                )
            expected_violations.append(
                (
                    RaplViolationKind.CIRCUIT_TELEMETRY_UNKNOWN,
                    circuit.circuit_id,
                    None,
                    sc.continuous_limit_w,
                )
            )
            continue
        if not circuit.has_bounded_telemetry:
            raise GridValueError(
                f"inconsistent audit: circuit {circuit.circuit_id!r} must be bounded"
            )
        bg_uw = _to_uw_ceil(sc.background_wall_w)
        exp_c_steady_uw = bg_uw + sum(
            _div_uw_ceil(spec_ups_steady_uw[su.ups_id], su.ups_efficiency) for su in attached_su
        )
        exp_c_surge_uw = bg_uw + sum(
            _div_uw_ceil(spec_ups_surge_uw[su.ups_id], su.ups_efficiency) for su in attached_su
        )
        exp_fleet_steady_uw += exp_c_steady_uw
        exp_fleet_surge_uw += exp_c_surge_uw
        sc_cont_uw = sc._continuous_limit_uw()
        sc_trip_uw = sc._breaker_trip_uw()
        sc_cont_w = _to_w(sc_cont_uw)
        sc_trip_w = _to_w(sc_trip_uw)
        exp_c_steady_w = _to_w(exp_c_steady_uw)
        exp_c_surge_w = _to_w(exp_c_surge_uw)
        if (
            circuit.continuous_limit_w != sc_cont_w
            or circuit.breaker_trip_w != sc_trip_w
            or circuit.steady_wall_w != exp_c_steady_w
            or circuit.surge_wall_w != exp_c_surge_w
            or circuit.continuous_headroom_w != _to_w(sc_cont_uw - exp_c_steady_uw)
            or circuit.surge_nec_headroom_w != _to_w(sc_cont_uw - exp_c_surge_uw)
            or circuit.breaker_trip_headroom_w != _to_w(sc_trip_uw - exp_c_surge_uw)
            or circuit.steady_nec_utilization_pct != 100.0 * exp_c_steady_uw / sc_cont_uw
            or circuit.surge_nec_utilization_pct != 100.0 * exp_c_surge_uw / sc_cont_uw
            or circuit.surge_trip_utilization_pct != 100.0 * exp_c_surge_uw / sc_trip_uw
        ):
            raise GridValueError(
                f"inconsistent audit: circuit {circuit.circuit_id!r} metrics conflict "
                "with exact recomputed UPS loads"
            )
        exp_c_breached = (
            exp_c_steady_uw > sc_cont_uw
            or exp_c_surge_uw > sc_cont_uw
            or exp_c_surge_uw > sc_trip_uw
        )
        exp_c_status = HeadroomStatus.BREACH if exp_c_breached else HeadroomStatus.OK
        if circuit.headroom_status != exp_c_status:
            raise GridValueError(
                f"inconsistent audit: circuit {circuit.circuit_id!r} headroom_status conflicts"
            )
        if exp_c_steady_uw > sc_cont_uw:
            expected_violations.append(
                (
                    RaplViolationKind.CIRCUIT_NEC_CONTINUOUS_CEILING,
                    circuit.circuit_id,
                    exp_c_steady_w,
                    sc_cont_w,
                )
            )
        if exp_c_surge_uw > sc_cont_uw:
            expected_violations.append(
                (
                    RaplViolationKind.CIRCUIT_NEC_SURGE_CEILING,
                    circuit.circuit_id,
                    exp_c_surge_w,
                    sc_cont_w,
                )
            )
        if exp_c_surge_uw > sc_trip_uw:
            expected_violations.append(
                (
                    RaplViolationKind.CIRCUIT_BREAKER_TRIP_CEILING,
                    circuit.circuit_id,
                    exp_c_surge_w,
                    sc_trip_w,
                )
            )

    all_bounded = all(c.has_bounded_telemetry for c in audit.circuits) and all(
        u.has_bounded_telemetry for u in audit.ups_units
    )
    if all_bounded and (
        audit.total_steady_wall_w != _to_w(exp_fleet_steady_uw)
        or audit.total_surge_wall_w != _to_w(exp_fleet_surge_uw)
    ):
        raise GridValueError(
            "inconsistent audit: total wall loads conflict with exact recomputed fleet sum"
        )

    exact_tp = float(_dec_sum(exact_host_tps))
    if audit.aggregate_effective_throughput != exact_tp:
        raise GridValueError(
            "inconsistent audit: aggregate_effective_throughput conflicts with exact sum"
        )

    if len(audit.violations) != len(expected_violations) or any(
        v.kind != ekind or v.entity_id != eid or v.observed != eobs or v.limit != elim
        for v, (ekind, eid, eobs, elim) in zip(audit.violations, expected_violations, strict=True)
    ):
        raise GridValueError(
            "inconsistent audit: violations conflict with exact recomputed breaches"
        )


@dataclass(frozen=True, slots=True)
class HostRaplRecommendation:
    """Safe simulated PL1/PL2 recommendation for one host."""

    host_id: str
    ups_id: str
    circuit_id: str
    uncapped_pl1_w: float
    uncapped_pl2_w: float
    recommended_pl1_w: float
    recommended_pl2_w: float
    steady_wall_w: float
    surge_wall_w: float
    perf_fraction: float
    effective_throughput: float
    pl1_reduction_w: float
    pl2_reduction_w: float
    thermal_throttled: bool = False
    _host_spec: HostRaplSpec | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        put = object.__setattr__
        _identifier(self.host_id, "host_id")
        _identifier(self.ups_id, "ups_id")
        _identifier(self.circuit_id, "circuit_id")
        put(
            self,
            "uncapped_pl1_w",
            _finite(
                self.uncapped_pl1_w,
                "uncapped_pl1_w",
                min_value=_MIN_POWER_W,
                max_value=_MAX_WATTS,
            ),
        )
        put(
            self,
            "uncapped_pl2_w",
            _finite(
                self.uncapped_pl2_w,
                "uncapped_pl2_w",
                min_value=_MIN_POWER_W,
                max_value=_MAX_WATTS,
            ),
        )
        if self.uncapped_pl2_w < self.uncapped_pl1_w:
            raise GridValueError(
                f"recommendation {self.host_id!r}: uncapped_pl2_w must be >= uncapped_pl1_w"
            )
        put(
            self,
            "recommended_pl1_w",
            _finite(
                self.recommended_pl1_w,
                "recommended_pl1_w",
                min_value=_MIN_POWER_W,
                max_value=_MAX_WATTS,
            ),
        )
        put(
            self,
            "recommended_pl2_w",
            _finite(
                self.recommended_pl2_w,
                "recommended_pl2_w",
                min_value=_MIN_POWER_W,
                max_value=_MAX_WATTS,
            ),
        )
        if self.recommended_pl2_w < self.recommended_pl1_w:
            raise GridValueError(
                f"recommendation {self.host_id!r}: recommended_pl2_w must be >= recommended_pl1_w"
            )
        if self.recommended_pl1_w > self.uncapped_pl1_w:
            raise GridValueError(
                f"recommendation {self.host_id!r}: recommended_pl1_w exceeds uncapped_pl1_w"
            )
        if self.recommended_pl2_w > self.uncapped_pl2_w:
            raise GridValueError(
                f"recommendation {self.host_id!r}: recommended_pl2_w exceeds uncapped_pl2_w"
            )
        put(self, "steady_wall_w", _positive(self.steady_wall_w, "steady_wall_w"))
        put(self, "surge_wall_w", _positive(self.surge_wall_w, "surge_wall_w"))
        if self.surge_wall_w < self.steady_wall_w:
            raise GridValueError(
                f"recommendation {self.host_id!r}: surge_wall_w must be >= steady_wall_w"
            )
        if self.steady_wall_w <= self.recommended_pl1_w:
            raise GridValueError(
                f"recommendation {self.host_id!r}: steady_wall_w ({self.steady_wall_w}) "
                f"must exceed recommended_pl1_w ({self.recommended_pl1_w})"
            )
        if self.surge_wall_w <= self.recommended_pl2_w:
            raise GridValueError(
                f"recommendation {self.host_id!r}: surge_wall_w ({self.surge_wall_w}) "
                f"must exceed recommended_pl2_w ({self.recommended_pl2_w})"
            )
        dec_ctx = Context(prec=_DEC_PREC)
        if (
            self.recommended_pl2_w == self.recommended_pl1_w
            and self.surge_wall_w != self.steady_wall_w
        ):
            raise GridValueError(
                f"recommendation {self.host_id!r}: surge_wall_w must equal steady_wall_w "
                "when recommended_pl2_w == recommended_pl1_w"
            )
        if _to_uw_ceil(self.surge_wall_w) - _to_uw_ceil(self.steady_wall_w) < _to_uw_floor(
            dec_ctx.subtract(_dec(self.recommended_pl2_w), _dec(self.recommended_pl1_w))
        ):
            raise GridValueError(
                f"recommendation {self.host_id!r}: wall power increase cannot be less than "
                "recommended PL2 - PL1 delta"
            )
        put(self, "perf_fraction", _positive(self.perf_fraction, "perf_fraction", max_value=1.0))
        put(
            self,
            "effective_throughput",
            _positive(self.effective_throughput, "effective_throughput", max_value=_MAX_WATTS),
        )
        pl1_red = _finite(
            self.pl1_reduction_w, "pl1_reduction_w", min_value=0.0, max_value=_MAX_WATTS
        )
        pl2_red = _finite(
            self.pl2_reduction_w, "pl2_reduction_w", min_value=0.0, max_value=_MAX_WATTS
        )
        if pl1_red == 0.0 and math.copysign(1.0, pl1_red) < 0.0:
            raise GridValueError(
                f"recommendation {self.host_id!r}: pl1_reduction_w must not be negative zero"
            )
        if pl2_red == 0.0 and math.copysign(1.0, pl2_red) < 0.0:
            raise GridValueError(
                f"recommendation {self.host_id!r}: pl2_reduction_w must not be negative zero"
            )
        expected_pl1_red = max(
            0.0,
            float(dec_ctx.subtract(_dec(self.uncapped_pl1_w), _dec(self.recommended_pl1_w))),
        )
        expected_pl2_red = max(
            0.0,
            float(dec_ctx.subtract(_dec(self.uncapped_pl2_w), _dec(self.recommended_pl2_w))),
        )
        if pl1_red != expected_pl1_red:
            raise GridValueError(
                f"recommendation {self.host_id!r}: pl1_reduction_w conflicts with "
                "exact uncapped_pl1_w - recommended_pl1_w delta"
            )
        if pl2_red != expected_pl2_red:
            raise GridValueError(
                f"recommendation {self.host_id!r}: pl2_reduction_w conflicts with "
                "exact uncapped_pl2_w - recommended_pl2_w delta"
            )
        put(self, "pl1_reduction_w", pl1_red)
        put(self, "pl2_reduction_w", pl2_red)
        if self.thermal_throttled is not False:
            raise GridValueError(
                f"recommendation {self.host_id!r}: thermal_throttled must be strictly False"
            )
        if self.recommended_pl1_w == self.uncapped_pl1_w:
            if self.perf_fraction != 1.0:
                raise GridValueError(
                    f"recommendation {self.host_id!r}: perf_fraction must be 1.0 when "
                    "recommended_pl1_w == uncapped_pl1_w and thermal_throttled is False"
                )
        else:
            cap_ratio = self.recommended_pl1_w / self.uncapped_pl1_w
            if self.perf_fraction < cap_ratio:
                raise GridValueError(
                    f"recommendation {self.host_id!r}: perf_fraction ({self.perf_fraction}) "
                    f"cannot be below linear cap ratio ({cap_ratio})"
                )
        if self._host_spec is not None:
            if type(self._host_spec) is not HostRaplSpec:
                raise GridValueError(
                    f"recommendation {self.host_id!r}: _host_spec must be HostRaplSpec, "
                    f"got {type(self._host_spec).__name__}"
                )
            spec = self._host_spec
            if (
                self.host_id != spec.host_id
                or self.ups_id != spec.ups_id
                or self.uncapped_pl1_w != spec.uncapped_pl1_w
                or self.uncapped_pl2_w != spec.uncapped_pl2_w
            ):
                raise GridValueError(
                    f"recommendation {self.host_id!r}: identity/uncapped caps conflict with "
                    "HostRaplSpec"
                )
            if self.recommended_pl1_w < spec.effective_min_pl1_w:
                raise GridValueError(
                    f"recommendation {self.host_id!r}: recommended_pl1_w "
                    f"({self.recommended_pl1_w}) is below HostRaplSpec effective_min_pl1_w "
                    f"({spec.effective_min_pl1_w})"
                )
            if spec.is_thermally_throttled(self.recommended_pl1_w) or spec.is_thermally_throttled(
                self.recommended_pl2_w
            ):
                raise GridValueError(
                    f"recommendation {self.host_id!r}: recommended cap breaches cooler knee"
                )
            expected_steady_w = _to_w(_host_wall_uw_ceil(spec, self.recommended_pl1_w))
            expected_surge_w = _to_w(_host_wall_uw_ceil(spec, self.recommended_pl2_w))
            if self.steady_wall_w != expected_steady_w:
                raise GridValueError(
                    f"recommendation {self.host_id!r}: steady_wall_w ({self.steady_wall_w}) "
                    f"conflicts with exact wall draw for recommended_pl1_w="
                    f"{self.recommended_pl1_w} ({expected_steady_w})"
                )
            if self.surge_wall_w != expected_surge_w:
                raise GridValueError(
                    f"recommendation {self.host_id!r}: surge_wall_w ({self.surge_wall_w}) "
                    f"conflicts with exact wall draw for recommended_pl2_w="
                    f"{self.recommended_pl2_w} ({expected_surge_w})"
                )
            if self.perf_fraction != spec.perf_fraction(self.recommended_pl1_w):
                raise GridValueError(
                    f"recommendation {self.host_id!r}: perf_fraction conflicts with HostRaplSpec"
                )
            if self.effective_throughput != spec.effective_throughput(self.recommended_pl1_w):
                raise GridValueError(
                    f"recommendation {self.host_id!r}: effective_throughput conflicts with "
                    "HostRaplSpec"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "host_id": self.host_id,
            "ups_id": self.ups_id,
            "circuit_id": self.circuit_id,
            "uncapped_pl1_w": self.uncapped_pl1_w,
            "uncapped_pl2_w": self.uncapped_pl2_w,
            "recommended_pl1_w": self.recommended_pl1_w,
            "recommended_pl2_w": self.recommended_pl2_w,
            "steady_wall_w": self.steady_wall_w,
            "surge_wall_w": self.surge_wall_w,
            "perf_fraction": self.perf_fraction,
            "effective_throughput": self.effective_throughput,
            "pl1_reduction_w": self.pl1_reduction_w,
            "pl2_reduction_w": self.pl2_reduction_w,
            "thermal_throttled": self.thermal_throttled,
        }


@dataclass(frozen=True, slots=True)
class FleetComparison:
    """Uncapped vs RAPL-capped simultaneous host capacity and effective throughput summary."""

    total_hosts: int
    uncapped_fleet_feasible: bool
    uncapped_electrically_safe_hosts: int
    uncapped_fully_safe_hosts: int
    uncapped_electrically_safe_throughput: float
    uncapped_fully_safe_throughput: float
    uncapped_total_nominal_throughput: float
    capped_simultaneous_hosts: int
    capped_aggregate_effective_throughput: float
    throughput_gain_vs_uncapped_safe: float
    host_capacity_gain_vs_uncapped_safe: int
    steady_wall_delta_w: float | None
    surge_wall_delta_w: float | None

    def __post_init__(self) -> None:
        put = object.__setattr__
        for name in (
            "total_hosts",
            "uncapped_electrically_safe_hosts",
            "uncapped_fully_safe_hosts",
            "capped_simultaneous_hosts",
        ):
            val = getattr(self, name)
            if type(val) is not int or val < 0:
                raise GridValueError(f"{name} must be a non-negative int, got {val!r}")
        if type(self.host_capacity_gain_vs_uncapped_safe) is not int:
            raise GridValueError(
                "host_capacity_gain_vs_uncapped_safe must be an int, "
                f"got {type(self.host_capacity_gain_vs_uncapped_safe).__name__}"
            )
        _require_bool(self.uncapped_fleet_feasible, "uncapped_fleet_feasible")
        for name in (
            "uncapped_electrically_safe_throughput",
            "uncapped_fully_safe_throughput",
            "uncapped_total_nominal_throughput",
            "capped_aggregate_effective_throughput",
        ):
            put(self, name, _finite(getattr(self, name), name, min_value=0.0))
        put(
            self,
            "throughput_gain_vs_uncapped_safe",
            _finite(self.throughput_gain_vs_uncapped_safe, "throughput_gain_vs_uncapped_safe"),
        )
        if self.steady_wall_delta_w is not None:
            put(
                self,
                "steady_wall_delta_w",
                _finite(self.steady_wall_delta_w, "steady_wall_delta_w"),
            )
        if self.surge_wall_delta_w is not None:
            put(
                self,
                "surge_wall_delta_w",
                _finite(self.surge_wall_delta_w, "surge_wall_delta_w"),
            )
        if self.uncapped_electrically_safe_hosts > self.total_hosts:
            raise GridValueError("uncapped_electrically_safe_hosts exceeds total_hosts")
        if self.uncapped_fully_safe_hosts > self.uncapped_electrically_safe_hosts:
            raise GridValueError(
                "uncapped_fully_safe_hosts exceeds uncapped_electrically_safe_hosts"
            )
        if self.capped_simultaneous_hosts > self.total_hosts:
            raise GridValueError("capped_simultaneous_hosts exceeds total_hosts")
        if self.uncapped_fleet_feasible and (
            self.uncapped_electrically_safe_hosts != self.total_hosts
            or self.uncapped_fully_safe_hosts != self.total_hosts
        ):
            raise GridValueError(
                "uncapped_fleet_feasible=True requires all hosts to be electrically and fully safe"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_hosts": self.total_hosts,
            "uncapped_fleet_feasible": self.uncapped_fleet_feasible,
            "uncapped_electrically_safe_hosts": self.uncapped_electrically_safe_hosts,
            "uncapped_fully_safe_hosts": self.uncapped_fully_safe_hosts,
            "uncapped_electrically_safe_throughput": self.uncapped_electrically_safe_throughput,
            "uncapped_fully_safe_throughput": self.uncapped_fully_safe_throughput,
            "uncapped_total_nominal_throughput": self.uncapped_total_nominal_throughput,
            "capped_simultaneous_hosts": self.capped_simultaneous_hosts,
            "capped_aggregate_effective_throughput": self.capped_aggregate_effective_throughput,
            "throughput_gain_vs_uncapped_safe": self.throughput_gain_vs_uncapped_safe,
            "host_capacity_gain_vs_uncapped_safe": self.host_capacity_gain_vs_uncapped_safe,
            "steady_wall_delta_w": self.steady_wall_delta_w,
            "surge_wall_delta_w": self.surge_wall_delta_w,
        }


@dataclass(frozen=True, slots=True)
class RaplEnvelopePlan:
    """Immutable simulation-only RAPL PL1/PL2 recommendation plan with hard safety invariants."""

    feasible: bool
    status: RaplPlanStatus
    recommendations: tuple[HostRaplRecommendation, ...]
    audit_before: FleetEnvelopeAudit
    audit_after: FleetEnvelopeAudit
    violations: tuple[RaplViolation, ...]
    comparison: FleetComparison
    warnings: tuple[str, ...]
    simulation_only: bool = True
    live_actuator_writes: int = 0
    live_clearance_granted: bool = False
    speculative_credit_w: float = 0.0
    _specs: (
        tuple[
            tuple[RaplCircuitSpec, ...],
            tuple[RaplUpsSpec, ...],
            tuple[HostRaplSpec, ...],
        ]
        | None
    ) = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        put = object.__setattr__
        _enforce_simulation_boundary(
            simulation_only=self.simulation_only,
            live_actuator_writes=self.live_actuator_writes,
            live_clearance_granted=self.live_clearance_granted,
            speculative_credit_w=self.speculative_credit_w,
        )
        put(self, "speculative_credit_w", 0.0)
        _require_bool(self.feasible, "feasible")
        if type(self.status) is not RaplPlanStatus:
            raise GridValueError(f"status must be RaplPlanStatus, got {type(self.status).__name__}")
        if type(self.audit_before) is not FleetEnvelopeAudit:
            raise GridValueError("audit_before must be FleetEnvelopeAudit")
        if type(self.audit_after) is not FleetEnvelopeAudit:
            raise GridValueError("audit_after must be FleetEnvelopeAudit")
        if type(self.comparison) is not FleetComparison:
            raise GridValueError("comparison must be FleetComparison")
        _require_exact_tuple(self.recommendations, HostRaplRecommendation, "plan.recommendations")
        _require_exact_tuple(self.violations, RaplViolation, "plan.violations")
        _require_exact_tuple(self.warnings, str, "plan.warnings")

        before_hosts_by_id = {h.host_id: h for h in self.audit_before.hosts}
        before_ups_by_id = {u.ups_id: u for u in self.audit_before.ups_units}
        before_circuits_by_id = {c.circuit_id: c for c in self.audit_before.circuits}
        if (
            set(before_hosts_by_id) != {h.host_id for h in self.audit_after.hosts}
            or set(before_ups_by_id) != {u.ups_id for u in self.audit_after.ups_units}
            or set(before_circuits_by_id) != {c.circuit_id for c in self.audit_after.circuits}
            or any(
                h.ups_id != before_hosts_by_id[h.host_id].ups_id
                or h.circuit_id != before_hosts_by_id[h.host_id].circuit_id
                or h.cooler_dissipation_w != before_hosts_by_id[h.host_id].cooler_dissipation_w
                for h in self.audit_after.hosts
            )
            or any(
                u.circuit_id != before_ups_by_id[u.ups_id].circuit_id
                or u.telemetry_mode != before_ups_by_id[u.ups_id].telemetry_mode
                or u.has_bounded_telemetry != before_ups_by_id[u.ups_id].has_bounded_telemetry
                or u.telemetry_bounded_by_simulation
                != before_ups_by_id[u.ups_id].telemetry_bounded_by_simulation
                or u.rated_watts != before_ups_by_id[u.ups_id].rated_watts
                or u.continuous_limit_w != before_ups_by_id[u.ups_id].continuous_limit_w
                or u.surge_limit_w != before_ups_by_id[u.ups_id].surge_limit_w
                for u in self.audit_after.ups_units
            )
            or any(
                c.effective_voltage_v != before_circuits_by_id[c.circuit_id].effective_voltage_v
                or c.continuous_limit_w != before_circuits_by_id[c.circuit_id].continuous_limit_w
                or c.breaker_trip_w != before_circuits_by_id[c.circuit_id].breaker_trip_w
                or c.has_bounded_telemetry
                != before_circuits_by_id[c.circuit_id].has_bounded_telemetry
                for c in self.audit_after.circuits
            )
        ):
            raise GridValueError(
                "inconsistent plan: audit_before and audit_after must reference identical "
                "host, UPS, and circuit IDs and hardware limits"
            )
        if self.audit_before._specs != self.audit_after._specs:
            raise GridValueError(
                "inconsistent plan: audit_before and audit_after must share identical fleet specs"
            )
        if self._specs is not None:
            plan_specs = _validate_specs_tuple(self._specs, "inconsistent plan")
            if self.audit_before._specs is not None and plan_specs != self.audit_before._specs:
                raise GridValueError(
                    "inconsistent plan: plan fleet specs conflict with audit fleet specs"
                )
        elif self.audit_before._specs is not None:
            plan_specs = _validate_specs_tuple(self.audit_before._specs, "inconsistent plan")
            put(self, "_specs", plan_specs)
        else:
            raise GridValueError(
                "inconsistent plan: fleet specs are required to verify plan invariants"
            )
        spec_circuits, spec_ups, spec_hosts = plan_specs
        if self.audit_before._specs is None:
            _validate_audit_against_specs(
                self.audit_before,
                plan_specs,
                require_entity_specs=False,
                is_before_audit=True,
                enforce_min_pl1=False,
            )
            _validate_audit_against_specs(
                self.audit_after,
                plan_specs,
                require_entity_specs=False,
                is_before_audit=False,
                enforce_min_pl1=True,
            )
        else:
            for host, sh in zip(self.audit_before.hosts, spec_hosts, strict=True):
                if host.pl1_w != sh.uncapped_pl1_w or host.pl2_w != sh.uncapped_pl2_w:
                    raise GridValueError(
                        f"inconsistent plan: audit_before host {host.host_id!r} caps conflict "
                        "with uncapped HostRaplSpec limits"
                    )
            for host, sh in zip(self.audit_after.hosts, spec_hosts, strict=True):
                if (
                    host.pl1_w < sh.effective_min_pl1_w
                    or host.pl1_w > sh.uncapped_pl1_w
                    or host.pl2_w < host.pl1_w
                    or host.pl2_w > sh.uncapped_pl2_w
                ):
                    raise GridValueError(
                        f"inconsistent plan: audit_after host {host.host_id!r} caps violate "
                        "HostRaplSpec [effective_min_pl1_w, uncapped] bounds"
                    )
        if self.comparison.total_hosts != len(self.audit_after.hosts):
            raise GridValueError(
                "inconsistent plan: comparison.total_hosts does not match audit_after host count"
            )
        if self.comparison.uncapped_fleet_feasible != self.audit_before.feasible:
            raise GridValueError(
                "inconsistent plan: comparison.uncapped_fleet_feasible conflicts with "
                "audit_before.feasible"
            )
        valid_entity_ids = (
            {h.host_id for h in self.audit_after.hosts}
            | {u.ups_id for u in self.audit_after.ups_units}
            | {c.circuit_id for c in self.audit_after.circuits}
            | {"fleet"}
        )
        for violation in self.violations:
            if violation.entity_id not in valid_entity_ids:
                raise GridValueError(
                    f"inconsistent plan: violation entity_id {violation.entity_id!r} "
                    "does not match any host, UPS, circuit, or 'fleet'"
                )
        if self.violations != self.audit_after.violations:
            raise GridValueError("inconsistent plan: violations must match audit_after.violations")
        if self.feasible != (len(self.violations) == 0):
            raise GridValueError(
                f"inconsistent plan: feasible={self.feasible} with "
                f"{len(self.violations)} violation(s)"
            )
        if self.feasible != self.audit_after.feasible:
            raise GridValueError(
                f"inconsistent plan: feasible={self.feasible} conflicts with "
                f"audit_after.feasible={self.audit_after.feasible}"
            )

        has_unknown_ups = any(not su.has_bounded_telemetry for su in spec_ups)
        if has_unknown_ups:
            if self.feasible or self.status != RaplPlanStatus.UNKNOWN_TELEMETRY:
                raise GridValueError(
                    "inconsistent plan: uninstrumented UPS without bound requires "
                    "feasible=False and status=UNKNOWN_TELEMETRY"
                )
        else:
            infeasible_reasons = _min_cap_infeasibility_reasons(spec_circuits, spec_ups, spec_hosts)
            if infeasible_reasons:
                if self.feasible or self.status != RaplPlanStatus.INFEASIBLE:
                    raise GridValueError(
                        "inconsistent plan: minimum-cap infeasible fleet requires "
                        "feasible=False and status=INFEASIBLE"
                    )
            else:
                if not self.feasible or self.status != RaplPlanStatus.OPTIMAL:
                    raise GridValueError(
                        "inconsistent plan: feasible fleet requires "
                        "feasible=True and status=OPTIMAL"
                    )

        if self.feasible:
            if len(self.recommendations) != len(self.audit_after.hosts):
                raise GridValueError(
                    "inconsistent plan: feasible plan must provide one recommendation per host"
                )
            dec_ctx = Context(prec=_DEC_PREC)
            for rec, status, sh in zip(
                self.recommendations, self.audit_after.hosts, spec_hosts, strict=True
            ):
                if (
                    rec.host_id != status.host_id
                    or rec.ups_id != status.ups_id
                    or rec.circuit_id != status.circuit_id
                    or rec.recommended_pl1_w != status.pl1_w
                    or rec.recommended_pl2_w != status.pl2_w
                    or rec.steady_wall_w != status.steady_wall_w
                    or rec.surge_wall_w != status.surge_wall_w
                    or rec.perf_fraction != status.perf_fraction
                    or rec.effective_throughput != status.effective_throughput
                    or rec._host_spec != status._host_spec
                ):
                    raise GridValueError(
                        f"inconsistent plan: recommendation for {rec.host_id!r} does not match "
                        "audit_after host status"
                    )
                before = before_hosts_by_id[status.host_id]
                if (
                    rec.ups_id != before.ups_id
                    or rec.circuit_id != before.circuit_id
                    or rec.uncapped_pl1_w != before.pl1_w
                    or rec.uncapped_pl2_w != before.pl2_w
                    or status.pl1_w > before.pl1_w
                    or status.pl2_w > before.pl2_w
                    or rec._host_spec != before._host_spec
                ):
                    raise GridValueError(
                        f"inconsistent plan: recommendation for {rec.host_id!r} does not match "
                        "audit_before host status"
                    )
                if (
                    rec.recommended_pl1_w < sh.effective_min_pl1_w
                    or rec.recommended_pl1_w > sh.uncapped_pl1_w
                    or rec.recommended_pl2_w < rec.recommended_pl1_w
                    or rec.recommended_pl2_w > sh.uncapped_pl2_w
                    or rec.uncapped_pl1_w != sh.uncapped_pl1_w
                    or rec.uncapped_pl2_w != sh.uncapped_pl2_w
                ):
                    raise GridValueError(
                        f"inconsistent plan: recommendation for {rec.host_id!r} violates "
                        "HostRaplSpec [effective_min_pl1_w, uncapped] bounds"
                    )
                expected_pl1_red = max(
                    0.0,
                    float(dec_ctx.subtract(_dec(sh.uncapped_pl1_w), _dec(rec.recommended_pl1_w))),
                )
                expected_pl2_red = max(
                    0.0,
                    float(dec_ctx.subtract(_dec(sh.uncapped_pl2_w), _dec(rec.recommended_pl2_w))),
                )
                if (
                    rec.pl1_reduction_w != expected_pl1_red
                    or rec.pl2_reduction_w != expected_pl2_red
                    or (
                        rec.pl1_reduction_w == 0.0 and math.copysign(1.0, rec.pl1_reduction_w) < 0.0
                    )
                    or (
                        rec.pl2_reduction_w == 0.0 and math.copysign(1.0, rec.pl2_reduction_w) < 0.0
                    )
                ):
                    raise GridValueError(
                        f"inconsistent plan: recommendation for {rec.host_id!r} reduction "
                        "conflicts with exact uncapped - recommended delta"
                    )
        else:
            if self.audit_after != self.audit_before:
                raise GridValueError(
                    "inconsistent plan: infeasible plan must report audit_after == audit_before"
                )
            if self.recommendations:
                raise GridValueError(
                    "inconsistent plan: infeasible plan must not emit cap recommendations"
                )

        after_exact_tp = float(
            _dec_sum(
                sh.effective_throughput(h.pl1_w)
                for h, sh in zip(self.audit_after.hosts, spec_hosts, strict=True)
            )
        )
        expected_comparison = _build_fleet_comparison(
            spec_circuits,
            spec_ups,
            spec_hosts,
            uncapped_fleet_feasible=self.audit_before.feasible,
            feasible=self.feasible,
            capped_aggregate_effective_throughput=after_exact_tp,
            before_steady_wall_w=self.audit_before.total_steady_wall_w,
            after_steady_wall_w=self.audit_after.total_steady_wall_w,
            before_surge_wall_w=self.audit_before.total_surge_wall_w,
            after_surge_wall_w=self.audit_after.total_surge_wall_w,
        )
        if self.comparison != expected_comparison:
            raise GridValueError(
                "inconsistent plan: comparison conflicts with exact recomputed fleet metrics"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "simulation_only": self.simulation_only,
            "live_actuator_writes": self.live_actuator_writes,
            "live_clearance_granted": self.live_clearance_granted,
            "speculative_credit_w": self.speculative_credit_w,
            "feasible": self.feasible,
            "status": self.status.value,
            "recommendations": [item.to_dict() for item in self.recommendations],
            "comparison": self.comparison.to_dict(),
            "audit_before": self.audit_before.to_dict(),
            "audit_after": self.audit_after.to_dict(),
            "violations": [item.to_dict() for item in self.violations],
            "warnings": list(self.warnings),
        }


def _validate_fleet_references(
    circuits: Sequence[RaplCircuitSpec],
    ups_units: Sequence[RaplUpsSpec],
    hosts: Sequence[HostRaplSpec],
) -> None:
    for items, item_cls in (
        (circuits, RaplCircuitSpec),
        (ups_units, RaplUpsSpec),
        (hosts, HostRaplSpec),
    ):
        for item in items:
            if type(item) is not item_cls:
                raise GridValueError(
                    f"expected {item_cls.__name__} entries, got {type(item).__name__}"
                )
    if not circuits or not ups_units:
        raise GridValueError("at least one circuit and one UPS are required")
    if len(hosts) > _MAX_HOSTS:
        raise GridValueError(f"at most {_MAX_HOSTS} hosts are supported")
    _reject_duplicates((c.circuit_id for c in circuits), "circuit_id")
    _reject_duplicates((u.ups_id for u in ups_units), "ups_id")
    _reject_duplicates((h.host_id for h in hosts), "host_id")
    circuit_ids = {c.circuit_id for c in circuits}
    ups_ids = {u.ups_id for u in ups_units}
    for ups in ups_units:
        if ups.circuit_id not in circuit_ids:
            raise GridValueError(f"UPS {ups.ups_id!r}: unknown circuit_id {ups.circuit_id!r}")
    for host in hosts:
        if host.ups_id not in ups_ids:
            raise GridValueError(f"host {host.host_id!r}: unknown ups_id {host.ups_id!r}")


def _resolve_caps(
    hosts: Sequence[HostRaplSpec],
    caps: Mapping[str, HostRaplCap | tuple[float, float]] | Sequence[HostRaplCap] | None,
) -> dict[str, tuple[float, float]]:
    host_by_id = {h.host_id: h for h in hosts}
    resolved: dict[str, tuple[float, float]] = {
        h.host_id: (h.uncapped_pl1_w, h.uncapped_pl2_w) for h in hosts
    }
    if caps is None:
        return resolved

    entries: list[HostRaplCap] = []
    if isinstance(caps, Mapping):
        for host_id, raw_val in caps.items():
            _identifier(host_id, "cap host_id")
            if type(raw_val) is HostRaplCap:
                if raw_val.host_id != host_id:
                    raise GridValueError(
                        f"cap key {host_id!r} does not match "
                        f"HostRaplCap.host_id {raw_val.host_id!r}"
                    )
                entries.append(raw_val)
            elif type(raw_val) is tuple and len(raw_val) == 2:
                entries.append(HostRaplCap(host_id=host_id, pl1_w=raw_val[0], pl2_w=raw_val[1]))
            else:
                raise GridValueError(
                    f"cap for host {host_id!r} must be HostRaplCap or (pl1_w, pl2_w) tuple"
                )
    else:
        for item in caps:
            if type(item) is not HostRaplCap:
                raise GridValueError(
                    f"caps sequence entries must be HostRaplCap, got {type(item).__name__}"
                )
            entries.append(item)

    _reject_duplicates((cap.host_id for cap in entries), "cap host_id")
    for cap in entries:
        if cap.host_id not in host_by_id:
            raise GridValueError(f"cap references unknown host_id {cap.host_id!r}")
        host = host_by_id[cap.host_id]
        if cap.pl1_w > host.uncapped_pl1_w:
            raise GridValueError(
                f"cap for host {cap.host_id!r}: pl1_w ({cap.pl1_w}) exceeds "
                f"uncapped_pl1_w ({host.uncapped_pl1_w})"
            )
        if cap.pl2_w > host.uncapped_pl2_w:
            raise GridValueError(
                f"cap for host {cap.host_id!r}: pl2_w ({cap.pl2_w}) exceeds "
                f"uncapped_pl2_w ({host.uncapped_pl2_w})"
            )
        resolved[cap.host_id] = (cap.pl1_w, cap.pl2_w)
    return resolved


def evaluate_fleet_rapl_envelope(
    circuits: Sequence[RaplCircuitSpec],
    ups_units: Sequence[RaplUpsSpec],
    hosts: Sequence[HostRaplSpec],
    *,
    caps: Mapping[str, HostRaplCap | tuple[float, float]] | Sequence[HostRaplCap] | None = None,
) -> FleetEnvelopeAudit:
    """Audit steady-state PL1 and simultaneous PL2 surge envelopes across hosts, UPS, and circuits.

    All electrical checks run in deterministic integer microwatts independent of input order.
    Uninstrumented UPS banks without an explicit ``assumed_bounded_load_w`` simulation parameter
    are flagged ``HeadroomStatus.UNKNOWN`` and emit fail-closed violations on both the UPS and
    its parent branch circuit.
    """
    _validate_fleet_references(circuits, ups_units, hosts)
    ordered_circuits = sorted(circuits, key=lambda c: c.circuit_id)
    ordered_ups = sorted(ups_units, key=lambda u: u.ups_id)
    ordered_hosts = sorted(hosts, key=lambda h: h.host_id)
    cap_map = _resolve_caps(ordered_hosts, caps)

    ups_by_id = {u.ups_id: u for u in ordered_ups}
    hosts_by_ups: dict[str, list[HostRaplSpec]] = {u.ups_id: [] for u in ordered_ups}
    for host in ordered_hosts:
        hosts_by_ups[host.ups_id].append(host)
    ups_by_circuit: dict[str, list[RaplUpsSpec]] = {c.circuit_id: [] for c in ordered_circuits}
    for ups in ordered_ups:
        ups_by_circuit[ups.circuit_id].append(ups)

    violations: list[RaplViolation] = []
    warnings: list[str] = []
    host_statuses: list[HostEnvelopeStatus] = []
    host_steady_uw: dict[str, int] = {}
    host_surge_uw: dict[str, int] = {}

    for host in ordered_hosts:
        pl1_w, pl2_w = cap_map[host.host_id]
        host_steady_uw[host.host_id] = _host_wall_uw_ceil(host, pl1_w)
        host_surge_uw[host.host_id] = _host_wall_uw_ceil(host, pl2_w)
        cooler_w = host.effective_cooler_dissipation_w
        pl1_throttled = host.is_thermally_throttled(pl1_w)
        pl2_throttled = host.is_thermally_throttled(pl2_w)
        perf = host.perf_fraction(pl1_w)
        eff_tp = host.effective_throughput(pl1_w)

        if pl1_throttled:
            violations.append(
                RaplViolation(
                    kind=RaplViolationKind.THERMAL_THROTTLE_PL1,
                    entity_id=host.host_id,
                    observed=pl1_w,
                    limit=cooler_w,
                    unit="W",
                    message=(
                        f"host {host.host_id!r} steady PL1 ({pl1_w:.1f} W) exceeds cooler "
                        f"dissipation knee ({cooler_w:.1f} W)"
                    ),
                )
            )
        if pl2_throttled:
            violations.append(
                RaplViolation(
                    kind=RaplViolationKind.THERMAL_THROTTLE_PL2,
                    entity_id=host.host_id,
                    observed=pl2_w,
                    limit=cooler_w,
                    unit="W",
                    message=(
                        f"host {host.host_id!r} surge PL2 ({pl2_w:.1f} W) exceeds cooler "
                        f"dissipation knee ({cooler_w:.1f} W)"
                    ),
                )
            )
        ups = ups_by_id[host.ups_id]
        host_statuses.append(
            HostEnvelopeStatus(
                host_id=host.host_id,
                ups_id=host.ups_id,
                circuit_id=ups.circuit_id,
                pl1_w=pl1_w,
                pl2_w=pl2_w,
                steady_wall_w=_to_w(host_steady_uw[host.host_id]),
                surge_wall_w=_to_w(host_surge_uw[host.host_id]),
                perf_fraction=perf,
                effective_throughput=eff_tp,
                cooler_dissipation_w=cooler_w,
                steady_junction_temp_c=host.junction_temp_c(pl1_w),
                surge_junction_temp_c=host.junction_temp_c(pl2_w),
                thermal_throttled=pl1_throttled or pl2_throttled,
                _host_spec=host,
            )
        )

    ups_statuses: list[UpsEnvelopeStatus] = []
    ups_steady_uw_map: dict[str, int] = {}
    ups_surge_uw_map: dict[str, int] = {}

    for ups in ordered_ups:
        if ups.telemetry_bounded_by_simulation:
            warnings.append(
                f"UPS {ups.ups_id!r} is uninstrumented; using explicit simulation bound "
                f"of {ups.assumed_bounded_load_w:.1f} W"
            )
        if not ups.has_bounded_telemetry:
            violations.append(
                RaplViolation(
                    kind=RaplViolationKind.UPS_TELEMETRY_UNKNOWN,
                    entity_id=ups.ups_id,
                    observed=None,
                    limit=ups.rated_watts,
                    unit="telemetry",
                    message=(
                        f"UPS {ups.ups_id!r} is uninstrumented without an explicit "
                        "assumed_bounded_load_w simulation parameter; headroom is UNKNOWN"
                    ),
                )
            )
            ups_statuses.append(
                UpsEnvelopeStatus(
                    ups_id=ups.ups_id,
                    circuit_id=ups.circuit_id,
                    telemetry_mode=ups.telemetry_mode,
                    has_bounded_telemetry=False,
                    telemetry_bounded_by_simulation=False,
                    headroom_status=HeadroomStatus.UNKNOWN,
                    rated_watts=ups.rated_watts,
                    continuous_limit_w=ups.continuous_limit_w,
                    surge_limit_w=ups.surge_limit_w,
                    steady_output_w=None,
                    surge_output_w=None,
                    continuous_headroom_w=None,
                    surge_headroom_w=None,
                    steady_utilization_pct=None,
                    surge_utilization_pct=None,
                    _ups_spec=ups,
                )
            )
            continue

        base_uw = _ups_baseline_uw_ceil(ups)
        steady_uw = base_uw + sum(host_steady_uw[h.host_id] for h in hosts_by_ups[ups.ups_id])
        surge_uw = base_uw + sum(host_surge_uw[h.host_id] for h in hosts_by_ups[ups.ups_id])
        ups_steady_uw_map[ups.ups_id] = steady_uw
        ups_surge_uw_map[ups.ups_id] = surge_uw

        rated_w = ups.rated_watts
        cont_limit_w = ups.continuous_limit_w
        surge_limit_w = ups.surge_limit_w
        cont_limit_uw = ups._continuous_limit_uw()
        surge_limit_uw = ups._surge_limit_uw()
        if (
            rated_w is None
            or cont_limit_w is None
            or surge_limit_w is None
            or cont_limit_uw is None
            or surge_limit_uw is None
        ):
            raise GridValueError(f"UPS {ups.ups_id!r}: bounded UPS missing rated_watts")

        rated_uw = _to_uw_floor(rated_w)
        status_rated_w = _to_w(rated_uw)
        status_cont_limit_w = _to_w(cont_limit_uw) if cont_limit_uw > 0 else cont_limit_w
        status_surge_limit_w = _to_w(surge_limit_uw) if surge_limit_uw > 0 else surge_limit_w

        steady_w = _to_w(steady_uw)
        surge_w = _to_w(surge_uw)
        breached = False

        if steady_uw > cont_limit_uw:
            breached = True
            violations.append(
                RaplViolation(
                    kind=RaplViolationKind.UPS_CONTINUOUS_CEILING,
                    entity_id=ups.ups_id,
                    observed=steady_w,
                    limit=status_cont_limit_w,
                    unit="W",
                    message=(
                        f"UPS {ups.ups_id!r} steady PL1 output ({steady_w:.1f} W) exceeds "
                        f"continuous safe ceiling ({status_cont_limit_w:.1f} W)"
                    ),
                )
            )
        if surge_uw > surge_limit_uw:
            breached = True
            violations.append(
                RaplViolation(
                    kind=RaplViolationKind.UPS_SURGE_CEILING,
                    entity_id=ups.ups_id,
                    observed=surge_w,
                    limit=status_surge_limit_w,
                    unit="W",
                    message=(
                        f"UPS {ups.ups_id!r} simultaneous PL2 surge output ({surge_w:.1f} W) "
                        f"exceeds surge ceiling ({status_surge_limit_w:.1f} W)"
                    ),
                )
            )
        if surge_uw > rated_uw:
            breached = True
            violations.append(
                RaplViolation(
                    kind=RaplViolationKind.UPS_RATED_OVERLOAD,
                    entity_id=ups.ups_id,
                    observed=surge_w,
                    limit=status_rated_w,
                    unit="W",
                    message=(
                        f"UPS {ups.ups_id!r} simultaneous PL2 surge output ({surge_w:.1f} W) "
                        f"exceeds rated inverter capacity ({status_rated_w:.1f} W)"
                    ),
                )
            )

        ups_statuses.append(
            UpsEnvelopeStatus(
                ups_id=ups.ups_id,
                circuit_id=ups.circuit_id,
                telemetry_mode=ups.telemetry_mode,
                has_bounded_telemetry=True,
                telemetry_bounded_by_simulation=ups.telemetry_bounded_by_simulation,
                headroom_status=HeadroomStatus.BREACH if breached else HeadroomStatus.OK,
                rated_watts=status_rated_w,
                continuous_limit_w=status_cont_limit_w,
                surge_limit_w=status_surge_limit_w,
                steady_output_w=steady_w,
                surge_output_w=surge_w,
                continuous_headroom_w=_to_w(cont_limit_uw - steady_uw),
                surge_headroom_w=_to_w(surge_limit_uw - surge_uw),
                steady_utilization_pct=100.0 * steady_uw / rated_uw,
                surge_utilization_pct=100.0 * surge_uw / rated_uw,
                _ups_spec=ups,
            )
        )

    circuit_statuses: list[CircuitEnvelopeStatus] = []
    all_circuits_bounded = True
    fleet_steady_uw = 0
    fleet_surge_uw = 0

    for circuit in ordered_circuits:
        attached = ups_by_circuit[circuit.circuit_id]
        unbounded_ups = [u.ups_id for u in attached if not u.has_bounded_telemetry]
        if unbounded_ups:
            all_circuits_bounded = False
            violations.append(
                RaplViolation(
                    kind=RaplViolationKind.CIRCUIT_TELEMETRY_UNKNOWN,
                    entity_id=circuit.circuit_id,
                    observed=None,
                    limit=circuit.continuous_limit_w,
                    unit="telemetry",
                    message=(
                        f"circuit {circuit.circuit_id!r} headroom is UNKNOWN due to uninstrumented "
                        f"UPS bank(s): {', '.join(unbounded_ups)}"
                    ),
                )
            )
            circuit_statuses.append(
                CircuitEnvelopeStatus(
                    circuit_id=circuit.circuit_id,
                    effective_voltage_v=circuit.effective_voltage_v,
                    continuous_limit_w=circuit.continuous_limit_w,
                    breaker_trip_w=circuit.breaker_trip_w,
                    has_bounded_telemetry=False,
                    headroom_status=HeadroomStatus.UNKNOWN,
                    steady_wall_w=None,
                    surge_wall_w=None,
                    continuous_headroom_w=None,
                    surge_nec_headroom_w=None,
                    breaker_trip_headroom_w=None,
                    steady_nec_utilization_pct=None,
                    surge_nec_utilization_pct=None,
                    surge_trip_utilization_pct=None,
                    _circuit_spec=circuit,
                )
            )
            continue

        bg_uw = _to_uw_ceil(circuit.background_wall_w)
        c_steady_uw = bg_uw + sum(
            _div_uw_ceil(ups_steady_uw_map[u.ups_id], u.ups_efficiency) for u in attached
        )
        c_surge_uw = bg_uw + sum(
            _div_uw_ceil(ups_surge_uw_map[u.ups_id], u.ups_efficiency) for u in attached
        )
        fleet_steady_uw += c_steady_uw
        fleet_surge_uw += c_surge_uw

        cont_limit_uw = circuit._continuous_limit_uw()
        trip_limit_uw = circuit._breaker_trip_uw()
        status_cont_limit_w = _to_w(cont_limit_uw)
        status_trip_limit_w = _to_w(trip_limit_uw)
        c_steady_w = _to_w(c_steady_uw)
        c_surge_w = _to_w(c_surge_uw)
        breached = False

        if c_steady_uw > cont_limit_uw:
            breached = True
            violations.append(
                RaplViolation(
                    kind=RaplViolationKind.CIRCUIT_NEC_CONTINUOUS_CEILING,
                    entity_id=circuit.circuit_id,
                    observed=c_steady_w,
                    limit=status_cont_limit_w,
                    unit="W",
                    message=(
                        f"circuit {circuit.circuit_id!r} steady PL1 wall draw ({c_steady_w:.1f} W) "
                        f"exceeds NEC continuous ceiling ({status_cont_limit_w:.1f} W)"
                    ),
                )
            )
        if c_surge_uw > cont_limit_uw:
            breached = True
            violations.append(
                RaplViolation(
                    kind=RaplViolationKind.CIRCUIT_NEC_SURGE_CEILING,
                    entity_id=circuit.circuit_id,
                    observed=c_surge_w,
                    limit=status_cont_limit_w,
                    unit="W",
                    message=(
                        f"circuit {circuit.circuit_id!r} simultaneous PL2 surge wall draw "
                        f"({c_surge_w:.1f} W) exceeds NEC continuous ceiling "
                        f"({status_cont_limit_w:.1f} W)"
                    ),
                )
            )
        if c_surge_uw > trip_limit_uw:
            breached = True
            violations.append(
                RaplViolation(
                    kind=RaplViolationKind.CIRCUIT_BREAKER_TRIP_CEILING,
                    entity_id=circuit.circuit_id,
                    observed=c_surge_w,
                    limit=status_trip_limit_w,
                    unit="W",
                    message=(
                        f"circuit {circuit.circuit_id!r} simultaneous PL2 surge wall draw "
                        f"({c_surge_w:.1f} W) exceeds breaker trip ceiling "
                        f"({status_trip_limit_w:.1f} W)"
                    ),
                )
            )

        circuit_statuses.append(
            CircuitEnvelopeStatus(
                circuit_id=circuit.circuit_id,
                effective_voltage_v=circuit.effective_voltage_v,
                continuous_limit_w=status_cont_limit_w,
                breaker_trip_w=status_trip_limit_w,
                has_bounded_telemetry=True,
                headroom_status=HeadroomStatus.BREACH if breached else HeadroomStatus.OK,
                steady_wall_w=c_steady_w,
                surge_wall_w=c_surge_w,
                continuous_headroom_w=_to_w(cont_limit_uw - c_steady_uw),
                surge_nec_headroom_w=_to_w(cont_limit_uw - c_surge_uw),
                breaker_trip_headroom_w=_to_w(trip_limit_uw - c_surge_uw),
                steady_nec_utilization_pct=100.0 * c_steady_uw / cont_limit_uw,
                surge_nec_utilization_pct=100.0 * c_surge_uw / cont_limit_uw,
                surge_trip_utilization_pct=100.0 * c_surge_uw / trip_limit_uw,
                _circuit_spec=circuit,
            )
        )

    total_throughput = float(_dec_sum(h.effective_throughput for h in host_statuses))
    return FleetEnvelopeAudit(
        feasible=len(violations) == 0,
        hosts=tuple(host_statuses),
        ups_units=tuple(ups_statuses),
        circuits=tuple(circuit_statuses),
        violations=tuple(violations),
        warnings=tuple(warnings),
        total_steady_wall_w=_to_w(fleet_steady_uw) if all_circuits_bounded else None,
        total_surge_wall_w=_to_w(fleet_surge_uw) if all_circuits_bounded else None,
        aggregate_effective_throughput=total_throughput,
        _specs=(tuple(ordered_circuits), tuple(ordered_ups), tuple(ordered_hosts)),
    )


def _host_kkt_params(
    host: HostRaplSpec,
    lo: float,
    hi: float,
    ups_efficiency: float = 1.0,
) -> tuple[bool, float, float, float, float]:
    """Return (is_near_linear, coeff, slope, tau_at_hi, tau_at_lo) for KKT water-filling."""
    alpha = host.vf_exponent
    coeff = host.throughput_weight * alpha / (host.uncapped_pl1_w**alpha)
    slope = 1.0 / (host.psu_efficiency * ups_efficiency)
    if 1.0 - alpha <= _NEAR_LINEAR_EPS:
        marginal = coeff / slope
        return True, coeff, slope, marginal, marginal
    tau_at_hi = coeff * (hi ** (alpha - 1.0)) / slope
    tau_at_lo = coeff * (lo ** (alpha - 1.0)) / slope
    if lo < hi and tau_at_lo <= tau_at_hi:
        return True, coeff, slope, tau_at_hi, tau_at_hi
    return False, coeff, slope, tau_at_hi, tau_at_lo


def _solve_ups_waterfill(
    hosts: Sequence[HostRaplSpec],
    lows: Sequence[float],
    highs: Sequence[float],
    budget_pkg_wall_w: float,
    min_tau: float,
) -> list[float]:
    """Solve single-UPS concave throughput maximization for fixed circuit multiplier floor."""
    if not hosts:
        return []

    def _cap_at(host: HostRaplSpec, lo: float, hi: float, tau: float) -> float:
        if lo >= hi or tau <= 0.0:
            return hi
        near_linear, coeff, slope, tau_at_hi, tau_at_lo = _host_kkt_params(host, lo, hi)
        if coeff <= 0.0:
            return lo
        if tau <= tau_at_hi:
            return hi
        if near_linear or tau >= tau_at_lo:
            return lo
        alpha = host.vf_exponent
        log_lo = math.log(lo)
        log_hi = math.log(hi)
        log_raw = (math.log(coeff) - math.log(tau) - math.log(slope)) / (1.0 - alpha)
        if log_raw <= log_lo:
            return lo
        if log_raw >= log_hi:
            return hi
        val = math.exp(log_raw)
        if val <= lo:
            return lo
        if val >= hi:
            return hi
        return float(val)

    def _usage(tau: float) -> tuple[float, list[float]]:
        caps = [_cap_at(h, lo, hi, tau) for h, lo, hi in zip(hosts, lows, highs, strict=True)]
        used = sum(p / h.psu_efficiency for h, p in zip(hosts, caps, strict=True))
        return used, caps

    used_at_floor, caps_at_floor = _usage(min_tau)
    if used_at_floor <= budget_pkg_wall_w:
        return caps_at_floor

    tau_lo = min_tau
    tau_hi = max(min_tau * 2.0, 1e-6)
    min_pos_tau_hi: float | None = None
    all_positive_hi = True
    for host, lo, hi in zip(hosts, lows, highs, strict=True):
        _, _, _, host_tau_at_hi, host_tau_at_lo = _host_kkt_params(host, lo, hi)
        tau_hi = max(tau_hi, host_tau_at_lo * 1.05)
        if lo < hi:
            if host_tau_at_hi > 0.0:
                min_pos_tau_hi = (
                    host_tau_at_hi
                    if min_pos_tau_hi is None
                    else min(min_pos_tau_hi, host_tau_at_hi)
                )
            else:
                all_positive_hi = False

    if all_positive_hi and min_pos_tau_hi is not None and min_pos_tau_hi > tau_lo:
        if _usage(min_pos_tau_hi)[0] > budget_pkg_wall_w:
            tau_lo = min_pos_tau_hi
        else:
            tau_hi = min(tau_hi, min_pos_tau_hi)

    for _ in range(_BISECTION_STEPS):
        if tau_lo > 0.0 and tau_hi / tau_lo > 4.0:
            mid = math.exp(0.5 * (math.log(tau_lo) + math.log(tau_hi)))
        else:
            mid = 0.5 * (tau_lo + tau_hi)
        if mid in (tau_lo, tau_hi):
            break
        used_mid, _ = _usage(mid)
        if used_mid > budget_pkg_wall_w:
            tau_lo = mid
        else:
            tau_hi = mid

    used_hi, caps_hi = _usage(tau_hi)
    rem_wall = budget_pkg_wall_w - used_hi
    if rem_wall > 0.0:
        _, caps_lo = _usage(tau_lo)
        candidates: list[tuple[float, str, int]] = []
        for idx, (host, lo, hi) in enumerate(zip(hosts, lows, highs, strict=True)):
            upper = min(hi, caps_lo[idx])
            if upper > caps_hi[idx]:
                near_linear, coeff, slope, tau_at_hi, _ = _host_kkt_params(host, lo, hi)
                if near_linear:
                    marginal = tau_at_hi
                else:
                    safe_pkg = max(caps_hi[idx], _MIN_POWER_W)
                    marginal = coeff * (safe_pkg ** (host.vf_exponent - 1.0)) / slope
                candidates.append((-marginal, host.host_id, idx))
        candidates.sort()
        for _, _, idx in candidates:
            if rem_wall <= 0.0:
                break
            host = hosts[idx]
            upper = min(highs[idx], caps_lo[idx])
            avail_pkg = upper - caps_hi[idx]
            if avail_pkg <= 0.0:
                continue
            add_pkg = min(avail_pkg, rem_wall * host.psu_efficiency)
            caps_hi[idx] = min(upper, caps_hi[idx] + add_pkg)
            rem_wall -= add_pkg / host.psu_efficiency
    return caps_hi


def _solve_circuit_waterfill(
    circuit: RaplCircuitSpec,
    attached_ups: Sequence[RaplUpsSpec],
    hosts_by_ups: Mapping[str, Sequence[HostRaplSpec]],
    lows_by_host: Mapping[str, float],
    highs_by_host: Mapping[str, float],
    ups_limit_w: Mapping[str, float],
    circuit_limit_w: float,
) -> dict[str, float]:
    """Exact 2-level nested KKT water-filling for one branch circuit."""
    ups_pkg_budget: dict[str, float] = {}
    fixed_circuit_wall = circuit.background_wall_w
    for ups in attached_ups:
        ups_hosts = hosts_by_ups[ups.ups_id]
        idle_sum = sum(h.idle_wall_w for h in ups_hosts)
        fixed_ups = ups.baseline_load_w + idle_sum
        ups_pkg_budget[ups.ups_id] = max(0.0, ups_limit_w[ups.ups_id] - fixed_ups)
        fixed_circuit_wall += fixed_ups / ups.ups_efficiency
    circuit_pkg_budget = max(0.0, circuit_limit_w - fixed_circuit_wall)

    def _eval_lambda(lam: float) -> tuple[float, dict[str, float]]:
        total_pkg_circuit = 0.0
        result: dict[str, float] = {}
        for ups in attached_ups:
            ups_hosts = hosts_by_ups[ups.ups_id]
            lows = [lows_by_host[h.host_id] for h in ups_hosts]
            highs = [highs_by_host[h.host_id] for h in ups_hosts]
            caps = _solve_ups_waterfill(
                ups_hosts,
                lows,
                highs,
                ups_pkg_budget[ups.ups_id],
                lam / ups.ups_efficiency,
            )
            ups_pkg_used = sum(p / h.psu_efficiency for h, p in zip(ups_hosts, caps, strict=True))
            total_pkg_circuit += ups_pkg_used / ups.ups_efficiency
            for h, cap in zip(ups_hosts, caps, strict=True):
                result[h.host_id] = cap
        return total_pkg_circuit, result

    used_zero, caps_zero = _eval_lambda(0.0)
    if used_zero <= circuit_pkg_budget:
        return caps_zero

    lam_lo = 0.0
    lam_hi = 1e-6
    min_pos_lam_hi: float | None = None
    all_positive_hi = True
    for ups in attached_ups:
        for host in hosts_by_ups[ups.ups_id]:
            lo = lows_by_host[host.host_id]
            hi = highs_by_host[host.host_id]
            _, _, _, host_lam_at_hi, host_lam_at_lo = _host_kkt_params(
                host, lo, hi, ups.ups_efficiency
            )
            lam_hi = max(lam_hi, host_lam_at_lo * 1.05)
            if lo < hi:
                if host_lam_at_hi > 0.0:
                    min_pos_lam_hi = (
                        host_lam_at_hi
                        if min_pos_lam_hi is None
                        else min(min_pos_lam_hi, host_lam_at_hi)
                    )
                else:
                    all_positive_hi = False

    if all_positive_hi and min_pos_lam_hi is not None and min_pos_lam_hi > lam_lo:
        if _eval_lambda(min_pos_lam_hi)[0] > circuit_pkg_budget:
            lam_lo = min_pos_lam_hi
        else:
            lam_hi = min(lam_hi, min_pos_lam_hi)

    for _ in range(_BISECTION_STEPS):
        if lam_lo > 0.0 and lam_hi / lam_lo > 4.0:
            mid = math.exp(0.5 * (math.log(lam_lo) + math.log(lam_hi)))
        else:
            mid = 0.5 * (lam_lo + lam_hi)
        if mid in (lam_lo, lam_hi):
            break
        used_mid, _ = _eval_lambda(mid)
        if used_mid > circuit_pkg_budget:
            lam_lo = mid
        else:
            lam_hi = mid

    used_hi, caps_hi = _eval_lambda(lam_hi)
    rem_circuit_wall = circuit_pkg_budget - used_hi
    if rem_circuit_wall > 0.0:
        _, caps_lo = _eval_lambda(lam_lo)
        ups_rem_wall: dict[str, float] = {}
        for ups in attached_ups:
            used_u = sum(caps_hi[h.host_id] / h.psu_efficiency for h in hosts_by_ups[ups.ups_id])
            ups_rem_wall[ups.ups_id] = max(0.0, ups_pkg_budget[ups.ups_id] - used_u)

        circuit_candidates: list[tuple[float, str, RaplUpsSpec, HostRaplSpec]] = []
        for ups in attached_ups:
            for host in hosts_by_ups[ups.ups_id]:
                hid = host.host_id
                lo = lows_by_host[hid]
                hi = highs_by_host[hid]
                upper = min(hi, caps_lo[hid])
                if upper > caps_hi[hid]:
                    near_linear, coeff, slope_c, lam_at_hi, _ = _host_kkt_params(
                        host, lo, hi, ups.ups_efficiency
                    )
                    if near_linear:
                        marginal = lam_at_hi
                    else:
                        safe_pkg = max(caps_hi[hid], _MIN_POWER_W)
                        marginal = coeff * (safe_pkg ** (host.vf_exponent - 1.0)) / slope_c
                    circuit_candidates.append((-marginal, hid, ups, host))
        circuit_candidates.sort(key=lambda item: (item[0], item[1]))
        for _, hid, ups, host in circuit_candidates:
            if rem_circuit_wall <= 0.0:
                break
            upper = min(highs_by_host[hid], caps_lo[hid])
            avail_pkg = upper - caps_hi[hid]
            u_rem = ups_rem_wall[ups.ups_id]
            if avail_pkg <= 0.0 or u_rem <= 0.0:
                continue
            max_pkg_by_ups = u_rem * host.psu_efficiency
            max_pkg_by_circuit = rem_circuit_wall * host.psu_efficiency * ups.ups_efficiency
            add_pkg = min(avail_pkg, max_pkg_by_ups, max_pkg_by_circuit)
            if add_pkg <= 0.0:
                continue
            caps_hi[hid] = min(upper, caps_hi[hid] + add_pkg)
            delta_ups_wall = add_pkg / host.psu_efficiency
            ups_rem_wall[ups.ups_id] = max(0.0, u_rem - delta_ups_wall)
            rem_circuit_wall -= delta_ups_wall / ups.ups_efficiency
    return caps_hi


def _conservative_uw_caps(
    circuit: RaplCircuitSpec,
    attached_ups: Sequence[RaplUpsSpec],
    hosts_by_ups: Mapping[str, Sequence[HostRaplSpec]],
    raw_caps: Mapping[str, float],
    min_w: Mapping[str, float],
    max_w: Mapping[str, float],
    ups_limit_uw: Mapping[str, int],
    circuit_limit_uw: int,
) -> dict[str, float]:
    """Floor caps to conservative microwatts and trim any rounding excess."""
    caps_w: dict[str, float] = {}
    lo_uw_map: dict[str, int] = {}
    for ups in attached_ups:
        for host in hosts_by_ups[ups.ups_id]:
            hid = host.host_id
            lo_uw = _to_uw_ceil(min_w[hid])
            hi_uw = _to_uw_floor(max_w[hid])
            lo_uw_map[hid] = lo_uw
            if lo_uw > hi_uw:
                caps_w[hid] = min_w[hid]
            else:
                floored = _to_uw_floor(raw_caps[hid])
                caps_w[hid] = _to_w(max(lo_uw, min(hi_uw, floored)))

    def _marginal_per_wall_w(host: HostRaplSpec, pkg_w: float, ups_eff: float) -> float:
        safe_pkg = max(pkg_w, _MIN_POWER_W)
        alpha = host.vf_exponent
        deriv = (
            host.throughput_weight
            * alpha
            * (safe_pkg ** (alpha - 1.0))
            / (host.uncapped_pl1_w**alpha)
        )
        return float(deriv * host.psu_efficiency * ups_eff)

    def _trim_host(hid: str, step_uw: int) -> None:
        cur_uw = _to_uw_floor(caps_w[hid])
        next_uw = cur_uw - step_uw
        if next_uw >= lo_uw_map[hid]:
            caps_w[hid] = _to_w(next_uw)
        else:
            caps_w[hid] = min_w[hid]

    def _ups_load_uw(ups: RaplUpsSpec) -> int:
        return _ups_baseline_uw_ceil(ups) + sum(
            _host_wall_uw_ceil(h, caps_w[h.host_id]) for h in hosts_by_ups[ups.ups_id]
        )

    for ups in attached_ups:
        limit_uw = ups_limit_uw[ups.ups_id]
        while True:
            excess_uw = _ups_load_uw(ups) - limit_uw
            if excess_uw <= 0:
                break
            candidates = [
                h for h in hosts_by_ups[ups.ups_id] if caps_w[h.host_id] > min_w[h.host_id]
            ]
            if not candidates:
                break
            victim = min(
                candidates,
                key=lambda h: (_marginal_per_wall_w(h, caps_w[h.host_id], 1.0), h.host_id),
            )
            step = max(1, math.ceil(excess_uw * victim.psu_efficiency))
            _trim_host(victim.host_id, step)

    def _circuit_load_uw() -> int:
        return _to_uw_ceil(circuit.background_wall_w) + sum(
            _div_uw_ceil(_ups_load_uw(ups), ups.ups_efficiency) for ups in attached_ups
        )

    while True:
        excess_uw = _circuit_load_uw() - circuit_limit_uw
        if excess_uw <= 0:
            break
        circuit_candidates = [
            (ups, h)
            for ups in attached_ups
            for h in hosts_by_ups[ups.ups_id]
            if caps_w[h.host_id] > min_w[h.host_id]
        ]
        if not circuit_candidates:
            break
        victim_ups, victim = min(
            circuit_candidates,
            key=lambda pair: (
                _marginal_per_wall_w(pair[1], caps_w[pair[1].host_id], pair[0].ups_efficiency),
                pair[1].host_id,
            ),
        )
        step = max(1, math.ceil(excess_uw * victim.psu_efficiency * victim_ups.ups_efficiency))
        _trim_host(victim.host_id, step)

    return caps_w


def _prune_1d_pareto_dec(cands: list[tuple[int, Decimal]]) -> list[tuple[int, Decimal]]:
    """Keep strictly increasing (cost, value) Pareto skyline for 1D maximization."""
    cands.sort(key=lambda item: (item[0], -item[1]))
    out: list[tuple[int, Decimal]] = []
    best_val = Decimal(-1)
    for cost, val in cands:
        if val > best_val:
            out.append((cost, val))
            best_val = val
    return out


def _prune_3d_pareto_int(cands: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """Discard states (s, g, v) dominated by an earlier (s' <= s, g' <= g, v' >= v)."""
    cands.sort(key=lambda item: (item[0], item[1], -item[2]))
    sky_g: list[int] = []
    sky_v: list[int] = []
    out: list[tuple[int, int, int]] = []
    for st_s, st_g, val in cands:
        idx = bisect_right(sky_g, st_g) - 1
        if idx >= 0 and sky_v[idx] >= val:
            continue
        out.append((st_s, st_g, val))
        if idx >= 0 and sky_g[idx] == st_g:
            sky_v[idx] = val
            start = idx + 1
        else:
            start = idx + 1
            sky_g.insert(start, st_g)
            sky_v.insert(start, val)
            start += 1
        end = start
        n_sky = len(sky_v)
        while end < n_sky and sky_v[end] <= val:
            end += 1
        if end > start:
            del sky_g[start:end]
            del sky_v[start:end]
    return out


def _prune_3d_pareto_dec(cands: list[tuple[int, int, Decimal]]) -> list[tuple[int, int, Decimal]]:
    """Discard states (s, g, tp) dominated by an earlier (s' <= s, g' <= g, tp' >= tp)."""
    cands.sort(key=lambda item: (item[0], item[1], -item[2]))
    sky_g: list[int] = []
    sky_tp: list[Decimal] = []
    out: list[tuple[int, int, Decimal]] = []
    for st_s, st_g, tp_val in cands:
        idx = bisect_right(sky_g, st_g) - 1
        if idx >= 0 and sky_tp[idx] >= tp_val:
            continue
        out.append((st_s, st_g, tp_val))
        if idx >= 0 and sky_g[idx] == st_g:
            sky_tp[idx] = tp_val
            start = idx + 1
        else:
            start = idx + 1
            sky_g.insert(start, st_g)
            sky_tp.insert(start, tp_val)
            start += 1
        end = start
        n_sky = len(sky_tp)
        while end < n_sky and sky_tp[end] <= tp_val:
            end += 1
        if end > start:
            del sky_g[start:end]
            del sky_tp[start:end]
    return out


def _count_1d_ub(
    groups: Sequence[tuple[int, int, int, tuple[Decimal, ...]]],
    order: Sequence[int],
    pos: int,
    rem_cap: int,
    use_surge: bool,
) -> int:
    """Exact prefix-packing upper bound on remaining host count for one resource dimension."""
    if rem_cap <= 0:
        return 0
    ub = 0
    rem = rem_cap
    for idx in order:
        if idx < pos:
            continue
        st_uw, sg_uw, mult, _ = groups[idx]
        w = sg_uw if use_surge else st_uw
        if w > rem:
            break
        take = rem // w
        if take >= mult:
            ub += mult
            rem -= mult * w
        else:
            ub += take
            break
    return ub


def _build_tp_runs(
    groups: Sequence[tuple[int, int, int, tuple[Decimal, ...]]],
    dec_ctx: Context,
) -> tuple[
    list[tuple[int, int, int, Decimal, int]],
    list[tuple[int, int, int, Decimal, int]],
]:
    """Expand group prefix sums into merged constant-throughput runs sorted by density."""
    runs: list[tuple[int, int, int, Decimal, int]] = []
    for g_idx, (st_uw, sg_uw, mult, tp_pref) in enumerate(groups):
        if mult <= 0:
            continue
        cur_tp = dec_ctx.subtract(tp_pref[1], tp_pref[0])
        cur_cnt = 1
        for j in range(2, mult + 1):
            step_tp = dec_ctx.subtract(tp_pref[j], tp_pref[j - 1])
            if step_tp == cur_tp:
                cur_cnt += 1
            else:
                runs.append((g_idx, st_uw, sg_uw, cur_tp, cur_cnt))
                cur_tp = step_tp
                cur_cnt = 1
        runs.append((g_idx, st_uw, sg_uw, cur_tp, cur_cnt))
    by_s = sorted(runs, key=lambda r: (-dec_ctx.divide(r[3], Decimal(r[1])), -r[3], r[0]))
    by_g = sorted(runs, key=lambda r: (-dec_ctx.divide(r[3], Decimal(r[2])), -r[3], r[0]))
    return by_s, by_g


def _tp_1d_ub(
    runs: Sequence[tuple[int, int, int, Decimal, int]],
    pos: int,
    rem_cap: int,
    use_surge: bool,
    dec_ctx: Context,
) -> Decimal:
    """Exact sound fractional knapsack upper bound on remaining throughput for one dimension."""
    if rem_cap <= 0:
        return Decimal(0)
    ub = Decimal(0)
    rem = rem_cap
    for g_idx, st_uw, sg_uw, tp_val, mult in runs:
        if g_idx < pos:
            continue
        w = sg_uw if use_surge else st_uw
        full = w * mult
        if full <= rem:
            ub = dec_ctx.add(ub, dec_ctx.multiply(tp_val, Decimal(mult)))
            rem -= full
            if rem == 0:
                break
        else:
            q, r = divmod(rem, w)
            if q:
                ub = dec_ctx.add(ub, dec_ctx.multiply(tp_val, Decimal(q)))
            if r:
                frac = dec_ctx.divide(dec_ctx.multiply(tp_val, Decimal(r)), Decimal(w))
                guard = dec_ctx.multiply(tp_val, Decimal("1e-50"))
                ub = dec_ctx.add(ub, dec_ctx.add(frac, guard))
            break
    return ub


def _solve_single_ups_count(
    groups: Sequence[tuple[int, int, int, tuple[Decimal, ...]]],
    s_max: int,
    g_max: int,
) -> int:
    """Exact maximum simultaneous uncapped host count on one independent UPS."""
    if not groups:
        return 0
    tot_s = sum(s * m for s, _, m, _ in groups)
    tot_g = sum(g * m for _, g, m, _ in groups)
    tot_c = sum(m for _, _, m, _ in groups)
    if tot_s <= s_max and tot_g <= g_max:
        return tot_c
    all_eq = all(s == g for s, g, _, _ in groups)
    if tot_s <= s_max or g_max <= s_max or all_eq:
        rem_cap = min(s_max, g_max) if all_eq else g_max
        best = 0
        for _, g, m, _ in sorted(groups, key=lambda x: (x[1], x[0])):
            if g > rem_cap:
                break
            take = min(m, rem_cap // g)
            best += take
            rem_cap -= take * g
        return best

    # Greedy lower bound across balanced and single-dimension orderings.
    s_scale = max(s_max, 1)
    g_scale = max(g_max, 1)
    bb_groups = sorted(groups, key=lambda x: (x[0] / s_scale + x[1] / g_scale, x[1], x[0]))
    best_c = 0
    for order in (
        bb_groups,
        sorted(groups, key=lambda x: (x[0], x[1])),
        sorted(groups, key=lambda x: (x[1], x[0])),
        sorted(groups, key=lambda x: (max(x[0] / s_scale, x[1] / g_scale), x[1], x[0])),
    ):
        cs = 0
        cg = 0
        cc = 0
        for s, g, m, _ in order:
            take = min(m, (s_max - cs) // s, (g_max - cg) // g)
            cs += take * s
            cg += take * g
            cc += take
        if cc > best_c:
            best_c = cc

    n_g = len(bb_groups)
    order_s = sorted(range(n_g), key=lambda i: (bb_groups[i][0], bb_groups[i][1]))
    order_g = sorted(range(n_g), key=lambda i: (bb_groups[i][1], bb_groups[i][0]))
    root_ub = min(
        _count_1d_ub(bb_groups, order_s, 0, s_max, False),
        _count_1d_ub(bb_groups, order_g, 0, g_max, True),
    )
    if best_c >= root_ub:
        return best_c

    # Exact 2D Pareto DP with sound residual-slack collapse.
    dp_groups = sorted(groups, key=lambda x: (-x[0], -x[1]))
    rem_s = [0] * (n_g + 1)
    rem_g = [0] * (n_g + 1)
    for i in range(n_g - 1, -1, -1):
        s, g, m, _ = dp_groups[i]
        rem_s[i] = rem_s[i + 1] + m * s
        rem_g[i] = rem_g[i + 1] + m * g

    states: list[tuple[int, int, int]] = [(0, 0, 0)]
    dp_complete = True
    for i, (s, g, m, _) in enumerate(dp_groups):
        dead_s = s_max - rem_s[i + 1]
        dead_g = g_max - rem_g[i + 1]
        new_cands: list[tuple[int, int, int]] = []
        for st_s, st_g, st_c in states:
            new_cands.append((0 if st_s <= dead_s else st_s, 0 if st_g <= dead_g else st_g, st_c))
            ns = st_s
            ng = st_g
            for j in range(1, m + 1):
                ns += s
                ng += g
                if ns > s_max or ng > g_max:
                    break
                new_cands.append((0 if ns <= dead_s else ns, 0 if ng <= dead_g else ng, st_c + j))
        states = _prune_3d_pareto_int(new_cands)
        if len(states) > _UPS_PARETO_STATE_LIMIT:
            dp_complete = False
            break

    if dp_complete:
        return max(item[2] for item in states)

    # Exact grouped branch-and-bound fallback with dual prefix upper bounds.
    def _dfs(pos: int, cur_c: int, cur_s: int, cur_g: int) -> None:
        nonlocal best_c
        if cur_c > best_c:
            best_c = cur_c
        if pos == n_g:
            return
        rem_cap_s = s_max - cur_s
        rem_cap_g = g_max - cur_g
        ub = min(
            _count_1d_ub(bb_groups, order_s, pos, rem_cap_s, False),
            _count_1d_ub(bb_groups, order_g, pos, rem_cap_g, True),
        )
        if cur_c + ub <= best_c:
            return
        s, g, m, _ = bb_groups[pos]
        max_take = min(m, rem_cap_s // s, rem_cap_g // g)
        for take in range(max_take, -1, -1):
            _dfs(pos + 1, cur_c + take, cur_s + take * s, cur_g + take * g)

    _dfs(0, 0, 0, 0)
    return best_c


def _solve_single_ups_tp(
    groups: Sequence[tuple[int, int, int, tuple[Decimal, ...]]],
    s_max: int,
    g_max: int,
    dec_ctx: Context,
) -> Decimal:
    """Exact maximum uncapped aggregate effective throughput on one independent UPS."""
    if not groups:
        return Decimal(0)
    tot_s = sum(s * m for s, _, m, _ in groups)
    tot_g = sum(g * m for _, g, m, _ in groups)
    if tot_s <= s_max and tot_g <= g_max:
        total_tp = Decimal(0)
        for _, _, m, tp_pref in groups:
            total_tp = dec_ctx.add(total_tp, tp_pref[m])
        return total_tp

    n_g = len(groups)
    all_eq = all(s == g for s, g, _, _ in groups)
    steady_nonbinding = tot_s <= s_max or g_max <= s_max or all_eq
    cap_1d = min(s_max, g_max) if all_eq else g_max
    if steady_nonbinding:
        dp_groups = sorted(groups, key=lambda x: (-x[1], -x[0]))
        rem_g = [0] * (n_g + 1)
        for i in range(n_g - 1, -1, -1):
            rem_g[i] = rem_g[i + 1] + dp_groups[i][2] * dp_groups[i][1]
        states_1d: list[tuple[int, Decimal]] = [(0, Decimal(0))]
        dp_1d_complete = True
        for i, (_, g, m, tp_pref) in enumerate(dp_groups):
            dead_g = cap_1d - rem_g[i + 1]
            cands_1d: list[tuple[int, Decimal]] = []
            for st_g, st_tp in states_1d:
                cands_1d.append((0 if st_g <= dead_g else st_g, st_tp))
                ng = st_g
                for j in range(1, m + 1):
                    ng += g
                    if ng > cap_1d:
                        break
                    cands_1d.append((0 if ng <= dead_g else ng, dec_ctx.add(st_tp, tp_pref[j])))
            states_1d = _prune_1d_pareto_dec(cands_1d)
            if len(states_1d) > _UPS_PARETO_STATE_LIMIT:
                dp_1d_complete = False
                break
        if dp_1d_complete:
            return states_1d[-1][1]

    s_scale = max(s_max, 1)
    g_scale = max(g_max, 1)

    def _lead_tp(grp: tuple[int, int, int, tuple[Decimal, ...]]) -> float:
        return float(grp[3][1])

    bb_groups = sorted(
        groups,
        key=lambda x: (-_lead_tp(x) / (x[0] / s_scale + x[1] / g_scale), -_lead_tp(x), x[1]),
    )
    best_tp = Decimal(0)
    for order in (
        bb_groups,
        sorted(groups, key=lambda x: (-_lead_tp(x) / x[0], -_lead_tp(x), x[0])),
        sorted(groups, key=lambda x: (-_lead_tp(x) / x[1], -_lead_tp(x), x[1])),
        sorted(groups, key=lambda x: (-_lead_tp(x), x[1], x[0])),
    ):
        cs = 0
        cg = 0
        ctp = Decimal(0)
        for s, g, m, tp_pref in order:
            take = min(m, (s_max - cs) // s, (g_max - cg) // g)
            cs += take * s
            cg += take * g
            ctp = dec_ctx.add(ctp, tp_pref[take])
        if ctp > best_tp:
            best_tp = ctp

    runs_by_s, runs_by_g = _build_tp_runs(bb_groups, dec_ctx)
    if steady_nonbinding:
        root_ub = _tp_1d_ub(runs_by_g, 0, cap_1d, True, dec_ctx)
    else:
        root_ub = min(
            _tp_1d_ub(runs_by_s, 0, s_max, False, dec_ctx),
            _tp_1d_ub(runs_by_g, 0, g_max, True, dec_ctx),
        )
    if best_tp >= root_ub:
        return best_tp

    if not steady_nonbinding:
        dp_groups = sorted(groups, key=lambda x: (-x[0], -x[1]))
        rem_s = [0] * (n_g + 1)
        rem_g = [0] * (n_g + 1)
        for i in range(n_g - 1, -1, -1):
            s, g, m, _ = dp_groups[i]
            rem_s[i] = rem_s[i + 1] + m * s
            rem_g[i] = rem_g[i + 1] + m * g
        states: list[tuple[int, int, Decimal]] = [(0, 0, Decimal(0))]
        dp_complete = True
        for i, (s, g, m, tp_pref) in enumerate(dp_groups):
            dead_s = s_max - rem_s[i + 1]
            dead_g = g_max - rem_g[i + 1]
            new_cands: list[tuple[int, int, Decimal]] = []
            for st_s, st_g, st_tp in states:
                new_cands.append(
                    (0 if st_s <= dead_s else st_s, 0 if st_g <= dead_g else st_g, st_tp)
                )
                ns = st_s
                ng = st_g
                for j in range(1, m + 1):
                    ns += s
                    ng += g
                    if ns > s_max or ng > g_max:
                        break
                    new_cands.append(
                        (
                            0 if ns <= dead_s else ns,
                            0 if ng <= dead_g else ng,
                            dec_ctx.add(st_tp, tp_pref[j]),
                        )
                    )
            states = _prune_3d_pareto_dec(new_cands)
            if len(states) > _UPS_PARETO_STATE_LIMIT:
                dp_complete = False
                break
        if dp_complete:
            return max(item[2] for item in states)

    # Exact grouped branch-and-bound fallback with dual fractional knapsack upper bounds.
    def _dfs(pos: int, cur_tp: Decimal, cur_s: int, cur_g: int) -> None:
        nonlocal best_tp
        if cur_tp > best_tp:
            best_tp = cur_tp
        if pos == n_g:
            return
        rem_cap_s = s_max - cur_s
        rem_cap_g = g_max - cur_g
        if steady_nonbinding:
            ub = _tp_1d_ub(runs_by_g, pos, cap_1d - cur_g, True, dec_ctx)
        else:
            ub = min(
                _tp_1d_ub(runs_by_s, pos, rem_cap_s, False, dec_ctx),
                _tp_1d_ub(runs_by_g, pos, rem_cap_g, True, dec_ctx),
            )
        if dec_ctx.add(cur_tp, ub) <= best_tp:
            return
        s, g, m, tp_pref = bb_groups[pos]
        max_take = min(m, rem_cap_s // s, rem_cap_g // g)
        for take in range(max_take, -1, -1):
            _dfs(
                pos + 1,
                dec_ctx.add(cur_tp, tp_pref[take]),
                cur_s + take * s,
                cur_g + take * g,
            )

    _dfs(0, Decimal(0), 0, 0)
    return best_tp


def _ups_count_curve(
    groups: Sequence[tuple[int, int, int, tuple[Decimal, ...]]],
    s_max: int,
    g_max: int,
    base_uw: int,
    ups_efficiency: float,
    base_wall_uw: int,
    circuit_rem_uw: int,
) -> list[tuple[int, int]] | None:
    """Return strictly increasing (count, circuit_wall_delta_uw) Pareto curve for one UPS."""
    if not groups:
        return [(0, 0)]
    tot_s = sum(s * m for s, _, m, _ in groups)
    all_eq = all(s == g for s, g, _, _ in groups)
    if tot_s <= s_max or g_max <= s_max or all_eq:
        cap_1d = min(s_max, g_max) if all_eq else g_max
        g_acc = 0
        k_acc = 0
        raw_pairs: list[tuple[int, int]] = [(0, 0)]
        for _, g, m, _ in sorted(groups, key=lambda x: (x[1], x[0])):
            for _ in range(m):
                if g_acc + g > cap_1d:
                    break
                g_acc += g
                k_acc += 1
                w_delta = _div_uw_ceil(base_uw + g_acc, ups_efficiency) - base_wall_uw
                if w_delta <= circuit_rem_uw:
                    raw_pairs.append((k_acc, w_delta))
        # Prune so both k and w_delta are strictly increasing (higher count at equal w dominates).
        best_by_w: dict[int, int] = {}
        for k_val, w_val in raw_pairs:
            prev_k = best_by_w.get(w_val)
            if prev_k is None or k_val > prev_k:
                best_by_w[w_val] = k_val
        curve: list[tuple[int, int]] = []
        best_k = -1
        for w_val in sorted(best_by_w):
            k_val = best_by_w[w_val]
            if k_val > best_k:
                curve.append((k_val, w_val))
                best_k = k_val
        return curve

    dp_groups = sorted(groups, key=lambda x: (-x[0], -x[1]))
    n_g = len(dp_groups)
    rem_s = [0] * (n_g + 1)
    for i in range(n_g - 1, -1, -1):
        rem_s[i] = rem_s[i + 1] + dp_groups[i][2] * dp_groups[i][0]

    states: list[tuple[int, int, int]] = [(0, 0, 0)]
    for i, (s, g, m, _) in enumerate(dp_groups):
        dead_s = s_max - rem_s[i + 1]
        new_cands: list[tuple[int, int, int]] = []
        for st_s, st_g, st_c in states:
            new_cands.append((0 if st_s <= dead_s else st_s, st_g, st_c))
            ns = st_s
            ng = st_g
            for j in range(1, m + 1):
                ns += s
                ng += g
                if ns > s_max or ng > g_max:
                    break
                new_cands.append((0 if ns <= dead_s else ns, ng, st_c + j))
        states = _prune_3d_pareto_int(new_cands)
        if len(states) > _UPS_PARETO_STATE_LIMIT:
            return None

    best_k_by_w: dict[int, int] = {}
    for _, st_g, st_c in states:
        w_delta = _div_uw_ceil(base_uw + st_g, ups_efficiency) - base_wall_uw
        if w_delta <= circuit_rem_uw:
            prev_k = best_k_by_w.get(w_delta)
            if prev_k is None or st_c > prev_k:
                best_k_by_w[w_delta] = st_c
    out_curve: list[tuple[int, int]] = []
    max_k = -1
    for w_val in sorted(best_k_by_w):
        k_val = best_k_by_w[w_val]
        if k_val > max_k:
            out_curve.append((k_val, w_val))
            max_k = k_val
    return out_curve


def _ups_tp_curve(
    groups: Sequence[tuple[int, int, int, tuple[Decimal, ...]]],
    s_max: int,
    g_max: int,
    base_uw: int,
    ups_efficiency: float,
    base_wall_uw: int,
    circuit_rem_uw: int,
    dec_ctx: Context,
) -> list[tuple[int, Decimal]] | None:
    """Return strictly increasing (circuit_wall_delta_uw, tp_dec) Pareto curve for one UPS."""
    if not groups:
        return [(0, Decimal(0))]
    tot_s = sum(s * m for s, _, m, _ in groups)
    all_eq = all(s == g for s, g, _, _ in groups)
    if tot_s <= s_max or g_max <= s_max or all_eq:
        cap_1d = min(s_max, g_max) if all_eq else g_max
        dp_groups = sorted(groups, key=lambda x: (-x[1], -x[0]))
        states_1d: list[tuple[int, Decimal]] = [(0, Decimal(0))]
        for _, g, m, tp_pref in dp_groups:
            cands_1d: list[tuple[int, Decimal]] = list(states_1d)
            for st_g, st_tp in states_1d:
                ng = st_g
                for j in range(1, m + 1):
                    ng += g
                    if ng > cap_1d:
                        break
                    cands_1d.append((ng, dec_ctx.add(st_tp, tp_pref[j])))
            states_1d = _prune_1d_pareto_dec(cands_1d)
            if len(states_1d) > _UPS_PARETO_STATE_LIMIT:
                return None
        proj_1d: list[tuple[int, Decimal]] = []
        for st_g, st_tp in states_1d:
            w_delta = _div_uw_ceil(base_uw + st_g, ups_efficiency) - base_wall_uw
            if w_delta <= circuit_rem_uw:
                proj_1d.append((w_delta, st_tp))
        return _prune_1d_pareto_dec(proj_1d)

    dp_groups = sorted(groups, key=lambda x: (-x[0], -x[1]))
    n_g = len(dp_groups)
    rem_s = [0] * (n_g + 1)
    for i in range(n_g - 1, -1, -1):
        rem_s[i] = rem_s[i + 1] + dp_groups[i][2] * dp_groups[i][0]

    states: list[tuple[int, int, Decimal]] = [(0, 0, Decimal(0))]
    for i, (s, g, m, tp_pref) in enumerate(dp_groups):
        dead_s = s_max - rem_s[i + 1]
        new_cands: list[tuple[int, int, Decimal]] = []
        for st_s, st_g, st_tp in states:
            new_cands.append((0 if st_s <= dead_s else st_s, st_g, st_tp))
            ns = st_s
            ng = st_g
            for j in range(1, m + 1):
                ns += s
                ng += g
                if ns > s_max or ng > g_max:
                    break
                new_cands.append((0 if ns <= dead_s else ns, ng, dec_ctx.add(st_tp, tp_pref[j])))
        states = _prune_3d_pareto_dec(new_cands)
        if len(states) > _UPS_PARETO_STATE_LIMIT:
            return None

    proj: list[tuple[int, Decimal]] = []
    for _, st_g, st_tp in states:
        w_delta = _div_uw_ceil(base_uw + st_g, ups_efficiency) - base_wall_uw
        if w_delta <= circuit_rem_uw:
            proj.append((w_delta, st_tp))
    return _prune_1d_pareto_dec(proj)


def _combine_ups_count_curves(
    curves: Sequence[Sequence[tuple[int, int]]],
    circuit_rem_uw: int,
) -> int:
    """Exact 1D DP combining per-UPS (count, wall_delta_uw) curves under circuit_rem_uw."""
    dp: dict[int, int] = {0: 0}
    for curve in curves:
        if len(curve) <= 1:
            continue
        new_dp: dict[int, int] = {}
        for k_prev, w_prev in dp.items():
            for k_add, w_add in curve:
                nw = w_prev + w_add
                if nw > circuit_rem_uw:
                    break
                nk = k_prev + k_add
                prev = new_dp.get(nk)
                if prev is None or nw < prev:
                    new_dp[nk] = nw
        dp = new_dp
    return max(dp) if dp else 0


def _combine_ups_tp_curves(
    curves: Sequence[Sequence[tuple[int, Decimal]]],
    circuit_rem_uw: int,
    dec_ctx: Context,
) -> Decimal | None:
    """Meet-in-the-middle 1D Pareto DP combining per-UPS throughput curves."""
    active = [list(c) for c in curves if len(c) > 1]
    if not active:
        return Decimal(0)
    if len(active) == 1:
        return active[0][-1][1]

    # Partition active curves into two balanced halves to minimize frontier size.
    active.sort(key=lambda c: (-len(c), -c[-1][0]))
    left_curves: list[list[tuple[int, Decimal]]] = []
    right_curves: list[list[tuple[int, Decimal]]] = []
    left_load = 1.0
    right_load = 1.0
    for curve in active:
        if left_load <= right_load:
            left_curves.append(curve)
            left_load *= len(curve)
        else:
            right_curves.append(curve)
            right_load *= len(curve)

    def _build_half(
        half: Sequence[Sequence[tuple[int, Decimal]]],
        other_max_w: int,
    ) -> list[tuple[int, Decimal]] | None:
        ordered = sorted(half, key=lambda c: -c[-1][0])
        n_h = len(ordered)
        rem_w = [other_max_w] * (n_h + 1)
        for i in range(n_h - 1, -1, -1):
            rem_w[i] = rem_w[i + 1] + ordered[i][-1][0]
        frontier: list[tuple[int, Decimal]] = [(0, Decimal(0))]
        for i, curve in enumerate(ordered):
            dead_w = circuit_rem_uw - rem_w[i + 1]
            cands: list[tuple[int, Decimal]] = []
            for fw, ftp in frontier:
                for cw, ctp in curve:
                    nw = fw + cw
                    if nw > circuit_rem_uw:
                        break
                    cands.append((0 if nw <= dead_w else nw, dec_ctx.add(ftp, ctp)))
            frontier = _prune_1d_pareto_dec(cands)
            if len(frontier) > _CIRCUIT_PARETO_STATE_LIMIT:
                return None
        return frontier

    left_max_w = sum(c[-1][0] for c in left_curves)
    right_max_w = sum(c[-1][0] for c in right_curves)
    left_front = _build_half(left_curves, right_max_w)
    if left_front is None:
        return None
    right_front = _build_half(right_curves, left_max_w)
    if right_front is None:
        return None

    best = Decimal(0)
    r_idx = len(right_front) - 1
    for l_w, l_tp in left_front:
        while r_idx >= 0 and l_w + right_front[r_idx][0] > circuit_rem_uw:
            r_idx -= 1
        if r_idx < 0:
            break
        cand = dec_ctx.add(l_tp, right_front[r_idx][1])
        if cand > best:
            best = cand
    return best


def _bb_mckp_tp(
    curves: Sequence[Sequence[tuple[int, Decimal]]],
    circuit_rem_uw: int,
    dec_ctx: Context,
) -> Decimal:
    """Exact multiple-choice knapsack branch-and-bound over per-UPS 1D Pareto curves."""
    active = [list(c) for c in curves if len(c) > 1]
    if not active:
        return Decimal(0)

    # Compute upper concave hull segments for each curve to get an exact LP upper bound.
    def _hull_segments(
        curve: Sequence[tuple[int, Decimal]],
    ) -> list[tuple[int, Decimal]]:
        hull: list[tuple[int, Decimal]] = []
        for pt in curve:
            while len(hull) >= 2:
                w0, t0 = hull[-2]
                w1, t1 = hull[-1]
                w2, t2 = pt
                # Drop hull[-1] if slope(0->1) <= slope(1->2).
                lhs = dec_ctx.multiply(dec_ctx.subtract(t1, t0), Decimal(w2 - w1))
                rhs = dec_ctx.multiply(dec_ctx.subtract(t2, t1), Decimal(w1 - w0))
                if lhs <= rhs:
                    hull.pop()
                else:
                    break
            hull.append(pt)
        return [
            (hull[i][0] - hull[i - 1][0], dec_ctx.subtract(hull[i][1], hull[i - 1][1]))
            for i in range(1, len(hull))
        ]

    # Sort curves by highest initial marginal slope descending.
    active.sort(
        key=lambda c: (
            -dec_ctx.divide(c[1][1], Decimal(max(c[1][0], 1))),
            -c[-1][1],
        )
    )
    n_c = len(active)
    all_segs: list[tuple[int, int, Decimal]] = []
    for c_idx, curve in enumerate(active):
        for dw, dtp in _hull_segments(curve):
            all_segs.append((c_idx, dw, dtp))
    all_segs.sort(key=lambda s: (-dec_ctx.divide(s[2], Decimal(max(s[1], 1))), -s[2], s[0]))

    # Greedy lower bound.
    best = Decimal(0)
    rem_w = circuit_rem_uw
    for curve in active:
        chosen_w = 0
        chosen_tp = Decimal(0)
        for cw, ctp in curve:
            if cw <= rem_w:
                chosen_w = cw
                chosen_tp = ctp
            else:
                break
        rem_w -= chosen_w
        best = dec_ctx.add(best, chosen_tp)

    def _dfs(pos: int, cur_w: int, cur_tp: Decimal) -> None:
        nonlocal best
        if cur_tp > best:
            best = cur_tp
        if pos == n_c:
            return
        rem = circuit_rem_uw - cur_w
        ub = cur_tp
        for c_idx, dw, dtp in all_segs:
            if c_idx < pos:
                continue
            if dw <= rem:
                ub = dec_ctx.add(ub, dtp)
                rem -= dw
                if rem == 0:
                    break
            else:
                if dw > 0 and rem > 0:
                    frac = dec_ctx.divide(dec_ctx.multiply(dtp, Decimal(rem)), Decimal(dw))
                    guard = dec_ctx.multiply(dtp, Decimal("1e-50"))
                    ub = dec_ctx.add(ub, dec_ctx.add(frac, guard))
                break
        if ub <= best:
            return
        curve = active[pos]
        for cw, ctp in reversed(curve):
            nw = cur_w + cw
            if nw <= circuit_rem_uw:
                _dfs(pos + 1, nw, dec_ctx.add(cur_tp, ctp))

    _dfs(0, 0, Decimal(0))
    return best


def _bb_multi_ups_count(
    attached_ups: Sequence[RaplUpsSpec],
    ups_base_uw: Sequence[int],
    ups_cont_uw: Sequence[int],
    ups_surge_uw: Sequence[int],
    ups_groups: Sequence[Sequence[tuple[int, int, int, tuple[Decimal, ...]]]],
    bg_uw: int,
    c_limit_uw: int,
) -> int:
    """Exact grouped branch-and-bound fallback for multi-UPS uncapped host count."""
    flat: list[tuple[int, int, int, int, int]] = []
    for uidx, groups in enumerate(ups_groups):
        eff_n, eff_d = _dec(attached_ups[uidx].ups_efficiency).as_integer_ratio()
        for st_uw, sg_uw, mult, _ in groups:
            c_floor = (sg_uw * eff_d) // eff_n
            flat.append((uidx, st_uw, sg_uw, mult, c_floor))
    flat.sort(key=lambda item: (item[4], item[2], item[1], item[0]))
    n_f = len(flat)
    n_u = len(attached_ups)
    effs = [u.ups_efficiency for u in attached_ups]

    u_st = list(ups_base_uw)
    u_sg = list(ups_base_uw)
    u_wall = [_div_uw_ceil(ups_base_uw[i], effs[i]) for i in range(n_u)]
    c_wall_base = bg_uw + sum(u_wall)

    best_c = 0
    # Greedy lower bound.
    g_st = list(u_st)
    g_sg = list(u_sg)
    g_wall = list(u_wall)
    g_c_wall = c_wall_base
    for uidx, st_uw, sg_uw, mult, _ in flat:
        for _ in range(mult):
            nst = g_st[uidx] + st_uw
            nsg = g_sg[uidx] + sg_uw
            if nst > ups_cont_uw[uidx] or nsg > ups_surge_uw[uidx]:
                break
            nw = _div_uw_ceil(nsg, effs[uidx])
            nc = g_c_wall - g_wall[uidx] + nw
            if nc > c_limit_uw:
                break
            g_st[uidx] = nst
            g_sg[uidx] = nsg
            g_wall[uidx] = nw
            g_c_wall = nc
            best_c += 1

    def _dfs(pos: int, cur_c: int, cur_c_wall: int) -> None:
        nonlocal best_c
        if cur_c > best_c:
            best_c = cur_c
        if pos == n_f:
            return
        rem = c_limit_uw - cur_c_wall
        max_extra = 0
        for idx in range(pos, n_f):
            _, _, _, mult, c_floor = flat[idx]
            if c_floor > rem:
                break
            take = min(mult, rem // c_floor)
            max_extra += take
            rem -= take * c_floor
        if cur_c + max_extra <= best_c:
            return

        uidx, st_uw, sg_uw, mult, _ = flat[pos]
        max_u = min(
            mult,
            (ups_cont_uw[uidx] - u_st[uidx]) // st_uw,
            (ups_surge_uw[uidx] - u_sg[uidx]) // sg_uw,
        )
        old_st = u_st[uidx]
        old_sg = u_sg[uidx]
        old_w = u_wall[uidx]
        for take in range(max_u, -1, -1):
            nsg = old_sg + take * sg_uw
            nw = _div_uw_ceil(nsg, effs[uidx]) if take else old_w
            nc = cur_c_wall - old_w + nw
            if nc <= c_limit_uw:
                u_st[uidx] = old_st + take * st_uw
                u_sg[uidx] = nsg
                u_wall[uidx] = nw
                _dfs(pos + 1, cur_c + take, nc)
        u_st[uidx] = old_st
        u_sg[uidx] = old_sg
        u_wall[uidx] = old_w

    _dfs(0, 0, c_wall_base)
    return best_c


def _bb_multi_ups_tp(
    attached_ups: Sequence[RaplUpsSpec],
    ups_base_uw: Sequence[int],
    ups_cont_uw: Sequence[int],
    ups_surge_uw: Sequence[int],
    ups_groups: Sequence[Sequence[tuple[int, int, int, tuple[Decimal, ...]]]],
    bg_uw: int,
    c_limit_uw: int,
    dec_ctx: Context,
) -> Decimal:
    """Exact grouped branch-and-bound fallback for multi-UPS uncapped throughput."""
    flat: list[tuple[int, int, int, int, tuple[Decimal, ...], int]] = []
    for uidx, groups in enumerate(ups_groups):
        eff_n, eff_d = _dec(attached_ups[uidx].ups_efficiency).as_integer_ratio()
        for st_uw, sg_uw, mult, tp_pref in groups:
            c_floor = (sg_uw * eff_d) // eff_n
            flat.append((uidx, st_uw, sg_uw, mult, tp_pref, c_floor))
    flat.sort(
        key=lambda item: (
            -dec_ctx.divide(item[4][1], Decimal(item[5])),
            -item[4][1],
            item[5],
            item[0],
        )
    )
    n_f = len(flat)
    n_u = len(attached_ups)
    effs = [u.ups_efficiency for u in attached_ups]

    # Build constant-throughput runs ordered by descending throughput / circuit_surge_floor.
    runs: list[tuple[int, int, Decimal, int]] = []
    for f_idx, (_, _, _, mult, tp_pref, c_floor) in enumerate(flat):
        cur_tp = dec_ctx.subtract(tp_pref[1], tp_pref[0])
        cur_cnt = 1
        for j in range(2, mult + 1):
            step_tp = dec_ctx.subtract(tp_pref[j], tp_pref[j - 1])
            if step_tp == cur_tp:
                cur_cnt += 1
            else:
                runs.append((f_idx, c_floor, cur_tp, cur_cnt))
                cur_tp = step_tp
                cur_cnt = 1
        runs.append((f_idx, c_floor, cur_tp, cur_cnt))
    runs.sort(key=lambda r: (-dec_ctx.divide(r[2], Decimal(r[1])), -r[2], r[0]))

    u_st = list(ups_base_uw)
    u_sg = list(ups_base_uw)
    u_wall = [_div_uw_ceil(ups_base_uw[i], effs[i]) for i in range(n_u)]
    c_wall_base = bg_uw + sum(u_wall)

    best_tp = Decimal(0)
    g_st = list(u_st)
    g_sg = list(u_sg)
    g_wall = list(u_wall)
    g_c_wall = c_wall_base
    for uidx, st_uw, sg_uw, mult, tp_pref, _ in flat:
        taken = 0
        for j in range(1, mult + 1):
            nst = g_st[uidx] + j * st_uw
            nsg = g_sg[uidx] + j * sg_uw
            if nst > ups_cont_uw[uidx] or nsg > ups_surge_uw[uidx]:
                break
            nw = _div_uw_ceil(nsg, effs[uidx])
            nc = g_c_wall - g_wall[uidx] + nw
            if nc > c_limit_uw:
                break
            taken = j
        if taken:
            g_st[uidx] += taken * st_uw
            g_sg[uidx] += taken * sg_uw
            nw = _div_uw_ceil(g_sg[uidx], effs[uidx])
            g_c_wall = g_c_wall - g_wall[uidx] + nw
            g_wall[uidx] = nw
            best_tp = dec_ctx.add(best_tp, tp_pref[taken])

    def _dfs(pos: int, cur_tp: Decimal, cur_c_wall: int) -> None:
        nonlocal best_tp
        if cur_tp > best_tp:
            best_tp = cur_tp
        if pos == n_f:
            return
        rem = c_limit_uw - cur_c_wall
        ub = cur_tp
        for f_idx, c_floor, tp_val, mult in runs:
            if f_idx < pos:
                continue
            full = c_floor * mult
            if full <= rem:
                ub = dec_ctx.add(ub, dec_ctx.multiply(tp_val, Decimal(mult)))
                rem -= full
                if rem == 0:
                    break
            else:
                q, r = divmod(rem, c_floor)
                if q:
                    ub = dec_ctx.add(ub, dec_ctx.multiply(tp_val, Decimal(q)))
                if r:
                    frac = dec_ctx.divide(dec_ctx.multiply(tp_val, Decimal(r)), Decimal(c_floor))
                    guard = dec_ctx.multiply(tp_val, Decimal("1e-50"))
                    ub = dec_ctx.add(ub, dec_ctx.add(frac, guard))
                break
        if ub <= best_tp:
            return

        uidx, st_uw, sg_uw, mult, tp_pref, _ = flat[pos]
        max_u = min(
            mult,
            (ups_cont_uw[uidx] - u_st[uidx]) // st_uw,
            (ups_surge_uw[uidx] - u_sg[uidx]) // sg_uw,
        )
        old_st = u_st[uidx]
        old_sg = u_sg[uidx]
        old_w = u_wall[uidx]
        for take in range(max_u, -1, -1):
            nsg = old_sg + take * sg_uw
            nw = _div_uw_ceil(nsg, effs[uidx]) if take else old_w
            nc = cur_c_wall - old_w + nw
            if nc <= c_limit_uw:
                u_st[uidx] = old_st + take * st_uw
                u_sg[uidx] = nsg
                u_wall[uidx] = nw
                _dfs(pos + 1, dec_ctx.add(cur_tp, tp_pref[take]), nc)
        u_st[uidx] = old_st
        u_sg[uidx] = old_sg
        u_wall[uidx] = old_w

    _dfs(0, Decimal(0), c_wall_base)
    return best_tp


def _max_uncapped_subset_for_circuit(
    circuit: RaplCircuitSpec,
    attached_ups: Sequence[RaplUpsSpec],
    eligible_hosts: Sequence[HostRaplSpec],
) -> tuple[int, Decimal]:
    """Compute exact (max simultaneous hosts, max effective throughput) for uncapped hosts."""
    if not eligible_hosts or any(not u.has_bounded_telemetry for u in attached_ups):
        return 0, Decimal(0)

    dec_ctx = Context(prec=_DEC_PREC)
    n_ups = len(attached_ups)
    ups_index = {u.ups_id: idx for idx, u in enumerate(attached_ups)}
    ups_base_uw = [_ups_baseline_uw_ceil(u) for u in attached_ups]
    ups_cont_uw: list[int] = []
    ups_surge_uw: list[int] = []
    for u in attached_ups:
        u_cont_uw = u._continuous_limit_uw()
        u_surge_uw = u._surge_limit_uw()
        if u_cont_uw is None or u_surge_uw is None or u.rated_watts is None:
            return 0, Decimal(0)
        ups_cont_uw.append(u_cont_uw)
        ups_surge_uw.append(min(u_surge_uw, _to_uw_floor(u.rated_watts)))

    for idx in range(n_ups):
        if ups_base_uw[idx] > ups_cont_uw[idx] or ups_base_uw[idx] > ups_surge_uw[idx]:
            return 0, Decimal(0)

    bg_uw = _to_uw_ceil(circuit.background_wall_w)
    c_limit_uw = min(circuit._continuous_limit_uw(), circuit._breaker_trip_uw())
    ups_base_wall_uw = [
        _div_uw_ceil(ups_base_uw[idx], attached_ups[idx].ups_efficiency) for idx in range(n_ups)
    ]
    c_base_uw = bg_uw + sum(ups_base_wall_uw)
    if c_base_uw > c_limit_uw:
        return 0, Decimal(0)
    circuit_rem_uw = c_limit_uw - c_base_uw

    # Tighten per-UPS surge ceilings by the circuit budget and group identical (st_uw, sg_uw).
    eff_surge_uw: list[int] = []
    ups_s_max: list[int] = []
    ups_g_max: list[int] = []
    for idx, u in enumerate(attached_ups):
        eff_n, eff_d = _dec(u.ups_efficiency).as_integer_ratio()
        max_wall_u = ups_base_wall_uw[idx] + circuit_rem_uw
        circuit_y_cap = (max_wall_u * eff_n) // eff_d
        tight_surge = min(ups_surge_uw[idx], circuit_y_cap)
        eff_surge_uw.append(tight_surge)
        ups_s_max.append(ups_cont_uw[idx] - ups_base_uw[idx])
        ups_g_max.append(tight_surge - ups_base_uw[idx])

    grouped_raw: list[dict[tuple[int, int], list[Decimal]]] = [{} for _ in range(n_ups)]
    for h in eligible_hosts:
        uidx = ups_index[h.ups_id]
        st_uw = _host_wall_uw_ceil(h, h.uncapped_pl1_w)
        sg_uw = _host_wall_uw_ceil(h, h.uncapped_pl2_w)
        if st_uw > ups_s_max[uidx] or sg_uw > ups_g_max[uidx]:
            continue
        tp_dec = _dec(h.effective_throughput(h.uncapped_pl1_w))
        grouped_raw[uidx].setdefault((st_uw, sg_uw), []).append(tp_dec)

    ups_groups: list[list[tuple[int, int, int, tuple[Decimal, ...]]]] = []
    max_ups_wall_delta: list[int] = []
    for idx, bucket_map in enumerate(grouped_raw):
        s_max = ups_s_max[idx]
        g_max = ups_g_max[idx]
        g_list: list[tuple[int, int, int, tuple[Decimal, ...]]] = []
        tot_g_cap = 0
        for (st_uw, sg_uw), tps in sorted(bucket_map.items()):
            tps.sort(reverse=True)
            mult = min(len(tps), s_max // st_uw, g_max // sg_uw)
            if mult <= 0:
                continue
            pref: list[Decimal] = [Decimal(0)]
            acc = Decimal(0)
            for j in range(mult):
                acc = dec_ctx.add(acc, tps[j])
                pref.append(acc)
            g_list.append((st_uw, sg_uw, mult, tuple(pref)))
            tot_g_cap += sg_uw * mult
        ups_groups.append(g_list)
        max_possible_g = min(g_max, tot_g_cap)
        max_ups_wall_delta.append(
            _div_uw_ceil(ups_base_uw[idx] + max_possible_g, attached_ups[idx].ups_efficiency)
            - ups_base_wall_uw[idx]
        )

    # Since every host has sg_uw >= st_uw and _div_uw_ceil is monotone, circuit feasibility
    # is governed solely by sum(wall_delta_u) <= circuit_rem_uw. If all UPSes at maximum
    # possible surge fit within circuit_rem_uw (always true for 1 UPS after tightening),
    # each UPS decouples completely.
    circuit_binds = (n_ups > 1) and (sum(max_ups_wall_delta) > circuit_rem_uw)
    if not circuit_binds:
        best_count = 0
        best_tp = Decimal(0)
        for idx in range(n_ups):
            if not ups_groups[idx]:
                continue
            best_count += _solve_single_ups_count(ups_groups[idx], ups_s_max[idx], ups_g_max[idx])
            best_tp = dec_ctx.add(
                best_tp,
                _solve_single_ups_tp(ups_groups[idx], ups_s_max[idx], ups_g_max[idx], dec_ctx),
            )
        return best_count, best_tp

    # Multi-UPS circuit where the shared circuit NEC ceiling binds across UPS banks.
    count_curves: list[list[tuple[int, int]]] = []
    count_curves_ok = True
    for idx in range(n_ups):
        curve_c = _ups_count_curve(
            ups_groups[idx],
            ups_s_max[idx],
            ups_g_max[idx],
            ups_base_uw[idx],
            attached_ups[idx].ups_efficiency,
            ups_base_wall_uw[idx],
            circuit_rem_uw,
        )
        if curve_c is None:
            count_curves_ok = False
            break
        count_curves.append(curve_c)

    if count_curves_ok:
        best_count = _combine_ups_count_curves(count_curves, circuit_rem_uw)
    else:
        best_count = _bb_multi_ups_count(
            attached_ups, ups_base_uw, ups_cont_uw, eff_surge_uw, ups_groups, bg_uw, c_limit_uw
        )

    tp_curves: list[list[tuple[int, Decimal]]] = []
    tp_curves_ok = True
    for idx in range(n_ups):
        curve_tp = _ups_tp_curve(
            ups_groups[idx],
            ups_s_max[idx],
            ups_g_max[idx],
            ups_base_uw[idx],
            attached_ups[idx].ups_efficiency,
            ups_base_wall_uw[idx],
            circuit_rem_uw,
            dec_ctx,
        )
        if curve_tp is None:
            tp_curves_ok = False
            break
        tp_curves.append(curve_tp)

    if tp_curves_ok:
        combined_tp = _combine_ups_tp_curves(tp_curves, circuit_rem_uw, dec_ctx)
        if combined_tp is not None:
            best_tp = combined_tp
        else:
            best_tp = _bb_mckp_tp(tp_curves, circuit_rem_uw, dec_ctx)
    else:
        best_tp = _bb_multi_ups_tp(
            attached_ups,
            ups_base_uw,
            ups_cont_uw,
            eff_surge_uw,
            ups_groups,
            bg_uw,
            c_limit_uw,
            dec_ctx,
        )

    return best_count, best_tp


def _compute_uncapped_capacity(
    ordered_circuits: Sequence[RaplCircuitSpec],
    ups_by_circuit: Mapping[str, Sequence[RaplUpsSpec]],
    hosts_by_ups: Mapping[str, Sequence[HostRaplSpec]],
) -> tuple[int, float, int, float]:
    dec_ctx = Context(prec=_DEC_PREC)
    elec_hosts = 0
    elec_tp_dec = Decimal(0)
    full_hosts = 0
    full_tp_dec = Decimal(0)
    for circuit in ordered_circuits:
        attached = ups_by_circuit[circuit.circuit_id]
        c_hosts = [h for u in attached for h in hosts_by_ups[u.ups_id]]
        e_cnt, e_val = _max_uncapped_subset_for_circuit(circuit, attached, c_hosts)
        elec_hosts += e_cnt
        elec_tp_dec = dec_ctx.add(elec_tp_dec, e_val)

        therm_safe = [h for h in c_hosts if not h.is_thermally_throttled(h.uncapped_pl2_w)]
        if len(therm_safe) == len(c_hosts):
            f_cnt, f_val = e_cnt, e_val
        else:
            f_cnt, f_val = _max_uncapped_subset_for_circuit(circuit, attached, therm_safe)
        full_hosts += f_cnt
        full_tp_dec = dec_ctx.add(full_tp_dec, f_val)
    return elec_hosts, float(elec_tp_dec), full_hosts, float(full_tp_dec)


def _min_cap_infeasibility_reasons(
    ordered_circuits: Sequence[RaplCircuitSpec],
    ordered_ups: Sequence[RaplUpsSpec],
    ordered_hosts: Sequence[HostRaplSpec],
) -> list[str]:
    """Return all minimum-cap thermal, UPS, and circuit infeasibility reasons."""
    hosts_by_ups: dict[str, list[HostRaplSpec]] = {u.ups_id: [] for u in ordered_ups}
    for host in ordered_hosts:
        hosts_by_ups[host.ups_id].append(host)
    ups_by_circuit: dict[str, list[RaplUpsSpec]] = {c.circuit_id: [] for c in ordered_circuits}
    for ups in ordered_ups:
        ups_by_circuit[ups.circuit_id].append(ups)

    reasons: list[str] = []
    min_pl1_w: dict[str, float] = {}
    for host in ordered_hosts:
        lo_w = host.effective_min_pl1_w
        hi_pl1 = min(host.uncapped_pl1_w, host.effective_cooler_dissipation_w)
        min_pl1_w[host.host_id] = lo_w
        if lo_w > hi_pl1:
            reasons.append(
                f"host {host.host_id!r} min_pl1_w ({lo_w:.1f} W) exceeds cooler knee "
                f"({host.effective_cooler_dissipation_w:.1f} W)"
            )

    for ups in ordered_ups:
        u_cont_uw = ups._continuous_limit_uw()
        u_surge_uw = ups._surge_limit_uw()
        if (
            ups.continuous_limit_w is None
            or ups.surge_limit_w is None
            or ups.rated_watts is None
            or u_cont_uw is None
            or u_surge_uw is None
        ):
            raise GridValueError(f"UPS {ups.ups_id!r}: bounded UPS missing rated_watts")
        u_surge_eff_uw = min(u_surge_uw, _to_uw_floor(ups.rated_watts))
        min_ups_load_uw = _ups_baseline_uw_ceil(ups) + sum(
            _host_wall_uw_ceil(h, min_pl1_w[h.host_id]) for h in hosts_by_ups[ups.ups_id]
        )
        if min_ups_load_uw > u_cont_uw or min_ups_load_uw > u_surge_eff_uw:
            reasons.append(
                f"UPS {ups.ups_id!r} minimum-cap load ({_to_w(min_ups_load_uw):.1f} W) exceeds "
                f"continuous ceiling ({ups.continuous_limit_w:.1f} W)"
            )

    for circuit in ordered_circuits:
        c_limit_uw = min(circuit._continuous_limit_uw(), circuit._breaker_trip_uw())
        min_c_load_uw = _to_uw_ceil(circuit.background_wall_w) + sum(
            _div_uw_ceil(
                _ups_baseline_uw_ceil(u)
                + sum(_host_wall_uw_ceil(h, min_pl1_w[h.host_id]) for h in hosts_by_ups[u.ups_id]),
                u.ups_efficiency,
            )
            for u in ups_by_circuit[circuit.circuit_id]
        )
        if min_c_load_uw > c_limit_uw:
            reasons.append(
                f"circuit {circuit.circuit_id!r} minimum-cap wall draw "
                f"({_to_w(min_c_load_uw):.1f} W) exceeds NEC continuous ceiling "
                f"({circuit.continuous_limit_w:.1f} W)"
            )

    return reasons


def _build_fleet_comparison(
    circuits: Sequence[RaplCircuitSpec],
    ups_units: Sequence[RaplUpsSpec],
    hosts: Sequence[HostRaplSpec],
    *,
    uncapped_fleet_feasible: bool,
    feasible: bool,
    capped_aggregate_effective_throughput: float,
    before_steady_wall_w: float | None,
    after_steady_wall_w: float | None,
    before_surge_wall_w: float | None,
    after_surge_wall_w: float | None,
) -> FleetComparison:
    """Deterministically build the exact uncapped-vs-capped FleetComparison from fleet specs."""
    ordered_circuits = sorted(circuits, key=lambda c: c.circuit_id)
    ordered_ups = sorted(ups_units, key=lambda u: u.ups_id)
    ordered_hosts = sorted(hosts, key=lambda h: h.host_id)
    hosts_by_ups: dict[str, list[HostRaplSpec]] = {u.ups_id: [] for u in ordered_ups}
    for host in ordered_hosts:
        hosts_by_ups[host.ups_id].append(host)
    ups_by_circuit: dict[str, list[RaplUpsSpec]] = {c.circuit_id: [] for c in ordered_circuits}
    for ups in ordered_ups:
        ups_by_circuit[ups.circuit_id].append(ups)

    elec_hosts, elec_tp, full_hosts, full_tp = _compute_uncapped_capacity(
        ordered_circuits, ups_by_circuit, hosts_by_ups
    )
    nominal_tp = float(_dec_sum(h.effective_throughput(h.uncapped_pl1_w) for h in ordered_hosts))
    capped_hosts = len(ordered_hosts) if feasible else 0
    capped_tp = capped_aggregate_effective_throughput if feasible else 0.0
    dec_ctx = Context(prec=_DEC_PREC)
    steady_delta = (
        None
        if before_steady_wall_w is None or after_steady_wall_w is None
        else float(dec_ctx.subtract(_dec(after_steady_wall_w), _dec(before_steady_wall_w)))
    )
    surge_delta = (
        None
        if before_surge_wall_w is None or after_surge_wall_w is None
        else float(dec_ctx.subtract(_dec(after_surge_wall_w), _dec(before_surge_wall_w)))
    )
    return FleetComparison(
        total_hosts=len(ordered_hosts),
        uncapped_fleet_feasible=uncapped_fleet_feasible,
        uncapped_electrically_safe_hosts=elec_hosts,
        uncapped_fully_safe_hosts=full_hosts,
        uncapped_electrically_safe_throughput=elec_tp,
        uncapped_fully_safe_throughput=full_tp,
        uncapped_total_nominal_throughput=nominal_tp,
        capped_simultaneous_hosts=capped_hosts,
        capped_aggregate_effective_throughput=capped_tp,
        throughput_gain_vs_uncapped_safe=capped_tp - elec_tp,
        host_capacity_gain_vs_uncapped_safe=capped_hosts - elec_hosts,
        steady_wall_delta_w=steady_delta,
        surge_wall_delta_w=surge_delta,
    )


def optimize_fleet_rapl_caps(
    circuits: Sequence[RaplCircuitSpec],
    ups_units: Sequence[RaplUpsSpec],
    hosts: Sequence[HostRaplSpec],
) -> RaplEnvelopePlan:
    """Compute exact safe per-host PL1/PL2 RAPL caps maximizing aggregate fleet throughput.

    Enforces zero UPS continuous/surge/rated overload, zero branch-circuit NEC 80% continuous
    or breaker-trip breach, and zero thermal-throttle knee breach across all hosts running
    simultaneously. Uninstrumented UPS banks without explicit simulation bounds fail closed.
    """
    _validate_fleet_references(circuits, ups_units, hosts)
    ordered_circuits = sorted(circuits, key=lambda c: c.circuit_id)
    ordered_ups = sorted(ups_units, key=lambda u: u.ups_id)
    ordered_hosts = sorted(hosts, key=lambda h: h.host_id)

    hosts_by_ups: dict[str, list[HostRaplSpec]] = {u.ups_id: [] for u in ordered_ups}
    for host in ordered_hosts:
        hosts_by_ups[host.ups_id].append(host)
    ups_by_circuit: dict[str, list[RaplUpsSpec]] = {c.circuit_id: [] for c in ordered_circuits}
    for ups in ordered_ups:
        ups_by_circuit[ups.circuit_id].append(ups)

    audit_before = evaluate_fleet_rapl_envelope(ordered_circuits, ordered_ups, ordered_hosts)
    warnings: list[str] = list(audit_before.warnings)

    # Fail closed if any UPS bank is uninstrumented without an explicit simulation bound.
    if any(not ups.has_bounded_telemetry for ups in ordered_ups):
        warnings.append(
            "optimization blocked: one or more UPS banks have UNKNOWN telemetry headroom; "
            "supply explicit assumed_bounded_load_w simulation bounds to model them"
        )
        comparison = _build_fleet_comparison(
            ordered_circuits,
            ordered_ups,
            ordered_hosts,
            uncapped_fleet_feasible=audit_before.feasible,
            feasible=False,
            capped_aggregate_effective_throughput=0.0,
            before_steady_wall_w=None,
            after_steady_wall_w=None,
            before_surge_wall_w=None,
            after_surge_wall_w=None,
        )
        return RaplEnvelopePlan(
            feasible=False,
            status=RaplPlanStatus.UNKNOWN_TELEMETRY,
            recommendations=(),
            audit_before=audit_before,
            audit_after=audit_before,
            violations=audit_before.violations,
            comparison=comparison,
            warnings=tuple(warnings),
            _specs=audit_before._specs,
        )

    if audit_before.feasible:
        audit_after = audit_before
    else:
        infeasible_reasons = _min_cap_infeasibility_reasons(
            ordered_circuits, ordered_ups, ordered_hosts
        )
        if infeasible_reasons:
            warnings.extend(f"infeasible: {reason}" for reason in infeasible_reasons)
            comparison = _build_fleet_comparison(
                ordered_circuits,
                ordered_ups,
                ordered_hosts,
                uncapped_fleet_feasible=audit_before.feasible,
                feasible=False,
                capped_aggregate_effective_throughput=0.0,
                before_steady_wall_w=audit_before.total_steady_wall_w,
                after_steady_wall_w=audit_before.total_steady_wall_w,
                before_surge_wall_w=audit_before.total_surge_wall_w,
                after_surge_wall_w=audit_before.total_surge_wall_w,
            )
            return RaplEnvelopePlan(
                feasible=False,
                status=RaplPlanStatus.INFEASIBLE,
                recommendations=(),
                audit_before=audit_before,
                audit_after=audit_before,
                violations=audit_before.violations,
                comparison=comparison,
                warnings=tuple(warnings),
                _specs=audit_before._specs,
            )

        min_pl1_w: dict[str, float] = {}
        max_pl1_w: dict[str, float] = {}
        max_pl2_w: dict[str, float] = {}
        for host in ordered_hosts:
            min_pl1_w[host.host_id] = host.effective_min_pl1_w
            max_pl1_w[host.host_id] = min(host.uncapped_pl1_w, host.effective_cooler_dissipation_w)
            max_pl2_w[host.host_id] = min(host.uncapped_pl2_w, host.effective_cooler_dissipation_w)

        ups_cont_limit_uw: dict[str, int] = {}
        ups_surge_limit_uw: dict[str, int] = {}
        for ups in ordered_ups:
            u_cont_uw = ups._continuous_limit_uw()
            u_surge_uw = ups._surge_limit_uw()
            if ups.rated_watts is None or u_cont_uw is None or u_surge_uw is None:
                raise GridValueError(f"UPS {ups.ups_id!r}: bounded UPS missing rated_watts")
            ups_cont_limit_uw[ups.ups_id] = u_cont_uw
            ups_surge_limit_uw[ups.ups_id] = min(u_surge_uw, _to_uw_floor(ups.rated_watts))

        # Solve exact per-circuit nested water-filling for PL1, then PL2 surge headroom.
        pl1_w_final: dict[str, float] = {}
        pl2_w_final: dict[str, float] = {}

        for circuit in ordered_circuits:
            attached = ups_by_circuit[circuit.circuit_id]
            c_limit_uw = min(circuit._continuous_limit_uw(), circuit._breaker_trip_uw())
            c_limit_w = _to_w(c_limit_uw)

            lows_pl1 = {
                h.host_id: min_pl1_w[h.host_id] for u in attached for h in hosts_by_ups[u.ups_id]
            }
            highs_pl1 = {
                h.host_id: max_pl1_w[h.host_id] for u in attached for h in hosts_by_ups[u.ups_id]
            }
            ups_cont_w = {u.ups_id: _to_w(ups_cont_limit_uw[u.ups_id]) for u in attached}
            raw_pl1 = _solve_circuit_waterfill(
                circuit, attached, hosts_by_ups, lows_pl1, highs_pl1, ups_cont_w, c_limit_w
            )
            circuit_pl1_w = _conservative_uw_caps(
                circuit,
                attached,
                hosts_by_ups,
                raw_pl1,
                min_pl1_w,
                max_pl1_w,
                ups_cont_limit_uw,
                c_limit_uw,
            )
            pl1_w_final.update(circuit_pl1_w)

            # Allocate safe transient PL2 burst headroom above PL1 up to UPS surge & NEC ceilings.
            highs_pl2 = {
                h.host_id: max_pl2_w[h.host_id] for u in attached for h in hosts_by_ups[u.ups_id]
            }
            ups_surge_w = {u.ups_id: _to_w(ups_surge_limit_uw[u.ups_id]) for u in attached}
            raw_pl2 = _solve_circuit_waterfill(
                circuit, attached, hosts_by_ups, circuit_pl1_w, highs_pl2, ups_surge_w, c_limit_w
            )
            circuit_pl2_w = _conservative_uw_caps(
                circuit,
                attached,
                hosts_by_ups,
                raw_pl2,
                circuit_pl1_w,
                max_pl2_w,
                ups_surge_limit_uw,
                c_limit_uw,
            )
            pl2_w_final.update(circuit_pl2_w)

        recommended_caps = [
            HostRaplCap(
                host_id=h.host_id,
                pl1_w=pl1_w_final[h.host_id],
                pl2_w=pl2_w_final[h.host_id],
            )
            for h in ordered_hosts
        ]
        audit_after = evaluate_fleet_rapl_envelope(
            ordered_circuits, ordered_ups, ordered_hosts, caps=recommended_caps
        )
        if not audit_after.feasible:
            raise GridValueError(
                "internal invariant error: optimized caps failed independent audit"
            )

    dec_ctx = Context(prec=_DEC_PREC)
    ups_by_id = {u.ups_id: u for u in ordered_ups}
    recommendations: list[HostRaplRecommendation] = []
    for host, status in zip(ordered_hosts, audit_after.hosts, strict=True):
        ups = ups_by_id[host.ups_id]
        pl1_red = max(0.0, float(dec_ctx.subtract(_dec(host.uncapped_pl1_w), _dec(status.pl1_w))))
        pl2_red = max(0.0, float(dec_ctx.subtract(_dec(host.uncapped_pl2_w), _dec(status.pl2_w))))
        recommendations.append(
            HostRaplRecommendation(
                host_id=host.host_id,
                ups_id=host.ups_id,
                circuit_id=ups.circuit_id,
                uncapped_pl1_w=host.uncapped_pl1_w,
                uncapped_pl2_w=host.uncapped_pl2_w,
                recommended_pl1_w=status.pl1_w,
                recommended_pl2_w=status.pl2_w,
                steady_wall_w=status.steady_wall_w,
                surge_wall_w=status.surge_wall_w,
                perf_fraction=status.perf_fraction,
                effective_throughput=status.effective_throughput,
                pl1_reduction_w=pl1_red,
                pl2_reduction_w=pl2_red,
                thermal_throttled=False,
                _host_spec=host,
            )
        )

    comparison = _build_fleet_comparison(
        ordered_circuits,
        ordered_ups,
        ordered_hosts,
        uncapped_fleet_feasible=audit_before.feasible,
        feasible=True,
        capped_aggregate_effective_throughput=audit_after.aggregate_effective_throughput,
        before_steady_wall_w=audit_before.total_steady_wall_w,
        after_steady_wall_w=audit_after.total_steady_wall_w,
        before_surge_wall_w=audit_before.total_surge_wall_w,
        after_surge_wall_w=audit_after.total_surge_wall_w,
    )

    return RaplEnvelopePlan(
        feasible=True,
        status=RaplPlanStatus.OPTIMAL,
        recommendations=tuple(recommendations),
        audit_before=audit_before,
        audit_after=audit_after,
        violations=(),
        comparison=comparison,
        warnings=tuple(warnings),
        _specs=audit_before._specs,
    )


__all__ = [
    "CircuitEnvelopeStatus",
    "FleetComparison",
    "FleetEnvelopeAudit",
    "HeadroomStatus",
    "HostEnvelopeStatus",
    "HostRaplCap",
    "HostRaplRecommendation",
    "HostRaplSpec",
    "RaplCircuitSpec",
    "RaplEnvelopePlan",
    "RaplFleetSpec",
    "RaplPlanStatus",
    "RaplUpsSpec",
    "RaplViolation",
    "RaplViolationKind",
    "UpsEnvelopeStatus",
    "UpsTelemetryMode",
    "evaluate_fleet_rapl_envelope",
    "optimize_fleet_rapl_caps",
]
