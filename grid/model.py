"""Electrical topology graph, telemetry provenance, and job models for Boylenet Grid."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final

# Standard conservative multipliers when direct wall-meter telemetry is absent.
# Silicon RAPL and GPU board readings exclude PSU conversion losses, VR/DRAM/NIC/fan
# overhead, or host CPU draw and must never be treated as equal to wall power.


class GridState(StrEnum):
    """Circuit admission and safety state."""

    OK = "OK"
    WARN = "WARN"
    SHED = "SHED"
    CRITICAL = "CRITICAL"
    FAIL_CLOSED_UNKNOWN = "FAIL_CLOSED_UNKNOWN"


STATE_SEVERITY: Final[dict[GridState, int]] = {
    GridState.OK: 0,
    GridState.WARN: 1,
    GridState.SHED: 2,
    GridState.CRITICAL: 3,
    GridState.FAIL_CLOSED_UNKNOWN: 4,
}


class Provenance(StrEnum):
    """Explicit power telemetry source classification."""

    WALL_UPS_W = "wall_ups_w"
    UPS_LOAD_PCT = "ups_load_pct"
    PDU_OUTLET_W = "pdu_outlet_w"
    REDFISH_PSU_W = "redfish_psu_w"
    IPMI_DCMI_W = "ipmi_dcmi_w"
    RAPL_PSYS_W = "rapl_psys_w"
    RAPL_PKG_W = "rapl_pkg_w"
    NVML_BOARD_W = "nvml_board_w"
    ACCEL_ESTIMATED = "accel_estimated"
    TDP_FALLBACK = "tdp_fallback"


PROVENANCE_SAFETY_FACTORS: Final[dict[Provenance, float]] = {
    Provenance.WALL_UPS_W: 1.00,
    Provenance.PDU_OUTLET_W: 1.02,
    Provenance.REDFISH_PSU_W: 1.02,
    Provenance.IPMI_DCMI_W: 1.05,
    Provenance.UPS_LOAD_PCT: 1.05,
    Provenance.RAPL_PSYS_W: 1.15,
    Provenance.NVML_BOARD_W: 1.25,
    Provenance.RAPL_PKG_W: 1.30,
    Provenance.ACCEL_ESTIMATED: 1.30,
    Provenance.TDP_FALLBACK: 1.00,
}

WALL_DIRECT_PROVENANCES: Final[frozenset[Provenance]] = frozenset(
    {
        Provenance.WALL_UPS_W,
        Provenance.PDU_OUTLET_W,
        Provenance.REDFISH_PSU_W,
        Provenance.IPMI_DCMI_W,
    }
)

NON_WALL_SILICON_PROVENANCES: Final[frozenset[Provenance]] = frozenset(
    {
        Provenance.RAPL_PSYS_W,
        Provenance.RAPL_PKG_W,
        Provenance.NVML_BOARD_W,
        Provenance.ACCEL_ESTIMATED,
    }
)

STALE_UPS_FLAGS: Final[frozenset[str]] = frozenset(
    {"DATASTALE", "NOCOMM", "COMMLOST", "UNKNOWN", "ERROR"}
)
CRITICAL_UPS_FLAGS: Final[frozenset[str]] = frozenset({"OVER", "FSD", "OFF"})
DEFAULT_PSU_EFFICIENCY: Final[float] = 0.88


class CoverageLevel(StrEnum):
    """Telemetry coverage completeness for a circuit."""

    FULL = "full"
    PARTIAL = "partial"
    NONE = "none"


class AdmissionVerdict(StrEnum):
    """Structured admission solver outcome."""

    ALLOW = "ALLOW"
    DEFER = "DEFER"
    DENY = "DENY"


class GridValueError(ValueError):
    """Raised when numeric or structural inputs fail safety checks."""


def require_finite(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    """Validate that value is a finite real number (never bool, NaN, or Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GridValueError(f"{name} must be a finite number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise GridValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None and result < min_value:
        raise GridValueError(f"{name} must be >= {min_value}, got {result}")
    if max_value is not None and result > max_value:
        raise GridValueError(f"{name} must be <= {max_value}, got {result}")
    return result


def optional_finite(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float | None:
    """Validate an optional finite real number."""
    if value is None:
        return None
    return require_finite(value, name, min_value=min_value, max_value=max_value)


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise GridValueError(f"{name} must be a boolean, got {type(value).__name__}")
    return value


def _as_str_tuple(raw: Any, name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)):
        raise GridValueError(f"{name} must be a list of strings")
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise GridValueError(f"{name} entries must be strings, got {type(item).__name__}")
        out.append(item)
    return tuple(out)


@dataclass(frozen=True, slots=True)
class EfficiencyPoint:
    """Point on a PSU or UPS load-efficiency curve."""

    load_pct: float
    efficiency: float


def interpolate_efficiency(
    curve: tuple[EfficiencyPoint, ...],
    load_pct: float,
    default: float = DEFAULT_PSU_EFFICIENCY,
) -> float:
    """Linearly interpolate efficiency from a sorted load-% curve."""
    if not curve:
        return default
    ordered = sorted(curve, key=lambda pt: pt.load_pct)
    clamped = max(0.0, min(100.0, load_pct))
    if clamped <= ordered[0].load_pct:
        return ordered[0].efficiency
    if clamped >= ordered[-1].load_pct:
        return ordered[-1].efficiency
    for left, right in itertools.pairwise(ordered):
        if left.load_pct <= clamped <= right.load_pct:
            span = right.load_pct - left.load_pct
            if span <= 0.0:
                return min(left.efficiency, right.efficiency)
            frac = (clamped - left.load_pct) / span
            return left.efficiency + frac * (right.efficiency - left.efficiency)
    return ordered[-1].efficiency


@dataclass(frozen=True, slots=True)
class FreshnessConfig:
    """Telemetry freshness, skew, storm, and frozen-gauge parameters."""

    max_stale_s: float
    max_future_skew_s: float
    stale_event_window_s: float
    stale_event_threshold: int
    frozen_gauge_window_s: float
    frozen_gauge_delta_w: float


@dataclass(frozen=True, slots=True)
class StateMachineConfig:
    """Asymmetric hysteresis and fast-trip state-machine thresholds."""

    enter_warn_dwell_s: float
    enter_shed_dwell_s: float
    enter_critical_dwell_s: float
    exit_dwell_s: float
    recovery_margin_pct: float
    fast_trip_pct_of_trip_limit: float
    min_state_hold_s: float = 15.0


@dataclass(frozen=True, slots=True)
class StaggerConfig:
    """Inrush and cold-boot stagger token-bucket defaults."""

    max_concurrent_starts: int
    inrush_window_s: float
    min_start_spacing_s: float
    jitter_max_s: float
    cold_boot_release_step_w: float = 300.0


@dataclass(frozen=True, slots=True)
class CalibrationConfig:
    """Online power-estimator calibration parameters."""

    enabled: bool
    ewma_fast_alpha: float
    ewma_slow_alpha: float
    ucb_z_score: float
    prior_variance_w2: float
    max_update_delta_w: float
    min_identifiability_cond: float
    reject_thermal_throttled: bool
    observation_noise_w2: float = 25.0
    forgetting_factor: float = 0.995
    drift_rollback_mae_w: float = 60.0


@dataclass(frozen=True, slots=True)
class DefaultsConfig:
    """Policy-wide default electrical and controller settings."""

    nominal_voltage_v: float
    nominal_frequency_hz: float
    continuous_load_factor: float
    fail_closed_mode: str
    shadow_mode: bool
    freshness: FreshnessConfig
    state_machine: StateMachineConfig
    stagger: StaggerConfig
    calibration: CalibrationConfig


@dataclass(frozen=True, slots=True)
class VoltageBounds:
    """Plausible and brownout line-voltage thresholds for a circuit."""

    min_plausible_v: float
    max_plausible_v: float
    brownout_derate_v: float


@dataclass(frozen=True, slots=True)
class CircuitThresholds:
    """Percentage thresholds relative to effective continuous limit."""

    warn_pct: float
    shed_pct: float
    critical_pct: float
    recovery_margin_pct: float | None = None


@dataclass(frozen=True, slots=True)
class BreakerSpec:
    """Optional physical breaker curve and override metadata."""

    thermal_curve: str = "standard_thermal_mag"
    instant_trip_factor: float = 6.0
    continuous_limit_w_override: float | None = None
    derated_floor_w: float | None = None


@dataclass(frozen=True, slots=True)
class CircuitSpec:
    """Branch electrical circuit definition."""

    id: str
    display_name: str
    phase: str
    rated_amps: float
    nominal_voltage_v: float
    power_factor: float
    continuous_load_factor: float
    ambient_derate_factor: float
    voltage_bounds_v: VoltageBounds
    thresholds_pct: CircuitThresholds
    breaker: BreakerSpec
    shared_panel_group: str | None
    cold_boot_budget_w: float | None
    max_concurrent_starts: int | None
    inrush_window_s: float | None
    unmeasured_allowance_w: float
    unknown_member_policy: str
    enabled: bool


@dataclass(frozen=True, slots=True)
class CircuitLimits:
    """Computed active power envelopes for a circuit at a given line voltage."""

    circuit_id: str
    nominal_trip_w: float
    nominal_continuous_w: float
    live_voltage_v: float
    derated_continuous_w: float
    effective_limit_w: float
    trip_limit_w: float
    brownout_active: bool
    warn_w: float
    shed_w: float
    critical_w: float
    fast_trip_w: float
    voltage_implausible: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "circuit_id": self.circuit_id,
            "nominal_trip_w": round(self.nominal_trip_w, 3),
            "nominal_continuous_w": round(self.nominal_continuous_w, 3),
            "live_voltage_v": round(self.live_voltage_v, 3),
            "derated_continuous_w": round(self.derated_continuous_w, 3),
            "effective_limit_w": round(self.effective_limit_w, 3),
            "trip_limit_w": round(self.trip_limit_w, 3),
            "brownout_active": self.brownout_active,
            "voltage_implausible": self.voltage_implausible,
            "warn_w": round(self.warn_w, 3),
            "shed_w": round(self.shed_w, 3),
            "critical_w": round(self.critical_w, 3),
            "fast_trip_w": round(self.fast_trip_w, 3),
        }


def compute_circuit_limits(
    circuit: CircuitSpec,
    *,
    fast_trip_pct_of_trip_limit: float = 95.0,
    live_voltage_v: float | None = None,
) -> CircuitLimits:
    """Compute NEC continuous, brownout-derated, and hard trip limits for a circuit.

    For single-phase or split-phase per-pole circuits at 120 V, PF=1.0, k_cont=0.80:
      - 15 A -> 1,440 W continuous / 1,800 W trip
      - 20 A -> 1,920 W continuous / 2,400 W trip
      - 30 A -> 2,880 W continuous / 3,600 W trip
    """
    phi = math.sqrt(3.0) if circuit.phase == "three_phase" else 1.0
    nominal_trip_w = phi * circuit.nominal_voltage_v * circuit.rated_amps * circuit.power_factor
    computed_cont_w = (
        nominal_trip_w * circuit.continuous_load_factor * circuit.ambient_derate_factor
    )
    if circuit.breaker.continuous_limit_w_override is not None:
        nominal_continuous_w = min(circuit.breaker.continuous_limit_w_override, nominal_trip_w)
    else:
        nominal_continuous_w = computed_cont_w

    effective_voltage = circuit.nominal_voltage_v
    voltage_implausible = False
    if live_voltage_v is not None:
        bounds = circuit.voltage_bounds_v
        if live_voltage_v < bounds.min_plausible_v:
            # Fail closed and monotonic: clamp deep/implausible sags at min_plausible_v
            # rather than reverting upward to nominal voltage.
            effective_voltage = bounds.min_plausible_v
            voltage_implausible = True
        elif live_voltage_v > bounds.max_plausible_v:
            effective_voltage = circuit.nominal_voltage_v
            voltage_implausible = True
        else:
            effective_voltage = min(live_voltage_v, circuit.nominal_voltage_v)

    brownout_active = effective_voltage < circuit.voltage_bounds_v.brownout_derate_v
    derated_trip_w = phi * effective_voltage * circuit.rated_amps * circuit.power_factor
    derated_continuous_w = (
        derated_trip_w * circuit.continuous_load_factor * circuit.ambient_derate_factor
    )
    effective_limit_w = min(nominal_continuous_w, derated_continuous_w)
    if circuit.breaker.derated_floor_w is not None:
        effective_limit_w = max(
            effective_limit_w,
            min(circuit.breaker.derated_floor_w, nominal_continuous_w),
        )
    trip_limit_w = min(nominal_trip_w, derated_trip_w) if brownout_active else nominal_trip_w

    return CircuitLimits(
        circuit_id=circuit.id,
        nominal_trip_w=nominal_trip_w,
        nominal_continuous_w=nominal_continuous_w,
        live_voltage_v=effective_voltage,
        derated_continuous_w=derated_continuous_w,
        effective_limit_w=effective_limit_w,
        trip_limit_w=trip_limit_w,
        brownout_active=brownout_active,
        warn_w=effective_limit_w * (circuit.thresholds_pct.warn_pct / 100.0),
        shed_w=effective_limit_w * (circuit.thresholds_pct.shed_pct / 100.0),
        critical_w=effective_limit_w * (circuit.thresholds_pct.critical_pct / 100.0),
        fast_trip_w=trip_limit_w * (fast_trip_pct_of_trip_limit / 100.0),
        voltage_implausible=voltage_implausible,
    )


@dataclass(frozen=True, slots=True)
class CollectorSpec:
    """Read-only collector metadata declared on UPS/PDU/node specs."""

    protocol: str
    endpoint_ref: str
    poll_interval_s: float
    timeout_s: float
    max_stale_s: float
    target_name: str | None = None
    stale_event_threshold: int | None = None
    frozen_gauge_delta_w: float | None = None
    frozen_gauge_window_s: float | None = None
    known_quirks: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class BatteryPolicy:
    """UPS on-battery and low-battery escalation thresholds."""

    on_battery_state: GridState
    low_battery_pct: float
    critical_battery_pct: float
    shed_runtime_s: float
    critical_runtime_s: float
    recharge_restore_pct: float
    recharge_hold_s: float
    min_runtime_s_for_normal: float | None = None


@dataclass(frozen=True, slots=True)
class UPSSpec:
    """Uninterruptible Power Supply unit in the distribution DAG."""

    id: str
    circuit_id: str
    parent_ups_id: str | None
    role: str
    topology_mode: str
    rated_va: float
    nominal_watts: float | None
    power_factor: float
    passthrough_efficiency: float
    efficiency_curve: tuple[EfficiencyPoint, ...]
    collector: CollectorSpec
    battery_policy: BatteryPolicy

    @property
    def rated_active_ceiling_w(self) -> float:
        """Conservative rated continuous active-watt ceiling for the UPS."""
        va_ceiling = self.rated_va * self.power_factor
        if self.nominal_watts is not None:
            return min(self.nominal_watts, va_ceiling)
        return va_ceiling


def ups_input_power_w(spec: UPSSpec, output_w: float) -> float:
    """Convert UPS output active watts to AC input watts using curve or passthrough eta."""
    if output_w <= 0.0:
        return 0.0
    load_pct = (output_w / max(spec.rated_active_ceiling_w, 1.0)) * 100.0
    eta = interpolate_efficiency(
        spec.efficiency_curve,
        load_pct,
        default=spec.passthrough_efficiency,
    )
    return output_w / eta


@dataclass(frozen=True, slots=True)
class PDUSpec:
    """Optional smart PDU or outlet strip downstream of a circuit or UPS."""

    id: str
    circuit_id: str
    parent_ups_id: str | None
    outlet_count: int
    rated_amps: float | None
    supports_switching: bool
    collector: CollectorSpec


@dataclass(frozen=True, slots=True)
class CircuitFeedRef:
    """Single power feed binding a compute node to a circuit/UPS/PDU."""

    circuit_id: str
    feed_share: float
    ups_id: str | None = None
    pdu_id: str | None = None
    outlet_id: str | None = None
    failover_group: str | None = None


@dataclass(frozen=True, slots=True)
class PSUSpec:
    """Node PSU capacity, redundancy mode, overhead, and efficiency curve."""

    rated_watts: float
    count: int
    redundancy: str
    idle_board_overhead_w: float
    efficiency_curve: tuple[EfficiencyPoint, ...] = ()


@dataclass(frozen=True, slots=True)
class PowerDomains:
    """Available power telemetry rails on a node."""

    rapl_pkg_available: bool
    rapl_psys_available: bool
    gpu_nvml_count: int
    igpu_available: bool
    npu_available: bool
    ipmi_dcmi: bool
    redfish_power_subsystem: bool
    package_tdp_cap_w: float | None = None


@dataclass(frozen=True, slots=True)
class ThermalProfile:
    """Thermal and fan-surge profile for a node."""

    cooling: str
    warn_temp_c: float
    throttle_onset_c: float
    critical_temp_c: float
    fan_surge_watts: float
    fan_surge_duration_s: float
    coupled_chassis_group: str | None = None


@dataclass(frozen=True, slots=True)
class NodeSpec:
    """Compute host node in the electrical graph."""

    id: str
    node_class: str
    circuit_feeds: tuple[CircuitFeedRef, ...]
    psu: PSUSpec
    power_domains: PowerDomains
    thermal_profile: ThermalProfile
    idle_baseline_w: float
    tdp_fallback_w: float
    cold_boot_peak_w: float
    cold_boot_duration_s: float
    boot_priority_tier: int
    tags: tuple[str, ...] = ()

    @property
    def is_redundant_feed(self) -> bool:
        return self.psu.redundancy in {"n_plus_1", "2n"} and len(self.circuit_feeds) >= 2


@dataclass(frozen=True, slots=True)
class WorkloadClassSpec:
    """Workload class power delta, inrush, superposition, and preemption spec."""

    id: str
    device_kind: str
    priority_tier: int
    base_delta_w: float
    peak_inrush_w: float
    inrush_duration_s: float
    preemptible: bool
    graceful_drain_timeout_s: float
    checkpoint_supported: bool
    lease_ttl_s: int
    requires_ups_online: bool
    allow_on_battery: bool
    allow_partial_coverage: bool
    shared_package_group: str | None = None
    superposition_factor: float = 1.0
    min_headroom_w: float = 0.0
    max_power_envelope_w: float | None = None
    thermal_weight: float = 1.0
    description: str = ""
    estimated_duration_class: str | None = None


@dataclass(frozen=True, slots=True)
class PriorityTierSpec:
    """Admission, shedding, drain order, and reserve rules for a priority tier."""

    tier: int
    name: str
    admit_in_states: frozenset[GridState]
    shed_in_states: frozenset[GridState]
    drain_order: int
    hard_kill_after_s: float | None
    reserve_pct_of_continuous: float = 0.0


@dataclass(frozen=True, slots=True)
class UPSTelemetry:
    """Read-only telemetry sample for one UPS unit."""

    ups_id: str
    timestamp_epoch: float | None = None
    status_flags: tuple[str, ...] = ("UNKNOWN",)
    realpower_w: float | None = None
    load_pct: float | None = None
    nominal_watts_reported: float | None = None
    input_voltage_v: float | None = None
    output_voltage_v: float | None = None
    battery_charge_pct: float | None = None
    battery_runtime_s: float | None = None
    stale_flag: bool = False
    error: str | None = None
    recent_stale_events: int = 0
    frozen_flag: bool = False

    def __post_init__(self) -> None:
        optional_finite(self.timestamp_epoch, f"ups[{self.ups_id}].timestamp_epoch", min_value=0.0)
        optional_finite(self.realpower_w, f"ups[{self.ups_id}].realpower_w", min_value=0.0)
        optional_finite(
            self.load_pct, f"ups[{self.ups_id}].load_pct", min_value=0.0, max_value=250.0
        )
        optional_finite(
            self.nominal_watts_reported,
            f"ups[{self.ups_id}].nominal_watts_reported",
            min_value=0.0,
        )
        optional_finite(self.input_voltage_v, f"ups[{self.ups_id}].input_voltage_v", min_value=0.0)
        optional_finite(
            self.output_voltage_v, f"ups[{self.ups_id}].output_voltage_v", min_value=0.0
        )
        optional_finite(
            self.battery_charge_pct,
            f"ups[{self.ups_id}].battery_charge_pct",
            min_value=0.0,
            max_value=100.0,
        )
        optional_finite(
            self.battery_runtime_s, f"ups[{self.ups_id}].battery_runtime_s", min_value=0.0
        )

    @property
    def normalized_flags(self) -> frozenset[str]:
        return frozenset(flag.upper() for flag in self.status_flags)

    @property
    def is_on_battery(self) -> bool:
        return "OB" in self.normalized_flags

    @property
    def is_low_battery(self) -> bool:
        return "LB" in self.normalized_flags or "LOWBATT" in self.normalized_flags

    @property
    def is_critical_flag(self) -> bool:
        return bool(self.normalized_flags & CRITICAL_UPS_FLAGS)

    @property
    def has_datastale(self) -> bool:
        return self.stale_flag or bool(self.normalized_flags & STALE_UPS_FLAGS)

    def effective_meter_w(self, spec: UPSSpec) -> tuple[float | None, Provenance]:
        """Reconcile direct realpower_w and load_pct conservatively."""
        nominal = (
            spec.nominal_watts if spec.nominal_watts is not None else self.nominal_watts_reported
        )
        if nominal is None and spec.rated_va > 0.0:
            nominal_for_load: float | None = spec.rated_va * spec.power_factor
        else:
            nominal_for_load = nominal

        load_est_w: float | None = None
        if self.load_pct is not None and nominal_for_load is not None:
            load_est_w = (self.load_pct / 100.0) * nominal_for_load

        if self.realpower_w is not None and load_est_w is not None:
            if self.realpower_w >= load_est_w:
                return self.realpower_w, Provenance.WALL_UPS_W
            return load_est_w, Provenance.UPS_LOAD_PCT
        if self.realpower_w is not None:
            return self.realpower_w, Provenance.WALL_UPS_W
        if load_est_w is not None:
            return load_est_w, Provenance.UPS_LOAD_PCT
        return None, Provenance.TDP_FALLBACK

    @classmethod
    def from_dict(cls, ups_id: str, data: dict[str, Any]) -> UPSTelemetry:
        raw_flags = data.get("status_flags", data.get("status"))
        if raw_flags is None:
            flags: tuple[str, ...] = ("UNKNOWN",)
        elif isinstance(raw_flags, str):
            flags = tuple(tok for tok in raw_flags.split() if tok) or ("UNKNOWN",)
        else:
            flags = _as_str_tuple(raw_flags, f"ups[{ups_id}].status_flags") or ("UNKNOWN",)
        stale_raw = data.get("recent_stale_events", 0)
        if isinstance(stale_raw, bool) or not isinstance(stale_raw, int) or stale_raw < 0:
            raise GridValueError(f"ups[{ups_id}].recent_stale_events must be a non-negative int")
        return cls(
            ups_id=ups_id,
            timestamp_epoch=optional_finite(
                data.get("timestamp_epoch"), f"ups[{ups_id}].timestamp_epoch", min_value=0.0
            ),
            status_flags=flags,
            realpower_w=optional_finite(
                data.get("realpower_w"), f"ups[{ups_id}].realpower_w", min_value=0.0
            ),
            load_pct=optional_finite(
                data.get("load_pct"), f"ups[{ups_id}].load_pct", min_value=0.0, max_value=250.0
            ),
            nominal_watts_reported=optional_finite(
                data.get("nominal_watts_reported"),
                f"ups[{ups_id}].nominal_watts_reported",
                min_value=0.0,
            ),
            input_voltage_v=optional_finite(
                data.get("input_voltage_v"), f"ups[{ups_id}].input_voltage_v", min_value=0.0
            ),
            output_voltage_v=optional_finite(
                data.get("output_voltage_v"), f"ups[{ups_id}].output_voltage_v", min_value=0.0
            ),
            battery_charge_pct=optional_finite(
                data.get("battery_charge_pct"),
                f"ups[{ups_id}].battery_charge_pct",
                min_value=0.0,
                max_value=100.0,
            ),
            battery_runtime_s=optional_finite(
                data.get("battery_runtime_s"), f"ups[{ups_id}].battery_runtime_s", min_value=0.0
            ),
            stale_flag=_require_bool(data.get("stale_flag", False), f"ups[{ups_id}].stale_flag"),
            error=str(data["error"]) if data.get("error") is not None else None,
            recent_stale_events=stale_raw,
            frozen_flag=_require_bool(data.get("frozen_flag", False), f"ups[{ups_id}].frozen_flag"),
        )


@dataclass(frozen=True, slots=True)
class NodeTelemetry:
    """Read-only telemetry sample for one compute node, tagged by rail."""

    node_id: str
    timestamp_epoch: float | None = None
    wall_ups_w: float | None = None
    pdu_outlet_w: float | None = None
    redfish_psu_w: float | None = None
    ipmi_dcmi_w: float | None = None
    rapl_psys_w: float | None = None
    rapl_pkg_w: float | None = None
    nvml_board_w: float | None = None
    temperature_c: float | None = None
    clock_ratio: float | None = None
    stale_flag: bool = False
    error: str | None = None

    def __post_init__(self) -> None:
        optional_finite(
            self.timestamp_epoch, f"node[{self.node_id}].timestamp_epoch", min_value=0.0
        )
        optional_finite(self.wall_ups_w, f"node[{self.node_id}].wall_ups_w", min_value=0.0)
        optional_finite(self.pdu_outlet_w, f"node[{self.node_id}].pdu_outlet_w", min_value=0.0)
        optional_finite(self.redfish_psu_w, f"node[{self.node_id}].redfish_psu_w", min_value=0.0)
        optional_finite(self.ipmi_dcmi_w, f"node[{self.node_id}].ipmi_dcmi_w", min_value=0.0)
        optional_finite(self.rapl_psys_w, f"node[{self.node_id}].rapl_psys_w", min_value=0.0)
        optional_finite(self.rapl_pkg_w, f"node[{self.node_id}].rapl_pkg_w", min_value=0.0)
        optional_finite(self.nvml_board_w, f"node[{self.node_id}].nvml_board_w", min_value=0.0)
        optional_finite(
            self.temperature_c,
            f"node[{self.node_id}].temperature_c",
            min_value=-40.0,
            max_value=200.0,
        )
        optional_finite(
            self.clock_ratio, f"node[{self.node_id}].clock_ratio", min_value=0.0, max_value=2.0
        )

    @property
    def has_any_power_reading(self) -> bool:
        return any(
            val is not None
            for val in (
                self.wall_ups_w,
                self.pdu_outlet_w,
                self.redfish_psu_w,
                self.ipmi_dcmi_w,
                self.rapl_psys_w,
                self.rapl_pkg_w,
                self.nvml_board_w,
            )
        )

    @classmethod
    def from_dict(cls, node_id: str, data: dict[str, Any]) -> NodeTelemetry:
        return cls(
            node_id=node_id,
            timestamp_epoch=optional_finite(
                data.get("timestamp_epoch"), f"node[{node_id}].timestamp_epoch", min_value=0.0
            ),
            wall_ups_w=optional_finite(
                data.get("wall_ups_w"), f"node[{node_id}].wall_ups_w", min_value=0.0
            ),
            pdu_outlet_w=optional_finite(
                data.get("pdu_outlet_w"), f"node[{node_id}].pdu_outlet_w", min_value=0.0
            ),
            redfish_psu_w=optional_finite(
                data.get("redfish_psu_w"), f"node[{node_id}].redfish_psu_w", min_value=0.0
            ),
            ipmi_dcmi_w=optional_finite(
                data.get("ipmi_dcmi_w"), f"node[{node_id}].ipmi_dcmi_w", min_value=0.0
            ),
            rapl_psys_w=optional_finite(
                data.get("rapl_psys_w"), f"node[{node_id}].rapl_psys_w", min_value=0.0
            ),
            rapl_pkg_w=optional_finite(
                data.get("rapl_pkg_w"), f"node[{node_id}].rapl_pkg_w", min_value=0.0
            ),
            nvml_board_w=optional_finite(
                data.get("nvml_board_w"), f"node[{node_id}].nvml_board_w", min_value=0.0
            ),
            temperature_c=optional_finite(
                data.get("temperature_c"),
                f"node[{node_id}].temperature_c",
                min_value=-40.0,
                max_value=200.0,
            ),
            clock_ratio=optional_finite(
                data.get("clock_ratio"),
                f"node[{node_id}].clock_ratio",
                min_value=0.0,
                max_value=2.0,
            ),
            stale_flag=_require_bool(data.get("stale_flag", False), f"node[{node_id}].stale_flag"),
            error=str(data["error"]) if data.get("error") is not None else None,
        )


@dataclass(frozen=True, slots=True)
class NodePowerEstimate:
    """Converted wall-equivalent power estimate retaining source provenance."""

    node_id: str
    raw_w: float
    provenance: Provenance
    psu_efficiency: float
    board_overhead_w: float
    safety_multiplier: float
    wall_estimated_w: float
    wall_conservative_w: float
    is_wall_direct: bool
    thermal_throttled: bool
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "raw_w": round(self.raw_w, 3),
            "provenance": self.provenance.value,
            "psu_efficiency": round(self.psu_efficiency, 4),
            "board_overhead_w": round(self.board_overhead_w, 3),
            "safety_multiplier": round(self.safety_multiplier, 3),
            "wall_estimated_w": round(self.wall_estimated_w, 3),
            "wall_conservative_w": round(self.wall_conservative_w, 3),
            "is_wall_direct": self.is_wall_direct,
            "thermal_throttled": self.thermal_throttled,
            "notes": list(self.notes),
        }


def estimate_node_wall_power(
    node: NodeSpec,
    sample: NodeTelemetry | None,
) -> NodePowerEstimate:
    """Convert node telemetry to conservative wall-watt power without conflating rails."""
    if (
        sample is None
        or sample.stale_flag
        or sample.error is not None
        or not sample.has_any_power_reading
    ):
        return NodePowerEstimate(
            node_id=node.id,
            raw_w=node.tdp_fallback_w,
            provenance=Provenance.TDP_FALLBACK,
            psu_efficiency=1.0,
            board_overhead_w=0.0,
            safety_multiplier=PROVENANCE_SAFETY_FACTORS[Provenance.TDP_FALLBACK],
            wall_estimated_w=node.tdp_fallback_w,
            wall_conservative_w=node.tdp_fallback_w,
            is_wall_direct=False,
            thermal_throttled=False,
            notes=("missing_or_stale_node_telemetry_tdp_fallback",),
        )

    thermal_throttled = False
    notes: list[str] = []
    if (
        sample.temperature_c is not None
        and sample.temperature_c >= node.thermal_profile.throttle_onset_c
    ):
        thermal_throttled = True
        notes.append("temp_at_or_above_throttle_onset")
    if sample.clock_ratio is not None and sample.clock_ratio < 0.90:
        thermal_throttled = True
        notes.append("clock_ratio_below_0_90")

    direct_candidates: tuple[tuple[float | None, Provenance], ...] = (
        (sample.wall_ups_w, Provenance.WALL_UPS_W),
        (sample.pdu_outlet_w, Provenance.PDU_OUTLET_W),
        (sample.redfish_psu_w, Provenance.REDFISH_PSU_W),
        (sample.ipmi_dcmi_w, Provenance.IPMI_DCMI_W),
    )
    for reading, prov in direct_candidates:
        if reading is not None:
            mult = PROVENANCE_SAFETY_FACTORS[prov]
            return NodePowerEstimate(
                node_id=node.id,
                raw_w=reading,
                provenance=prov,
                psu_efficiency=1.0,
                board_overhead_w=0.0,
                safety_multiplier=mult,
                wall_estimated_w=reading,
                wall_conservative_w=reading * mult,
                is_wall_direct=True,
                thermal_throttled=thermal_throttled,
                notes=tuple(notes),
            )

    # Silicon-only telemetry (RAPL psys/pkg and/or NVML board watts): never equal to wall watts!
    silicon_w = 0.0
    primary_prov = Provenance.ACCEL_ESTIMATED
    extra_overhead_w = node.psu.idle_board_overhead_w
    if sample.rapl_psys_w is not None and (
        sample.rapl_pkg_w is None or sample.rapl_psys_w >= sample.rapl_pkg_w
    ):
        silicon_w = sample.rapl_psys_w
        primary_prov = Provenance.RAPL_PSYS_W
        notes.append("rapl_psys_converted_with_psu_loss_and_safety_factor")
    elif sample.rapl_pkg_w is not None:
        silicon_w = sample.rapl_pkg_w
        primary_prov = Provenance.RAPL_PKG_W
        notes.append("rapl_pkg_excludes_dram_vr_nvme_nic_and_psu_loss")

    mult = PROVENANCE_SAFETY_FACTORS[primary_prov]
    if sample.nvml_board_w is not None:
        if silicon_w == 0.0:
            primary_prov = Provenance.NVML_BOARD_W
            mult = PROVENANCE_SAFETY_FACTORS[Provenance.NVML_BOARD_W]
            extra_overhead_w = max(node.idle_baseline_w, node.psu.idle_board_overhead_w)
            notes.append("nvml_board_only_excludes_host_cpu_ram_and_psu_loss")
        else:
            mult = max(mult, PROVENANCE_SAFETY_FACTORS[Provenance.NVML_BOARD_W])
            notes.append("added_nvml_board_power_to_silicon_domain")
        silicon_w += sample.nvml_board_w

    est_load_pct = (silicon_w / max(node.psu.rated_watts, 1.0)) * 100.0
    psu_eta = interpolate_efficiency(node.psu.efficiency_curve, est_load_pct)
    wall_est_w = (silicon_w / psu_eta) + extra_overhead_w
    wall_cons_w = wall_est_w * mult
    return NodePowerEstimate(
        node_id=node.id,
        raw_w=silicon_w,
        provenance=primary_prov,
        psu_efficiency=psu_eta,
        board_overhead_w=extra_overhead_w,
        safety_multiplier=mult,
        wall_estimated_w=wall_est_w,
        wall_conservative_w=wall_cons_w,
        is_wall_direct=False,
        thermal_throttled=thermal_throttled,
        notes=tuple(notes),
    )


def detect_frozen_gauge(
    prev_ups_w: float,
    curr_ups_w: float,
    prev_downstream_w: float,
    curr_downstream_w: float,
    delta_threshold_w: float,
) -> bool:
    """Detect zombie upstream sensor reporting constant watts while downstream shifts."""
    ups_unchanged = math.isclose(prev_ups_w, curr_ups_w, rel_tol=0.0, abs_tol=1e-6)
    downstream_shift = abs(curr_downstream_w - prev_downstream_w)
    return ups_unchanged and downstream_shift >= delta_threshold_w


@dataclass(frozen=True, slots=True)
class UPSHistoryPoint:
    """Single historical observation pairing UPS output watts with downstream watts."""

    epoch: float
    ups_w: float
    downstream_w: float


@dataclass(frozen=True, slots=True)
class TelemetryHistory:
    """Windowed telemetry history for stale-storm and frozen-gauge detection."""

    ups_samples: dict[str, tuple[UPSHistoryPoint, ...]] = field(default_factory=dict)
    stale_event_epochs: dict[str, tuple[float, ...]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TelemetrySnapshot:
    """Point-in-time read-only snapshot across UPS, PDU, and node telemetry."""

    generated_epoch: float | None
    ups: dict[str, UPSTelemetry] = field(default_factory=dict)
    nodes: dict[str, NodeTelemetry] = field(default_factory=dict)
    pdu_power_w: dict[str, float] = field(default_factory=dict)
    circuit_background_w: dict[str, float] = field(default_factory=dict)
    running_jobs: tuple[RunningJob, ...] = ()

    def __post_init__(self) -> None:
        optional_finite(self.generated_epoch, "telemetry.generated_epoch", min_value=0.0)
        for pdu_id, watts in self.pdu_power_w.items():
            require_finite(watts, f"telemetry.pdu_power_w[{pdu_id}]", min_value=0.0)
        for cid, watts in self.circuit_background_w.items():
            require_finite(watts, f"telemetry.circuit_background_w[{cid}]", min_value=0.0)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TelemetrySnapshot:
        gen_epoch = optional_finite(
            data.get("generated_epoch"), "telemetry.generated_epoch", min_value=0.0
        )
        ups_map: dict[str, UPSTelemetry] = {}
        raw_ups = data.get("ups", {})
        if not isinstance(raw_ups, dict):
            raise GridValueError("telemetry.ups must be an object keyed by ups_id")
        for ups_id, entry in raw_ups.items():
            if not isinstance(entry, dict):
                raise GridValueError(f"telemetry.ups[{ups_id}] must be an object")
            ups_map[ups_id] = UPSTelemetry.from_dict(ups_id, entry)

        node_map: dict[str, NodeTelemetry] = {}
        raw_nodes = data.get("nodes", {})
        if not isinstance(raw_nodes, dict):
            raise GridValueError("telemetry.nodes must be an object keyed by node_id")
        for node_id, entry in raw_nodes.items():
            if not isinstance(entry, dict):
                raise GridValueError(f"telemetry.nodes[{node_id}] must be an object")
            node_map[node_id] = NodeTelemetry.from_dict(node_id, entry)

        pdu_map: dict[str, float] = {}
        raw_pdus = data.get("pdu_power_w", {})
        if not isinstance(raw_pdus, dict):
            raise GridValueError("telemetry.pdu_power_w must be an object")
        for pdu_id, val in raw_pdus.items():
            pdu_map[pdu_id] = require_finite(val, f"telemetry.pdu_power_w[{pdu_id}]", min_value=0.0)

        bg_map: dict[str, float] = {}
        raw_bg = data.get("circuit_background_w", {})
        if not isinstance(raw_bg, dict):
            raise GridValueError("telemetry.circuit_background_w must be an object")
        for cid, val in raw_bg.items():
            bg_map[cid] = require_finite(
                val, f"telemetry.circuit_background_w[{cid}]", min_value=0.0
            )

        jobs_list: list[RunningJob] = []
        raw_jobs = data.get("running_jobs", [])
        if not isinstance(raw_jobs, list):
            raise GridValueError("telemetry.running_jobs must be a list")
        for idx, item in enumerate(raw_jobs):
            if not isinstance(item, dict):
                raise GridValueError(f"telemetry.running_jobs[{idx}] must be an object")
            jobs_list.append(RunningJob.from_dict(item))

        return cls(
            generated_epoch=gen_epoch,
            ups=ups_map,
            nodes=node_map,
            pdu_power_w=pdu_map,
            circuit_background_w=bg_map,
            running_jobs=tuple(jobs_list),
        )


@dataclass(frozen=True, slots=True)
class RunningJob:
    """Active workload holding capacity on a node."""

    job_id: str
    node_id: str
    workload_class: str
    priority_tier: int | None = None
    owner: str = "default"
    count: int = 1
    delta_w_override: float | None = None
    started_epoch: float = 0.0
    preemptible: bool | None = None
    checkpoint_supported: bool | None = None
    protected_reservation: bool = False
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.job_id:
            raise GridValueError("job_id must be non-empty")
        if isinstance(self.count, bool) or self.count < 1:
            raise GridValueError(f"job[{self.job_id}].count must be >= 1")
        optional_finite(
            self.delta_w_override, f"job[{self.job_id}].delta_w_override", min_value=0.0
        )
        require_finite(self.started_epoch, f"job[{self.job_id}].started_epoch", min_value=0.0)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunningJob:
        raw_tier = data.get("priority_tier")
        if raw_tier is not None and (
            isinstance(raw_tier, bool) or not isinstance(raw_tier, int) or not 0 <= raw_tier <= 4
        ):
            raise GridValueError("priority_tier must be an integer in [0, 4]")
        raw_count = data.get("count", 1)
        if isinstance(raw_count, bool) or not isinstance(raw_count, int) or raw_count < 1:
            raise GridValueError("count must be a positive integer")
        return cls(
            job_id=str(data["job_id"]),
            node_id=str(data["node_id"]),
            workload_class=str(data["workload_class"]),
            priority_tier=raw_tier,
            owner=str(data.get("owner", "default")),
            count=raw_count,
            delta_w_override=optional_finite(
                data.get("delta_w_override"), "delta_w_override", min_value=0.0
            ),
            started_epoch=require_finite(
                data.get("started_epoch", 0.0), "started_epoch", min_value=0.0
            ),
            preemptible=(
                _require_bool(data["preemptible"], "preemptible")
                if data.get("preemptible") is not None
                else None
            ),
            checkpoint_supported=(
                _require_bool(data["checkpoint_supported"], "checkpoint_supported")
                if data.get("checkpoint_supported") is not None
                else None
            ),
            protected_reservation=_require_bool(
                data.get("protected_reservation", False), "protected_reservation"
            ),
            tags=_as_str_tuple(data.get("tags"), "tags"),
        )


@dataclass(frozen=True, slots=True)
class CandidateJob:
    """Proposed job awaiting pre-dispatch admission evaluation."""

    job_id: str
    node_id: str
    workload_class: str
    priority_tier: int | None = None
    owner: str = "default"
    count: int = 1
    delta_w_override: float | None = None
    peak_inrush_w_override: float | None = None
    expected_duration_s: float = 60.0
    protected_reservation: bool = False
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.job_id:
            raise GridValueError("job_id must be non-empty")
        if isinstance(self.count, bool) or self.count < 1:
            raise GridValueError(f"candidate[{self.job_id}].count must be >= 1")
        optional_finite(
            self.delta_w_override, f"candidate[{self.job_id}].delta_w_override", min_value=0.0
        )
        optional_finite(
            self.peak_inrush_w_override,
            f"candidate[{self.job_id}].peak_inrush_w_override",
            min_value=0.0,
        )
        require_finite(
            self.expected_duration_s,
            f"candidate[{self.job_id}].expected_duration_s",
            min_value=0.0,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CandidateJob:
        raw_tier = data.get("priority_tier")
        if raw_tier is not None and (
            isinstance(raw_tier, bool) or not isinstance(raw_tier, int) or not 0 <= raw_tier <= 4
        ):
            raise GridValueError("priority_tier must be an integer in [0, 4]")
        raw_count = data.get("count", 1)
        if isinstance(raw_count, bool) or not isinstance(raw_count, int) or raw_count < 1:
            raise GridValueError("count must be a positive integer")
        return cls(
            job_id=str(data["job_id"]),
            node_id=str(data["node_id"]),
            workload_class=str(data["workload_class"]),
            priority_tier=raw_tier,
            owner=str(data.get("owner", "default")),
            count=raw_count,
            delta_w_override=optional_finite(
                data.get("delta_w_override"), "delta_w_override", min_value=0.0
            ),
            peak_inrush_w_override=optional_finite(
                data.get("peak_inrush_w_override"), "peak_inrush_w_override", min_value=0.0
            ),
            expected_duration_s=require_finite(
                data.get("expected_duration_s", 60.0), "expected_duration_s", min_value=0.0
            ),
            protected_reservation=_require_bool(
                data.get("protected_reservation", False), "protected_reservation"
            ),
            tags=_as_str_tuple(data.get("tags"), "tags"),
        )


def _parse_efficiency_curve(raw: Any) -> tuple[EfficiencyPoint, ...]:
    if not raw:
        return ()
    return tuple(
        EfficiencyPoint(load_pct=float(pt["load_pct"]), efficiency=float(pt["efficiency"]))
        for pt in raw
    )


def _parse_collector(raw: dict[str, Any]) -> CollectorSpec:
    return CollectorSpec(
        protocol=str(raw["protocol"]),
        endpoint_ref=str(raw["endpoint_ref"]),
        poll_interval_s=float(raw["poll_interval_s"]),
        timeout_s=float(raw["timeout_s"]),
        max_stale_s=float(raw["max_stale_s"]),
        target_name=str(raw["target_name"]) if raw.get("target_name") is not None else None,
        stale_event_threshold=(
            int(raw["stale_event_threshold"])
            if raw.get("stale_event_threshold") is not None
            else None
        ),
        frozen_gauge_delta_w=(
            float(raw["frozen_gauge_delta_w"])
            if raw.get("frozen_gauge_delta_w") is not None
            else None
        ),
        frozen_gauge_window_s=(
            float(raw["frozen_gauge_window_s"])
            if raw.get("frozen_gauge_window_s") is not None
            else None
        ),
        known_quirks=tuple(str(q) for q in raw.get("known_quirks", ())),
    )


@dataclass(frozen=True, slots=True)
class Topology:
    """Immutable compiled electrical distribution DAG and policy lookup tables."""

    policy_id: str
    schema_version: str
    defaults: DefaultsConfig
    circuits: dict[str, CircuitSpec]
    ups_units: dict[str, UPSSpec]
    pdus: dict[str, PDUSpec]
    nodes: dict[str, NodeSpec]
    workload_classes: dict[str, WorkloadClassSpec]
    priority_tiers: dict[int, PriorityTierSpec]

    def circuit_ups_ids(self, circuit_id: str) -> tuple[str, ...]:
        return tuple(u.id for u in self.ups_units.values() if u.circuit_id == circuit_id)

    def circuit_pdu_ids(self, circuit_id: str) -> tuple[str, ...]:
        return tuple(p.id for p in self.pdus.values() if p.circuit_id == circuit_id)

    def circuit_nodes(self, circuit_id: str) -> tuple[NodeSpec, ...]:
        return tuple(
            node
            for node in self.nodes.values()
            if any(feed.circuit_id == circuit_id for feed in node.circuit_feeds)
        )

    def panel_group_circuits(self, panel_group: str) -> tuple[str, ...]:
        return tuple(
            c.id
            for c in self.circuits.values()
            if c.shared_panel_group == panel_group and c.enabled
        )

    def ups_ancestors(self, ups_id: str) -> tuple[str, ...]:
        """Return ordered ancestor UPS chain from immediate parent up to root."""
        chain: list[str] = []
        seen: set[str] = {ups_id}
        curr = self.ups_units[ups_id].parent_ups_id
        while curr is not None:
            if curr in seen:
                raise GridValueError(f"cycle detected in UPS parent chain involving {curr!r}")
            seen.add(curr)
            chain.append(curr)
            curr = self.ups_units[curr].parent_ups_id
        return tuple(chain)

    def node_ups_chain(self, node_id: str) -> tuple[str, ...]:
        """Return all unique UPS IDs feeding a node (including cascaded parents)."""
        result: list[str] = []
        seen: set[str] = set()
        node = self.nodes[node_id]
        for feed in node.circuit_feeds:
            direct_ups = feed.ups_id
            if direct_ups is None and feed.pdu_id is not None:
                direct_ups = self.pdus[feed.pdu_id].parent_ups_id
            if direct_ups is not None:
                for uid in (direct_ups, *self.ups_ancestors(direct_ups)):
                    if uid not in seen:
                        seen.add(uid)
                        result.append(uid)
        return tuple(result)

    def effective_priority_tier(self, tier_id: int) -> PriorityTierSpec:
        if tier_id in self.priority_tiers:
            return self.priority_tiers[tier_id]
        raise GridValueError(f"undeclared priority tier: {tier_id}")

    def recovery_margin_pct(self, circuit_id: str) -> float:
        margin = self.circuits[circuit_id].thresholds_pct.recovery_margin_pct
        if margin is not None:
            return margin
        return self.defaults.state_machine.recovery_margin_pct

    def max_stale_s_for_ups(self, ups_id: str) -> float:
        return min(
            self.defaults.freshness.max_stale_s,
            self.ups_units[ups_id].collector.max_stale_s,
        )

    def stale_storm_threshold_for_ups(self, ups_id: str) -> int:
        override = self.ups_units[ups_id].collector.stale_event_threshold
        if override is not None:
            return override
        return self.defaults.freshness.stale_event_threshold

    def limits_for_circuit(
        self,
        circuit_id: str,
        *,
        live_voltage_v: float | None = None,
    ) -> CircuitLimits:
        return compute_circuit_limits(
            self.circuits[circuit_id],
            fast_trip_pct_of_trip_limit=self.defaults.state_machine.fast_trip_pct_of_trip_limit,
            live_voltage_v=live_voltage_v,
        )

    @classmethod
    def from_policy_dict(cls, policy: dict[str, Any]) -> Topology:
        """Compile a validated policy dictionary into an immutable Topology DAG."""
        d = policy["defaults"]
        fr = d["freshness"]
        sm = d["state_machine"]
        st = d["stagger"]
        ca = d["calibration"]
        defaults = DefaultsConfig(
            nominal_voltage_v=float(d["nominal_voltage_v"]),
            nominal_frequency_hz=float(d["nominal_frequency_hz"]),
            continuous_load_factor=float(d["continuous_load_factor"]),
            fail_closed_mode=str(d["fail_closed_mode"]),
            shadow_mode=bool(d.get("shadow_mode", False)),
            freshness=FreshnessConfig(
                max_stale_s=float(fr["max_stale_s"]),
                max_future_skew_s=float(fr["max_future_skew_s"]),
                stale_event_window_s=float(fr["stale_event_window_s"]),
                stale_event_threshold=int(fr["stale_event_threshold"]),
                frozen_gauge_window_s=float(fr["frozen_gauge_window_s"]),
                frozen_gauge_delta_w=float(fr["frozen_gauge_delta_w"]),
            ),
            state_machine=StateMachineConfig(
                enter_warn_dwell_s=float(sm["enter_warn_dwell_s"]),
                enter_shed_dwell_s=float(sm["enter_shed_dwell_s"]),
                enter_critical_dwell_s=float(sm["enter_critical_dwell_s"]),
                exit_dwell_s=float(sm["exit_dwell_s"]),
                recovery_margin_pct=float(sm["recovery_margin_pct"]),
                fast_trip_pct_of_trip_limit=float(sm["fast_trip_pct_of_trip_limit"]),
                min_state_hold_s=float(sm.get("min_state_hold_s", 15.0)),
            ),
            stagger=StaggerConfig(
                max_concurrent_starts=int(st["max_concurrent_starts"]),
                inrush_window_s=float(st["inrush_window_s"]),
                min_start_spacing_s=float(st["min_start_spacing_s"]),
                jitter_max_s=float(st["jitter_max_s"]),
                cold_boot_release_step_w=float(st.get("cold_boot_release_step_w", 300.0)),
            ),
            calibration=CalibrationConfig(
                enabled=bool(ca["enabled"]),
                ewma_fast_alpha=float(ca["ewma_fast_alpha"]),
                ewma_slow_alpha=float(ca["ewma_slow_alpha"]),
                ucb_z_score=float(ca["ucb_z_score"]),
                prior_variance_w2=float(ca["prior_variance_w2"]),
                max_update_delta_w=float(ca["max_update_delta_w"]),
                min_identifiability_cond=float(ca["min_identifiability_cond"]),
                reject_thermal_throttled=bool(ca["reject_thermal_throttled"]),
                observation_noise_w2=float(ca.get("observation_noise_w2", 25.0)),
                forgetting_factor=float(ca.get("forgetting_factor", 0.995)),
                drift_rollback_mae_w=float(ca.get("drift_rollback_mae_w", 60.0)),
            ),
        )

        circuits: dict[str, CircuitSpec] = {}
        for raw_c in policy["circuits"]:
            vb = raw_c["voltage_bounds_v"]
            th = raw_c["thresholds_pct"]
            br = raw_c.get("breaker", {})
            c = CircuitSpec(
                id=str(raw_c["id"]),
                display_name=str(raw_c.get("display_name", raw_c["id"])),
                phase=str(raw_c["phase"]),
                rated_amps=float(raw_c["rated_amps"]),
                nominal_voltage_v=float(raw_c["nominal_voltage_v"]),
                power_factor=float(raw_c.get("power_factor", 1.0)),
                continuous_load_factor=float(raw_c["continuous_load_factor"]),
                ambient_derate_factor=float(raw_c.get("ambient_derate_factor", 1.0)),
                voltage_bounds_v=VoltageBounds(
                    min_plausible_v=float(vb["min_plausible_v"]),
                    max_plausible_v=float(vb["max_plausible_v"]),
                    brownout_derate_v=float(vb["brownout_derate_v"]),
                ),
                thresholds_pct=CircuitThresholds(
                    warn_pct=float(th["warn_pct"]),
                    shed_pct=float(th["shed_pct"]),
                    critical_pct=float(th["critical_pct"]),
                    recovery_margin_pct=(
                        float(th["recovery_margin_pct"])
                        if th.get("recovery_margin_pct") is not None
                        else None
                    ),
                ),
                breaker=BreakerSpec(
                    thermal_curve=str(br.get("thermal_curve", "standard_thermal_mag")),
                    instant_trip_factor=float(br.get("instant_trip_factor", 6.0)),
                    continuous_limit_w_override=(
                        float(br["continuous_limit_w_override"])
                        if br.get("continuous_limit_w_override") is not None
                        else None
                    ),
                    derated_floor_w=(
                        float(br["derated_floor_w"])
                        if br.get("derated_floor_w") is not None
                        else None
                    ),
                ),
                shared_panel_group=(
                    str(raw_c["shared_panel_group"])
                    if raw_c.get("shared_panel_group") is not None
                    else None
                ),
                cold_boot_budget_w=(
                    float(raw_c["cold_boot_budget_w"])
                    if raw_c.get("cold_boot_budget_w") is not None
                    else None
                ),
                max_concurrent_starts=(
                    int(raw_c["max_concurrent_starts"])
                    if raw_c.get("max_concurrent_starts") is not None
                    else None
                ),
                inrush_window_s=(
                    float(raw_c["inrush_window_s"])
                    if raw_c.get("inrush_window_s") is not None
                    else None
                ),
                unmeasured_allowance_w=float(raw_c.get("unmeasured_allowance_w", 0.0)),
                unknown_member_policy=str(raw_c["unknown_member_policy"]),
                enabled=bool(raw_c["enabled"]),
            )
            circuits[c.id] = c

        ups_units: dict[str, UPSSpec] = {}
        for raw_u in policy["ups_units"]:
            bp = raw_u["battery_policy"]
            u = UPSSpec(
                id=str(raw_u["id"]),
                circuit_id=str(raw_u["circuit_id"]),
                parent_ups_id=(
                    str(raw_u["parent_ups_id"]) if raw_u.get("parent_ups_id") is not None else None
                ),
                role=str(raw_u["role"]),
                topology_mode=str(raw_u["topology_mode"]),
                rated_va=float(raw_u["rated_va"]),
                nominal_watts=(
                    float(raw_u["nominal_watts"])
                    if raw_u.get("nominal_watts") is not None
                    else None
                ),
                power_factor=float(raw_u.get("power_factor", 0.9)),
                passthrough_efficiency=float(raw_u.get("passthrough_efficiency", 0.96)),
                efficiency_curve=_parse_efficiency_curve(raw_u.get("efficiency_curve")),
                collector=_parse_collector(raw_u["collector"]),
                battery_policy=BatteryPolicy(
                    on_battery_state=GridState(str(bp["on_battery_state"])),
                    low_battery_pct=float(bp["low_battery_pct"]),
                    critical_battery_pct=float(bp["critical_battery_pct"]),
                    shed_runtime_s=float(bp["shed_runtime_s"]),
                    critical_runtime_s=float(bp["critical_runtime_s"]),
                    recharge_restore_pct=float(bp["recharge_restore_pct"]),
                    recharge_hold_s=float(bp["recharge_hold_s"]),
                    min_runtime_s_for_normal=(
                        float(bp["min_runtime_s_for_normal"])
                        if bp.get("min_runtime_s_for_normal") is not None
                        else None
                    ),
                ),
            )
            ups_units[u.id] = u

        pdus: dict[str, PDUSpec] = {}
        for raw_p in policy.get("pdus", ()):
            p = PDUSpec(
                id=str(raw_p["id"]),
                circuit_id=str(raw_p["circuit_id"]),
                parent_ups_id=(
                    str(raw_p["parent_ups_id"]) if raw_p.get("parent_ups_id") is not None else None
                ),
                outlet_count=int(raw_p["outlet_count"]),
                rated_amps=(
                    float(raw_p["rated_amps"]) if raw_p.get("rated_amps") is not None else None
                ),
                supports_switching=bool(raw_p["supports_switching"]),
                collector=_parse_collector(raw_p["collector"]),
            )
            pdus[p.id] = p

        nodes: dict[str, NodeSpec] = {}
        for raw_n in policy["nodes"]:
            feeds = tuple(
                CircuitFeedRef(
                    circuit_id=str(f["circuit_id"]),
                    feed_share=float(f["feed_share"]),
                    ups_id=str(f["ups_id"]) if f.get("ups_id") is not None else None,
                    pdu_id=str(f["pdu_id"]) if f.get("pdu_id") is not None else None,
                    outlet_id=str(f["outlet_id"]) if f.get("outlet_id") is not None else None,
                    failover_group=(
                        str(f["failover_group"]) if f.get("failover_group") is not None else None
                    ),
                )
                for f in raw_n["circuit_feeds"]
            )
            psu_raw = raw_n["psu"]
            pd_raw = raw_n["power_domains"]
            tp_raw = raw_n["thermal_profile"]
            node = NodeSpec(
                id=str(raw_n["id"]),
                node_class=str(raw_n["node_class"]),
                circuit_feeds=feeds,
                psu=PSUSpec(
                    rated_watts=float(psu_raw["rated_watts"]),
                    count=int(psu_raw["count"]),
                    redundancy=str(psu_raw["redundancy"]),
                    idle_board_overhead_w=float(psu_raw["idle_board_overhead_w"]),
                    efficiency_curve=_parse_efficiency_curve(psu_raw.get("efficiency_curve")),
                ),
                power_domains=PowerDomains(
                    rapl_pkg_available=bool(pd_raw["rapl_pkg_available"]),
                    rapl_psys_available=bool(pd_raw["rapl_psys_available"]),
                    gpu_nvml_count=int(pd_raw["gpu_nvml_count"]),
                    igpu_available=bool(pd_raw["igpu_available"]),
                    npu_available=bool(pd_raw["npu_available"]),
                    ipmi_dcmi=bool(pd_raw["ipmi_dcmi"]),
                    redfish_power_subsystem=bool(pd_raw["redfish_power_subsystem"]),
                    package_tdp_cap_w=(
                        float(pd_raw["package_tdp_cap_w"])
                        if pd_raw.get("package_tdp_cap_w") is not None
                        else None
                    ),
                ),
                thermal_profile=ThermalProfile(
                    cooling=str(tp_raw["cooling"]),
                    warn_temp_c=float(tp_raw["warn_temp_c"]),
                    throttle_onset_c=float(tp_raw["throttle_onset_c"]),
                    critical_temp_c=float(tp_raw["critical_temp_c"]),
                    fan_surge_watts=float(tp_raw["fan_surge_watts"]),
                    fan_surge_duration_s=float(tp_raw["fan_surge_duration_s"]),
                    coupled_chassis_group=(
                        str(tp_raw["coupled_chassis_group"])
                        if tp_raw.get("coupled_chassis_group") is not None
                        else None
                    ),
                ),
                idle_baseline_w=float(raw_n.get("idle_baseline_w", 0.0)),
                tdp_fallback_w=float(raw_n["tdp_fallback_w"]),
                cold_boot_peak_w=float(raw_n["cold_boot_peak_w"]),
                cold_boot_duration_s=float(raw_n["cold_boot_duration_s"]),
                boot_priority_tier=int(raw_n["boot_priority_tier"]),
                tags=tuple(str(t) for t in raw_n.get("tags", ())),
            )
            nodes[node.id] = node

        workload_classes: dict[str, WorkloadClassSpec] = {}
        for raw_w in policy["workload_classes"]:
            wc = WorkloadClassSpec(
                id=str(raw_w["id"]),
                device_kind=str(raw_w["device_kind"]),
                priority_tier=int(raw_w["priority_tier"]),
                base_delta_w=float(raw_w["base_delta_w"]),
                peak_inrush_w=float(raw_w["peak_inrush_w"]),
                inrush_duration_s=float(raw_w["inrush_duration_s"]),
                preemptible=bool(raw_w["preemptible"]),
                graceful_drain_timeout_s=float(raw_w["graceful_drain_timeout_s"]),
                checkpoint_supported=bool(raw_w["checkpoint_supported"]),
                lease_ttl_s=int(raw_w["lease_ttl_s"]),
                requires_ups_online=bool(raw_w["requires_ups_online"]),
                allow_on_battery=bool(raw_w["allow_on_battery"]),
                allow_partial_coverage=bool(raw_w["allow_partial_coverage"]),
                shared_package_group=(
                    str(raw_w["shared_package_group"])
                    if raw_w.get("shared_package_group") is not None
                    else None
                ),
                superposition_factor=float(raw_w.get("superposition_factor", 1.0)),
                min_headroom_w=float(raw_w.get("min_headroom_w", 0.0)),
                max_power_envelope_w=(
                    float(raw_w["max_power_envelope_w"])
                    if raw_w.get("max_power_envelope_w") is not None
                    else None
                ),
                thermal_weight=float(raw_w.get("thermal_weight", 1.0)),
                description=str(raw_w.get("description", "")),
                estimated_duration_class=(
                    str(raw_w["estimated_duration_class"])
                    if raw_w.get("estimated_duration_class") is not None
                    else None
                ),
            )
            workload_classes[wc.id] = wc

        priority_tiers: dict[int, PriorityTierSpec] = {}
        for raw_t in policy["priority_tiers"]:
            tier = PriorityTierSpec(
                tier=int(raw_t["tier"]),
                name=str(raw_t["name"]),
                admit_in_states=frozenset(GridState(str(s)) for s in raw_t["admit_in_states"]),
                shed_in_states=frozenset(GridState(str(s)) for s in raw_t["shed_in_states"]),
                drain_order=int(raw_t["drain_order"]),
                hard_kill_after_s=(
                    float(raw_t["hard_kill_after_s"])
                    if raw_t.get("hard_kill_after_s") is not None
                    else None
                ),
                reserve_pct_of_continuous=float(raw_t.get("reserve_pct_of_continuous", 0.0)),
            )
            priority_tiers[tier.tier] = tier

        return cls(
            policy_id=str(policy["policy_id"]),
            schema_version=str(policy["schema_version"]),
            defaults=defaults,
            circuits=circuits,
            ups_units=ups_units,
            pdus=pdus,
            nodes=nodes,
            workload_classes=workload_classes,
            priority_tiers=priority_tiers,
        )
