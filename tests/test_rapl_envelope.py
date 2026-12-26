"""Comprehensive tests for simulation-only RAPL PL1/PL2 surge envelope co-optimization."""

from __future__ import annotations

import ast
import json
import math
import random
import re
import subprocess
import sys
from dataclasses import FrozenInstanceError, replace
from decimal import Context, Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import grid
import grid.cli as grid_cli
import grid.rapl_envelope as rapl_mod
from grid.model import GridValueError
from grid.rapl_envelope import (
    CircuitEnvelopeStatus,
    FleetComparison,
    FleetEnvelopeAudit,
    HeadroomStatus,
    HostEnvelopeStatus,
    HostRaplCap,
    HostRaplRecommendation,
    HostRaplSpec,
    RaplCircuitSpec,
    RaplEnvelopePlan,
    RaplFleetSpec,
    RaplPlanStatus,
    RaplUpsSpec,
    RaplViolation,
    RaplViolationKind,
    UpsEnvelopeStatus,
    UpsTelemetryMode,
    evaluate_fleet_rapl_envelope,
    optimize_fleet_rapl_caps,
)
from grid.schema import dumps_strict_json, loads_strict_json

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE = REPO_ROOT / "grid" / "rapl_envelope.py"
EXAMPLE = REPO_ROOT / "examples" / "rapl_fleet_heterogeneous.json"

BAD_NUMBERS: list[Any] = [math.nan, math.inf, -math.inf, True, False, "65", None, 10**400]


def _circuit_15a(circuit_id: str = "circuit-15a", **overrides: Any) -> RaplCircuitSpec:
    params: dict[str, Any] = {"breaker_amps": 15.0, "nominal_voltage_v": 120.0}
    return RaplCircuitSpec(circuit_id, **{**params, **overrides})


def _circuit_20a(circuit_id: str = "circuit-20a", **overrides: Any) -> RaplCircuitSpec:
    params: dict[str, Any] = {"breaker_amps": 20.0, "nominal_voltage_v": 120.0}
    return RaplCircuitSpec(circuit_id, **{**params, **overrides})


def _ups(
    ups_id: str = "ups-a",
    circuit_id: str = "circuit-15a",
    **overrides: Any,
) -> RaplUpsSpec:
    params: dict[str, Any] = {"rated_watts": 1500.0}
    return RaplUpsSpec(ups_id, circuit_id, **{**params, **overrides})


def _host_t35(host_id: str, ups_id: str = "ups-a", **overrides: Any) -> HostRaplSpec:
    params: dict[str, Any] = {
        "rated_tdp_w": 35.0,
        "uncapped_pl1_w": 35.0,
        "uncapped_pl2_w": 106.0,
        "idle_wall_w": 18.0,
        "psu_efficiency": 0.88,
        "cooler_dissipation_w": 55.0,
        "vf_exponent": 0.45,
        "throughput_weight": 1.0,
    }
    return HostRaplSpec(host_id, ups_id, **{**params, **overrides})


def _host_d65(host_id: str, ups_id: str = "ups-a", **overrides: Any) -> HostRaplSpec:
    params: dict[str, Any] = {
        "rated_tdp_w": 65.0,
        "uncapped_pl1_w": 65.0,
        "uncapped_pl2_w": 180.0,
        "idle_wall_w": 32.0,
        "psu_efficiency": 0.88,
        "cooler_dissipation_w": 95.0,
        "vf_exponent": 0.45,
        "throughput_weight": 1.5,
    }
    return HostRaplSpec(host_id, ups_id, **{**params, **overrides})


# --- Physics, V/f concavity, thermal knee, and electrical limits -------------------------


def test_host_wall_power_and_concave_vf_curve() -> None:
    host = _host_d65("host-01")
    assert host.wall_power_w(0.0) == pytest.approx(32.0)
    assert host.wall_power_w(65.0) == pytest.approx(32.0 + 65.0 / 0.88)
    assert host.wall_power_w(180.0) == pytest.approx(32.0 + 180.0 / 0.88)

    # Strictly monotonic increasing below min(uncapped_pl1_w, cooler_dissipation_w).
    p_low = host.perf_fraction(25.0)
    p_mid = host.perf_fraction(45.0)
    p_high = host.perf_fraction(65.0)
    assert 0.0 < p_low < p_mid < p_high == pytest.approx(1.0)
    # Strictly concave: f((a + b) / 2) > (f(a) + f(b)) / 2.
    assert p_mid > 0.5 * (p_low + p_high)
    assert host.effective_throughput(65.0) == pytest.approx(1.5)


def test_thermal_throttle_t_junction_knee() -> None:
    host = _host_d65("host-01", cooler_dissipation_w=95.0, t_ambient_c=25.0, t_junction_max_c=100.0)
    assert not host.is_thermally_throttled(65.0)
    assert not host.is_thermally_throttled(95.0)
    assert host.is_thermally_throttled(95.1)
    assert host.is_thermally_throttled(180.0)
    assert host.junction_temp_c(95.0) == pytest.approx(100.0)
    assert host.unclamped_junction_temp_c(180.0) > 100.0
    assert host.junction_temp_c(180.0) == pytest.approx(100.0)

    # Undersized cooler (< uncapped_pl1_w) creates a throughput plateau at cooler knee.
    throttled = _host_d65("host-02", cooler_dissipation_w=50.0)
    assert throttled.is_thermally_throttled(65.0)
    assert throttled.perf_fraction(50.0) == pytest.approx(throttled.perf_fraction(65.0))
    assert throttled.perf_fraction(50.0) == pytest.approx(throttled.perf_fraction(180.0))
    assert throttled.perf_fraction(50.0) < 1.0


def test_host_defaults_cooler_to_tdp_and_min_pl1_proportionally() -> None:
    host = HostRaplSpec(
        host_id="host-default",
        ups_id="ups-a",
        rated_tdp_w=35.0,
        uncapped_pl1_w=35.0,
        uncapped_pl2_w=106.0,
        idle_wall_w=18.0,
    )
    assert host.effective_cooler_dissipation_w == pytest.approx(35.0)
    assert host.effective_min_pl1_w == pytest.approx(14.0)
    assert host.is_thermally_throttled(106.0)
    assert not host.is_thermally_throttled(35.0)


@pytest.mark.parametrize(
    ("amps", "measured_v", "expected_nec", "expected_trip"),
    [
        (15.0, None, 1440.0, 1800.0),
        (20.0, None, 1920.0, 2400.0),
        (15.0, 110.0, 1320.0, 1650.0),
        (20.0, 126.0, 1920.0, 2400.0),
    ],
)
def test_circuit_nec_80pct_and_breaker_trip_derating(
    amps: float,
    measured_v: float | None,
    expected_nec: float,
    expected_trip: float,
) -> None:
    circuit = RaplCircuitSpec("c1", amps, 120.0, measured_voltage_v=measured_v)
    assert circuit.continuous_limit_w == pytest.approx(expected_nec)
    assert circuit.breaker_trip_w == pytest.approx(expected_trip)


# --- Fail-closed validation --------------------------------------------------------------


@pytest.mark.parametrize("bad", BAD_NUMBERS)
@pytest.mark.parametrize(
    "field",
    [
        "rated_tdp_w",
        "uncapped_pl1_w",
        "uncapped_pl2_w",
        "idle_wall_w",
        "psu_efficiency",
        "vf_exponent",
        "throughput_weight",
        "t_ambient_c",
        "t_junction_max_c",
    ],
)
def test_host_rejects_bad_numeric_values(field: str, bad: Any) -> None:
    with pytest.raises(GridValueError):
        _host_d65("host-01", **{field: bad})


@pytest.mark.parametrize(
    "overrides",
    [
        {"rated_tdp_w": 0.0},
        {"rated_tdp_w": -35.0},
        {"uncapped_pl1_w": 0.0},
        {"uncapped_pl1_w": -10.0},
        {"uncapped_pl2_w": 64.9},  # pl2 < pl1
        {"idle_wall_w": 0.0},
        {"idle_wall_w": -5.0},
        {"psu_efficiency": 0.0},
        {"psu_efficiency": -0.5},
        {"psu_efficiency": 1.01},
        {"cooler_dissipation_w": 0.0},
        {"cooler_dissipation_w": -10.0},
        {"cooler_dissipation_w": True},
        {"min_pl1_w": 0.0},
        {"min_pl1_w": -1.0},
        {"min_pl1_w": 66.0},  # min_pl1_w > uncapped_pl1_w
        {"vf_exponent": 0.0},
        {"vf_exponent": 1.0},
        {"vf_exponent": 1.2},
        {"throughput_weight": 0.0},
        {"t_ambient_c": 100.0, "t_junction_max_c": 100.0},
        {"t_ambient_c": 105.0, "t_junction_max_c": 100.0},
    ],
)
def test_host_rejects_out_of_range_and_ordering_errors(overrides: dict[str, Any]) -> None:
    with pytest.raises(GridValueError):
        _host_d65("host-01", **overrides)


def test_host_methods_reject_invalid_inputs() -> None:
    host = _host_t35("host-01")
    for bad in (*BAD_NUMBERS, 0.0, -5.0):
        with pytest.raises(GridValueError):
            host.perf_fraction(bad)
    for bad in (*BAD_NUMBERS, -0.1):
        with pytest.raises(GridValueError):
            host.wall_power_w(bad)
        with pytest.raises(GridValueError):
            host.is_thermally_throttled(bad)


@pytest.mark.parametrize("bad", BAD_NUMBERS)
@pytest.mark.parametrize(
    "field",
    [
        "rated_watts",
        "continuous_max_utilization",
        "surge_max_utilization",
        "fixed_overhead_w",
        "ups_efficiency",
    ],
)
def test_ups_rejects_bad_numeric_values(field: str, bad: Any) -> None:
    with pytest.raises(GridValueError):
        _ups("ups-a", "circuit-15a", **{field: bad})


@pytest.mark.parametrize(
    "overrides",
    [
        {"rated_watts": 0.0},
        {"rated_watts": -100.0},
        {"continuous_max_utilization": 0.0},
        {"continuous_max_utilization": 1.1},
        {"surge_max_utilization": 0.75},  # < continuous_max_utilization (0.80)
        {"surge_max_utilization": 1.05},
        {"fixed_overhead_w": -1.0},
        {"ups_efficiency": 0.0},
        {"ups_efficiency": 1.01},
        {"telemetry_mode": "invalid_mode"},
        {"telemetry_mode": 42},
        {"assumed_bounded_load_w": 100.0},  # forbidden on instrumented UPS
        {
            "telemetry_mode": UpsTelemetryMode.UNINSTRUMENTED,
            "rated_watts": None,
            "assumed_bounded_load_w": 100.0,  # requires rated_watts
        },
        {
            "telemetry_mode": UpsTelemetryMode.UNINSTRUMENTED,
            "rated_watts": 1000.0,
            "assumed_bounded_load_w": -1.0,
        },
    ],
)
def test_ups_rejects_invalid_configurations(overrides: dict[str, Any]) -> None:
    with pytest.raises(GridValueError):
        _ups("ups-a", "circuit-15a", **overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"breaker_amps": 0.0},
        {"breaker_amps": True},
        {"nominal_voltage_v": 0.0},
        {"nominal_voltage_v": math.nan},
        {"nec_continuous_factor": 0.0},
        {"nec_continuous_factor": 1.1},
        {"measured_voltage_v": 0.0},
        {"measured_voltage_v": -120.0},
        {"background_wall_w": -5.0},
        {"background_wall_w": math.inf},
    ],
)
def test_circuit_rejects_invalid_values(overrides: dict[str, Any]) -> None:
    with pytest.raises(GridValueError):
        _circuit_15a("circuit-15a", **overrides)


def test_fleet_reference_and_duplicate_id_validation() -> None:
    c1 = _circuit_15a("c1")
    u1 = _ups("u1", "c1")
    h1 = _host_t35("h1", "u1")

    # Duplicate host IDs
    with pytest.raises(GridValueError, match="duplicate host_id"):
        evaluate_fleet_rapl_envelope([c1], [u1], [h1, _host_d65("h1", "u1")])
    # Duplicate UPS IDs
    with pytest.raises(GridValueError, match="duplicate ups_id"):
        evaluate_fleet_rapl_envelope([c1], [u1, _ups("u1", "c1")], [h1])
    # Duplicate circuit IDs
    with pytest.raises(GridValueError, match="duplicate circuit_id"):
        evaluate_fleet_rapl_envelope([c1, _circuit_20a("c1")], [u1], [h1])
    # Unknown UPS reference
    with pytest.raises(GridValueError, match="unknown ups_id"):
        evaluate_fleet_rapl_envelope([c1], [u1], [_host_t35("h1", "missing-ups")])
    # Unknown circuit reference
    with pytest.raises(GridValueError, match="unknown circuit_id"):
        evaluate_fleet_rapl_envelope([c1], [_ups("u1", "missing-circuit")], [h1])
    # Unknown cap host_id and invalid cap bounds
    with pytest.raises(GridValueError, match="unknown host_id"):
        evaluate_fleet_rapl_envelope([c1], [u1], [h1], caps=[HostRaplCap("ghost", 20.0, 30.0)])
    with pytest.raises(GridValueError, match="exceeds uncapped_pl1_w"):
        evaluate_fleet_rapl_envelope([c1], [u1], [h1], caps=[HostRaplCap("h1", 40.0, 50.0)])
    with pytest.raises(GridValueError, match="must be >= pl1_w"):
        HostRaplCap("h1", 30.0, 20.0)
    # Empty circuits/UPS
    with pytest.raises(GridValueError, match="at least one circuit"):
        optimize_fleet_rapl_caps([], [u1], [])
    with pytest.raises(GridValueError, match="at least one circuit"):
        optimize_fleet_rapl_caps([c1], [], [])
    # Bad identifiers
    for bad_id in ("", " h1", "h1 ", "h\n1", 123):
        with pytest.raises(GridValueError):
            _host_t35(bad_id, "u1")  # type: ignore[arg-type]


# --- Uninstrumented UPS handling (UNKNOWN vs bounded simulation parameter) ---------------


def test_uninstrumented_ups_flags_unknown_headroom_and_fails_closed() -> None:
    c1 = _circuit_15a("circuit-15a")
    u_blind = RaplUpsSpec(
        ups_id="ups-blind",
        circuit_id="circuit-15a",
        rated_watts=None,
        telemetry_mode=UpsTelemetryMode.UNINSTRUMENTED,
    )
    hosts = [_host_t35("host-01", "ups-blind")]

    audit = evaluate_fleet_rapl_envelope([c1], [u_blind], hosts)
    assert audit.feasible is False
    assert audit.total_steady_wall_w is None
    assert audit.total_surge_wall_w is None
    assert audit.ups_units[0].headroom_status == HeadroomStatus.UNKNOWN
    assert audit.ups_units[0].continuous_headroom_w is None
    assert audit.ups_units[0].surge_headroom_w is None
    assert audit.circuits[0].headroom_status == HeadroomStatus.UNKNOWN
    assert audit.circuits[0].continuous_headroom_w is None
    kinds = {v.kind for v in audit.violations}
    assert RaplViolationKind.UPS_TELEMETRY_UNKNOWN in kinds
    assert RaplViolationKind.CIRCUIT_TELEMETRY_UNKNOWN in kinds

    plan = optimize_fleet_rapl_caps([c1], [u_blind], hosts)
    assert plan.feasible is False
    assert plan.status == RaplPlanStatus.UNKNOWN_TELEMETRY
    assert plan.recommendations == ()
    assert plan.comparison.uncapped_electrically_safe_hosts == 0
    assert plan.comparison.capped_simultaneous_hosts == 0


def test_uninstrumented_ups_with_explicit_simulation_bound_proceeds_with_warning() -> None:
    c1 = _circuit_15a("circuit-15a")
    u_bounded = RaplUpsSpec(
        ups_id="ups-uninstrumented-bounded",
        circuit_id="circuit-15a",
        rated_watts=1200.0,
        telemetry_mode=UpsTelemetryMode.UNINSTRUMENTED,
        assumed_bounded_load_w=200.0,
    )
    hosts = [
        _host_t35("host-01", "ups-uninstrumented-bounded"),
        _host_d65("host-02", "ups-uninstrumented-bounded"),
    ]

    plan = optimize_fleet_rapl_caps([c1], [u_bounded], hosts)
    assert plan.feasible is True
    assert plan.status == RaplPlanStatus.OPTIMAL
    assert plan.audit_after.ups_units[0].telemetry_bounded_by_simulation is True
    assert plan.audit_after.ups_units[0].headroom_status == HeadroomStatus.OK
    assert any("uninstrumented; using explicit simulation bound" in w for w in plan.warnings)
    # Baseline includes the 200 W explicit simulation bound.
    expected_steady = 200.0 + sum(r.steady_wall_w for r in plan.recommendations)
    assert plan.audit_after.ups_units[0].steady_output_w == pytest.approx(expected_steady, abs=1e-2)


# --- Uncapped PL2 surge infeasibility vs RAPL-capped simultaneous feasibility ------------


def test_heterogeneous_fleet_uncapped_surge_infeasible_but_rapl_capped_feasible() -> None:
    raw = loads_strict_json(EXAMPLE.read_text(encoding="utf-8"))
    fleet = RaplFleetSpec.from_dict(raw)

    plan = optimize_fleet_rapl_caps(fleet.circuits, fleet.ups_units, fleet.hosts)
    assert plan.simulation_only is True
    assert plan.live_actuator_writes == 0
    assert plan.live_clearance_granted is False
    assert plan.speculative_credit_w == 0.0

    # Before capping: uncapped BIOS PL2 surge violates UPS surge, NEC 80%, breaker trip, & thermal.
    assert plan.audit_before.feasible is False
    before_kinds = {v.kind for v in plan.audit_before.violations}
    assert RaplViolationKind.UPS_SURGE_CEILING in before_kinds
    assert RaplViolationKind.CIRCUIT_NEC_SURGE_CEILING in before_kinds
    assert RaplViolationKind.CIRCUIT_BREAKER_TRIP_CEILING in before_kinds
    assert RaplViolationKind.THERMAL_THROTTLE_PL2 in before_kinds

    # After capping: ALL 19 heterogeneous hosts run simultaneously with zero breaches.
    assert plan.feasible is True
    assert plan.status == RaplPlanStatus.OPTIMAL
    assert plan.violations == ()
    assert plan.audit_after.feasible is True
    assert len(plan.recommendations) == len(fleet.hosts)
    assert all(not h.thermal_throttled for h in plan.audit_after.hosts)
    assert all(u.headroom_status == HeadroomStatus.OK for u in plan.audit_after.ups_units)
    assert all(c.headroom_status == HeadroomStatus.OK for c in plan.audit_after.circuits)

    # Capped fleet strictly beats uncapped safe host capacity and aggregate effective throughput.
    comp = plan.comparison
    assert comp.uncapped_fleet_feasible is False
    assert comp.capped_simultaneous_hosts == len(fleet.hosts)
    assert comp.capped_simultaneous_hosts > comp.uncapped_electrically_safe_hosts
    assert comp.capped_aggregate_effective_throughput > comp.uncapped_electrically_safe_throughput
    assert comp.host_capacity_gain_vs_uncapped_safe > 0
    assert comp.throughput_gain_vs_uncapped_safe > 0.0
    assert comp.surge_wall_delta_w is not None and comp.surge_wall_delta_w < 0.0


def test_steady_state_bound_kkt_optimizer_beats_uniform_scaling_and_allocates_pl2_headroom() -> (
    None
):
    # Single 15A circuit (1,440 W NEC) with 1,350 W UPS (1,080 W cont / 1,215 W surge).
    # 13 heterogeneous hosts whose uncapped steady PL1 (~1,204 W) exceeds UPS 80% (1,080 W)
    # and whose uncapped PL2 (~2,703 W) exceeds BOTH UPS rated output AND 15A breaker trip!
    c1 = _circuit_15a("circuit-15a")
    u1 = _ups("ups-a", "circuit-15a", rated_watts=1350.0, fixed_overhead_w=20.0)
    hosts = [
        _host_t35(f"t35-{i}", "ups-a", throughput_weight=1.1, vf_exponent=0.40) for i in range(4)
    ] + [_host_d65(f"d65-{i}", "ups-a", throughput_weight=1.8, vf_exponent=0.50) for i in range(9)]

    plan = optimize_fleet_rapl_caps([c1], [u1], hosts)
    assert plan.feasible is True
    assert plan.audit_before.feasible is False
    before_kinds = {v.kind for v in plan.audit_before.violations}
    assert RaplViolationKind.UPS_CONTINUOUS_CEILING in before_kinds
    assert RaplViolationKind.UPS_RATED_OVERLOAD in before_kinds
    assert RaplViolationKind.CIRCUIT_BREAKER_TRIP_CEILING in before_kinds

    # Verify UPS continuous ceiling binds tightly on steady-state PL1, while UPS 90% surge
    # (1,215 W) grants safe transient PL2 > PL1 burst headroom above PL1!
    ups_after = plan.audit_after.ups_units[0]
    assert ups_after.steady_output_w is not None
    assert ups_after.surge_output_w is not None
    assert ups_after.steady_output_w <= 1080.0
    assert ups_after.steady_output_w > 1079.9
    assert ups_after.surge_output_w <= 1215.0
    assert ups_after.surge_output_w > ups_after.steady_output_w + 50.0
    assert any(r.recommended_pl2_w > r.recommended_pl1_w + 1.0 for r in plan.recommendations)

    # Compare against naive uniform proportional PL1 scaling to same UPS steady budget.
    fixed_wall = 20.0 + sum(h.idle_wall_w for h in hosts)
    avail_pkg_wall = 1080.0 - fixed_wall
    uncapped_pkg_wall = sum(h.uncapped_pl1_w / h.psu_efficiency for h in hosts)
    scale = avail_pkg_wall / uncapped_pkg_wall
    uniform_tp = sum(h.effective_throughput(h.uncapped_pl1_w * scale) for h in hosts)
    assert plan.audit_after.aggregate_effective_throughput > uniform_tp

    # KKT first-order optimality check: no small budget-neutral transfer between any two interior
    # hosts can improve aggregate effective throughput.
    rec_by_id = {r.host_id: r for r in plan.recommendations}
    host_by_id = {h.host_id: h for h in hosts}
    eps_w = 0.05
    opt_tp = plan.audit_after.aggregate_effective_throughput
    for h_a in hosts:
        for h_b in hosts:
            if h_a.host_id == h_b.host_id:
                continue
            pa = rec_by_id[h_a.host_id].recommended_pl1_w
            pb = rec_by_id[h_b.host_id].recommended_pl1_w
            # Shift eps_w of wall power from b to a.
            delta_a = eps_w * h_a.psu_efficiency
            delta_b = eps_w * h_b.psu_efficiency
            if (
                pa + delta_a <= min(h_a.uncapped_pl1_w, h_a.effective_cooler_dissipation_w)
                and pb - delta_b >= h_b.effective_min_pl1_w
            ):
                new_tp = (
                    opt_tp
                    - host_by_id[h_a.host_id].effective_throughput(pa)
                    - host_by_id[h_b.host_id].effective_throughput(pb)
                    + host_by_id[h_a.host_id].effective_throughput(pa + delta_a)
                    + host_by_id[h_b.host_id].effective_throughput(pb - delta_b)
                )
                assert new_tp <= opt_tp + 1e-6


def test_shared_circuit_multi_ups_waterfill_and_input_order_invariance() -> None:
    # Two UPS units on one 20A circuit (1,920 W NEC), where each UPS has 1,200 W continuous
    # (2,400 W combined > 1,920 W circuit NEC!), forcing cross-UPS circuit-level co-optimization.
    c20 = _circuit_20a("circuit-20a")
    u1 = _ups("ups-1", "circuit-20a", rated_watts=1500.0, ups_efficiency=0.95)
    u2 = _ups("ups-2", "circuit-20a", rated_watts=1500.0, ups_efficiency=0.92)
    hosts = [
        _host_d65(
            f"h1-{i}",
            "ups-1",
            uncapped_pl1_w=125.0,
            uncapped_pl2_w=220.0,
            cooler_dissipation_w=140.0,
        )
        for i in range(6)
    ] + [
        _host_d65(
            f"h2-{i}",
            "ups-2",
            uncapped_pl1_w=125.0,
            uncapped_pl2_w=220.0,
            cooler_dissipation_w=140.0,
        )
        for i in range(6)
    ]

    plan_a = optimize_fleet_rapl_caps([c20], [u1, u2], hosts)
    plan_b = optimize_fleet_rapl_caps([c20], [u2, u1], hosts[::-1])
    assert plan_a.feasible is True
    assert plan_a.to_dict() == plan_b.to_dict()
    c_after = plan_a.audit_after.circuits[0]
    assert c_after.steady_wall_w is not None and c_after.steady_wall_w <= 1920.0
    assert c_after.surge_wall_w is not None and c_after.surge_wall_w <= 1920.0
    # More efficient UPS-1 hosts should receive higher steady PL1 caps than identical UPS-2 hosts.
    cap_u1 = next(r.recommended_pl1_w for r in plan_a.recommendations if r.ups_id == "ups-1")
    cap_u2 = next(r.recommended_pl1_w for r in plan_a.recommendations if r.ups_id == "ups-2")
    assert cap_u1 > cap_u2


def test_infeasible_fleet_when_minimum_caps_exceed_power_or_cooler() -> None:
    c15 = _circuit_15a("circuit-15a")
    u1 = _ups("ups-a", "circuit-15a", rated_watts=500.0)  # 400 W continuous ceiling
    hosts = [_host_d65(f"h-{i}", "ups-a", idle_wall_w=45.0, min_pl1_w=35.0) for i in range(6)]
    plan = optimize_fleet_rapl_caps([c15], [u1], hosts)
    assert plan.feasible is False
    assert plan.status == RaplPlanStatus.INFEASIBLE
    assert plan.recommendations == ()
    assert plan.audit_after == plan.audit_before
    assert plan.violations == plan.audit_before.violations
    assert plan.comparison.capped_simultaneous_hosts == 0

    # Thermal infeasibility: min_pl1_w > cooler_dissipation_w.
    h_hot = _host_d65("h-hot", "ups-a", min_pl1_w=45.0, cooler_dissipation_w=30.0)
    hot_plan = optimize_fleet_rapl_caps(
        [c15], [_ups("ups-a", "circuit-15a", rated_watts=1500.0)], [h_hot]
    )
    assert hot_plan.feasible is False
    assert hot_plan.status == RaplPlanStatus.INFEASIBLE
    assert any(v.kind == RaplViolationKind.THERMAL_THROTTLE_PL1 for v in hot_plan.violations)


def test_already_feasible_uncapped_fleet_and_empty_host_fleet() -> None:
    c20 = _circuit_20a("circuit-20a")
    u1 = _ups("ups-a", "circuit-20a", rated_watts=1500.0)
    h1 = _host_t35("h1", "ups-a", uncapped_pl2_w=50.0, cooler_dissipation_w=55.0)
    plan = optimize_fleet_rapl_caps([c20], [u1], [h1])
    assert plan.feasible is True
    assert plan.audit_before.feasible is True
    assert plan.recommendations[0].recommended_pl1_w == pytest.approx(35.0)
    assert plan.recommendations[0].recommended_pl2_w == pytest.approx(50.0)
    assert plan.recommendations[0].pl1_reduction_w == pytest.approx(0.0)
    assert plan.recommendations[0].pl2_reduction_w == pytest.approx(0.0)

    # Empty hosts with safe overhead vs overloaded overhead.
    empty_ok = optimize_fleet_rapl_caps([c20], [u1], [])
    assert empty_ok.feasible is True
    assert empty_ok.recommendations == ()
    empty_bad = optimize_fleet_rapl_caps(
        [c20], [_ups("u-bad", "circuit-20a", rated_watts=500.0, fixed_overhead_w=450.0)], []
    )
    assert empty_bad.feasible is False
    assert empty_bad.status == RaplPlanStatus.INFEASIBLE


def test_randomized_non_terminating_efficiencies_zero_rounding_breaches() -> None:
    rng = random.Random(2026)
    feasible_count = 0
    for trial in range(40):
        c1 = RaplCircuitSpec("c1", breaker_amps=rng.choice([15.0, 20.0]), nominal_voltage_v=120.0)
        u1 = RaplUpsSpec(
            "u1",
            "c1",
            rated_watts=rng.uniform(900.0, 1600.0),
            continuous_max_utilization=0.80,
            surge_max_utilization=0.90,
            ups_efficiency=rng.uniform(0.87, 0.99),
            fixed_overhead_w=rng.uniform(0.0, 50.0),
        )
        u2 = RaplUpsSpec(
            "u2",
            "c1",
            rated_watts=rng.uniform(900.0, 1600.0),
            continuous_max_utilization=0.80,
            surge_max_utilization=0.90,
            ups_efficiency=rng.uniform(0.87, 0.99),
            fixed_overhead_w=rng.uniform(0.0, 50.0),
        )
        hosts = []
        for idx in range(rng.randint(4, 10)):
            tdp = rng.choice([35.0, 65.0, 95.0])
            pl1 = tdp
            pl2 = tdp * rng.uniform(1.4, 2.8)
            cooler = tdp * rng.uniform(0.95, 1.5)
            hosts.append(
                HostRaplSpec(
                    host_id=f"h-{trial}-{idx}",
                    ups_id=rng.choice(["u1", "u2"]),
                    rated_tdp_w=tdp,
                    uncapped_pl1_w=pl1,
                    uncapped_pl2_w=pl2,
                    idle_wall_w=rng.uniform(15.0, 40.0),
                    psu_efficiency=rng.uniform(0.81, 0.94),
                    cooler_dissipation_w=cooler,
                    min_pl1_w=tdp * 0.35,
                    vf_exponent=rng.uniform(0.32, 0.58),
                    throughput_weight=rng.uniform(0.8, 2.2),
                )
            )
        plan = optimize_fleet_rapl_caps([c1], [u1, u2], hosts)
        if plan.feasible:
            feasible_count += 1
            recheck = evaluate_fleet_rapl_envelope(
                [c1],
                [u1, u2],
                hosts,
                caps=[
                    HostRaplCap(r.host_id, r.recommended_pl1_w, r.recommended_pl2_w)
                    for r in plan.recommendations
                ],
            )
            assert recheck.feasible is True
            assert recheck.violations == ()
            # Exact-arithmetic zero-overage check across every UPS and circuit.
            cap_by_host = {
                r.host_id: (r.recommended_pl1_w, r.recommended_pl2_w) for r in plan.recommendations
            }
            for ups in (u1, u2):
                u_hosts = [h for h in hosts if h.ups_id == ups.ups_id]
                exact_st = ups.baseline_load_w + sum(
                    h.wall_power_w(cap_by_host[h.host_id][0]) for h in u_hosts
                )
                exact_sg = ups.baseline_load_w + sum(
                    h.wall_power_w(cap_by_host[h.host_id][1]) for h in u_hosts
                )
                assert ups.continuous_limit_w is not None
                assert ups.surge_limit_w is not None
                assert ups.rated_watts is not None
                assert exact_st <= ups.continuous_limit_w
                assert exact_sg <= min(ups.surge_limit_w, ups.rated_watts)
            exact_c_st = c1.background_wall_w + sum(
                (
                    ups.baseline_load_w
                    + sum(
                        h.wall_power_w(cap_by_host[h.host_id][0])
                        for h in hosts
                        if h.ups_id == ups.ups_id
                    )
                )
                / ups.ups_efficiency
                for ups in (u1, u2)
            )
            exact_c_sg = c1.background_wall_w + sum(
                (
                    ups.baseline_load_w
                    + sum(
                        h.wall_power_w(cap_by_host[h.host_id][1])
                        for h in hosts
                        if h.ups_id == ups.ups_id
                    )
                )
                / ups.ups_efficiency
                for ups in (u1, u2)
            )
            assert exact_c_st <= c1.continuous_limit_w
            assert exact_c_sg <= min(c1.continuous_limit_w, c1.breaker_trip_w)
    assert feasible_count > 10


# --- Numerical hardening regressions (near-1 exponents, tiny floors, sub-uW boundaries) --


def test_waterfill_near_unity_vf_exponent_and_extreme_heterogeneous_weights_no_overflow() -> None:
    c20 = _circuit_20a("c20")

    # Repro A: 6 hosts, vf_exponent=0.99999, throughput_weight=1e4, 1000 W UPS.
    u_a = _ups("u-a", "c20", rated_watts=1000.0)
    hosts_a = [
        _host_d65(
            f"ha-{i}",
            "u-a",
            uncapped_pl1_w=120.0,
            uncapped_pl2_w=200.0,
            cooler_dissipation_w=150.0,
            vf_exponent=0.99999,
            throughput_weight=1e4,
        )
        for i in range(6)
    ]
    plan_a = optimize_fleet_rapl_caps([c20], [u_a], hosts_a)
    assert plan_a.feasible is True
    assert plan_a.status == RaplPlanStatus.OPTIMAL
    assert plan_a.audit_after.feasible is True
    assert plan_a.audit_after.ups_units[0].steady_output_w is not None
    assert plan_a.audit_after.ups_units[0].steady_output_w <= 800.0

    # Repro B: 2 hosts, vf_exponent=0.999, w=1e6 mixed with vf_exponent=0.01, w=1e-5.
    u_b = _ups("u-b", "c20", rated_watts=300.0)  # 240 W continuous, 270 W surge
    hosts_b = [
        _host_d65(
            "hb-heavy",
            "u-b",
            uncapped_pl1_w=120.0,
            uncapped_pl2_w=180.0,
            cooler_dissipation_w=150.0,
            idle_wall_w=20.0,
            min_pl1_w=20.0,
            vf_exponent=0.999,
            throughput_weight=1e6,
        ),
        _host_d65(
            "hb-light",
            "u-b",
            uncapped_pl1_w=120.0,
            uncapped_pl2_w=180.0,
            cooler_dissipation_w=150.0,
            idle_wall_w=20.0,
            min_pl1_w=20.0,
            vf_exponent=0.01,
            throughput_weight=1e-5,
        ),
    ]
    plan_b = optimize_fleet_rapl_caps([c20], [u_b], hosts_b)
    assert plan_b.feasible is True
    assert plan_b.status == RaplPlanStatus.OPTIMAL
    rec_b = {r.host_id: r for r in plan_b.recommendations}
    assert rec_b["hb-heavy"].recommended_pl1_w > rec_b["hb-light"].recommended_pl1_w
    assert plan_b.audit_after.ups_units[0].steady_output_w is not None
    assert plan_b.audit_after.ups_units[0].steady_output_w <= 240.0

    # Repro C: vf_exponent=0.999999, throughput_weight=1.0 vs 2.0.
    u_c = _ups("u-c", "c20", rated_watts=260.0)  # 208 W continuous
    hosts_c = [
        _host_d65(
            "hc-w1",
            "u-c",
            uncapped_pl1_w=100.0,
            uncapped_pl2_w=150.0,
            cooler_dissipation_w=120.0,
            idle_wall_w=20.0,
            min_pl1_w=20.0,
            vf_exponent=0.999999,
            throughput_weight=1.0,
        ),
        _host_d65(
            "hc-w2",
            "u-c",
            uncapped_pl1_w=100.0,
            uncapped_pl2_w=150.0,
            cooler_dissipation_w=120.0,
            idle_wall_w=20.0,
            min_pl1_w=20.0,
            vf_exponent=0.999999,
            throughput_weight=2.0,
        ),
    ]
    plan_c = optimize_fleet_rapl_caps([c20], [u_c], hosts_c)
    assert plan_c.feasible is True
    assert plan_c.status == RaplPlanStatus.OPTIMAL
    rec_c = {r.host_id: r for r in plan_c.recommendations}
    assert rec_c["hc-w2"].recommended_pl1_w > rec_c["hc-w1"].recommended_pl1_w


def test_tiny_input_floors_prevent_zero_division_and_subnormal_overflow(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    # UPS rated_watts < 1.0 and subnormal ups_efficiency rejected cleanly with GridValueError.
    for bad_rated in (1e-8, 0.5, 0.999999):
        with pytest.raises(GridValueError):
            _ups("u-tiny", "c1", rated_watts=bad_rated)
    for bad_eff in (1e-320, 1e-8, 9.99e-4):
        with pytest.raises(GridValueError):
            _ups("u-eff", "c1", ups_efficiency=bad_eff)

    # Host power/cap fields < 1e-3 W and subnormal psu_efficiency rejected with GridValueError.
    for overrides in (
        {"rated_tdp_w": 1e-8},
        {"uncapped_pl1_w": 1e-8, "uncapped_pl2_w": 1.0},
        {"uncapped_pl1_w": 1e-8, "uncapped_pl2_w": 1e-8},
        {"min_pl1_w": 1e-8},
        {"cooler_dissipation_w": 1e-8},
        {"psu_efficiency": 1e-320},
        {"psu_efficiency": 1e-4},
    ):
        with pytest.raises(GridValueError):
            _host_d65("h-tiny", **overrides)
    with pytest.raises(GridValueError):
        HostRaplCap("h-tiny", pl1_w=1e-8, pl2_w=1.0)
    with pytest.raises(GridValueError):
        HostRaplCap("h-tiny", pl1_w=1e-8, pl2_w=1e-8)

    # Minimum valid floors (rated_watts=1.0, power=1e-3, eff=1e-3) evaluate cleanly without crash.
    c_min = RaplCircuitSpec("c-min", breaker_amps=1.0, nominal_voltage_v=20.0)
    u_min = RaplUpsSpec("u-min", "c-min", rated_watts=1.0, ups_efficiency=1e-3)
    h_min = HostRaplSpec(
        host_id="h-min",
        ups_id="u-min",
        rated_tdp_w=1e-3,
        uncapped_pl1_w=1e-3,
        uncapped_pl2_w=1e-3,
        idle_wall_w=1e-3,
        psu_efficiency=1e-3,
        cooler_dissipation_w=1e-3,
        min_pl1_w=1e-3,
    )
    audit_min = evaluate_fleet_rapl_envelope([c_min], [u_min], [h_min])
    assert audit_min.feasible is False
    plan_min = optimize_fleet_rapl_caps([c_min], [u_min], [h_min])
    assert plan_min.feasible is False
    assert plan_min.status == RaplPlanStatus.INFEASIBLE

    # CLI main() wraps ZeroDivisionError cleanly (exit code 2 + JSON error, no traceback).
    def _raise_zde(*_args: Any, **_kwargs: Any) -> Any:
        raise ZeroDivisionError("synthetic zero division")

    monkeypatch.setattr(grid_cli, "optimize_fleet_rapl_caps", _raise_zde)
    fleet_path = tmp_path / "fleet.json"
    fleet_path.write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    rc = grid_cli.main(["rapl-envelope", "--fleet", str(fleet_path), "--json"])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    err_data = json.loads(captured.err)
    assert "synthetic zero division" in err_data["error"]


def test_sub_microwatt_boundary_consistency_ups_and_circuit() -> None:
    # Exact repro: 50.0000006 W at psu_efficiency=0.5 + 10 W idle => 110.0000012 W exact wall draw
    # against a 110.000001 W continuous ceiling. Must fail BOTH audit_before AND optimizer cleanly
    # (never crashing with feasible=False and 0 violations!).
    host_over = HostRaplSpec(
        host_id="h-sub-uw",
        ups_id="u-sub",
        rated_tdp_w=50.0000006,
        uncapped_pl1_w=50.0000006,
        uncapped_pl2_w=50.0000006,
        idle_wall_w=10.0,
        psu_efficiency=0.5,
        cooler_dissipation_w=100.0,
        min_pl1_w=50.0000006,
    )

    # 1) UPS boundary (continuous_limit_w = 110.000001 W).
    c_wide = _circuit_15a("c-wide")
    u_tight = RaplUpsSpec(
        ups_id="u-sub",
        circuit_id="c-wide",
        rated_watts=110.000001 / 0.80,
        continuous_max_utilization=0.80,
        surge_max_utilization=0.90,
        ups_efficiency=1.0,
    )
    audit_ups = evaluate_fleet_rapl_envelope([c_wide], [u_tight], [host_over])
    assert audit_ups.feasible is False
    assert any(v.kind == RaplViolationKind.UPS_CONTINUOUS_CEILING for v in audit_ups.violations)
    plan_ups = optimize_fleet_rapl_caps([c_wide], [u_tight], [host_over])
    assert plan_ups.feasible is False
    assert plan_ups.status == RaplPlanStatus.INFEASIBLE
    assert plan_ups.violations == audit_ups.violations

    # 2) Circuit boundary (continuous_limit_w = 110.000001 W).
    c_tight = RaplCircuitSpec(
        circuit_id="c-tight",
        breaker_amps=1.0,
        nominal_voltage_v=110.000001 / 0.80,
        nec_continuous_factor=0.80,
    )
    u_wide = RaplUpsSpec(
        ups_id="u-sub",
        circuit_id="c-tight",
        rated_watts=500.0,
        ups_efficiency=1.0,
    )
    audit_circ = evaluate_fleet_rapl_envelope([c_tight], [u_wide], [host_over])
    assert audit_circ.feasible is False
    assert any(
        v.kind == RaplViolationKind.CIRCUIT_NEC_CONTINUOUS_CEILING for v in audit_circ.violations
    )
    plan_circ = optimize_fleet_rapl_caps([c_tight], [u_wide], [host_over])
    assert plan_circ.feasible is False
    assert plan_circ.status == RaplPlanStatus.INFEASIBLE
    assert plan_circ.violations == audit_circ.violations

    # 3) Just-feasible sub-microwatt boundary: 50.0000004 W => 110.0000008 W <= 110.000001 W.
    host_ok = HostRaplSpec(
        host_id="h-sub-ok",
        ups_id="u-sub",
        rated_tdp_w=50.0000004,
        uncapped_pl1_w=50.0000004,
        uncapped_pl2_w=50.0000004,
        idle_wall_w=10.0,
        psu_efficiency=0.5,
        cooler_dissipation_w=50.0000004,
        min_pl1_w=50.0000004,
    )
    for circuits, ups_units in (([c_wide], [u_tight]), ([c_tight], [u_wide])):
        plan_ok = optimize_fleet_rapl_caps(circuits, ups_units, [host_ok])
        assert plan_ok.audit_before.feasible is True
        assert plan_ok.feasible is True
        assert plan_ok.status == RaplPlanStatus.OPTIMAL
        assert host_ok.wall_power_w(plan_ok.recommendations[0].recommended_pl1_w) <= 110.000001

    # 4) Sub-microwatt pinned PL1 with excessive uncapped PL2 requiring PL2 capping.
    host_pl2_cap = HostRaplSpec(
        host_id="h-sub-pl2",
        ups_id="u-sub",
        rated_tdp_w=50.0000004,
        uncapped_pl1_w=50.0000004,
        uncapped_pl2_w=90.0,
        idle_wall_w=10.0,
        psu_efficiency=0.5,
        cooler_dissipation_w=100.0,
        min_pl1_w=50.0000004,
    )
    plan_pl2 = optimize_fleet_rapl_caps([c_tight], [u_wide], [host_pl2_cap])
    assert plan_pl2.audit_before.feasible is False
    assert plan_pl2.feasible is True
    assert host_pl2_cap.wall_power_w(plan_pl2.recommendations[0].recommended_pl2_w) <= 110.000001


# --- Immutable simulation-only safety boundary & dataclasses.replace() forgery -----------


def test_simulation_only_boundary_and_replace_forgery_blocked() -> None:
    c1 = _circuit_15a("circuit-15a")
    u1 = _ups("ups-a", "circuit-15a", rated_watts=1200.0)
    hosts = [_host_t35("h1", "ups-a"), _host_d65("h2", "ups-a")]
    feasible_plan = optimize_fleet_rapl_caps([c1], [u1], hosts)
    assert feasible_plan.feasible is True

    # Frozen immutability.
    with pytest.raises(FrozenInstanceError):
        feasible_plan.simulation_only = False  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        feasible_plan.audit_after.live_actuator_writes = 1  # type: ignore[misc]

    # Forgery attempts on RaplEnvelopePlan boundary flags.
    for bad_kwargs in (
        {"simulation_only": False},
        {"simulation_only": 1},
        {"live_actuator_writes": 1},
        {"live_actuator_writes": -1},
        {"live_actuator_writes": False},
        {"live_actuator_writes": 0.0},
        {"live_clearance_granted": True},
        {"live_clearance_granted": 0},
        {"speculative_credit_w": 1.0},
        {"speculative_credit_w": -0.001},
        {"speculative_credit_w": math.nan},
        {"speculative_credit_w": math.inf},
        {"speculative_credit_w": False},
    ):
        with pytest.raises(GridValueError):
            replace(feasible_plan, **bad_kwargs)
        with pytest.raises(GridValueError):
            replace(feasible_plan.audit_after, **bad_kwargs)

    # Self-consistency forgery on feasible plan.
    fake_v = RaplViolation(
        kind=RaplViolationKind.UPS_SURGE_CEILING,
        entity_id="ups-a",
        observed=1300.0,
        limit=1080.0,
        unit="W",
        message="forged violation",
    )
    for bad_kwargs in (
        {"feasible": False},
        {"status": RaplPlanStatus.INFEASIBLE},
        {"violations": (fake_v,)},
        {"recommendations": ()},
        {"comparison": replace(feasible_plan.comparison, capped_simultaneous_hosts=0)},
    ):
        with pytest.raises(GridValueError):
            replace(feasible_plan, **bad_kwargs)

    # Self-consistency forgery on infeasible plan & audit (trying to flip infeasible -> feasible!).
    infeasible_plan = optimize_fleet_rapl_caps(
        [c1],
        [_ups("ups-small", "circuit-15a", rated_watts=300.0)],
        [_host_d65(f"h-{i}", "ups-small", idle_wall_w=50.0, min_pl1_w=40.0) for i in range(5)],
    )
    assert infeasible_plan.feasible is False

    for bad_kwargs in (
        {"feasible": True},
        {"feasible": True, "violations": ()},
        {"feasible": True, "violations": (), "status": RaplPlanStatus.OPTIMAL},
        {"status": RaplPlanStatus.OPTIMAL},
        {"status": RaplPlanStatus.UNKNOWN_TELEMETRY},
        {"recommendations": feasible_plan.recommendations},
    ):
        with pytest.raises(GridValueError):
            replace(infeasible_plan, **bad_kwargs)

    # Forgery on FleetEnvelopeAudit / entity statuses.
    with pytest.raises(GridValueError):
        replace(infeasible_plan.audit_after, feasible=True)
    with pytest.raises(GridValueError):
        replace(infeasible_plan.audit_after, feasible=True, violations=())
    with pytest.raises(GridValueError):
        replace(infeasible_plan.audit_after.ups_units[0], headroom_status=HeadroomStatus.OK)
    with pytest.raises(GridValueError):
        replace(infeasible_plan.audit_after.hosts[0], thermal_throttled=False)
    with pytest.raises(GridValueError):
        replace(feasible_plan.recommendations[0], thermal_throttled=True)
    with pytest.raises(GridValueError):
        replace(feasible_plan.audit_after.ups_units[0], steady_output_w=math.nan)
    with pytest.raises(GridValueError):
        replace(feasible_plan.audit_after.circuits[0], steady_wall_w=True)  # type: ignore[arg-type]

    # Uninstrumented status cannot be forged to OK or carry numeric headroom.
    blind_audit = evaluate_fleet_rapl_envelope(
        [c1],
        [RaplUpsSpec("u-blind", "circuit-15a", telemetry_mode=UpsTelemetryMode.UNINSTRUMENTED)],
        [_host_t35("h1", "u-blind")],
    )
    with pytest.raises(GridValueError):
        replace(blind_audit.ups_units[0], headroom_status=HeadroomStatus.OK)
    with pytest.raises(GridValueError):
        replace(blind_audit.ups_units[0], continuous_headroom_w=500.0)
    with pytest.raises(GridValueError):
        replace(blind_audit.circuits[0], headroom_status=HeadroomStatus.OK)
    with pytest.raises(GridValueError):
        replace(blind_audit.circuits[0], steady_wall_w=100.0)


def test_replace_forgery_hardening_all_gaps_closed() -> None:
    c1 = _circuit_15a("circuit-15a")
    u1 = _ups("ups-a", "circuit-15a", rated_watts=1200.0)
    h1 = _host_t35("h1", "ups-a")
    h2 = _host_d65("h2", "ups-a")
    feasible_plan = optimize_fleet_rapl_caps([c1], [u1], [h1, h2])
    assert feasible_plan.feasible is True

    infeasible_plan = optimize_fleet_rapl_caps(
        [c1],
        [_ups("ups-small", "circuit-15a", rated_watts=300.0)],
        [_host_d65(f"h-{i}", "ups-small", idle_wall_w=50.0, min_pl1_w=40.0) for i in range(5)],
    )
    assert infeasible_plan.feasible is False

    # 1) Dropping ups_units/circuits to forge feasible=True on audit with remaining hosts.
    with pytest.raises(GridValueError):
        replace(
            infeasible_plan.audit_after,
            feasible=True,
            violations=(),
            ups_units=(),
            circuits=(),
        )
    # Also rejected on empty-host audit (at least one circuit and one UPS required).
    empty_bad = optimize_fleet_rapl_caps(
        [c1], [_ups("u-bad", "circuit-15a", rated_watts=500.0, fixed_overhead_w=450.0)], []
    )
    with pytest.raises(GridValueError):
        replace(empty_bad.audit_after, feasible=True, violations=(), ups_units=(), circuits=())

    # 2) Duck-typed SimpleNamespace / int entries rejected in FleetEnvelopeAudit & RaplEnvelopePlan.
    fake_host = SimpleNamespace(
        host_id="h1", ups_id="ups-a", circuit_id="circuit-15a", thermal_throttled=False
    )
    fake_ups = SimpleNamespace(
        ups_id="ups-a",
        circuit_id="circuit-15a",
        has_bounded_telemetry=True,
        headroom_status=HeadroomStatus.OK,
    )
    fake_circuit = SimpleNamespace(
        circuit_id="circuit-15a",
        has_bounded_telemetry=True,
        headroom_status=HeadroomStatus.OK,
        steady_wall_w=100.0,
        surge_wall_w=100.0,
    )
    fake_violation = SimpleNamespace(kind=RaplViolationKind.UPS_SURGE_CEILING)
    for bad_audit_kwargs in (
        {"hosts": (fake_host,)},
        {"hosts": (1,)},
        {"ups_units": (fake_ups,)},
        {"ups_units": (1,)},
        {"circuits": (fake_circuit,)},
        {"circuits": (1,)},
        {"violations": (fake_violation,)},
        {"violations": (1,)},
        {"warnings": (123,)},
    ):
        with pytest.raises(GridValueError):
            replace(feasible_plan.audit_after, **bad_audit_kwargs)
    for bad_plan_kwargs in (
        {"audit_before": fake_host},
        {"audit_after": fake_host},
        {"recommendations": (fake_host,)},
        {"violations": (fake_violation,)},
        {"warnings": (123,)},
    ):
        with pytest.raises(GridValueError):
            replace(feasible_plan, **bad_plan_kwargs)

    # 3) UNKNOWN UPS/circuit/audit forgery: utilization %, NaN limits, sim-bound flag, total wall W.
    blind_audit = evaluate_fleet_rapl_envelope(
        [c1],
        [
            RaplUpsSpec(
                "u-blind",
                "circuit-15a",
                rated_watts=1000.0,
                telemetry_mode=UpsTelemetryMode.UNINSTRUMENTED,
            )
        ],
        [_host_t35("h1", "u-blind")],
    )
    for bad_ups_kwargs in (
        {"steady_utilization_pct": 0.0},
        {"surge_utilization_pct": 0.0},
        {"telemetry_bounded_by_simulation": True},
        {"rated_watts": math.nan},
        {"continuous_limit_w": math.nan},
        {"surge_limit_w": math.nan},
    ):
        with pytest.raises(GridValueError):
            replace(blind_audit.ups_units[0], **bad_ups_kwargs)
    for bad_circuit_kwargs in (
        {"steady_nec_utilization_pct": 0.0},
        {"surge_nec_utilization_pct": 0.0},
        {"surge_trip_utilization_pct": 0.0},
        {"continuous_limit_w": math.nan},
        {"breaker_trip_w": math.nan},
    ):
        with pytest.raises(GridValueError):
            replace(blind_audit.circuits[0], **bad_circuit_kwargs)
    with pytest.raises(GridValueError):
        replace(blind_audit, total_steady_wall_w=100.0)
    with pytest.raises(GridValueError):
        replace(blind_audit, total_surge_wall_w=100.0)

    # 4) BREACH UPS and circuit forged headroom (+99999.0) rejected.
    breach_audit = evaluate_fleet_rapl_envelope(
        [c1],
        [_ups("u-breach", "circuit-15a", rated_watts=400.0)],
        [_host_d65(f"hb-{i}", "u-breach", uncapped_pl2_w=300.0) for i in range(6)],
    )
    assert breach_audit.ups_units[0].headroom_status == HeadroomStatus.BREACH
    assert breach_audit.circuits[0].headroom_status == HeadroomStatus.BREACH
    with pytest.raises(GridValueError):
        replace(breach_audit.ups_units[0], continuous_headroom_w=99999.0)
    with pytest.raises(GridValueError):
        replace(breach_audit.ups_units[0], surge_headroom_w=99999.0)
    with pytest.raises(GridValueError):
        replace(breach_audit.circuits[0], continuous_headroom_w=99999.0)
    with pytest.raises(GridValueError):
        replace(breach_audit.circuits[0], surge_nec_headroom_w=99999.0)
    with pytest.raises(GridValueError):
        replace(breach_audit.circuits[0], breaker_trip_headroom_w=99999.0)

    # 5) INSTRUMENTED UPS with telemetry_bounded_by_simulation=True (and reverse on UNINSTRUMENTED).
    with pytest.raises(GridValueError):
        replace(feasible_plan.audit_after.ups_units[0], telemetry_bounded_by_simulation=True)
    sim_bounded_audit = evaluate_fleet_rapl_envelope(
        [c1],
        [
            RaplUpsSpec(
                "u-sim",
                "circuit-15a",
                rated_watts=1200.0,
                telemetry_mode=UpsTelemetryMode.UNINSTRUMENTED,
                assumed_bounded_load_w=100.0,
            )
        ],
        [_host_t35("h1", "u-sim", uncapped_pl2_w=50.0)],
    )
    with pytest.raises(GridValueError):
        replace(sim_bounded_audit.ups_units[0], telemetry_bounded_by_simulation=False)

    # 6) HostRaplRecommendation surge_wall_w < steady_wall_w and invalid reductions rejected.
    rec0 = feasible_plan.recommendations[0]
    with pytest.raises(GridValueError):
        replace(rec0, surge_wall_w=rec0.steady_wall_w - 1.0)
    with pytest.raises(GridValueError):
        replace(rec0, pl1_reduction_w=-0.1)
    with pytest.raises(GridValueError):
        replace(rec0, pl2_reduction_w=math.nan)
    with pytest.raises(GridValueError):
        replace(rec0, pl1_reduction_w=rec0.pl1_reduction_w + 5.0)

    # 7) RaplEnvelopePlan mismatched audit_before / audit_after IDs (e.g. swapping clean fleet).
    other_plan = optimize_fleet_rapl_caps(
        [_circuit_20a("circuit-other")],
        [_ups("ups-other", "circuit-other", rated_watts=1500.0)],
        [_host_t35("h-other", "ups-other", uncapped_pl2_w=50.0)],
    )
    assert other_plan.feasible is True
    with pytest.raises(GridValueError):
        replace(
            infeasible_plan,
            feasible=True,
            status=RaplPlanStatus.OPTIMAL,
            audit_after=other_plan.audit_after,
            recommendations=other_plan.recommendations,
            violations=(),
            comparison=other_plan.comparison,
        )
    # Same UPS/circuit IDs but different host IDs also rejected.
    other_host_plan = optimize_fleet_rapl_caps(
        [c1],
        [_ups("ups-small", "circuit-15a", rated_watts=1500.0)],
        [_host_t35("h-clean", "ups-small", uncapped_pl2_w=50.0)],
    )
    with pytest.raises(GridValueError):
        replace(
            infeasible_plan,
            feasible=True,
            status=RaplPlanStatus.OPTIMAL,
            audit_after=other_host_plan.audit_after,
            recommendations=other_host_plan.recommendations,
            violations=(),
            comparison=other_host_plan.comparison,
        )


# --- JSON serialization, CLI (normal and -O), AST, exports, and OPSEC --------------------


def _run_cli(*args: str, optimize: bool = False) -> subprocess.CompletedProcess[str]:
    flags = ["-B", "-O"] if optimize else ["-B"]
    return subprocess.run(
        [sys.executable, *flags, "-m", "grid.cli", "rapl-envelope", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def test_fleet_and_plan_strict_json_round_trip() -> None:
    raw = loads_strict_json(EXAMPLE.read_text(encoding="utf-8"))
    fleet = RaplFleetSpec.from_dict(raw)
    assert RaplFleetSpec.from_dict(loads_strict_json(dumps_strict_json(fleet.to_dict()))) == fleet

    plan = optimize_fleet_rapl_caps(fleet.circuits, fleet.ups_units, fleet.hosts)
    payload = plan.to_dict()
    assert loads_strict_json(dumps_strict_json(payload)) == payload
    assert payload["simulation_only"] is True
    assert payload["live_actuator_writes"] == 0
    assert payload["live_clearance_granted"] is False
    assert payload["speculative_credit_w"] == 0.0


@pytest.mark.parametrize(
    "mutation",
    [
        {"circuits": None},
        {"ups_units": {}},
        {"hosts": ["host-01"]},
        {"unknown_key": 1},
        {"fleet_id": 7},
    ],
)
def test_fleet_from_dict_rejects_malformed_documents(mutation: dict[str, Any]) -> None:
    raw = loads_strict_json(EXAMPLE.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    with pytest.raises(GridValueError):
        RaplFleetSpec.from_dict({**raw, **mutation})
    with pytest.raises(GridValueError):
        RaplFleetSpec.from_dict([])


@pytest.mark.parametrize("optimize", [False, True])
def test_cli_rapl_envelope_optimize_and_audit_modes(optimize: bool) -> None:
    res_json = _run_cli("--fleet", str(EXAMPLE), "--json", optimize=optimize)
    assert (res_json.returncode, res_json.stderr) == (0, "")
    payload = json.loads(res_json.stdout)
    assert payload["fleet_id"] == "synthetic-heterogeneous-rapl-fleet"
    assert payload["feasible"] is True
    assert payload["simulation_only"] is True
    assert payload["live_actuator_writes"] == 0
    assert payload["live_clearance_granted"] is False
    assert payload["speculative_credit_w"] == 0.0
    assert len(payload["recommendations"]) == 19

    res_text = _run_cli("--fleet", str(EXAMPLE), optimize=optimize)
    assert res_text.returncode == 0
    assert (
        "mode: simulation_only (live_actuator_writes=0, live_clearance_granted=false)"
        in res_text.stdout
    )
    assert "feasible: yes (optimal)" in res_text.stdout

    res_audit = _run_cli("--fleet", str(EXAMPLE), "--audit-only", "--json", optimize=optimize)
    assert (res_audit.returncode, res_audit.stderr) == (2, "")
    audit_payload = json.loads(res_audit.stdout)
    assert audit_payload["feasible"] is False
    assert audit_payload["violations"]


def test_cli_uninstrumented_and_invalid_inputs_exit_2(tmp_path: Path) -> None:
    blind_doc = {
        "fleet_id": "blind-ups-fleet",
        "circuits": [{"circuit_id": "c1", "breaker_amps": 15, "nominal_voltage_v": 120}],
        "ups_units": [
            {"ups_id": "u-blind", "circuit_id": "c1", "telemetry_mode": "uninstrumented"}
        ],
        "hosts": [
            {
                "host_id": "h1",
                "ups_id": "u-blind",
                "rated_tdp_w": 35,
                "uncapped_pl1_w": 35,
                "uncapped_pl2_w": 106,
                "idle_wall_w": 18,
            }
        ],
    }
    blind_path = tmp_path / "blind.json"
    blind_path.write_text(json.dumps(blind_doc), encoding="utf-8")
    res = _run_cli("--fleet", str(blind_path), "--json")
    assert (res.returncode, res.stderr) == (2, "")
    data = json.loads(res.stdout)
    assert data["feasible"] is False
    assert data["status"] == "unknown_telemetry"
    assert data["audit_after"]["ups_units"][0]["headroom_status"] == "unknown"

    res_txt = _run_cli("--fleet", str(blind_path))
    assert res_txt.returncode == 2
    assert "headroom=UNKNOWN" in res_txt.stdout

    bad_json = tmp_path / "bad.json"
    bad_json.write_text('{"fleet_id": NaN}', encoding="utf-8")
    for path in (str(bad_json), str(tmp_path / "absent.json")):
        err_res = _run_cli("--fleet", path, "--json")
        assert (err_res.returncode, err_res.stdout) == (2, "")
        assert "error" in json.loads(err_res.stderr)


# --- Precision & anti-forgery regressions ------------------------------------------------


def test_to_dict_and_cli_json_replay_preserves_microwatt_ceiling(tmp_path: Path) -> None:
    # 3 identical hosts sharing an 80 W UPS continuous ceiling (30 W idle + 50 W / 3 = 16.666666 W).
    # 3-decimal rounding (16.667 W) would turn 79.999998 W into 80.001 W on replay!
    c1 = _circuit_15a("c1")
    u1 = RaplUpsSpec(
        ups_id="u80",
        circuit_id="c1",
        rated_watts=100.0,
        continuous_max_utilization=0.80,
        surge_max_utilization=0.90,
        ups_efficiency=1.0,
    )
    hosts = [
        HostRaplSpec(
            host_id=f"h-{i}",
            ups_id="u80",
            rated_tdp_w=35.0,
            uncapped_pl1_w=35.0,
            uncapped_pl2_w=50.0,
            idle_wall_w=10.0,
            psu_efficiency=1.0,
            cooler_dissipation_w=50.0,
            min_pl1_w=10.0,
        )
        for i in range(3)
    ]

    plan = optimize_fleet_rapl_caps([c1], [u1], hosts)
    assert plan.feasible is True
    payload = plan.to_dict()
    for rec in payload["recommendations"]:
        assert rec["recommended_pl1_w"] == pytest.approx(16.666666, abs=1e-9)
    replay_caps = [
        HostRaplCap(r["host_id"], r["recommended_pl1_w"], r["recommended_pl2_w"])
        for r in payload["recommendations"]
    ]
    replay_audit = evaluate_fleet_rapl_envelope([c1], [u1], hosts, caps=replay_caps)
    assert replay_audit.feasible is True
    assert replay_audit.violations == ()
    assert replay_audit.ups_units[0].steady_output_w is not None
    assert replay_audit.ups_units[0].steady_output_w <= 80.0
    assert replay_audit.ups_units[0].surge_output_w is not None
    assert replay_audit.ups_units[0].surge_output_w <= 90.0

    # End-to-end CLI JSON replay must also stay <= 80.0 W and feasible=True.
    fleet = RaplFleetSpec("replay-80w", (c1,), (u1,), tuple(hosts))
    fleet_path = tmp_path / "replay_80w.json"
    fleet_path.write_text(dumps_strict_json(fleet.to_dict()), encoding="utf-8")
    res = _run_cli("--fleet", str(fleet_path), "--json")
    assert (res.returncode, res.stderr) == (0, "")
    cli_data = loads_strict_json(res.stdout)
    cli_caps = [
        HostRaplCap(r["host_id"], r["recommended_pl1_w"], r["recommended_pl2_w"])
        for r in cli_data["recommendations"]
    ]
    cli_audit = evaluate_fleet_rapl_envelope([c1], [u1], hosts, caps=cli_caps)
    assert cli_audit.feasible is True
    assert cli_audit.ups_units[0].steady_output_w is not None
    assert cli_audit.ups_units[0].steady_output_w <= 80.0


def test_near_linear_vf_exponent_at_machine_epsilon_allocates_full_budget() -> None:
    # Single host with vf_exponent = 0.9999999999999999 (1 - alpha ~ 1.11e-16) sharing an 80 W UPS
    # with 10 W idle => 70 W package budget (throughput = 0.7, NOT 10 W / 0.1).
    c1 = _circuit_15a("c1")
    u1 = RaplUpsSpec(
        ups_id="u80",
        circuit_id="c1",
        rated_watts=100.0,
        continuous_max_utilization=0.80,
        surge_max_utilization=0.90,
        ups_efficiency=1.0,
    )
    h1 = HostRaplSpec(
        host_id="h-lin",
        ups_id="u80",
        rated_tdp_w=100.0,
        uncapped_pl1_w=100.0,
        uncapped_pl2_w=100.0,
        idle_wall_w=10.0,
        psu_efficiency=1.0,
        cooler_dissipation_w=100.0,
        min_pl1_w=10.0,
        vf_exponent=0.9999999999999999,
        throughput_weight=1.0,
    )
    plan = optimize_fleet_rapl_caps([c1], [u1], [h1])
    assert plan.feasible is True
    assert plan.status == RaplPlanStatus.OPTIMAL
    assert plan.recommendations[0].recommended_pl1_w == pytest.approx(70.0, abs=1e-6)
    assert plan.recommendations[0].recommended_pl2_w == pytest.approx(80.0, abs=1e-6)
    assert plan.recommendations[0].effective_throughput == pytest.approx(0.7, abs=1e-6)
    assert plan.audit_after.ups_units[0].steady_output_w is not None
    assert plan.audit_after.ups_units[0].steady_output_w <= 80.0
    assert plan.audit_after.ups_units[0].surge_output_w is not None
    assert plan.audit_after.ups_units[0].surge_output_w <= 90.0

    # Multi-UPS shared circuit with near-linear hosts allocates remaining circuit budget greedily
    # in descending order of marginal throughput per circuit wall watt, breaking ties by host_id.
    c_tight = RaplCircuitSpec("c-tight", breaker_amps=1.0, nominal_voltage_v=150.0)  # 120 W NEC
    u_a = RaplUpsSpec("u-a", "c-tight", rated_watts=125.0, ups_efficiency=1.0)  # 100 W cont
    u_b = RaplUpsSpec("u-b", "c-tight", rated_watts=125.0, ups_efficiency=1.0)  # 100 W cont
    hosts_multi = [
        HostRaplSpec(
            host_id="h-a",
            ups_id="u-a",
            rated_tdp_w=100.0,
            uncapped_pl1_w=100.0,
            uncapped_pl2_w=100.0,
            idle_wall_w=10.0,
            psu_efficiency=1.0,
            cooler_dissipation_w=100.0,
            min_pl1_w=10.0,
            vf_exponent=0.9999999999999999,
            throughput_weight=1.0,
        ),
        HostRaplSpec(
            host_id="h-b",
            ups_id="u-b",
            rated_tdp_w=100.0,
            uncapped_pl1_w=100.0,
            uncapped_pl2_w=100.0,
            idle_wall_w=10.0,
            psu_efficiency=1.0,
            cooler_dissipation_w=100.0,
            min_pl1_w=10.0,
            vf_exponent=0.9999999999999999,
            throughput_weight=2.0,
        ),
    ]
    plan_multi = optimize_fleet_rapl_caps([c_tight], [u_a, u_b], hosts_multi)
    assert plan_multi.feasible is True
    rec_multi = {r.host_id: r for r in plan_multi.recommendations}
    # 120 W NEC - 20 W idle = 100 W pkg budget; h-b saturates u-b at 90 W, h-a gets 10 W.
    assert rec_multi["h-b"].recommended_pl1_w == pytest.approx(90.0, abs=1e-6)
    assert rec_multi["h-a"].recommended_pl1_w == pytest.approx(10.0, abs=1e-6)
    assert plan_multi.audit_after.circuits[0].steady_wall_w is not None
    assert plan_multi.audit_after.circuits[0].steady_wall_w <= 120.0

    # Mixed fleet: strictly concave host + near-linear host on same UPS still uses full budget.
    h_conc = HostRaplSpec(
        host_id="h-conc",
        ups_id="u80",
        rated_tdp_w=50.0,
        uncapped_pl1_w=50.0,
        uncapped_pl2_w=50.0,
        idle_wall_w=10.0,
        psu_efficiency=1.0,
        cooler_dissipation_w=50.0,
        min_pl1_w=10.0,
        vf_exponent=0.5,
        throughput_weight=1.0,
    )
    h_lin2 = HostRaplSpec(
        host_id="h-lin2",
        ups_id="u80",
        rated_tdp_w=50.0,
        uncapped_pl1_w=50.0,
        uncapped_pl2_w=50.0,
        idle_wall_w=10.0,
        psu_efficiency=1.0,
        cooler_dissipation_w=50.0,
        min_pl1_w=10.0,
        vf_exponent=0.9999999999999999,
        throughput_weight=1.0,
    )
    plan_mix = optimize_fleet_rapl_caps([c1], [u1], [h_conc, h_lin2])
    assert plan_mix.feasible is True
    assert plan_mix.audit_after.ups_units[0].steady_output_w == pytest.approx(80.0, abs=1e-5)


def test_aggregate_and_dangling_violation_forgery_blocked() -> None:
    c1 = _circuit_15a("c1")
    u1 = RaplUpsSpec(
        ups_id="u80",
        circuit_id="c1",
        rated_watts=100.0,
        continuous_max_utilization=0.80,
        surge_max_utilization=0.90,
        ups_efficiency=1.0,
    )
    h1 = HostRaplSpec(
        host_id="h1",
        ups_id="u80",
        rated_tdp_w=100.0,
        uncapped_pl1_w=100.0,
        uncapped_pl2_w=100.0,
        idle_wall_w=10.0,
        psu_efficiency=1.0,
        cooler_dissipation_w=100.0,
        min_pl1_w=10.0,
    )
    plan = optimize_fleet_rapl_caps([c1], [u1], [h1])
    assert plan.feasible is True
    audit = plan.audit_after

    # 1) Replacing host steady/surge wall draw inconsistently fails at HostEnvelopeStatus, AND
    # substituting a valid higher-draw host status (audit_before.hosts[0] at 110 W, or a valid
    # spec-free surge-only bump) under unchanged 80 W / 90 W UPS aggregate fails at audit level!
    with pytest.raises(GridValueError):
        replace(audit.hosts[0], steady_wall_w=110.0, surge_wall_w=110.0)
    with pytest.raises(GridValueError):
        replace(audit.hosts[0], surge_wall_w=110.0)
    with pytest.raises(GridValueError, match="below attached host steady sum"):
        replace(audit, hosts=(plan.audit_before.hosts[0],))
    valid_higher_surge_host = evaluate_fleet_rapl_envelope(
        [c1], [u1], [h1], caps=[HostRaplCap("h1", 70.0, 100.0)]
    ).hosts[0]
    with pytest.raises(GridValueError, match="below attached host surge sum"):
        replace(audit, hosts=(valid_higher_surge_host,))

    # 2) Replacing UPS limits/output inconsistently fails at UpsEnvelopeStatus, AND substituting
    # a valid higher-draw UPS status under an unchanged 80 W circuit aggregate fails at audit level!
    with pytest.raises(GridValueError):
        replace(
            audit.ups_units[0],
            rated_watts=300.0,
            continuous_limit_w=240.0,
            surge_limit_w=270.0,
            steady_output_w=200.0,
            surge_output_w=200.0,
            continuous_headroom_w=40.0,
            surge_headroom_w=70.0,
        )
    spec_free_ups = replace(
        audit.ups_units[0],
        rated_watts=300.0,
        continuous_limit_w=240.0,
        surge_limit_w=270.0,
        steady_output_w=200.0,
        surge_output_w=200.0,
        continuous_headroom_w=40.0,
        surge_headroom_w=70.0,
        _ups_spec=None,
    )
    with pytest.raises(GridValueError, match="below attached UPS steady sum"):
        replace(audit, ups_units=(spec_free_ups,))

    # 3) Dangling violation entity_id="ghost-ups" rejected on both audit and plan.
    ghost_v = RaplViolation(
        kind=RaplViolationKind.UPS_CONTINUOUS_CEILING,
        entity_id="ghost-ups",
        observed=90.0,
        limit=80.0,
        unit="W",
        message="forged ghost violation",
    )
    with pytest.raises(GridValueError, match="ghost-ups"):
        replace(audit, feasible=False, violations=(ghost_v,))
    with pytest.raises(GridValueError, match="ghost-ups"):
        replace(
            plan,
            feasible=False,
            status=RaplPlanStatus.INFEASIBLE,
            recommendations=(),
            violations=(ghost_v,),
            comparison=replace(plan.comparison, capped_simultaneous_hosts=0),
        )

    # 4) Forged recommendation wall power fails at HostRaplRecommendation, AND a valid lower-cap
    # recommendation diverging from audit_after.hosts fails on RaplEnvelopePlan!
    with pytest.raises(GridValueError):
        replace(plan.recommendations[0], steady_wall_w=12.0, surge_wall_w=12.0)
    divergent_rec = replace(
        plan.recommendations[0],
        recommended_pl1_w=60.0,
        pl1_reduction_w=40.0,
        steady_wall_w=70.0,
        perf_fraction=h1.perf_fraction(60.0),
        effective_throughput=h1.effective_throughput(60.0),
    )
    with pytest.raises(GridValueError, match="does not match audit_after host status"):
        replace(plan, recommendations=(divergent_rec,))

    # 5) Forged aggregate_effective_throughput diverging from host throughputs rejected.
    with pytest.raises(GridValueError, match="aggregate_effective_throughput"):
        replace(audit, aggregate_effective_throughput=999.0)


def test_headroom_tight_tolerance_and_no_sign_reversal() -> None:
    c1 = _circuit_15a("c1")
    u_breach = RaplUpsSpec(
        ups_id="u-breach",
        circuit_id="c1",
        rated_watts=100.0,
        continuous_max_utilization=0.80,
        surge_max_utilization=0.90,
        ups_efficiency=1.0,
    )
    # 10 W idle + 70.0001 W pkg = 80.0001 W => actual continuous headroom = -0.0001 W.
    h_over = HostRaplSpec(
        host_id="h-over",
        ups_id="u-breach",
        rated_tdp_w=80.0,
        uncapped_pl1_w=70.0001,
        uncapped_pl2_w=70.0001,
        idle_wall_w=10.0,
        psu_efficiency=1.0,
        cooler_dissipation_w=80.0,
    )
    audit = evaluate_fleet_rapl_envelope([c1], [u_breach], [h_over])
    ups_status = audit.ups_units[0]
    assert ups_status.continuous_headroom_w == pytest.approx(-0.0001, abs=1e-9)

    # Forging -0.0001 W actual headroom to +0.0007 W (previously under 1e-3 W!) MUST raise.
    with pytest.raises(GridValueError):
        replace(ups_status, continuous_headroom_w=0.0007)
    with pytest.raises(GridValueError):
        replace(ups_status, continuous_headroom_w=0.0)

    # Even sub-micro-watt sign flip (-1e-6 W -> +5e-7 W or 0.0 W) MUST raise on UPS and circuit.
    c_tight = RaplCircuitSpec("c-tight", breaker_amps=1.0, nominal_voltage_v=100.0)  # 80 W NEC
    audit_c = evaluate_fleet_rapl_envelope(
        [c_tight],
        [RaplUpsSpec("u-wide", "c-tight", rated_watts=500.0, ups_efficiency=1.0)],
        [
            HostRaplSpec(
                host_id="h-c-over",
                ups_id="u-wide",
                rated_tdp_w=80.0,
                uncapped_pl1_w=70.000001,
                uncapped_pl2_w=70.000001,
                idle_wall_w=10.0,
                psu_efficiency=1.0,
                cooler_dissipation_w=80.0,
            )
        ],
    )
    c_status = audit_c.circuits[0]
    assert c_status.continuous_headroom_w == pytest.approx(-1e-6, abs=1e-12)
    with pytest.raises(GridValueError):
        replace(c_status, continuous_headroom_w=0.0)
    with pytest.raises(GridValueError):
        replace(c_status, continuous_headroom_w=5e-7)
    with pytest.raises(GridValueError):
        replace(c_status, surge_nec_headroom_w=0.0)


def test_exact_decimal_limit_products_zero_overage_at_1ulp_boundary() -> None:
    # 50 W rated UPS * 0.7999999999999999 = 39.999999999999995 W in exact Decimal
    # (whereas binary64 50.0 * 0.7999999999999999 rounds UP to 40.0 W, a 5e-15 W overage).
    c1 = _circuit_15a("c1")
    u_ulp = RaplUpsSpec(
        ups_id="u-ulp",
        circuit_id="c1",
        rated_watts=50.0,
        continuous_max_utilization=0.7999999999999999,
        surge_max_utilization=0.90,
        ups_efficiency=1.0,
    )
    h1 = HostRaplSpec(
        host_id="h-ulp",
        ups_id="u-ulp",
        rated_tdp_w=35.0,
        uncapped_pl1_w=35.0,
        uncapped_pl2_w=40.0,
        idle_wall_w=10.0,
        psu_efficiency=1.0,
        cooler_dissipation_w=40.0,
        min_pl1_w=10.0,
    )
    plan = optimize_fleet_rapl_caps([c1], [u_ulp], [h1])
    assert plan.feasible is True
    assert plan.status == RaplPlanStatus.OPTIMAL
    rec = plan.recommendations[0]
    exact_limit = Decimal("50.0") * Decimal("0.7999999999999999")
    exact_load = Decimal(str(h1.idle_wall_w)) + Decimal(str(rec.recommended_pl1_w)) / Decimal(
        str(h1.psu_efficiency)
    )
    assert exact_load - exact_limit <= Decimal(0)
    assert rec.recommended_pl1_w == pytest.approx(29.999999, abs=1e-9)

    # Also verify audit rejects 30.0 W pkg (40.0 W wall > 39.999999999999995 W exact limit).
    over_audit = evaluate_fleet_rapl_envelope(
        [c1], [u_ulp], [h1], caps=[HostRaplCap("h-ulp", 30.0, 30.0)]
    )
    assert over_audit.feasible is False
    assert any(v.kind == RaplViolationKind.UPS_CONTINUOUS_CEILING for v in over_audit.violations)

    # Same 1-ULP guarantee on branch-circuit NEC 3-factor product (1 A * 50 V * 0.7999999999999999).
    c_ulp = RaplCircuitSpec(
        circuit_id="c-ulp",
        breaker_amps=1.0,
        nominal_voltage_v=50.0,
        nec_continuous_factor=0.7999999999999999,
    )
    u_wide = RaplUpsSpec("u-wide", "c-ulp", rated_watts=200.0, ups_efficiency=1.0)
    h_c = HostRaplSpec(
        host_id="h-c-ulp",
        ups_id="u-wide",
        rated_tdp_w=35.0,
        uncapped_pl1_w=35.0,
        uncapped_pl2_w=40.0,
        idle_wall_w=10.0,
        psu_efficiency=1.0,
        cooler_dissipation_w=40.0,
        min_pl1_w=10.0,
    )
    c_plan = optimize_fleet_rapl_caps([c_ulp], [u_wide], [h_c])
    assert c_plan.feasible is True
    c_rec = c_plan.recommendations[0]
    exact_c_limit = Decimal("1.0") * Decimal("50.0") * Decimal("0.7999999999999999")
    exact_c_load = Decimal(str(h_c.idle_wall_w)) + Decimal(str(c_rec.recommended_pl1_w))
    assert exact_c_load - exact_c_limit <= Decimal(0)


@pytest.mark.parametrize(
    ("uncapped_pl2_w", "field", "forged_value", "reduction_field", "matching_reduction"),
    [
        # Recommended PL1/PL2 ±1 uW boundary mutations (70.000001 and 80.000001).
        (100.0, "recommended_pl1_w", 70.000001, "pl1_reduction_w", 29.999999),
        (100.0, "recommended_pl1_w", 69.999999, "pl1_reduction_w", 30.000001),
        (100.0, "recommended_pl2_w", 80.000001, "pl2_reduction_w", 19.999999),
        (100.0, "recommended_pl2_w", 79.999999, "pl2_reduction_w", 20.000001),
        # Uncapped/current PL1/PL2 ±1 uW against audit_before.hosts (with uncapped_pl2_w=120 so
        # ordering uncapped_pl2 >= uncapped_pl1 holds and RaplEnvelopePlan's audit_before check
        # is directly exercised).
        (120.0, "uncapped_pl1_w", 100.000001, "pl1_reduction_w", 30.000001),
        (120.0, "uncapped_pl1_w", 99.999999, "pl1_reduction_w", 29.999999),
        (120.0, "uncapped_pl2_w", 120.000001, "pl2_reduction_w", 40.000001),
        (120.0, "uncapped_pl2_w", 119.999999, "pl2_reduction_w", 39.999999),
    ],
)
def test_microwatt_recommendation_forgery_rejected_and_replay_consistent(
    uncapped_pl2_w: float,
    field: str,
    forged_value: float,
    reduction_field: str,
    matching_reduction: float,
) -> None:
    c = RaplCircuitSpec("branch", 15.0)
    u = RaplUpsSpec("ups", "branch", 100.0)
    h = HostRaplSpec(
        "h",
        "ups",
        100.0,
        100.0,
        uncapped_pl2_w,
        10.0,
        1.0,
        100.0,
        10.0,
        0.9999999999999999,
    )
    original = optimize_fleet_rapl_caps([c], [u], [h])
    assert original.feasible is True
    assert (original.audit_after.hosts[0].pl1_w, original.audit_after.hosts[0].pl2_w) == (
        70.0,
        80.0,
    )

    # Unmodified plan replays cleanly through strict JSON serialization.
    doc = loads_strict_json(dumps_strict_json(original.to_dict()))
    row = doc["recommendations"][0]
    replay = evaluate_fleet_rapl_envelope(
        [c],
        [u],
        [h],
        caps={row["host_id"]: (row["recommended_pl1_w"], row["recommended_pl2_w"])},
    )
    assert replay.feasible is True

    # 1) Mutating the cap/uncapped field alone by ±1 uW breaks pl{1,2}_reduction_w consistency.
    with pytest.raises(GridValueError):
        replace(original.recommendations[0], **{field: forged_value})

    # 2) Even when pl{1,2}_reduction_w is simultaneously adjusted to match, HostRaplRecommendation
    # (exact spec physics) AND RaplEnvelopePlan (even if _host_spec is stripped) reject the ±1 uW
    # discrepancy!
    with pytest.raises(GridValueError):
        replace(
            original.recommendations[0],
            **{field: forged_value, reduction_field: matching_reduction},
        )
    if (
        field in ("uncapped_pl1_w", "uncapped_pl2_w")
        or (field == "recommended_pl1_w" and forged_value > 70.0)
        or (field == "recommended_pl2_w" and forged_value < 80.0)
    ):
        rec_overrides: dict[str, Any] = {
            field: forged_value,
            reduction_field: matching_reduction,
            "_host_spec": None,
        }
        if (field == "recommended_pl1_w" and forged_value > 70.0) or (
            field == "uncapped_pl1_w" and forged_value < 100.0
        ):
            # Exact lossless cap-ratio check rejects unadjusted perf_fraction even without spec.
            with pytest.raises(GridValueError, match="linear cap ratio"):
                replace(original.recommendations[0], **rec_overrides)
            rec_pl1 = forged_value if field == "recommended_pl1_w" else 70.0
            rec_uncapped = forged_value if field == "uncapped_pl1_w" else 100.0
            rec_overrides["perf_fraction"] = rec_pl1 / rec_uncapped
        rec_stripped = replace(original.recommendations[0], **rec_overrides)
        with pytest.raises(
            GridValueError, match=r"does not match audit_(?:after|before) host status"
        ):
            replace(original, recommendations=(rec_stripped,))
    else:
        # Even without _host_spec, widening PL2 - PL1 by +1 uW violates wall-delta >= pkg-delta.
        with pytest.raises(GridValueError):
            replace(
                original.recommendations[0],
                **{field: forged_value, reduction_field: matching_reduction, "_host_spec": None},
            )


@pytest.mark.parametrize(
    ("cap_field", "rec_field", "reduction_field", "delta"),
    [
        ("pl1_w", "recommended_pl1_w", "pl1_reduction_w", 1e-6),
        ("pl1_w", "recommended_pl1_w", "pl1_reduction_w", -1e-6),
        ("pl2_w", "recommended_pl2_w", "pl2_reduction_w", 1e-6),
        ("pl2_w", "recommended_pl2_w", "pl2_reduction_w", -1e-6),
    ],
)
def test_coordinated_microwatt_host_and_recommendation_forgery_rejected(
    cap_field: str,
    rec_field: str,
    reduction_field: str,
    delta: float,
) -> None:
    c = RaplCircuitSpec("branch", 15.0)
    u = RaplUpsSpec("ups", "branch", 100.0)
    h = HostRaplSpec("h", "ups", 100.0, 100.0, 100.0, 10.0, 1.0, 100.0, 10.0, 0.9999999999999999)
    plan = optimize_fleet_rapl_caps([c], [u], [h])
    assert plan.feasible is True
    status = plan.audit_after.hosts[0]
    assert (status.pl1_w, status.pl2_w) == (70.0, 80.0)
    forged_val = getattr(status, cap_field) + delta

    # 1) Coordinated forgery: replace host cap + audit_after + recommendation
    # + matching reduction together -> rejected immediately by exact host wall-power physics!
    with pytest.raises(GridValueError):
        row = replace(status, **{cap_field: forged_val})
        audit = replace(plan.audit_after, hosts=(row,))
        rec = replace(
            plan.recommendations[0],
            **{rec_field: forged_val, reduction_field: 100.0 - forged_val},
        )
        replace(plan, audit_after=audit, recommendations=(rec,))

    # 2) Even if attacker also recomputes ALL host-level wall/perf/thermal fields to satisfy
    # HostEnvelopeStatus and HostRaplRecommendation, FleetEnvelopeAudit rejects the 1 uW mismatch
    # against UPS/circuit limits and aggregate throughput!
    new_pl1 = forged_val if cap_field == "pl1_w" else status.pl1_w
    new_pl2 = forged_val if cap_field == "pl2_w" else status.pl2_w
    row_recomputed = replace(
        status,
        pl1_w=new_pl1,
        pl2_w=new_pl2,
        steady_wall_w=10.0 + new_pl1,
        surge_wall_w=10.0 + new_pl2,
        perf_fraction=h.perf_fraction(new_pl1),
        effective_throughput=h.effective_throughput(new_pl1),
        steady_junction_temp_c=h.junction_temp_c(new_pl1),
        surge_junction_temp_c=h.junction_temp_c(new_pl2),
    )
    with pytest.raises(GridValueError):
        replace(plan.audit_after, hosts=(row_recomputed,))

    # 3) Even if attacker strips _host_spec=None on host and recommendation AND _specs=None on
    # audit_after, RaplEnvelopePlan rejects the spec strip against audit_before!
    if (cap_field == "pl1_w" and delta > 0.0) or (cap_field == "pl2_w" and delta < 0.0):
        row_stripped = replace(status, **{cap_field: forged_val, "_host_spec": None})
        rec_kw: dict[str, Any] = {
            rec_field: forged_val,
            reduction_field: float(Decimal("100.0") - Decimal(str(forged_val))),
            "_host_spec": None,
        }
        if cap_field == "pl1_w" and delta > 0.0:
            with pytest.raises(GridValueError, match="linear cap ratio"):
                replace(plan.recommendations[0], **rec_kw)
            rec_kw["perf_fraction"] = forged_val / 100.0
        rec_stripped = replace(plan.recommendations[0], **rec_kw)
        ups_stripped = replace(plan.audit_after.ups_units[0], _ups_spec=None)
        circ_stripped = replace(plan.audit_after.circuits[0], _circuit_spec=None)
        audit_stripped = replace(
            plan.audit_after,
            hosts=(row_stripped,),
            ups_units=(ups_stripped,),
            circuits=(circ_stripped,),
            _specs=None,
        )
        with pytest.raises(GridValueError, match="identical fleet specs"):
            replace(plan, audit_after=audit_stripped, recommendations=(rec_stripped,))
    else:
        with pytest.raises(GridValueError):
            replace(status, **{cap_field: forged_val, "_host_spec": None})


@pytest.mark.parametrize("delta", [1e-6, -1e-6])
def test_high_weight_aggregate_throughput_forgery_rejected(delta: float) -> None:
    c = RaplCircuitSpec("branch", 15.0)
    u = RaplUpsSpec("ups", "branch", 100.0)
    h = HostRaplSpec(
        "h",
        "ups",
        100.0,
        100.0,
        100.0,
        10.0,
        1.0,
        100.0,
        10.0,
        0.9999999999999999,
        throughput_weight=2_000_000.0,
    )
    plan = optimize_fleet_rapl_caps([c], [u], [h])
    assert plan.feasible is True
    audit = plan.audit_after
    assert audit.aggregate_effective_throughput == pytest.approx(1_400_000.0, abs=1e-9)

    # Single-host ±1e-6 at weight=2_000_000 rejected (both with specs and spec-free).
    with pytest.raises(GridValueError, match="aggregate_effective_throughput"):
        replace(audit, aggregate_effective_throughput=audit.aggregate_effective_throughput + delta)

    # Multi-host ±1e-6 at weight=2_000_000 per host (~2.8e6 aggregate) also rejected even when
    # specs are stripped (4 * ulp(2.8e6) ~ 1.86e-9 << 1e-6)!
    u2 = RaplUpsSpec("ups", "branch", 200.0)
    h1 = HostRaplSpec(
        "h1", "ups", 100.0, 100.0, 100.0, 10.0, 1.0, 100.0, 10.0, 0.9999999999999999, 2_000_000.0
    )
    h2 = HostRaplSpec(
        "h2", "ups", 100.0, 100.0, 100.0, 10.0, 1.0, 100.0, 10.0, 0.9999999999999999, 2_000_000.0
    )
    multi_plan = optimize_fleet_rapl_caps([c], [u2], [h1, h2])
    assert multi_plan.feasible is True
    multi_audit = multi_plan.audit_after
    with pytest.raises(GridValueError, match="aggregate_effective_throughput"):
        replace(
            multi_audit,
            aggregate_effective_throughput=multi_audit.aggregate_effective_throughput + delta,
        )
    with pytest.raises(GridValueError, match="aggregate_effective_throughput"):
        replace(
            multi_audit,
            hosts=tuple(replace(item, _host_spec=None) for item in multi_audit.hosts),
            ups_units=tuple(replace(item, _ups_spec=None) for item in multi_audit.ups_units),
            circuits=tuple(replace(item, _circuit_spec=None) for item in multi_audit.circuits),
            _specs=None,
            aggregate_effective_throughput=multi_audit.aggregate_effective_throughput + delta,
        )


def _rebuild_audit_from_dict(doc: dict[str, Any]) -> FleetEnvelopeAudit:
    fields: dict[str, Any] = dict(doc)
    fields["hosts"] = tuple(HostEnvelopeStatus(**h) for h in doc["hosts"])
    fields["ups_units"] = tuple(
        UpsEnvelopeStatus(
            **{
                **u,
                "headroom_status": HeadroomStatus(u["headroom_status"]),
                "telemetry_mode": UpsTelemetryMode(u["telemetry_mode"]),
            }
        )
        for u in doc["ups_units"]
    )
    fields["circuits"] = tuple(
        CircuitEnvelopeStatus(
            **{
                **c,
                "headroom_status": HeadroomStatus(c["headroom_status"]),
            }
        )
        for c in doc["circuits"]
    )
    fields["violations"] = tuple(
        RaplViolation(**{**v, "kind": RaplViolationKind(v["kind"])}) for v in doc["violations"]
    )
    fields["warnings"] = tuple(doc["warnings"])
    return FleetEnvelopeAudit(**fields)


@pytest.mark.parametrize(
    ("x", "y", "expect_valid"),
    [
        (70.0, 80.0, True),
        (70.000001, 80.0, False),
        (70.000001, 80.000001, False),
        (70.0, 80.000001, False),
        (69.999999, 80.0, False),
        (70.0, 79.999999, False),
    ],
)
def test_public_field_reconstruction_and_coordinated_forgery_rejected(
    x: float,
    y: float,
    expect_valid: bool,
) -> None:
    circuits = [RaplCircuitSpec("branch", 15.0)]
    ups_units = [RaplUpsSpec("ups", "branch", 100.0)]
    hosts = [
        HostRaplSpec("h", "ups", 100.0, 100.0, 100.0, 10.0, 1.0, 100.0, 10.0, 0.9999999999999999)
    ]
    plan = optimize_fleet_rapl_caps(circuits, ups_units, hosts)
    doc = loads_strict_json(dumps_strict_json(plan.to_dict()))

    # Reconstructing BOTH audit_before, audit_after, and recommendations from public to_dict()
    # fields preserves plan._specs and round-trips cleanly for unmodified caps (70, 80).
    rebuilt = replace(
        plan,
        audit_before=_rebuild_audit_from_dict(doc["audit_before"]),
        audit_after=_rebuild_audit_from_dict(doc["audit_after"]),
        recommendations=tuple(HostRaplRecommendation(**r) for r in doc["recommendations"]),
    )
    assert rebuilt.to_dict() == doc

    if expect_valid:
        row = replace(rebuilt.audit_after.hosts[0], pl1_w=x, pl2_w=y)
        after = replace(rebuilt.audit_after, hosts=(row,))
        rec = replace(
            rebuilt.recommendations[0],
            recommended_pl1_w=x,
            recommended_pl2_w=y,
            pl1_reduction_w=100.0 - x,
            pl2_reduction_w=100.0 - y,
        )
        unchanged = replace(rebuilt, audit_after=after, recommendations=(rec,))
        result = loads_strict_json(dumps_strict_json(unchanged.to_dict()))
        r0 = result["recommendations"][0]
        fresh = evaluate_fleet_rapl_envelope(
            circuits,
            ups_units,
            hosts,
            caps={r0["host_id"]: (r0["recommended_pl1_w"], r0["recommended_pl2_w"])},
        )
        assert result["feasible"] == fresh.feasible is True
    else:
        with pytest.raises(GridValueError):
            row = replace(rebuilt.audit_after.hosts[0], pl1_w=x, pl2_w=y)
            after = replace(rebuilt.audit_after, hosts=(row,))
            rec = replace(
                rebuilt.recommendations[0],
                recommended_pl1_w=x,
                recommended_pl2_w=y,
                pl1_reduction_w=100.0 - x,
                pl2_reduction_w=100.0 - y,
            )
            replace(rebuilt, audit_after=after, recommendations=(rec,))


def test_spec_strip_and_nonlinear_vf_eff_rejected() -> None:
    # Realistic non-linear vf_exponent=0.45 and psu_efficiency=0.88 (UPS-limited, non-thermal).
    circuits = [RaplCircuitSpec("branch", 15.0)]
    ups_units = [RaplUpsSpec("ups", "branch", 150.0)]
    hosts = [HostRaplSpec("h", "ups", 200.0, 150.0, 180.0, 20.0, 0.88, 200.0, 20.0, 0.45)]
    plan = optimize_fleet_rapl_caps(circuits, ups_units, hosts)
    assert plan.feasible is True
    doc = loads_strict_json(dumps_strict_json(plan.to_dict()))
    rebuilt_before = _rebuild_audit_from_dict(doc["audit_before"])
    rebuilt_after = _rebuild_audit_from_dict(doc["audit_after"])
    rebuilt_recs = tuple(HostRaplRecommendation(**r) for r in doc["recommendations"])
    rebuilt_comp = FleetComparison(**doc["comparison"])

    # 1) Public-field reconstruction via replace(plan, ...) succeeds for unmodified plan.
    rebuilt_plan = replace(
        plan,
        audit_before=rebuilt_before,
        audit_after=rebuilt_after,
        recommendations=rebuilt_recs,
        comparison=rebuilt_comp,
    )
    assert rebuilt_plan.to_dict() == doc

    # 2) Coordinated +1 uW PL1/PL2 forgery on rebuilt non-linear plan is rejected.
    h0 = rebuilt_plan.audit_after.hosts[0]
    r0 = rebuilt_plan.recommendations[0]
    for d1, d2 in ((1e-6, 0.0), (0.0, 1e-6), (1e-6, 1e-6)):
        x = round(h0.pl1_w + d1, 6)
        y = round(h0.pl2_w + d2, 6)
        with pytest.raises(GridValueError):
            row = replace(h0, pl1_w=x, pl2_w=y)
            after = replace(rebuilt_plan.audit_after, hosts=(row,))
            rec = replace(
                r0,
                recommended_pl1_w=x,
                recommended_pl2_w=y,
                pl1_reduction_w=round(r0.uncapped_pl1_w - x, 6),
                pl2_reduction_w=round(r0.uncapped_pl2_w - y, 6),
            )
            replace(rebuilt_plan, audit_after=after, recommendations=(rec,))

    # 3) Stripping _specs=None on plan AND both audits is rejected immediately.
    with pytest.raises(GridValueError, match="fleet specs are required"):
        replace(rebuilt_plan, _specs=None)

    # 4) Constructing RaplEnvelopePlan directly from spec-free audits is rejected immediately.
    with pytest.raises(GridValueError, match="fleet specs are required"):
        RaplEnvelopePlan(
            feasible=doc["feasible"],
            status=RaplPlanStatus(doc["status"]),
            recommendations=rebuilt_recs,
            audit_before=rebuilt_before,
            audit_after=rebuilt_after,
            violations=(),
            comparison=rebuilt_comp,
            warnings=tuple(doc["warnings"]),
        )

    # 5) Constructing RaplEnvelopePlan directly from real spec-attached audits succeeds and
    # inherits _specs automatically.
    direct_real = RaplEnvelopePlan(
        feasible=plan.feasible,
        status=plan.status,
        recommendations=plan.recommendations,
        audit_before=plan.audit_before,
        audit_after=plan.audit_after,
        violations=plan.violations,
        comparison=plan.comparison,
        warnings=plan.warnings,
    )
    assert direct_real == plan
    assert direct_real._specs == plan._specs

    # 6) Substituting capped audit_after as audit_before or swapping to another fleet's specs
    # or malformed _specs tuple are all rejected.
    with pytest.raises(GridValueError, match="uncapped HostRaplSpec"):
        replace(plan, audit_before=plan.audit_after)
    other_plan = optimize_fleet_rapl_caps(
        circuits,
        [RaplUpsSpec("ups", "branch", 200.0)],
        [HostRaplSpec("h", "ups", 200.0, 150.0, 180.0, 20.0, 0.88, 200.0, 20.0, 0.45)],
    )
    with pytest.raises(GridValueError, match="plan fleet specs conflict"):
        replace(
            plan,
            audit_before=other_plan.audit_before,
            audit_after=other_plan.audit_after,
            recommendations=other_plan.recommendations,
            comparison=other_plan.comparison,
        )
    with pytest.raises(GridValueError, match="_specs must be a 3-tuple"):
        replace(plan, _specs=("bad",))  # type: ignore[arg-type]


def test_sub_microwatt_audit_before_swap_rejected_and_roundtrip_consistent() -> None:
    circuits = [RaplCircuitSpec("branch", 15.0)]
    ups_units = [RaplUpsSpec("ups", "branch", 100.0)]

    # 1) Electrical sub-uW breach: true audit_before exceeds UPS continuous (80 W) and surge (90 W)
    # by 0.9 uW; genuine to_dict() roundtrips cleanly while forged (70.0, 80.0) swap is rejected.
    h_elec = HostRaplSpec(
        "h",
        "ups",
        70.0,
        70.0000009,
        80.0000009,
        10.0,
        1.0,
        cooler_dissipation_w=100.0,
        min_pl1_w=10.0,
    )
    plan_elec = optimize_fleet_rapl_caps(circuits, ups_units, [h_elec])
    assert plan_elec.feasible is True
    assert plan_elec.audit_before.feasible is False
    elec_kinds = {v.kind for v in plan_elec.audit_before.violations}
    assert RaplViolationKind.UPS_CONTINUOUS_CEILING in elec_kinds
    assert RaplViolationKind.UPS_SURGE_CEILING in elec_kinds

    doc_elec = loads_strict_json(dumps_strict_json(plan_elec.to_dict()))
    rebuilt_elec = replace(
        plan_elec,
        audit_before=_rebuild_audit_from_dict(doc_elec["audit_before"]),
        audit_after=_rebuild_audit_from_dict(doc_elec["audit_after"]),
        recommendations=tuple(HostRaplRecommendation(**r) for r in doc_elec["recommendations"]),
        comparison=FleetComparison(**doc_elec["comparison"]),
    )
    assert rebuilt_elec.to_dict() == doc_elec

    forged_before_elec = _rebuild_audit_from_dict(doc_elec["audit_after"])
    forged_comp_elec = replace(
        rebuilt_elec.comparison,
        uncapped_fleet_feasible=True,
        uncapped_electrically_safe_hosts=1,
        uncapped_fully_safe_hosts=1,
        host_capacity_gain_vs_uncapped_safe=0,
        steady_wall_delta_w=0.0,
        surge_wall_delta_w=0.0,
    )
    # Lossless perf_fraction < 1.0 rejects forging uncapped_pl1_w == recommended_pl1_w immediately;
    # even if perf_fraction and effective_throughput are also forged to 1.0, RaplEnvelopePlan
    # rejects the audit_before swap against plan specs.
    with pytest.raises(GridValueError, match=r"perf_fraction must be 1\.0"):
        replace(
            rebuilt_elec.recommendations[0],
            uncapped_pl1_w=70.0,
            uncapped_pl2_w=80.0,
            pl1_reduction_w=0.0,
            pl2_reduction_w=0.0,
        )
    forged_rec_elec = replace(
        rebuilt_elec.recommendations[0],
        uncapped_pl1_w=70.0,
        uncapped_pl2_w=80.0,
        perf_fraction=1.0,
        effective_throughput=1.0,
        pl1_reduction_w=0.0,
        pl2_reduction_w=0.0,
    )
    with pytest.raises(GridValueError):
        replace(
            rebuilt_elec,
            audit_before=forged_before_elec,
            comparison=forged_comp_elec,
            recommendations=(forged_rec_elec,),
        )

    # 2) Thermal sub-uW breach: true audit_before has thermal_throttled=True, feasible=False;
    # genuine to_dict() roundtrips cleanly (including sub-half-uW cases), while forged (70.0, 70.0)
    # swap is rejected.
    for uncapped_w, cooler_w in (
        (70.0000009, 70.0),
        (70.0000004, 70.0),
        (70.0000009, 70.0000004),
    ):
        h_therm = HostRaplSpec(
            "h",
            "ups",
            70.0,
            uncapped_w,
            uncapped_w,
            10.0,
            1.0,
            cooler_dissipation_w=cooler_w,
            min_pl1_w=10.0,
        )
        plan_therm = optimize_fleet_rapl_caps(circuits, ups_units, [h_therm])
        assert plan_therm.feasible is True
        assert plan_therm.audit_before.feasible is False
        assert plan_therm.audit_before.hosts[0].thermal_throttled is True
        doc_therm = loads_strict_json(dumps_strict_json(plan_therm.to_dict()))
        rebuilt_therm = replace(
            plan_therm,
            audit_before=_rebuild_audit_from_dict(doc_therm["audit_before"]),
            audit_after=_rebuild_audit_from_dict(doc_therm["audit_after"]),
            recommendations=tuple(
                HostRaplRecommendation(**r) for r in doc_therm["recommendations"]
            ),
            comparison=FleetComparison(**doc_therm["comparison"]),
        )
        assert rebuilt_therm.to_dict() == doc_therm

        forged_before_therm = _rebuild_audit_from_dict(doc_therm["audit_after"])
        forged_comp_therm = replace(
            rebuilt_therm.comparison,
            uncapped_fleet_feasible=True,
            uncapped_electrically_safe_hosts=1,
            uncapped_fully_safe_hosts=1,
            host_capacity_gain_vs_uncapped_safe=0,
            steady_wall_delta_w=0.0,
            surge_wall_delta_w=0.0,
        )
        with pytest.raises(GridValueError, match=r"perf_fraction must be 1\.0"):
            replace(
                rebuilt_therm.recommendations[0],
                uncapped_pl1_w=rebuilt_therm.audit_after.hosts[0].pl1_w,
                uncapped_pl2_w=rebuilt_therm.audit_after.hosts[0].pl2_w,
                pl1_reduction_w=0.0,
                pl2_reduction_w=0.0,
            )
        forged_rec_therm = replace(
            rebuilt_therm.recommendations[0],
            uncapped_pl1_w=rebuilt_therm.audit_after.hosts[0].pl1_w,
            uncapped_pl2_w=rebuilt_therm.audit_after.hosts[0].pl2_w,
            perf_fraction=1.0,
            effective_throughput=1.0,
            pl1_reduction_w=0.0,
            pl2_reduction_w=0.0,
        )
        with pytest.raises(GridValueError):
            replace(
                rebuilt_therm,
                audit_before=forged_before_therm,
                comparison=forged_comp_therm,
                recommendations=(forged_rec_therm,),
            )


def test_infeasible_min_pl1_flip_to_optimal_and_status_forgeries_rejected() -> None:
    circuits = [RaplCircuitSpec("branch", 15.0)]
    ups_100 = [RaplUpsSpec("ups", "branch", 100.0)]  # 80 W cont, 90 W surge

    # 1) Electrical min_pl1_w=70.0000009 (and default 0.40 * rated_tdp_w = 70.0000009):
    # optimizer returns INFEASIBLE, and flipping to feasible=True / OPTIMAL at (70.0, 70.0)
    # is rejected whether specs are attached or stripped from audits/recommendations.
    cases = [
        (
            ups_100,
            HostRaplSpec(
                "h",
                "ups",
                70.0,
                100.0,
                100.0,
                10.0,
                1.0,
                cooler_dissipation_w=100.0,
                min_pl1_w=70.0000009,
            ),
        ),
        (
            ups_100,
            HostRaplSpec(
                "h",
                "ups",
                175.00000225,
                100.0,
                100.0,
                10.0,
                1.0,
                cooler_dissipation_w=100.0,
                min_pl1_w=None,
            ),
        ),
        (
            [RaplUpsSpec("ups", "branch", 500.0)],
            HostRaplSpec(
                "h",
                "ups",
                70.0,
                100.0,
                100.0,
                10.0,
                1.0,
                cooler_dissipation_w=70.0,
                min_pl1_w=70.0000009,
            ),
        ),
    ]
    for ups_case, host_case in cases:
        plan = optimize_fleet_rapl_caps(circuits, ups_case, [host_case])
        assert plan.feasible is False
        assert plan.status == RaplPlanStatus.INFEASIBLE
        doc = loads_strict_json(dumps_strict_json(plan.to_dict()))
        rebuilt = replace(
            plan,
            audit_before=_rebuild_audit_from_dict(doc["audit_before"]),
            audit_after=_rebuild_audit_from_dict(doc["audit_after"]),
            comparison=FleetComparison(**doc["comparison"]),
        )
        assert rebuilt.to_dict() == doc

        # Spec-attached recommendation below effective_min_pl1_w fails immediately.
        with pytest.raises(GridValueError, match="effective_min_pl1_w"):
            HostRaplRecommendation(
                host_id="h",
                ups_id="ups",
                circuit_id="branch",
                uncapped_pl1_w=100.0,
                uncapped_pl2_w=100.0,
                recommended_pl1_w=70.0,
                recommended_pl2_w=70.0,
                steady_wall_w=80.0,
                surge_wall_w=80.0,
                perf_fraction=host_case.perf_fraction(70.0),
                effective_throughput=host_case.effective_throughput(70.0),
                pl1_reduction_w=30.0,
                pl2_reduction_w=30.0,
                thermal_throttled=False,
                _host_spec=host_case,
            )

        forged_after = evaluate_fleet_rapl_envelope(
            circuits, ups_case, [host_case], caps={"h": (70.0, 70.0)}
        )
        assert forged_after.feasible is True
        forged_rec = HostRaplRecommendation(
            host_id="h",
            ups_id="ups",
            circuit_id="branch",
            uncapped_pl1_w=100.0,
            uncapped_pl2_w=100.0,
            recommended_pl1_w=70.0,
            recommended_pl2_w=70.0,
            steady_wall_w=80.0,
            surge_wall_w=80.0,
            perf_fraction=host_case.perf_fraction(70.0),
            effective_throughput=host_case.effective_throughput(70.0),
            pl1_reduction_w=30.0,
            pl2_reduction_w=30.0,
            thermal_throttled=False,
        )
        forged_comp = replace(
            plan.comparison,
            capped_simultaneous_hosts=1,
            capped_aggregate_effective_throughput=forged_after.aggregate_effective_throughput,
            throughput_gain_vs_uncapped_safe=forged_after.aggregate_effective_throughput
            - plan.comparison.uncapped_electrically_safe_throughput,
            host_capacity_gain_vs_uncapped_safe=1
            - plan.comparison.uncapped_electrically_safe_hosts,
            steady_wall_delta_w=-30.0,
            surge_wall_delta_w=-30.0,
        )
        with pytest.raises(GridValueError):
            replace(
                plan,
                feasible=True,
                status=RaplPlanStatus.OPTIMAL,
                audit_after=forged_after,
                recommendations=(forged_rec,),
                violations=(),
                comparison=forged_comp,
            )
        forged_after_doc = loads_strict_json(dumps_strict_json(forged_after.to_dict()))
        with pytest.raises(GridValueError):
            replace(
                rebuilt,
                feasible=True,
                status=RaplPlanStatus.OPTIMAL,
                audit_after=_rebuild_audit_from_dict(forged_after_doc),
                recommendations=(
                    replace(
                        forged_rec,
                        perf_fraction=round(forged_rec.perf_fraction, 6),
                        effective_throughput=round(forged_rec.effective_throughput, 6),
                    ),
                ),
                violations=(),
                comparison=replace(
                    forged_comp,
                    capped_aggregate_effective_throughput=round(
                        forged_after.aggregate_effective_throughput, 6
                    ),
                    throughput_gain_vs_uncapped_safe=round(
                        forged_after.aggregate_effective_throughput
                        - plan.comparison.uncapped_electrically_safe_throughput,
                        6,
                    ),
                ),
            )

        # Infeasible plan cannot substitute a partially-capped infeasible audit_after.
        partial_after = evaluate_fleet_rapl_envelope(
            circuits, ups_case, [host_case], caps={"h": (90.0, 90.0)}
        )
        assert partial_after.feasible is False
        with pytest.raises(GridValueError):
            replace(
                plan,
                audit_after=partial_after,
                violations=partial_after.violations,
                comparison=replace(
                    plan.comparison, steady_wall_delta_w=-10.0, surge_wall_delta_w=-10.0
                ),
            )

    # 2) Reverse flip: feasible fleet cannot be downgraded to INFEASIBLE, and UNKNOWN_TELEMETRY
    # fleet cannot be reclassified as INFEASIBLE.
    h_ok = HostRaplSpec(
        "h", "ups", 100.0, 100.0, 100.0, 10.0, 1.0, cooler_dissipation_w=100.0, min_pl1_w=10.0
    )
    ok_plan = optimize_fleet_rapl_caps(circuits, ups_100, [h_ok])
    assert ok_plan.feasible is True
    with pytest.raises(GridValueError):
        replace(
            ok_plan,
            feasible=False,
            status=RaplPlanStatus.INFEASIBLE,
            recommendations=(),
            audit_after=ok_plan.audit_before,
            violations=ok_plan.audit_before.violations,
            comparison=replace(
                ok_plan.comparison,
                capped_simultaneous_hosts=0,
                capped_aggregate_effective_throughput=0.0,
                throughput_gain_vs_uncapped_safe=0.0,
                host_capacity_gain_vs_uncapped_safe=0,
                steady_wall_delta_w=0.0,
                surge_wall_delta_w=0.0,
            ),
        )
    blind_plan = optimize_fleet_rapl_caps(
        circuits,
        [RaplUpsSpec("ups", "branch", telemetry_mode=UpsTelemetryMode.UNINSTRUMENTED)],
        [h_ok],
    )
    assert blind_plan.status == RaplPlanStatus.UNKNOWN_TELEMETRY
    with pytest.raises(GridValueError):
        replace(blind_plan, status=RaplPlanStatus.INFEASIBLE)


def test_contradictory_fleet_comparison_recomputed_and_rejected() -> None:
    circuits = [RaplCircuitSpec("branch", 15.0)]
    ups_units = [RaplUpsSpec("ups", "branch", 100.0)]
    hosts = [
        HostRaplSpec(
            "h",
            "ups",
            100.0,
            100.0,
            100.0,
            10.0,
            1.0,
            cooler_dissipation_w=100.0,
            min_pl1_w=10.0,
        )
    ]
    plan = optimize_fleet_rapl_caps(circuits, ups_units, hosts)
    assert plan.feasible is True
    assert plan.audit_before.feasible is False
    assert plan.comparison.uncapped_fleet_feasible is False
    assert plan.comparison.uncapped_electrically_safe_hosts == 0
    assert plan.comparison.uncapped_fully_safe_hosts == 0

    # Forging uncapped_electrically_safe_hosts=1, uncapped_fully_safe_hosts=1, gain=0 contradicts
    # the 1-host fleet's true uncapped capacity and must be rejected on both original & rebuilt.
    forged_comp = replace(
        plan.comparison,
        uncapped_electrically_safe_hosts=1,
        uncapped_fully_safe_hosts=1,
        uncapped_electrically_safe_throughput=1.0,
        uncapped_fully_safe_throughput=1.0,
        host_capacity_gain_vs_uncapped_safe=0,
        throughput_gain_vs_uncapped_safe=plan.comparison.capped_aggregate_effective_throughput
        - 1.0,
    )
    with pytest.raises(GridValueError, match="comparison conflicts"):
        replace(plan, comparison=forged_comp)

    doc = loads_strict_json(dumps_strict_json(plan.to_dict()))
    rebuilt = replace(
        plan,
        audit_before=_rebuild_audit_from_dict(doc["audit_before"]),
        audit_after=_rebuild_audit_from_dict(doc["audit_after"]),
        recommendations=tuple(HostRaplRecommendation(**r) for r in doc["recommendations"]),
        comparison=FleetComparison(**doc["comparison"]),
    )
    with pytest.raises(GridValueError, match="comparison conflicts"):
        replace(
            rebuilt,
            comparison=replace(
                rebuilt.comparison,
                uncapped_electrically_safe_hosts=1,
                uncapped_fully_safe_hosts=1,
                uncapped_electrically_safe_throughput=1.0,
                uncapped_fully_safe_throughput=1.0,
                host_capacity_gain_vs_uncapped_safe=0,
                throughput_gain_vs_uncapped_safe=round(
                    rebuilt.comparison.capped_aggregate_effective_throughput - 1.0, 6
                ),
            ),
        )

    # Subtle 1e-6 mutations on any float comparison metric are rejected on both original & rebuilt.
    for field_name in (
        "uncapped_electrically_safe_throughput",
        "uncapped_fully_safe_throughput",
        "uncapped_total_nominal_throughput",
        "capped_aggregate_effective_throughput",
        "throughput_gain_vs_uncapped_safe",
        "steady_wall_delta_w",
        "surge_wall_delta_w",
    ):
        for target_plan in (plan, rebuilt):
            cur_val = getattr(target_plan.comparison, field_name)
            assert isinstance(cur_val, float)
            with pytest.raises(GridValueError, match="comparison conflicts"):
                replace(
                    target_plan,
                    comparison=replace(target_plan.comparison, **{field_name: cur_val + 1e-6}),
                )

    # Standalone FleetComparison rejects structurally contradictory host counts.
    with pytest.raises(GridValueError):
        replace(plan.comparison, uncapped_electrically_safe_hosts=2)
    with pytest.raises(GridValueError):
        replace(plan.comparison, uncapped_fully_safe_hosts=1)
    with pytest.raises(GridValueError):
        replace(plan.comparison, capped_simultaneous_hosts=2)
    with pytest.raises(GridValueError):
        replace(plan.comparison, uncapped_fleet_feasible=True)


def test_immutable_containers_and_exact_element_types_enforced() -> None:
    class _TupleSub(tuple):  # type: ignore[type-arg]
        pass

    class _StrSub(str):
        pass

    class _IntSub(int):
        pass

    class _FloatSub(float):
        pass

    class _HostStatusSub(HostEnvelopeStatus):
        pass

    class _UpsStatusSub(UpsEnvelopeStatus):
        pass

    class _CircuitStatusSub(CircuitEnvelopeStatus):
        pass

    class _ViolationSub(RaplViolation):
        pass

    class _RecSub(HostRaplRecommendation):
        pass

    class _AuditSub(FleetEnvelopeAudit):
        pass

    class _CompSub(FleetComparison):
        pass

    class _CircuitSpecSub(RaplCircuitSpec):
        pass

    class _UpsSpecSub(RaplUpsSpec):
        pass

    class _HostSpecSub(HostRaplSpec):
        pass

    c = RaplCircuitSpec("branch", 15.0)
    u = RaplUpsSpec("ups", "branch", 100.0)
    h = HostRaplSpec(
        "h",
        "ups",
        100.0,
        100.0,
        100.0,
        10.0,
        1.0,
        cooler_dissipation_w=100.0,
        min_pl1_w=10.0,
    )
    plan = optimize_fleet_rapl_caps([c], [u], [h])
    audit = plan.audit_after

    # Non-tuple containers (list, bytearray, dict, set, tuple subclass) rejected on frozen types.
    for bad_seq in (
        list(audit.hosts),
        _TupleSub(audit.hosts),
        bytearray(b"x"),
        {"h": audit.hosts[0]},
        set(audit.hosts),
    ):
        with pytest.raises(GridValueError, match="exact tuple"):
            replace(audit, hosts=bad_seq)  # type: ignore[arg-type]
    with pytest.raises(GridValueError, match="exact tuple"):
        replace(audit, ups_units=list(audit.ups_units))  # type: ignore[arg-type]
    with pytest.raises(GridValueError, match="exact tuple"):
        replace(audit, circuits=list(audit.circuits))  # type: ignore[arg-type]
    with pytest.raises(GridValueError, match="exact tuple"):
        replace(audit, violations=[])  # type: ignore[arg-type]
    with pytest.raises(GridValueError, match="exact tuple"):
        replace(audit, warnings=[])  # type: ignore[arg-type]
    with pytest.raises(GridValueError, match="exact tuple"):
        replace(audit, warnings=_TupleSub(("ok",)))
    with pytest.raises(GridValueError, match="exact tuple"):
        replace(plan, recommendations=list(plan.recommendations))  # type: ignore[arg-type]
    with pytest.raises(GridValueError, match="exact tuple"):
        replace(plan, recommendations=_TupleSub(plan.recommendations))
    with pytest.raises(GridValueError, match="exact tuple"):
        replace(plan, violations=[])  # type: ignore[arg-type]
    with pytest.raises(GridValueError, match="exact tuple"):
        replace(plan, warnings=["msg"])  # type: ignore[arg-type]
    with pytest.raises(GridValueError, match="_specs must be a 3-tuple"):
        replace(plan, _specs=_TupleSub(plan._specs))  # type: ignore[arg-type]
    assert plan._specs is not None
    with pytest.raises(GridValueError, match="exact tuple"):
        replace(plan, _specs=(_TupleSub(plan._specs[0]), plan._specs[1], plan._specs[2]))
    with pytest.raises(GridValueError, match="exact tuple"):
        RaplFleetSpec("f", [c], (u,), (h,))  # type: ignore[arg-type]
    with pytest.raises(GridValueError, match="exact tuple"):
        RaplFleetSpec("f", _TupleSub((c,)), (u,), (h,))

    # Subclasses of primitives and frozen dataclasses rejected everywhere.
    with pytest.raises(GridValueError):
        RaplCircuitSpec(_StrSub("branch"), 15.0)
    with pytest.raises(GridValueError):
        RaplCircuitSpec("branch", _FloatSub(15.0))
    with pytest.raises(GridValueError):
        RaplCircuitSpec("branch", _IntSub(15))
    with pytest.raises(GridValueError):
        replace(audit, warnings=(_StrSub("warn"),))
    with pytest.raises(GridValueError):
        replace(plan, warnings=(_StrSub("warn"),))

    sub_host = _HostStatusSub(
        **{k: getattr(audit.hosts[0], k) for k in HostEnvelopeStatus.__slots__}
    )
    sub_ups = _UpsStatusSub(
        **{k: getattr(audit.ups_units[0], k) for k in UpsEnvelopeStatus.__slots__}
    )
    sub_circ = _CircuitStatusSub(
        **{k: getattr(audit.circuits[0], k) for k in CircuitEnvelopeStatus.__slots__}
    )
    sub_viol = _ViolationSub(
        **{k: getattr(plan.audit_before.violations[0], k) for k in RaplViolation.__slots__}
    )
    sub_rec = _RecSub(
        **{k: getattr(plan.recommendations[0], k) for k in HostRaplRecommendation.__slots__}
    )
    sub_audit = _AuditSub(**{k: getattr(audit, k) for k in FleetEnvelopeAudit.__slots__})
    sub_comp = _CompSub(**{k: getattr(plan.comparison, k) for k in FleetComparison.__slots__})
    sub_c = _CircuitSpecSub(**{k: getattr(c, k) for k in RaplCircuitSpec.__slots__})
    sub_u = _UpsSpecSub(**{k: getattr(u, k) for k in RaplUpsSpec.__slots__})
    sub_h = _HostSpecSub(**{k: getattr(h, k) for k in HostRaplSpec.__slots__})

    with pytest.raises(GridValueError):
        replace(audit, hosts=(sub_host,))
    with pytest.raises(GridValueError):
        replace(audit, ups_units=(sub_ups,))
    with pytest.raises(GridValueError):
        replace(audit, circuits=(sub_circ,))
    with pytest.raises(GridValueError):
        replace(plan.audit_before, violations=(sub_viol, *plan.audit_before.violations[1:]))
    with pytest.raises(GridValueError):
        replace(plan, recommendations=(sub_rec,))
    with pytest.raises(GridValueError):
        replace(plan, audit_after=sub_audit)
    with pytest.raises(GridValueError):
        replace(plan, comparison=sub_comp)
    with pytest.raises(GridValueError):
        evaluate_fleet_rapl_envelope([sub_c], [u], [h])
    with pytest.raises(GridValueError):
        evaluate_fleet_rapl_envelope([c], [sub_u], [h])
    with pytest.raises(GridValueError):
        evaluate_fleet_rapl_envelope([c], [u], [sub_h])


@pytest.mark.parametrize("optimize", [False, True])
def test_microwatt_forgery_and_sibling_tolerances_rejected_in_normal_and_dash_o(
    optimize: bool,
) -> None:
    # Verify in a subprocess under both `python3 -B` and `python3 -B -O` that all ±1 uW
    # recommendation, reduction, headroom, aggregate-power, throughput, sub-uW audit_before swap,
    # min_pl1_w infeasibility-flip, comparison, and container forgeries raise GridValueError
    # (never relying on bare assert statements).
    script = """
from dataclasses import replace
import json
import grid.rapl_envelope as g

c = g.RaplCircuitSpec("branch", 15.0)
u = g.RaplUpsSpec("ups", "branch", 100.0)
h = g.HostRaplSpec("h", "ups", 100.0, 100.0, 100.0, 10.0, 1.0, 100.0, 10.0, 0.9999999999999999)
plan = g.optimize_fleet_rapl_caps([c], [u], [h])
if not plan.feasible:
    raise SystemExit("expected feasible plan")
rec = plan.recommendations[0]
audit = plan.audit_after

def must_reject(fn, label):
    try:
        fn()
    except g.GridValueError:
        return
    raise SystemExit(f"FORGERY NOT REJECTED: {label}")

# Recommended PL1/PL2 ±1 uW (with and without matching reduction adjustment).
must_reject(lambda: replace(rec, recommended_pl1_w=70.000001), "pl1 +1uW alone")
must_reject(lambda: replace(rec, recommended_pl1_w=69.999999), "pl1 -1uW alone")
must_reject(lambda: replace(rec, recommended_pl2_w=80.000001), "pl2 +1uW alone")
must_reject(lambda: replace(rec, recommended_pl2_w=79.999999), "pl2 -1uW alone")
for label, kw in (
    ("pl1 +1uW matching", {"recommended_pl1_w": 70.000001, "pl1_reduction_w": 29.999999}),
    ("pl1 -1uW matching", {"recommended_pl1_w": 69.999999, "pl1_reduction_w": 30.000001}),
    ("pl2 +1uW matching", {"recommended_pl2_w": 80.000001, "pl2_reduction_w": 19.999999}),
    ("pl2 -1uW matching", {"recommended_pl2_w": 79.999999, "pl2_reduction_w": 20.000001}),
):
    must_reject(lambda kw=kw: replace(plan, recommendations=(replace(rec, **kw),)), label)

# Coordinated replace: host cap + audit_after + recommendation + reduction together.
for cap, red, delta in (
    ("pl1_w", "pl1_reduction_w", 1e-6),
    ("pl1_w", "pl1_reduction_w", -1e-6),
    ("pl2_w", "pl2_reduction_w", 1e-6),
    ("pl2_w", "pl2_reduction_w", -1e-6),
):
    def _coord(cap=cap, red=red, delta=delta):
        st = plan.audit_after.hosts[0]
        val = getattr(st, cap) + delta
        row = replace(st, **{cap: val})
        aud = replace(plan.audit_after, hosts=(row,))
        r_mod = replace(rec, **{"recommended_" + cap: val, red: 100.0 - val})
        return replace(plan, audit_after=aud, recommendations=(r_mod,))
    must_reject(_coord, f"coordinated {cap} {delta:+.0e}")

# High-weight (2_000_000) aggregate_effective_throughput ±1e-6 forgery.
h_big = g.HostRaplSpec(
    "h", "ups", 100.0, 100.0, 100.0, 10.0, 1.0, 100.0, 10.0, 0.9999999999999999, 2_000_000.0
)
plan_big = g.optimize_fleet_rapl_caps([c], [u], [h_big])
audit_big = plan_big.audit_after
for delta in (1e-6, -1e-6):
    must_reject(
        lambda d=delta: replace(
            audit_big,
            aggregate_effective_throughput=audit_big.aggregate_effective_throughput + d,
        ),
        f"high-weight aggregate_effective_throughput {delta:+.0e}",
    )

# Current/uncapped PL1 & PL2 ±1 uW and reduction ±1 uW.
h_wide = g.HostRaplSpec("h", "ups", 100.0, 100.0, 120.0, 10.0, 1.0, 100.0, 10.0, 0.9999999999999999)
plan_wide = g.optimize_fleet_rapl_caps([c], [u], [h_wide])
rec_wide = plan_wide.recommendations[0]
must_reject(lambda: replace(rec_wide, uncapped_pl1_w=100.000001), "uncapped_pl1 +1uW alone")
must_reject(lambda: replace(rec_wide, uncapped_pl1_w=99.999999), "uncapped_pl1 -1uW alone")
must_reject(lambda: replace(rec_wide, uncapped_pl2_w=120.000001), "uncapped_pl2 +1uW alone")
must_reject(lambda: replace(rec_wide, uncapped_pl2_w=119.999999), "uncapped_pl2 -1uW alone")
for label, kw in (
    ("uncapped_pl1 +1uW matching", {"uncapped_pl1_w": 100.000001, "pl1_reduction_w": 30.000001}),
    ("uncapped_pl1 -1uW matching", {"uncapped_pl1_w": 99.999999, "pl1_reduction_w": 29.999999}),
    ("uncapped_pl2 +1uW matching", {"uncapped_pl2_w": 120.000001, "pl2_reduction_w": 40.000001}),
    ("uncapped_pl2 -1uW matching", {"uncapped_pl2_w": 119.999999, "pl2_reduction_w": 39.999999}),
):
    must_reject(lambda kw=kw: replace(plan_wide, recommendations=(replace(rec_wide, **kw),)), label)
must_reject(lambda: replace(rec, pl1_reduction_w=30.000001), "pl1_reduction +1uW")
must_reject(lambda: replace(rec, pl1_reduction_w=29.999999), "pl1_reduction -1uW")
must_reject(lambda: replace(rec, pl2_reduction_w=20.000001), "pl2_reduction +1uW")
must_reject(lambda: replace(rec, pl2_reduction_w=19.999999), "pl2_reduction -1uW")

# Sibling ±1 uW / ±1e-6 checks on plan recommendations, audit totals, headrooms, and throughput.
must_reject(
    lambda: replace(plan, recommendations=(replace(rec, steady_wall_w=rec.steady_wall_w + 1e-6),)),
    "rec steady_wall_w +1uW",
)
must_reject(
    lambda: replace(plan, recommendations=(replace(rec, surge_wall_w=rec.surge_wall_w + 1e-6),)),
    "rec surge_wall_w +1uW",
)
must_reject(
    lambda: replace(plan, recommendations=(replace(rec, perf_fraction=rec.perf_fraction + 1e-6),)),
    "rec perf_fraction +1e-6",
)
must_reject(
    lambda: replace(
        plan,
        recommendations=(replace(rec, effective_throughput=rec.effective_throughput + 1e-6),),
    ),
    "rec effective_throughput +1e-6",
)
must_reject(
    lambda: replace(audit, hosts=(replace(audit.hosts[0], steady_wall_w=80.000001),)),
    "audit host steady_wall_w +1uW above UPS",
)
must_reject(
    lambda: replace(audit, hosts=(replace(audit.hosts[0], surge_wall_w=90.000001),)),
    "audit host surge_wall_w +1uW above UPS",
)
must_reject(
    lambda: replace(audit.ups_units[0], continuous_headroom_w=1e-6),
    "ups continuous_headroom_w +1uW",
)
must_reject(
    lambda: replace(audit.ups_units[0], surge_headroom_w=1e-6),
    "ups surge_headroom_w +1uW",
)
must_reject(
    lambda: replace(
        audit.circuits[0],
        continuous_headroom_w=audit.circuits[0].continuous_headroom_w + 1e-6,
    ),
    "circuit continuous_headroom_w +1uW",
)
must_reject(
    lambda: replace(audit, total_steady_wall_w=audit.total_steady_wall_w - 1e-6),
    "audit total_steady_wall_w -1uW",
)
must_reject(
    lambda: replace(audit, total_surge_wall_w=audit.total_surge_wall_w - 1e-6),
    "audit total_surge_wall_w -1uW",
)
tp_forged = audit.aggregate_effective_throughput + 1e-6
must_reject(
    lambda: replace(audit, aggregate_effective_throughput=tp_forged),
    "audit aggregate_effective_throughput +1e-6",
)
comp_tp_forged = plan.comparison.capped_aggregate_effective_throughput + 1e-6
must_reject(
    lambda: replace(
        plan,
        comparison=replace(
            plan.comparison,
            capped_aggregate_effective_throughput=comp_tp_forged,
        ),
    ),
    "plan comparison capped_aggregate_effective_throughput +1e-6",
)
must_reject(
    lambda: replace(
        plan,
        comparison=replace(plan.comparison, uncapped_fleet_feasible=not plan.audit_before.feasible),
    ),
    "plan comparison uncapped_fleet_feasible mismatch",
)

# Spec-free public-field reconstruction + coordinated PL1/PL2 forgery + full spec-strip.
def _rebuild_audit(adoc):
    f = dict(adoc)
    f["hosts"] = tuple(g.HostEnvelopeStatus(**item) for item in adoc["hosts"])
    f["ups_units"] = tuple(
        g.UpsEnvelopeStatus(
            **{
                **item,
                "headroom_status": g.HeadroomStatus(item["headroom_status"]),
                "telemetry_mode": g.UpsTelemetryMode(item["telemetry_mode"]),
            }
        )
        for item in adoc["ups_units"]
    )
    f["circuits"] = tuple(
        g.CircuitEnvelopeStatus(
            **{**item, "headroom_status": g.HeadroomStatus(item["headroom_status"])}
        )
        for item in adoc["circuits"]
    )
    f["violations"] = tuple(
        g.RaplViolation(**{**item, "kind": g.RaplViolationKind(item["kind"])})
        for item in adoc["violations"]
    )
    f["warnings"] = tuple(adoc["warnings"])
    return g.FleetEnvelopeAudit(**f)

doc_rebuilt = json.loads(json.dumps(plan.to_dict(), allow_nan=False))
rebuilt_plan = replace(
    plan,
    audit_before=_rebuild_audit(doc_rebuilt["audit_before"]),
    audit_after=_rebuild_audit(doc_rebuilt["audit_after"]),
    recommendations=tuple(g.HostRaplRecommendation(**r) for r in doc_rebuilt["recommendations"]),
)
if rebuilt_plan.to_dict() != doc_rebuilt:
    raise SystemExit("rebuilt plan to_dict mismatch")
for x, y in ((70.000001, 80.0), (70.000001, 80.000001), (70.0, 80.000001)):
    def _rebuilt_forge(x=x, y=y):
        row = replace(rebuilt_plan.audit_after.hosts[0], pl1_w=x, pl2_w=y)
        after = replace(rebuilt_plan.audit_after, hosts=(row,))
        r_mod = replace(
            rebuilt_plan.recommendations[0],
            recommended_pl1_w=x,
            recommended_pl2_w=y,
            pl1_reduction_w=100.0 - x,
            pl2_reduction_w=100.0 - y,
        )
        return replace(rebuilt_plan, audit_after=after, recommendations=(r_mod,))
    must_reject(_rebuilt_forge, f"rebuilt forgery ({x}, {y})")
must_reject(lambda: replace(rebuilt_plan, _specs=None), "full spec-strip")
must_reject(
    lambda: g.RaplEnvelopePlan(
        feasible=doc_rebuilt["feasible"],
        status=g.RaplPlanStatus(doc_rebuilt["status"]),
        recommendations=tuple(
            g.HostRaplRecommendation(**r) for r in doc_rebuilt["recommendations"]
        ),
        audit_before=_rebuild_audit(doc_rebuilt["audit_before"]),
        audit_after=_rebuild_audit(doc_rebuilt["audit_after"]),
        violations=(),
        comparison=g.FleetComparison(**doc_rebuilt["comparison"]),
        warnings=tuple(doc_rebuilt["warnings"]),
    ),
    "direct spec-free RaplEnvelopePlan",
)

# Sub-uW electrical and thermal audit_before swaps rejected + genuine roundtrip succeeds.
for label, h_sub in (
    (
        "electrical",
        g.HostRaplSpec("h", "ups", 70.0, 70.0000009, 80.0000009, 10.0, 1.0, 100.0, 10.0),
    ),
    (
        "thermal",
        g.HostRaplSpec("h", "ups", 70.0, 70.0000009, 70.0000009, 10.0, 1.0, 70.0, 10.0),
    ),
):
    p_sub = g.optimize_fleet_rapl_caps([c], [u], [h_sub])
    d_sub = json.loads(json.dumps(p_sub.to_dict(), allow_nan=False))
    rb_sub = replace(
        p_sub,
        audit_before=_rebuild_audit(d_sub["audit_before"]),
        audit_after=_rebuild_audit(d_sub["audit_after"]),
        recommendations=tuple(g.HostRaplRecommendation(**r) for r in d_sub["recommendations"]),
        comparison=g.FleetComparison(**d_sub["comparison"]),
    )
    if rb_sub.to_dict() != d_sub:
        raise SystemExit(f"sub-uW {label} roundtrip mismatch")
    must_reject(
        lambda rb=rb_sub, d=d_sub: replace(
            rb,
            audit_before=_rebuild_audit(d["audit_after"]),
            comparison=replace(
                rb.comparison,
                uncapped_fleet_feasible=True,
                uncapped_electrically_safe_hosts=1,
                uncapped_fully_safe_hosts=1,
                host_capacity_gain_vs_uncapped_safe=0,
                steady_wall_delta_w=0.0,
                surge_wall_delta_w=0.0,
            ),
            recommendations=(
                replace(
                    rb.recommendations[0],
                    uncapped_pl1_w=rb.audit_after.hosts[0].pl1_w,
                    uncapped_pl2_w=rb.audit_after.hosts[0].pl2_w,
                    pl1_reduction_w=0.0,
                    pl2_reduction_w=0.0,
                ),
            ),
        ),
        f"sub-uW {label} audit_before swap",
    )

# INFEASIBLE min_pl1_w=70.0000009 flipped to feasible=True, OPTIMAL rejected.
h_inf = g.HostRaplSpec("h", "ups", 70.0, 100.0, 100.0, 10.0, 1.0, 100.0, 70.0000009)
p_inf = g.optimize_fleet_rapl_caps([c], [u], [h_inf])
if p_inf.feasible or p_inf.status != g.RaplPlanStatus.INFEASIBLE:
    raise SystemExit("expected INFEASIBLE min_pl1_w plan")
a_forged = g.evaluate_fleet_rapl_envelope([c], [u], [h_inf], caps={"h": (70.0, 70.0)})
r_forged = g.HostRaplRecommendation(
    host_id="h",
    ups_id="ups",
    circuit_id="branch",
    uncapped_pl1_w=100.0,
    uncapped_pl2_w=100.0,
    recommended_pl1_w=70.0,
    recommended_pl2_w=70.0,
    steady_wall_w=80.0,
    surge_wall_w=80.0,
    perf_fraction=h_inf.perf_fraction(70.0),
    effective_throughput=h_inf.effective_throughput(70.0),
    pl1_reduction_w=30.0,
    pl2_reduction_w=30.0,
    thermal_throttled=False,
)
must_reject(
    lambda: replace(
        p_inf,
        feasible=True,
        status=g.RaplPlanStatus.OPTIMAL,
        audit_after=a_forged,
        recommendations=(r_forged,),
        violations=(),
        comparison=replace(
            p_inf.comparison,
            capped_simultaneous_hosts=1,
            capped_aggregate_effective_throughput=a_forged.aggregate_effective_throughput,
            throughput_gain_vs_uncapped_safe=a_forged.aggregate_effective_throughput,
            host_capacity_gain_vs_uncapped_safe=1,
            steady_wall_delta_w=-30.0,
            surge_wall_delta_w=-30.0,
        ),
    ),
    "INFEASIBLE min_pl1_w flip to OPTIMAL",
)

# Contradictory FleetComparison counts and mutable containers rejected.
must_reject(
    lambda: replace(
        plan,
        comparison=replace(
            plan.comparison,
            uncapped_electrically_safe_hosts=1,
            uncapped_fully_safe_hosts=1,
            uncapped_electrically_safe_throughput=1.0,
            uncapped_fully_safe_throughput=1.0,
            host_capacity_gain_vs_uncapped_safe=0,
            throughput_gain_vs_uncapped_safe=plan.comparison.capped_aggregate_effective_throughput
            - 1.0,
        ),
    ),
    "contradictory FleetComparison counts",
)
class _TupleSub(tuple):
    pass
must_reject(lambda: replace(audit, hosts=list(audit.hosts)), "mutable list audit.hosts")
must_reject(
    lambda: replace(plan, recommendations=_TupleSub(plan.recommendations)),
    "tuple subclass plan.recommendations",
)
must_reject(lambda: g.RaplFleetSpec("f", [c], (u,), (h,)), "mutable list RaplFleetSpec.circuits")

# Multi-host lossless JSON round-trip and exact throughput/comparison forgery rejection.
for rating in (150.0, 200.0):
    c_two = [g.RaplCircuitSpec("c", 15.0)]
    u_two = [g.RaplUpsSpec("u", "c", rating)]
    h_two = [g.HostRaplSpec(i, "u", 100.0, 100.0, 100.0, 10.0, 1.0, 100.0, 10.0) for i in "ab"]
    p_two = g.optimize_fleet_rapl_caps(c_two, u_two, h_two)
    d_two = json.loads(json.dumps(p_two.to_dict(), allow_nan=False))
    rb_two = replace(
        p_two,
        audit_before=_rebuild_audit(d_two["audit_before"]),
        audit_after=_rebuild_audit(d_two["audit_after"]),
        comparison=g.FleetComparison(**d_two["comparison"]),
        recommendations=tuple(g.HostRaplRecommendation(**r) for r in d_two["recommendations"]),
    )
    if rb_two.to_dict() != d_two:
        raise SystemExit(f"lossless roundtrip mismatch for rating={rating}")
    for delta in (1e-6, -1e-6, 1e-9, -1e-9):
        d_mut = json.loads(json.dumps(d_two))
        d_mut["audit_after"]["aggregate_effective_throughput"] += delta
        must_reject(
            lambda dm=d_mut, p_ref=p_two: replace(
                p_ref,
                audit_before=_rebuild_audit(dm["audit_before"]),
                audit_after=_rebuild_audit(dm["audit_after"]),
                comparison=g.FleetComparison(**dm["comparison"]),
                recommendations=tuple(
                    g.HostRaplRecommendation(**r) for r in dm["recommendations"]
                ),
            ),
            f"two({rating}) aggregate_effective_throughput {delta:+.0e}",
        )

# Exact uncapped comparison on 1 special + n identical hosts (n=8, 20, 50).
for n_reg, min_pl1 in ((8, 10.0), (20, 10.0), (50, 1.0)):
    c_u = [g.RaplCircuitSpec("c", 15.0)]
    u_u = [g.RaplUpsSpec("u", "c", 1000.0)]
    sp = g.HostRaplSpec("a", "u", 100.0, 99.0, 99.0, 10.0, 1.0, 100.0, min_pl1)
    regs = [
        g.HostRaplSpec(f"b{i}", "u", 100.0, 90.0, 100.0, 10.0, 1.0, 100.0, min_pl1)
        for i in range(n_reg)
    ]
    p_u = g.optimize_fleet_rapl_caps(c_u, u_u, [sp, *regs])
    m_u = p_u.comparison
    if not p_u.feasible or (
        m_u.uncapped_electrically_safe_hosts,
        m_u.uncapped_fully_safe_hosts,
        m_u.uncapped_electrically_safe_throughput,
        m_u.uncapped_fully_safe_throughput,
        m_u.host_capacity_gain_vs_uncapped_safe,
    ) != (8, 8, 8.0, 8.0, n_reg + 1 - 8):
        raise SystemExit(f"uncapped comparison mismatch for n={n_reg}: {m_u}")

# Exact JSON replay still succeeds cleanly.
doc = json.loads(json.dumps(plan.to_dict()))
row = doc["recommendations"][0]
caps = {row["host_id"]: (row["recommended_pl1_w"], row["recommended_pl2_w"])}
replay = g.evaluate_fleet_rapl_envelope([c], [u], [h], caps=caps)
if doc["feasible"] != replay.feasible:
    raise SystemExit("exact replay failed")
print("OK")
"""
    flags = ["-B", "-O"] if optimize else ["-B"]
    proc = subprocess.run(
        [sys.executable, *flags, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r}, stdout={proc.stdout!r}"
    assert proc.stdout.strip() == "OK"


@pytest.mark.parametrize("rating", [150.0, 200.0])
def test_lossless_public_json_roundtrip_and_strict_mutation_rejection(rating: float) -> None:
    circuits = [RaplCircuitSpec("c", 15.0)]
    ups_units = [RaplUpsSpec("u", "c", rating)]
    hosts = [HostRaplSpec(i, "u", 100.0, 100.0, 100.0, 10.0, 1.0, 100.0, 10.0) for i in "ab"]
    plan = optimize_fleet_rapl_caps(circuits, ups_units, hosts)
    doc = loads_strict_json(dumps_strict_json(plan.to_dict()))

    def _reconstruct(p: RaplEnvelopePlan, d: dict[str, Any]) -> RaplEnvelopePlan:
        return replace(
            p,
            audit_before=_rebuild_audit_from_dict(d["audit_before"]),
            audit_after=_rebuild_audit_from_dict(d["audit_after"]),
            comparison=FleetComparison(**d["comparison"]),
            recommendations=tuple(HostRaplRecommendation(**r) for r in d["recommendations"]),
        )

    rebuilt = _reconstruct(plan, doc)
    assert rebuilt.to_dict() == doc

    # Any ±1e-6, ±1e-9, or 6-decimal-rounded mutation on aggregate_effective_throughput fails.
    exact_agg = doc["audit_after"]["aggregate_effective_throughput"]
    for forged_tp in (
        exact_agg + 1e-6,
        exact_agg - 1e-6,
        exact_agg + 1e-9,
        exact_agg - 1e-9,
        round(exact_agg, 6),
        round(exact_agg, 6) + 1e-6,
    ):
        if forged_tp == exact_agg:
            continue
        mutated = json.loads(json.dumps(doc))
        mutated["audit_after"]["aggregate_effective_throughput"] = forged_tp
        with pytest.raises(GridValueError):
            _reconstruct(plan, mutated)

    # Even a coordinated host + aggregate + comparison ±1e-9 forgery is rejected against specs.
    mutated_coord = json.loads(json.dumps(doc))
    mutated_coord["audit_after"]["hosts"][0]["effective_throughput"] += 1e-9
    mutated_coord["audit_after"]["aggregate_effective_throughput"] += 1e-9
    mutated_coord["recommendations"][0]["effective_throughput"] += 1e-9
    mutated_coord["comparison"]["capped_aggregate_effective_throughput"] += 1e-9
    mutated_coord["comparison"]["throughput_gain_vs_uncapped_safe"] += 1e-9
    with pytest.raises(GridValueError):
        _reconstruct(plan, mutated_coord)

    # Any ±1e-9 mutation on FleetComparison fields is rejected on public reconstruction.
    for comp_field in (
        "capped_aggregate_effective_throughput",
        "throughput_gain_vs_uncapped_safe",
        "steady_wall_delta_w",
        "surge_wall_delta_w",
    ):
        mutated_comp = json.loads(json.dumps(doc))
        mutated_comp["comparison"][comp_field] += 1e-9
        with pytest.raises(GridValueError, match="comparison conflicts"):
            _reconstruct(plan, mutated_comp)


def test_lossless_public_json_roundtrip_on_heterogeneous_example_and_random_fleets() -> None:
    def _reconstruct(p: RaplEnvelopePlan, d: dict[str, Any]) -> RaplEnvelopePlan:
        return replace(
            p,
            audit_before=_rebuild_audit_from_dict(d["audit_before"]),
            audit_after=_rebuild_audit_from_dict(d["audit_after"]),
            comparison=FleetComparison(**d["comparison"]),
            recommendations=tuple(HostRaplRecommendation(**r) for r in d["recommendations"]),
        )

    # 19-host heterogeneous example fleet round-trips bit-for-bit.
    fleet = RaplFleetSpec.from_dict(loads_strict_json(EXAMPLE.read_text(encoding="utf-8")))
    ex_plan = optimize_fleet_rapl_caps(fleet.circuits, fleet.ups_units, fleet.hosts)
    ex_doc = loads_strict_json(dumps_strict_json(ex_plan.to_dict()))
    assert _reconstruct(ex_plan, ex_doc).to_dict() == ex_doc

    # Randomized multi-host heterogeneous fleets round-trip bit-for-bit.
    rng = random.Random(9001)
    for idx in range(10):
        c = RaplCircuitSpec(f"c{idx}", 15.0)
        u = RaplUpsSpec(f"u{idx}", f"c{idx}", 600.0, 0.80, 0.90, 5.0, 0.91)
        hs = [
            HostRaplSpec(
                f"h{k}",
                f"u{idx}",
                round(rng.uniform(60.0, 120.0), 2),
                round(rng.uniform(60.0, 120.0), 2),
                140.0,
                round(rng.uniform(10.0, 20.0), 2),
                round(rng.uniform(0.85, 0.94), 3),
                cooler_dissipation_w=150.0,
                min_pl1_w=10.0,
                vf_exponent=round(rng.uniform(0.35, 0.70), 3),
                throughput_weight=round(rng.uniform(0.5, 2.5), 3),
            )
            for k in range(5)
        ]
        p = optimize_fleet_rapl_caps([c], [u], hs)
        d = loads_strict_json(dumps_strict_json(p.to_dict()))
        assert _reconstruct(p, d).to_dict() == d


@pytest.mark.parametrize(
    ("n_regular", "min_pl1_w", "expect_feasible"),
    [(8, 10.0, True), (20, 10.0, True), (50, 10.0, False), (50, 1.0, True)],
)
def test_uncapped_comparison_exact_on_identical_and_large_fleets(
    n_regular: int,
    min_pl1_w: float,
    expect_feasible: bool,
) -> None:
    circuits = [RaplCircuitSpec("c", 15.0)]
    ups_units = [RaplUpsSpec("u", "c", 1000.0)]
    special = HostRaplSpec("a", "u", 100.0, 99.0, 99.0, 10.0, 1.0, 100.0, min_pl1_w)
    regular = [
        HostRaplSpec(f"b{i}", "u", 100.0, 90.0, 100.0, 10.0, 1.0, 100.0, min_pl1_w)
        for i in range(n_regular)
    ]
    plan = optimize_fleet_rapl_caps(circuits, ups_units, [special, *regular])
    subset_audit = evaluate_fleet_rapl_envelope(circuits, ups_units, regular[:8])
    assert plan.feasible is expect_feasible
    assert subset_audit.feasible is True
    assert (subset_audit.total_steady_wall_w, subset_audit.total_surge_wall_w) == (800.0, 880.0)
    assert subset_audit.aggregate_effective_throughput == 8.0

    comp = plan.comparison
    expected_gain = (n_regular + 1 - 8) if expect_feasible else -8
    assert (
        comp.uncapped_electrically_safe_hosts,
        comp.uncapped_fully_safe_hosts,
        comp.uncapped_electrically_safe_throughput,
        comp.uncapped_fully_safe_throughput,
        comp.host_capacity_gain_vs_uncapped_safe,
    ) == (8, 8, 8.0, 8.0, expected_gain)

    doc = loads_strict_json(dumps_strict_json(plan.to_dict()))
    rebuilt = replace(
        plan,
        audit_before=_rebuild_audit_from_dict(doc["audit_before"]),
        audit_after=_rebuild_audit_from_dict(doc["audit_after"]),
        comparison=FleetComparison(**doc["comparison"]),
        recommendations=tuple(HostRaplRecommendation(**r) for r in doc["recommendations"]),
    )
    assert rebuilt.to_dict() == doc


def test_uncapped_subset_matches_brute_force_oracle_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dec_ctx = Context(prec=80)

    def _brute_force(
        circuit: RaplCircuitSpec,
        ups_units: list[RaplUpsSpec],
        hosts: list[HostRaplSpec],
    ) -> tuple[int, Decimal]:
        best_c = 0
        best_tp = Decimal(0)
        ups_idx = {u.ups_id: i for i, u in enumerate(ups_units)}
        base = [rapl_mod._ups_baseline_uw_ceil(u) for u in ups_units]
        cont = [u._continuous_limit_uw() or 0 for u in ups_units]
        surge = [
            min(u._surge_limit_uw() or 0, rapl_mod._to_uw_floor(u.rated_watts or 0.0))
            for u in ups_units
        ]
        effs = [u.ups_efficiency for u in ups_units]
        bg = rapl_mod._to_uw_ceil(circuit.background_wall_w)
        clim = min(circuit._continuous_limit_uw(), circuit._breaker_trip_uw())
        h_st = [rapl_mod._host_wall_uw_ceil(h, h.uncapped_pl1_w) for h in hosts]
        h_sg = [rapl_mod._host_wall_uw_ceil(h, h.uncapped_pl2_w) for h in hosts]
        h_ui = [ups_idx[h.ups_id] for h in hosts]
        h_tp = [rapl_mod._dec(h.effective_throughput(h.uncapped_pl1_w)) for h in hosts]
        m_u = len(ups_units)
        for mask in range(1 << len(hosts)):
            u_st = list(base)
            u_sg = list(base)
            cnt = 0
            tp = Decimal(0)
            ok = True
            for i in range(len(hosts)):
                if mask & (1 << i):
                    ui = h_ui[i]
                    u_st[ui] += h_st[i]
                    u_sg[ui] += h_sg[i]
                    if u_st[ui] > cont[ui] or u_sg[ui] > surge[ui]:
                        ok = False
                        break
                    cnt += 1
                    tp = dec_ctx.add(tp, h_tp[i])
            if not ok:
                continue
            c_st = bg + sum(rapl_mod._div_uw_ceil(u_st[j], effs[j]) for j in range(m_u))
            c_sg = bg + sum(rapl_mod._div_uw_ceil(u_sg[j], effs[j]) for j in range(m_u))
            if c_st <= clim and c_sg <= clim:
                if cnt > best_c:
                    best_c = cnt
                if tp > best_tp:
                    best_tp = tp
        return best_c, best_tp

    rng = random.Random(4042)
    for trial in range(60):
        mode = ("general", "all_eq", "mixed_ups", "thermal_eq_subset")[trial % 4]
        n_ups = rng.choice([2, 3]) if mode == "mixed_ups" else rng.choice([1, 2, 3])
        n_hosts = rng.randint(6, 10)
        circuit = RaplCircuitSpec(
            "c", rng.choice([10.0, 12.0, 15.0]), background_wall_w=rng.choice([0.0, 35.5])
        )
        ups_units = [
            RaplUpsSpec(
                f"u{ui}",
                "c",
                rng.choice([400.0, 700.0, 1000.0]),
                rng.choice([0.70, 0.80]),
                rng.choice([0.85, 0.90, 0.95]),
                rng.choice([0.0, 15.25]),
                rng.choice([0.87, 0.91, 1.0]),
            )
            for ui in range(n_ups)
        ]
        hosts: list[HostRaplSpec] = []
        for hi in range(n_hosts):
            uid = f"u{hi % n_ups}"
            if mode == "general" and rng.random() < 0.35 and hosts:
                tmpl = rng.choice(hosts)
                hosts.append(
                    HostRaplSpec(
                        f"h{hi}",
                        tmpl.ups_id,
                        tmpl.rated_tdp_w,
                        tmpl.uncapped_pl1_w,
                        tmpl.uncapped_pl2_w,
                        tmpl.idle_wall_w,
                        tmpl.psu_efficiency,
                        tmpl.cooler_dissipation_w,
                        tmpl.min_pl1_w,
                        tmpl.vf_exponent,
                        rng.choice([tmpl.throughput_weight, round(rng.uniform(0.5, 2.5), 3)]),
                    )
                )
            else:
                pl1 = round(rng.uniform(45.0, 220.0), 2)
                if mode == "all_eq":
                    pl2 = pl1
                    cooler = round(rng.uniform(pl1 * 0.85, pl1 + 25.0), 2)
                elif mode == "mixed_ups":
                    pl2 = pl1 if (hi % n_ups) % 2 == 0 else round(pl1 + rng.uniform(5.0, 70.0), 2)
                    cooler = round(rng.uniform(pl1 * 0.85, pl2 + 25.0), 2)
                elif mode == "thermal_eq_subset":
                    if hi % 3 == 0:
                        pl2 = round(pl1 + rng.uniform(10.0, 80.0), 2)
                        cooler = round(max(10.0, pl1 * 0.6), 2)
                    else:
                        pl2 = pl1
                        cooler = round(pl2 + 30.0, 2)
                else:
                    pl2 = round(pl1 + rng.uniform(0.0, 70.0), 2)
                    cooler = round(rng.uniform(pl1 * 0.85, pl2 + 10.0), 2)
                hosts.append(
                    HostRaplSpec(
                        f"h{hi}",
                        uid,
                        pl1,
                        pl1,
                        pl2,
                        round(rng.uniform(10.0, 30.0), 2),
                        rng.choice([0.85, 0.90, 1.0]),
                        cooler_dissipation_w=cooler,
                        min_pl1_w=10.0,
                        vf_exponent=0.45,
                        throughput_weight=round(rng.uniform(0.4, 3.0), 3),
                    )
                )

        therm_safe = [h for h in hosts if not h.is_thermally_throttled(h.uncapped_pl2_w)]
        for subset in (hosts, therm_safe):
            expected = _brute_force(circuit, ups_units, subset)
            got = rapl_mod._max_uncapped_subset_for_circuit(circuit, ups_units, subset)
            assert got == expected

            # Exercise branch-and-bound and MCKP fallback paths across all modes.
            if trial < 16:
                with monkeypatch.context() as mp:
                    mp.setattr(rapl_mod, "_UPS_PARETO_STATE_LIMIT", 1)
                    mp.setattr(rapl_mod, "_CIRCUIT_PARETO_STATE_LIMIT", 1)
                    assert (
                        rapl_mod._max_uncapped_subset_for_circuit(circuit, ups_units, subset)
                        == expected
                    )
                with monkeypatch.context() as mp:
                    mp.setattr(rapl_mod, "_CIRCUIT_PARETO_STATE_LIMIT", 1)
                    assert (
                        rapl_mod._max_uncapped_subset_for_circuit(circuit, ups_units, subset)
                        == expected
                    )

    # Multi-UPS 30-host mixed fleet with binding NEC ceiling is exact and order-invariant.
    c_mix = RaplCircuitSpec("cmix", 15.0, background_wall_w=40.0)
    u_mix = [
        RaplUpsSpec("u0", "cmix", 1000.0, 0.80, 0.90, 10.0, 0.91),
        RaplUpsSpec("u1", "cmix", 1000.0, 0.75, 0.90, 15.0, 0.89),
        RaplUpsSpec("u2", "cmix", 1000.0, 0.80, 0.95, 5.0, 0.93),
    ]
    h_mix = [
        HostRaplSpec(
            f"m{i:02d}",
            f"u{i % 3}",
            60.0 + (i % 5) * 12.0,
            60.0 + (i % 5) * 12.0,
            60.0 + (i % 5) * 12.0 + (i % 6) * 10.0,
            10.0 + (i % 4) * 2.0,
            0.90,
            cooler_dissipation_w=105.0,
            min_pl1_w=5.0,
            vf_exponent=0.45,
            throughput_weight=0.8 + (i % 7) * 0.25,
        )
        for i in range(30)
    ]
    plan_a = optimize_fleet_rapl_caps([c_mix], u_mix, h_mix)
    plan_b = optimize_fleet_rapl_caps([c_mix], list(reversed(u_mix)), list(reversed(h_mix)))
    assert plan_a.feasible is True
    assert plan_a.to_dict() == plan_b.to_dict()
    assert (
        0
        < plan_a.comparison.uncapped_fully_safe_hosts
        <= plan_a.comparison.uncapped_electrically_safe_hosts
        < 30
    )


def test_uncapped_equal_pl1_pl2_respects_continuous_ceiling_and_thermal_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dec_ctx = Context(prec=80)

    def _brute_force(
        circuit: RaplCircuitSpec,
        ups_units: list[RaplUpsSpec],
        hosts: list[HostRaplSpec],
    ) -> tuple[int, Decimal]:
        best_c = 0
        best_tp = Decimal(0)
        ups_idx = {u.ups_id: i for i, u in enumerate(ups_units)}
        base = [rapl_mod._ups_baseline_uw_ceil(u) for u in ups_units]
        cont = [u._continuous_limit_uw() or 0 for u in ups_units]
        surge = [
            min(u._surge_limit_uw() or 0, rapl_mod._to_uw_floor(u.rated_watts or 0.0))
            for u in ups_units
        ]
        effs = [u.ups_efficiency for u in ups_units]
        bg = rapl_mod._to_uw_ceil(circuit.background_wall_w)
        clim = min(circuit._continuous_limit_uw(), circuit._breaker_trip_uw())
        h_st = [rapl_mod._host_wall_uw_ceil(h, h.uncapped_pl1_w) for h in hosts]
        h_sg = [rapl_mod._host_wall_uw_ceil(h, h.uncapped_pl2_w) for h in hosts]
        h_ui = [ups_idx[h.ups_id] for h in hosts]
        h_tp = [rapl_mod._dec(h.effective_throughput(h.uncapped_pl1_w)) for h in hosts]
        m_u = len(ups_units)
        for mask in range(1 << len(hosts)):
            u_st = list(base)
            u_sg = list(base)
            cnt = 0
            tp = Decimal(0)
            ok = True
            for i in range(len(hosts)):
                if mask & (1 << i):
                    ui = h_ui[i]
                    u_st[ui] += h_st[i]
                    u_sg[ui] += h_sg[i]
                    if u_st[ui] > cont[ui] or u_sg[ui] > surge[ui]:
                        ok = False
                        break
                    cnt += 1
                    tp = dec_ctx.add(tp, h_tp[i])
            if not ok:
                continue
            c_st = bg + sum(rapl_mod._div_uw_ceil(u_st[j], effs[j]) for j in range(m_u))
            c_sg = bg + sum(rapl_mod._div_uw_ceil(u_sg[j], effs[j]) for j in range(m_u))
            if c_st <= clim and c_sg <= clim:
                if cnt > best_c:
                    best_c = cnt
                if tp > best_tp:
                    best_tp = tp
        return best_c, best_tp

    # 1) 3-host thermally-filtered fleet where removing the hot host leaves only pl1 == pl2 hosts.
    # On a 1000 W UPS (s_max=800 W < g_max=900 W), h0 + h1 exceeds 800 W continuous even though
    # it fits under 900 W surge; optimization must not crash and must report 1/1 safe hosts.
    c_single = [RaplCircuitSpec("c", 15.0)]
    u_single = [RaplUpsSpec("u", "c", 1000.0)]
    h_therm = [
        HostRaplSpec("h0", "u", 420.0, 420.0, 420.0, 1.0, 1.0, 500.0, 10.0, throughput_weight=1.0),
        HostRaplSpec("h1", "u", 421.0, 421.0, 421.0, 1.0, 1.0, 500.0, 10.0, throughput_weight=1.5),
        HostRaplSpec(
            "h_hot", "u", 450.0, 450.0, 500.0, 1.0, 1.0, 100.0, 10.0, throughput_weight=5.0
        ),
    ]
    plan_therm = optimize_fleet_rapl_caps(c_single, u_single, h_therm)
    expected_therm_elec_tp = max(h.effective_throughput(h.uncapped_pl1_w) for h in h_therm)
    assert plan_therm.feasible is True
    assert plan_therm.comparison.uncapped_electrically_safe_hosts == 1
    assert plan_therm.comparison.uncapped_fully_safe_hosts == 1
    assert plan_therm.comparison.uncapped_electrically_safe_throughput == expected_therm_elec_tp
    assert plan_therm.comparison.uncapped_fully_safe_throughput == 1.5
    assert expected_therm_elec_tp > 1.5

    # 2) 2-host and 4-host equal-PL1/PL2 single-UPS fleets (s_max=800 W < g_max=900 W):
    # must cap at 1 and 3 safe hosts respectively (not 2 and 4).
    h_two = [
        HostRaplSpec("h0", "u", 420.0, 420.0, 420.0, 1.0, 1.0, 500.0, 10.0, throughput_weight=1.2),
        HostRaplSpec("h1", "u", 421.0, 421.0, 421.0, 1.0, 1.0, 500.0, 10.0, throughput_weight=1.8),
    ]
    plan_two = optimize_fleet_rapl_caps(c_single, u_single, h_two)
    assert plan_two.comparison.uncapped_electrically_safe_hosts == 1
    assert plan_two.comparison.uncapped_fully_safe_hosts == 1
    assert plan_two.comparison.uncapped_electrically_safe_throughput == 1.8

    h_four = [
        HostRaplSpec(
            f"h{i}", "u", 200.0, 200.0, 200.0, 10.0, 1.0, 500.0, 10.0, throughput_weight=1.0 + i
        )
        for i in range(4)
    ]
    plan_four = optimize_fleet_rapl_caps(c_single, u_single, h_four)
    assert plan_four.comparison.uncapped_electrically_safe_hosts == 3
    assert plan_four.comparison.uncapped_fully_safe_hosts == 3
    assert plan_four.comparison.uncapped_electrically_safe_throughput == 9.0

    # Exercise single-UPS B&B fallback when DP state limit triggers on equal-PL1/PL2 hosts.
    with monkeypatch.context() as mp:
        mp.setattr(rapl_mod, "_UPS_PARETO_STATE_LIMIT", 1)
        assert rapl_mod._max_uncapped_subset_for_circuit(c_single[0], u_single, h_two) == (
            1,
            Decimal("1.8"),
        )
        assert rapl_mod._max_uncapped_subset_for_circuit(c_single[0], u_single, h_four) == (
            3,
            Decimal("9.0"),
        )

    # Non-equal hosts with tot_s <= s_max still pack up to g_max (not min(s_max, g_max)).
    h_nonbind = [
        HostRaplSpec(f"nb{i}", "u", 180.0, 180.0, 290.0, 10.0, 1.0, 500.0, 10.0) for i in range(4)
    ]
    plan_nb = optimize_fleet_rapl_caps(c_single, u_single, h_nonbind)
    assert plan_nb.comparison.uncapped_electrically_safe_hosts == 3
    assert plan_nb.comparison.uncapped_fully_safe_hosts == 3

    # 3) Multi-UPS binding-NEC circuit with equal-PL1/PL2 hosts (2x 1000 W UPS, eff=0.9, 15 A).
    c_multi = [RaplCircuitSpec("c", 15.0)]
    u_multi = [
        RaplUpsSpec("u0", "c", 1000.0, 0.80, 0.90, 0.0, 0.9),
        RaplUpsSpec("u1", "c", 1000.0, 0.80, 0.90, 0.0, 0.9),
    ]
    h_multi = [
        HostRaplSpec(
            "a0", "u0", 420.0, 420.0, 420.0, 10.0, 1.0, 500.0, 10.0, throughput_weight=2.4
        ),
        HostRaplSpec(
            "a1", "u0", 420.0, 420.0, 420.0, 10.0, 1.0, 500.0, 10.0, throughput_weight=1.9
        ),
        HostRaplSpec(
            "a2", "u0", 260.0, 260.0, 260.0, 10.0, 1.0, 500.0, 10.0, throughput_weight=1.1
        ),
        HostRaplSpec(
            "b0", "u1", 420.0, 420.0, 420.0, 10.0, 1.0, 500.0, 10.0, throughput_weight=2.7
        ),
        HostRaplSpec(
            "b1", "u1", 420.0, 420.0, 420.0, 10.0, 1.0, 500.0, 10.0, throughput_weight=2.1
        ),
        HostRaplSpec(
            "b2", "u1", 260.0, 260.0, 260.0, 10.0, 1.0, 500.0, 10.0, throughput_weight=1.3
        ),
    ]
    expected_multi = _brute_force(c_multi[0], u_multi, h_multi)
    assert rapl_mod._max_uncapped_subset_for_circuit(c_multi[0], u_multi, h_multi) == expected_multi
    plan_multi = optimize_fleet_rapl_caps(c_multi, u_multi, h_multi)
    assert plan_multi.comparison.uncapped_electrically_safe_hosts == expected_multi[0]
    assert plan_multi.comparison.uncapped_fully_safe_hosts == expected_multi[0]
    assert plan_multi.comparison.uncapped_electrically_safe_throughput == float(expected_multi[1])
    assert plan_multi.comparison.uncapped_fully_safe_throughput == float(expected_multi[1])

    # Exercise MCKP and multi-UPS branch-and-bound fallbacks on the same binding-NEC equal fleet.
    with monkeypatch.context() as mp:
        mp.setattr(rapl_mod, "_CIRCUIT_PARETO_STATE_LIMIT", 1)
        assert (
            rapl_mod._max_uncapped_subset_for_circuit(c_multi[0], u_multi, h_multi)
            == expected_multi
        )
    with monkeypatch.context() as mp:
        mp.setattr(rapl_mod, "_UPS_PARETO_STATE_LIMIT", 1)
        mp.setattr(rapl_mod, "_CIRCUIT_PARETO_STATE_LIMIT", 1)
        assert (
            rapl_mod._max_uncapped_subset_for_circuit(c_multi[0], u_multi, h_multi)
            == expected_multi
        )


def test_plan_rejects_ulp_and_nanowatt_reduction_mutations() -> None:
    def _assert_reduction_mutations_rejected(plan: RaplEnvelopePlan) -> None:
        doc = loads_strict_json(dumps_strict_json(plan.to_dict()))
        # Unmodified JSON round-trip succeeds bit-for-bit.
        rebuilt = replace(
            plan,
            audit_before=_rebuild_audit_from_dict(doc["audit_before"]),
            audit_after=_rebuild_audit_from_dict(doc["audit_after"]),
            comparison=FleetComparison(**doc["comparison"]),
            recommendations=tuple(HostRaplRecommendation(**r) for r in doc["recommendations"]),
        )
        assert rebuilt.to_dict() == doc

        for idx, rec in enumerate(plan.recommendations):
            for field_name in ("pl1_reduction_w", "pl2_reduction_w"):
                base_val = getattr(rec, field_name)
                candidates: list[tuple[float, str]] = [
                    (math.nextafter(base_val, math.inf), f"{field_name} conflicts"),
                    (base_val + 1e-9, f"{field_name} conflicts"),
                ]
                if base_val > 0.0:
                    candidates.append((math.nextafter(base_val, 0.0), f"{field_name} conflicts"))
                if base_val >= 1e-9:
                    candidates.append((base_val - 1e-9, f"{field_name} conflicts"))
                if base_val == 0.0:
                    candidates.append((-0.0, f"{field_name} must not be negative zero"))
                for bad_val, rec_match in candidates:
                    if bad_val == base_val and math.copysign(1.0, bad_val) == math.copysign(
                        1.0, base_val
                    ):
                        continue
                    # (a) Spec-attached, spec-stripped replace, and standalone JSON constructor.
                    with pytest.raises(GridValueError, match=rec_match):
                        replace(rec, **{field_name: bad_val})
                    with pytest.raises(GridValueError, match=rec_match):
                        replace(rec, _host_spec=None, **{field_name: bad_val})
                    mutated_rec_doc = dict(doc["recommendations"][idx])
                    mutated_rec_doc[field_name] = bad_val
                    with pytest.raises(GridValueError, match=rec_match):
                        HostRaplRecommendation(**mutated_rec_doc)

                    # (b) Direct defense-in-depth exercise of RaplEnvelopePlan.__post_init__
                    # on the spec-stripped rebuilt plan (no _host_spec mismatch masking).
                    tampered_recs = list(rebuilt.recommendations)
                    tampered_rec = HostRaplRecommendation(**doc["recommendations"][idx])
                    object.__setattr__(tampered_rec, field_name, bad_val)
                    tampered_recs[idx] = tampered_rec
                    with pytest.raises(
                        GridValueError, match=r"inconsistent plan: .*reduction conflicts"
                    ):
                        replace(rebuilt, recommendations=tuple(tampered_recs))

    # High-wattage (9e6 W) host where 4 * ulp(9e6) > 1e-9.
    c_hi = [RaplCircuitSpec("c", 10_000.0, nominal_voltage_v=1000.0)]
    u_hi = [RaplUpsSpec("u", "c", 10_000_000.0, 0.80, 0.90, 0.0, 1.0)]
    h_hi = [
        HostRaplSpec(
            "big", "u", 9_000_000.0, 9_000_000.0, 9_500_000.0, 10.0, 1.0, 10_000_000.0, 1000.0
        )
    ]
    plan_hi = optimize_fleet_rapl_caps(c_hi, u_hi, h_hi)
    assert plan_hi.feasible is True
    _assert_reduction_mutations_rejected(plan_hi)

    # Zero-reduction (already feasible) host verifying -0.0 rejection on both PL1 and PL2.
    c_zero = [RaplCircuitSpec("c", 15.0)]
    u_zero = [RaplUpsSpec("u", "c", 1000.0)]
    h_zero = [HostRaplSpec("clean", "u", 100.0, 100.0, 120.0, 10.0, 1.0, 200.0, 10.0)]
    plan_zero = optimize_fleet_rapl_caps(c_zero, u_zero, h_zero)
    assert plan_zero.feasible is True
    assert plan_zero.recommendations[0].pl1_reduction_w == 0.0
    assert plan_zero.recommendations[0].pl2_reduction_w == 0.0
    _assert_reduction_mutations_rejected(plan_zero)

    # Example heterogeneous fleet plan.
    fleet = RaplFleetSpec.from_dict(loads_strict_json(EXAMPLE.read_text(encoding="utf-8")))
    plan_ex = optimize_fleet_rapl_caps(fleet.circuits, fleet.ups_units, fleet.hosts)
    assert plan_ex.feasible is True
    _assert_reduction_mutations_rejected(plan_ex)


def test_public_exports_and_pure_stdlib_zero_bare_asserts_and_opsec() -> None:
    assert grid.optimize_fleet_rapl_caps is optimize_fleet_rapl_caps
    assert grid.evaluate_fleet_rapl_envelope is evaluate_fleet_rapl_envelope
    assert grid.HostRaplSpec is HostRaplSpec
    assert grid.RaplEnvelopePlan is RaplEnvelopePlan
    assert not hasattr(grid, "CircuitSpec")

    # Pure stdlib + grid.model only, zero side-effect calls, zero bare asserts under grid/.
    tree = ast.parse(MODULE.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
    assert imported == {
        "__future__",
        "bisect",
        "collections.abc",
        "dataclasses",
        "decimal",
        "enum",
        "grid.model",
        "math",
        "typing",
    }
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert called.isdisjoint({"open", "exec", "eval", "compile", "__import__", "print"})

    for py_file in sorted((REPO_ROOT / "grid").rglob("*.py")):
        file_tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(file_tree):
            assert not isinstance(node, ast.Assert), f"bare assert in {py_file}:{node.lineno}"

    # OPSEC cleanliness on new artifacts: 0 RFC1918/private IPs, 0 local paths, 0 live RAPL paths.
    private_ip = re.compile(
        r"(?<![\d.])(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
        r"192\.168\.\d{1,3}\.\d{1,3}|169\.254\.\d{1,3}\.\d{1,3}|"
        r"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3})(?![\d.])"
    )
    local_path = re.compile(r"(?<![A-Za-z0-9_./])/(?:ho" r"me|Us" r"ers|ro" r"ot)/[A-Za-z0-9._-]+")
    for artifact in (MODULE, EXAMPLE):
        text = artifact.read_text(encoding="utf-8")
        assert private_ip.search(text) is None, f"private IP in {artifact}"
        assert local_path.search(text) is None, f"local path in {artifact}"
        assert "/sys/class/powercap" not in text
        assert "/dev/cpu" not in text
