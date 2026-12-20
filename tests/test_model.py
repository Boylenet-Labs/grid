"""Tests for electrical circuit limits, provenance conversion, and frozen gauges."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest

from grid.model import (
    PROVENANCE_SAFETY_FACTORS,
    EfficiencyPoint,
    GridValueError,
    NodeTelemetry,
    Provenance,
    UPSTelemetry,
    compute_circuit_limits,
    detect_frozen_gauge,
    estimate_node_wall_power,
    interpolate_efficiency,
)
from grid.schema import load_policy

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_POLICY = REPO_ROOT / "examples" / "policy_dual_circuit.json"


@pytest.mark.parametrize(
    ("amps", "expected_cont", "expected_trip"),
    [
        (15.0, 1440.0, 1800.0),
        (20.0, 1920.0, 2400.0),
        (30.0, 2880.0, 3600.0),
    ],
)
def test_nec_80pct_continuous_ratings(
    amps: float,
    expected_cont: float,
    expected_trip: float,
) -> None:
    topo = load_policy(EXAMPLE_POLICY)
    circuit = replace(topo.circuits["circuit_a_15a"], rated_amps=amps, nominal_voltage_v=120.0)
    limits = compute_circuit_limits(circuit)
    assert math.isclose(limits.nominal_continuous_w, expected_cont, rel_tol=0.0, abs_tol=1e-6)
    assert math.isclose(limits.nominal_trip_w, expected_trip, rel_tol=0.0, abs_tol=1e-6)
    assert not limits.brownout_active


def test_three_phase_and_ambient_derating() -> None:
    topo = load_policy(EXAMPLE_POLICY)
    circuit = replace(
        topo.circuits["circuit_b_20a"],
        phase="three_phase",
        nominal_voltage_v=208.0,
        rated_amps=20.0,
        ambient_derate_factor=0.90,
    )
    limits = compute_circuit_limits(circuit)
    expected_trip = math.sqrt(3.0) * 208.0 * 20.0
    assert math.isclose(limits.nominal_trip_w, expected_trip, rel_tol=1e-6)
    assert math.isclose(limits.nominal_continuous_w, expected_trip * 0.80 * 0.90, rel_tol=1e-6)


def test_brownout_voltage_sag_derates_circuit() -> None:
    topo = load_policy(EXAMPLE_POLICY)
    circuit = topo.circuits["circuit_a_15a"]
    limits = compute_circuit_limits(circuit, live_voltage_v=106.0)
    assert limits.brownout_active
    assert math.isclose(limits.effective_limit_w, 106.0 * 15.0 * 0.80, abs_tol=1e-6)
    assert limits.effective_limit_w < 1440.0


def test_implausible_voltage_fails_closed_monotonically() -> None:
    """B6: voltages below min_plausible_v clamp at min_plausible_v instead of nominal."""
    topo = load_policy(EXAMPLE_POLICY)
    circuit = topo.circuits["circuit_a_15a"]
    limits_84 = compute_circuit_limits(circuit, live_voltage_v=84.0)
    limits_86 = compute_circuit_limits(circuit, live_voltage_v=86.0)
    assert limits_84.voltage_implausible
    assert limits_84.brownout_active
    assert math.isclose(limits_84.effective_limit_w, 85.0 * 15.0 * 0.80, abs_tol=1e-6)
    assert limits_84.effective_limit_w < limits_86.effective_limit_w

    limits_high = compute_circuit_limits(circuit, live_voltage_v=240.0)
    assert limits_high.voltage_implausible
    assert math.isclose(limits_high.effective_limit_w, 1440.0, abs_tol=1e-6)


def test_ups_default_status_and_strict_bools_and_va_ceiling() -> None:
    """B2 / N8 / N17: missing UPS status defaults UNKNOWN; string 'false' rejected."""
    from grid.model import RunningJob

    missing_status = UPSTelemetry.from_dict("ups_x", {"realpower_w": 100.0})
    assert missing_status.status_flags == ("UNKNOWN",)
    assert missing_status.has_datastale

    with pytest.raises(GridValueError):
        RunningJob.from_dict(
            {
                "job_id": "j1",
                "node_id": "n1",
                "workload_class": "wc1",
                "protected_reservation": "false",
            }
        )

    topo = load_policy(EXAMPLE_POLICY)
    tight_va_ups = replace(topo.ups_units["ups_primary_1500va"], rated_va=1000.0, power_factor=0.80)
    assert tight_va_ups.rated_active_ceiling_w == pytest.approx(800.0)


def test_ups_effective_meter_conservative_reconciliation() -> None:
    topo = load_policy(EXAMPLE_POLICY)
    ups_spec = topo.ups_units["ups_secondary_1500va"]
    # realpower omitted -> uses load_pct * nominal_watts
    t_load_only = UPSTelemetry(ups_id=ups_spec.id, load_pct=50.0)
    watts, prov = t_load_only.effective_meter_w(ups_spec)
    assert watts == pytest.approx(450.0)
    assert prov == Provenance.UPS_LOAD_PCT
    # Both present -> chooses larger conservatively
    t_both = UPSTelemetry(ups_id=ups_spec.id, realpower_w=410.0, load_pct=50.0)
    watts2, prov2 = t_both.effective_meter_w(ups_spec)
    assert watts2 == pytest.approx(450.0)
    assert prov2 == Provenance.UPS_LOAD_PCT


def test_telemetry_rejects_non_finite_and_out_of_range() -> None:
    with pytest.raises(GridValueError):
        UPSTelemetry(ups_id="u1", realpower_w=float("nan"))
    with pytest.raises(GridValueError):
        UPSTelemetry(ups_id="u1", load_pct=300.0)
    with pytest.raises(GridValueError):
        NodeTelemetry(node_id="n1", rapl_pkg_w=-5.0)


def test_rapl_and_nvml_never_equal_wall_power() -> None:
    topo = load_policy(EXAMPLE_POLICY)
    arl = topo.nodes["node_arl_1"]
    gpu = topo.nodes["node_gpu_a"]

    psys_est = estimate_node_wall_power(arl, NodeTelemetry(node_id=arl.id, rapl_psys_w=40.0))
    pkg_est = estimate_node_wall_power(arl, NodeTelemetry(node_id=arl.id, rapl_pkg_w=40.0))
    nvml_est = estimate_node_wall_power(gpu, NodeTelemetry(node_id=gpu.id, nvml_board_w=70.0))
    wall_est = estimate_node_wall_power(gpu, NodeTelemetry(node_id=gpu.id, wall_ups_w=120.0))
    miss_est = estimate_node_wall_power(gpu, None)

    assert psys_est.provenance == Provenance.RAPL_PSYS_W
    assert not psys_est.is_wall_direct
    assert psys_est.wall_conservative_w > psys_est.wall_estimated_w > 40.0
    assert pkg_est.provenance == Provenance.RAPL_PKG_W
    assert pkg_est.safety_multiplier == PROVENANCE_SAFETY_FACTORS[Provenance.RAPL_PKG_W]
    assert pkg_est.wall_conservative_w > psys_est.wall_conservative_w
    assert nvml_est.provenance == Provenance.NVML_BOARD_W
    assert nvml_est.wall_conservative_w > 70.0 + gpu.idle_baseline_w
    assert wall_est.is_wall_direct
    assert wall_est.wall_conservative_w == pytest.approx(120.0)
    assert miss_est.provenance == Provenance.TDP_FALLBACK
    assert miss_est.wall_conservative_w == pytest.approx(gpu.tdp_fallback_w)


def test_passive_gpu_silent_thermal_throttle_detected_by_clock_ratio() -> None:
    topo = load_policy(EXAMPLE_POLICY)
    gpu = topo.nodes["node_gpu_a"]
    est = estimate_node_wall_power(
        gpu,
        NodeTelemetry(node_id=gpu.id, ipmi_dcmi_w=180.0, temperature_c=78.0, clock_ratio=0.72),
    )
    assert est.thermal_throttled


def test_frozen_gauge_detector() -> None:
    assert detect_frozen_gauge(410.0, 410.0, 200.0, 280.0, 60.0)
    assert not detect_frozen_gauge(410.0, 410.0, 200.0, 230.0, 60.0)
    assert not detect_frozen_gauge(410.0, 490.0, 200.0, 280.0, 60.0)


def test_efficiency_interpolation() -> None:
    curve = (
        EfficiencyPoint(20.0, 0.80),
        EfficiencyPoint(60.0, 0.90),
    )
    assert interpolate_efficiency(curve, 10.0) == pytest.approx(0.80)
    assert interpolate_efficiency(curve, 40.0) == pytest.approx(0.85)
    assert interpolate_efficiency(curve, 95.0) == pytest.approx(0.90)
