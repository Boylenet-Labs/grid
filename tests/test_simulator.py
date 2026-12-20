"""Tests for discrete-event trace simulation, hysteresis, and determinism."""

from __future__ import annotations

from pathlib import Path

from grid.schema import dumps_strict_json, load_policy, load_strict_json_file
from grid.simulator import simulate_scenario

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_POLICY = REPO_ROOT / "examples" / "policy_dual_circuit.json"
SCENARIO_PATH = REPO_ROOT / "examples" / "scenario_dual_t4_compile_spike.json"


def test_dual_t4_plus_rust_compile_spike_scenario() -> None:
    topo = load_policy(EXAMPLE_POLICY)
    scenario = load_strict_json_file(SCENARIO_PATH)
    assert isinstance(scenario, dict)

    report = simulate_scenario(topo, scenario)
    assert report.breaker_trips == 0
    assert report.ups_overloads == 0
    assert report.jobs_shed >= 1
    assert any(ev["job_id"] == "codec_bg_opportunistic" for ev in report.shed_events)
    assert "control_core_p0" in report.protected_jobs_preserved
    assert "bench_dual_t4_active" in report.protected_jobs_preserved

    by_job = {d["job_id"]: d["decision"] for d in report.decisions}
    assert by_job["compile_rust_spike_01"] in {"DEFER", "DENY"}
    assert by_job["npu_embed_isolated_a"] == "ALLOW"
    assert by_job["compile_rust_after_bench"] == "ALLOW"

    # Deterministic replay must match byte for byte.
    report_2 = simulate_scenario(topo, scenario)
    assert dumps_strict_json(report.to_dict()) == dumps_strict_json(report_2.to_dict())


def test_deferred_job_retry_succeeds_after_blocker_finishes() -> None:
    topo = load_policy(EXAMPLE_POLICY)
    scenario = {
        "scenario_id": "defer_then_retry",
        "start_epoch": 1766260800.0,
        "duration_s": 60.0,
        "step_s": 5.0,
        "initial_telemetry": {
            "generated_epoch": 1766260800.0,
            "ups": {
                "ups_primary_1500va": {
                    "status_flags": ["OL"],
                    "input_voltage_v": 120.0,
                    "battery_charge_pct": 100.0,
                    "battery_runtime_s": 1800.0,
                },
                "ups_secondary_1500va": {
                    "status_flags": ["OL"],
                    "input_voltage_v": 120.0,
                    "battery_charge_pct": 100.0,
                    "battery_runtime_s": 1800.0,
                },
            },
        },
        "initial_running_jobs": [],
        "events": [
            {
                "t_s": 0.0,
                "type": "power_spike",
                "circuit_id": "circuit_a_15a",
                "background_w": 1150.0,
            },
            {
                "t_s": 5.0,
                "type": "job_submit",
                "job": {
                    "job_id": "retry_job",
                    "node_id": "node_arl_1",
                    "workload_class": "soc_cpu_infer",
                    "priority_tier": 3,
                    "expected_duration_s": 10.0,
                },
                "retry_interval_s": 10.0,
                "max_retries": 4,
            },
            {
                "t_s": 20.0,
                "type": "power_spike",
                "circuit_id": "circuit_a_15a",
                "background_w": 0.0,
            },
        ],
    }
    report = simulate_scenario(topo, scenario)
    assert report.breaker_trips == 0
    assert report.decisions_defer >= 1
    assert report.decisions_allow >= 1
    assert report.jobs_completed == 1


def test_brownout_and_on_battery_transitions() -> None:
    topo = load_policy(EXAMPLE_POLICY)
    scenario = {
        "scenario_id": "brownout_and_ob",
        "start_epoch": 1766260800.0,
        "duration_s": 140.0,
        "step_s": 5.0,
        "initial_telemetry": {
            "generated_epoch": 1766260800.0,
            "ups": {
                "ups_primary_1500va": {
                    "status_flags": ["OL"],
                    "input_voltage_v": 120.0,
                    "battery_charge_pct": 100.0,
                    "battery_runtime_s": 1800.0,
                }
            },
        },
        "events": [
            {
                "t_s": 5.0,
                "type": "ups_update",
                "ups_id": "ups_primary_1500va",
                "input_voltage_v": 105.0,
            },
            {
                "t_s": 20.0,
                "type": "ups_update",
                "ups_id": "ups_primary_1500va",
                "status_flags": ["OB"],
                "input_voltage_v": 0.0,
            },
            {
                "t_s": 35.0,
                "type": "ups_update",
                "ups_id": "ups_primary_1500va",
                "status_flags": ["OL"],
                "input_voltage_v": 120.0,
            },
        ],
    }
    report = simulate_scenario(topo, scenario)
    states = [(t["circuit_id"], t["to_state"]) for t in report.state_transitions]
    assert ("circuit_a_15a", "WARN") in states
    assert ("circuit_a_15a", "SHED") in states
    assert report.breaker_trips == 0


def test_simulator_detects_frozen_gauge_at_runtime() -> None:
    """B10: pinned constant UPS register + downstream node jump triggers frozen_gauge."""
    topo = load_policy(EXAMPLE_POLICY)
    scenario = {
        "scenario_id": "frozen_gauge_runtime",
        "start_epoch": 1766260800.0,
        "duration_s": 40.0,
        "step_s": 5.0,
        "initial_telemetry": {
            "generated_epoch": 1766260800.0,
            "ups": {
                "ups_primary_1500va": {
                    "status_flags": ["OL"],
                    "input_voltage_v": 120.0,
                    "battery_charge_pct": 100.0,
                    "battery_runtime_s": 1800.0,
                }
            },
            "nodes": {
                "node_svc_1": {"wall_ups_w": 60.0},
                "node_arl_1": {"wall_ups_w": 60.0},
            },
        },
        "events": [
            {
                "t_s": 0.0,
                "type": "ups_update",
                "ups_id": "ups_primary_1500va",
                "pinned_realpower_w": 120.0,
            },
            {
                "t_s": 10.0,
                "type": "node_update",
                "node_id": "node_arl_1",
                "wall_ups_w": 180.0,
            },
        ],
    }
    report = simulate_scenario(topo, scenario)
    assert any(
        t["circuit_id"] == "circuit_a_15a" and t["to_state"] == "SHED"
        for t in report.state_transitions
    )
