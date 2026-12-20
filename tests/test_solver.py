"""Tests for admission solver, NEC boundaries, isolation, shedding, and safety margins."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from grid.model import (
    AdmissionVerdict,
    CandidateJob,
    CoverageLevel,
    GridState,
    NodeTelemetry,
    RunningJob,
    TelemetrySnapshot,
    Topology,
    UPSTelemetry,
)
from grid.schema import load_policy, load_strict_json_file
from grid.solver import (
    assess_circuit,
    compute_node_jobs_power,
    evaluate_admission,
    plan_shedding,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_POLICY = REPO_ROOT / "examples" / "policy_dual_circuit.json"
NOW = 1766260800.0


def _raw_policy() -> dict[str, Any]:
    data = load_strict_json_file(EXAMPLE_POLICY)
    assert isinstance(data, dict)
    return data


def _make_boundary_topology(amps: float) -> Topology:
    """Build a single-circuit topology with large UPS so breaker NEC 80% is the exact edge."""
    raw = _raw_policy()
    raw["circuits"][0]["rated_amps"] = amps
    raw["circuits"][0]["unmeasured_allowance_w"] = 0.0
    raw["circuits"][0]["thresholds_pct"] = {
        "warn_pct": 95.0,
        "shed_pct": 98.0,
        "critical_pct": 99.5,
        "recovery_margin_pct": 2.0,
    }
    raw["ups_units"][0]["rated_va"] = 6000.0
    raw["ups_units"][0]["nominal_watts"] = 5000.0
    return Topology.from_policy_dict(raw)


@pytest.mark.parametrize(
    ("amps", "cont_w", "trip_w"),
    [
        (15.0, 1440.0, 1800.0),
        (20.0, 1920.0, 2400.0),
        (30.0, 2880.0, 3600.0),
    ],
)
def test_nec_80pct_exact_admission_boundary(amps: float, cont_w: float, trip_w: float) -> None:
    topo = _make_boundary_topology(amps)
    base_w = 1000.0
    snap = TelemetrySnapshot(
        generated_epoch=NOW,
        ups={
            "ups_primary_1500va": UPSTelemetry(
                ups_id="ups_primary_1500va",
                timestamp_epoch=NOW,
                status_flags=("OL",),
                realpower_w=base_w,
                input_voltage_v=120.0,
                battery_charge_pct=100.0,
                battery_runtime_s=1800.0,
            )
        },
    )
    exact_fit = CandidateJob(
        job_id="fit",
        node_id="node_arl_1",
        workload_class="rust_compile_heavy",
        delta_w_override=cont_w - base_w,
        peak_inrush_w_override=cont_w - base_w,
    )
    dec_ok = evaluate_admission(topo, snap, (), exact_fit)
    assert dec_ok.decision == AdmissionVerdict.ALLOW

    over_cont = CandidateJob(
        job_id="over_cont",
        node_id="node_arl_1",
        workload_class="rust_compile_heavy",
        delta_w_override=(cont_w - base_w) + 0.1,
        peak_inrush_w_override=(cont_w - base_w) + 0.1,
    )
    dec_defer = evaluate_admission(topo, snap, (), over_cont)
    assert dec_defer.decision == AdmissionVerdict.DEFER
    assert dec_defer.bottleneck_id == "circuit_a_15a"
    assert dec_defer.bottleneck_kind == "circuit"
    assert dec_defer.required_headroom_w == pytest.approx(0.1, abs=1e-3)
    assert dec_defer.earliest_safe_recommendation is not None

    over_trip = CandidateJob(
        job_id="over_trip",
        node_id="node_arl_1",
        workload_class="rust_compile_heavy",
        delta_w_override=(trip_w - base_w) + 1.0,
        peak_inrush_w_override=(trip_w - base_w) + 1.0,
    )
    dec_deny = evaluate_admission(topo, snap, (), over_trip)
    assert dec_deny.decision == AdmissionVerdict.DENY
    assert dec_deny.bottleneck_id == "circuit_a_15a"


def test_ups_hard_ceiling_denies_even_when_circuit_has_headroom() -> None:
    topo = load_policy(EXAMPLE_POLICY)
    snap = TelemetrySnapshot(
        generated_epoch=NOW,
        ups={
            "ups_secondary_1500va": UPSTelemetry(
                ups_id="ups_secondary_1500va",
                timestamp_epoch=NOW,
                status_flags=("OL",),
                realpower_w=700.0,
                input_voltage_v=120.0,
            )
        },
    )
    cand = CandidateJob(
        job_id="compile_over_ups",
        node_id="node_build_1",
        workload_class="rust_compile_heavy",  # 260 W steady / 310 W inrush -> 1010 W > 900 W
    )
    dec = evaluate_admission(topo, snap, (), cand)
    assert dec.decision == AdmissionVerdict.DENY
    assert dec.bottleneck_id == "ups_secondary_1500va"
    assert dec.bottleneck_kind == "ups"
    assert dec.required_headroom_w == pytest.approx(110.0, abs=1e-2)


def test_dual_circuit_isolation_and_shared_panel_override() -> None:
    topo = load_policy(EXAMPLE_POLICY)
    # Circuit B is completely faulted (OB + DATASTALE), Circuit A is healthy.
    snap = TelemetrySnapshot(
        generated_epoch=NOW,
        ups={
            "ups_primary_1500va": UPSTelemetry(
                ups_id="ups_primary_1500va",
                timestamp_epoch=NOW,
                status_flags=("OL",),
                realpower_w=180.0,
                input_voltage_v=120.0,
            ),
            "ups_secondary_1500va": UPSTelemetry(
                ups_id="ups_secondary_1500va",
                timestamp_epoch=NOW - 120.0,
                status_flags=("OB", "DATASTALE"),
                realpower_w=890.0,
                input_voltage_v=0.0,
                stale_flag=True,
                recent_stale_events=25,
            ),
        },
    )
    cand_a = CandidateJob(job_id="embed_a", node_id="node_arl_1", workload_class="soc_npu_embed")
    dec_a = evaluate_admission(topo, snap, (), cand_a)
    assert dec_a.decision == AdmissionVerdict.ALLOW
    assert dec_a.circuits_checked == ("circuit_a_15a",)

    # With an explicit tight shared upstream panel cap, Circuit B load blocks Circuit A.
    snap_panel = TelemetrySnapshot(
        generated_epoch=NOW,
        ups={
            "ups_primary_1500va": UPSTelemetry(
                ups_id="ups_primary_1500va",
                timestamp_epoch=NOW,
                status_flags=("OL",),
                realpower_w=400.0,
                input_voltage_v=120.0,
            ),
            "ups_secondary_1500va": UPSTelemetry(
                ups_id="ups_secondary_1500va",
                timestamp_epoch=NOW,
                status_flags=("OL",),
                realpower_w=750.0,
                input_voltage_v=120.0,
            ),
        },
    )
    dec_panel = evaluate_admission(
        topo,
        snap_panel,
        (),
        cand_a,
        panel_limits_w={"subpanel_lab_01": 1250.0},
    )
    assert dec_panel.decision == AdmissionVerdict.DEFER
    assert dec_panel.bottleneck_kind == "panel"
    assert dec_panel.bottleneck_id == "subpanel_lab_01"


def test_dual_corded_2n_single_fault_failover_accounting() -> None:
    raw = _raw_policy()
    dual_node = copy.deepcopy(raw["nodes"][2])
    dual_node["id"] = "node_dual_2n"
    dual_node["psu"]["redundancy"] = "2n"
    dual_node["idle_baseline_w"] = 100.0
    dual_node["circuit_feeds"] = [
        {"circuit_id": "circuit_a_15a", "ups_id": "ups_primary_1500va", "feed_share": 0.5},
        {"circuit_id": "circuit_b_20a", "ups_id": "ups_secondary_1500va", "feed_share": 0.5},
    ]
    raw["nodes"].append(dual_node)
    topo = Topology.from_policy_dict(raw)

    # Peer feed on Circuit B goes OB -> Circuit A absorbs 100% of node_dual_2n jobs.
    snap = TelemetrySnapshot(
        generated_epoch=NOW,
        ups={
            "ups_primary_1500va": UPSTelemetry(
                ups_id="ups_primary_1500va",
                timestamp_epoch=NOW,
                status_flags=("OL",),
                realpower_w=100.0,
                input_voltage_v=120.0,
            ),
            "ups_secondary_1500va": UPSTelemetry(
                ups_id="ups_secondary_1500va",
                timestamp_epoch=NOW,
                status_flags=("OB",),
                realpower_w=200.0,
                input_voltage_v=0.0,
            ),
        },
    )
    running = [
        RunningJob(
            job_id="dual_job",
            node_id="node_dual_2n",
            workload_class="dual_gpu_bench",
            delta_w_override=300.0,
        )
    ]
    assessment_a = assess_circuit(topo, "circuit_a_15a", snap, running)
    # 40 allowance + 100 idle + 300 full failover load = 440 W (not 50%!).
    assert assessment_a.occupied_w >= 440.0


def test_on_battery_admission_and_priority_shedding_order() -> None:
    topo = load_policy(EXAMPLE_POLICY)
    snap = TelemetrySnapshot(
        generated_epoch=NOW,
        ups={
            "ups_primary_1500va": UPSTelemetry(
                ups_id="ups_primary_1500va",
                timestamp_epoch=NOW,
                status_flags=("OL",),
                realpower_w=180.0,
                input_voltage_v=120.0,
            ),
            "ups_secondary_1500va": UPSTelemetry(
                ups_id="ups_secondary_1500va",
                timestamp_epoch=NOW,
                status_flags=("OB",),
                realpower_w=700.0,
                input_voltage_v=0.0,
                battery_charge_pct=65.0,
                battery_runtime_s=380.0,
            ),
        },
    )
    # New non-OB-safe job denied immediately.
    cand_compile = CandidateJob(
        job_id="compile_ob", node_id="node_build_1", workload_class="rust_compile_heavy"
    )
    dec = evaluate_admission(topo, snap, (), cand_compile)
    assert dec.decision == AdmissionVerdict.DENY
    assert "ups_on_battery_policy:ups_secondary_1500va" in dec.reasons

    running = [
        RunningJob(
            job_id="p0_svc",
            node_id="node_gpu_a",
            workload_class="infra_control_p0",
            priority_tier=0,
            started_epoch=NOW - 500.0,
        ),
        RunningJob(
            job_id="p1_bench_reserved",
            node_id="node_gpu_a",
            workload_class="dual_gpu_bench",
            priority_tier=1,
            started_epoch=NOW - 300.0,
            protected_reservation=True,
        ),
        RunningJob(
            job_id="p3_compile_a",
            node_id="node_build_1",
            workload_class="rust_compile_heavy",
            priority_tier=3,
            started_epoch=NOW - 100.0,
        ),
        RunningJob(
            job_id="p3_compile_b",
            node_id="node_build_1",
            workload_class="rust_compile_heavy",
            priority_tier=3,
            started_epoch=NOW - 100.0,
        ),
        RunningJob(
            job_id="p4_codec_ckpt",
            node_id="node_build_1",
            workload_class="kv_codec_batch",
            priority_tier=4,
            started_epoch=NOW - 200.0,
        ),
    ]
    plan = plan_shedding(topo, snap, running)
    victim_ids = [v.job_id for v in plan.victims]
    assert victim_ids == ["p4_codec_ckpt", "p3_compile_a", "p3_compile_b"]
    assert plan.victims[0].action_kind == "checkpoint_drain"
    assert "p0_svc" in plan.protected_jobs
    assert "p1_bench_reserved" in plan.protected_jobs
    assert "p0_svc" not in victim_ids
    assert "p1_bench_reserved" not in victim_ids


def test_low_battery_denies_even_allow_on_battery_non_p0() -> None:
    topo = load_policy(EXAMPLE_POLICY)
    snap = TelemetrySnapshot(
        generated_epoch=NOW,
        ups={
            "ups_primary_1500va": UPSTelemetry(
                ups_id="ups_primary_1500va",
                timestamp_epoch=NOW,
                status_flags=("OB", "LB"),
                realpower_w=120.0,
                battery_charge_pct=10.0,
                battery_runtime_s=90.0,
            )
        },
    )
    cand = CandidateJob(job_id="npu_lb", node_id="node_arl_1", workload_class="soc_npu_embed")
    dec = evaluate_admission(topo, snap, (), cand)
    assert dec.decision == AdmissionVerdict.DENY
    assert "ups_low_battery:ups_primary_1500va" in dec.reasons


def test_rapl_vs_wall_safety_margin_blocks_optimistic_admission() -> None:
    raw = _raw_policy()
    raw["circuits"][0]["unknown_member_policy"] = "reserve_tdp"
    topo = Topology.from_policy_dict(raw)
    # UPS is stale; only RAPL pkg readings exist (far below true wall draw).
    snap = TelemetrySnapshot(
        generated_epoch=NOW,
        ups={
            "ups_primary_1500va": UPSTelemetry(
                ups_id="ups_primary_1500va",
                timestamp_epoch=NOW - 120.0,
                status_flags=("DATASTALE",),
                stale_flag=True,
                realpower_w=100.0,
            )
        },
        nodes={
            "node_svc_1": NodeTelemetry(
                node_id="node_svc_1", timestamp_epoch=NOW, rapl_pkg_w=100.0
            ),
            "node_arl_1": NodeTelemetry(
                node_id="node_arl_1", timestamp_epoch=NOW, rapl_pkg_w=100.0
            ),
        },
    )
    assessment = assess_circuit(topo, "circuit_a_15a", snap, ())
    assert assessment.used_non_wall_fallback
    assert assessment.uncertainty_margin_w > 0.0
    # Raw RAPL sum is 200 W; conservative wall estimate (PSU loss + overhead + 1.30x) is >340 W.
    assert assessment.measured_total_w > 340.0
    cand = CandidateJob(job_id="check_prov", node_id="node_arl_1", workload_class="soc_npu_embed")
    dec = evaluate_admission(topo, snap, (), cand)
    assert dec.provenance == "rapl_pkg_w"
    assert dec.uncertainty_margin_w > 0.0


def test_shared_package_superposition() -> None:
    topo = load_policy(EXAMPLE_POLICY)
    jobs = [
        RunningJob(job_id="cpu", node_id="node_arl_1", workload_class="soc_cpu_infer"),  # 55 W
        RunningJob(
            job_id="npu", node_id="node_arl_1", workload_class="soc_npu_embed"
        ),  # 15 W * 0.35
    ]
    total_w = compute_node_jobs_power(topo, "node_arl_1", jobs)
    assert total_w == pytest.approx(55.0 + 15.0 * 0.35)

    # Package TDP cap (125 W) bounds shared-package workloads.
    capped_jobs = [
        RunningJob(
            job_id="cpu1",
            node_id="node_arl_1",
            workload_class="soc_cpu_infer",
            delta_w_override=110.0,
        ),
        RunningJob(
            job_id="cpu2",
            node_id="node_arl_1",
            workload_class="soc_cpu_infer",
            delta_w_override=80.0,
        ),
    ]
    assert compute_node_jobs_power(topo, "node_arl_1", capped_jobs) == pytest.approx(125.0)


def test_non_double_counting_dag_rollup() -> None:
    topo = load_policy(EXAMPLE_POLICY)
    snap = TelemetrySnapshot(
        generated_epoch=NOW,
        ups={
            "ups_primary_1500va": UPSTelemetry(
                ups_id="ups_primary_1500va",
                timestamp_epoch=NOW,
                status_flags=("OL",),
                realpower_w=500.0,
                input_voltage_v=120.0,
            )
        },
        nodes={
            "node_svc_1": NodeTelemetry(
                node_id="node_svc_1", timestamp_epoch=NOW, redfish_psu_w=200.0
            ),
            "node_arl_1": NodeTelemetry(
                node_id="node_arl_1", timestamp_epoch=NOW, redfish_psu_w=200.0
            ),
        },
    )
    assessment = assess_circuit(topo, "circuit_a_15a", snap, ())
    # 500 W UPS meter (NOT 500+400!) + 40 W allowance = 540 W.
    assert assessment.coverage == CoverageLevel.FULL
    assert assessment.measured_total_w == pytest.approx(540.0)


def test_stale_future_skew_storm_and_frozen_gauge_fail_closed() -> None:
    topo = load_policy(EXAMPLE_POLICY)
    cand = CandidateJob(job_id="j1", node_id="node_arl_1", workload_class="soc_cpu_infer")

    # Future clock skew (+45 s)
    snap_skew = TelemetrySnapshot(
        generated_epoch=NOW,
        ups={
            "ups_primary_1500va": UPSTelemetry(
                ups_id="ups_primary_1500va",
                timestamp_epoch=NOW + 45.0,
                status_flags=("OL",),
                realpower_w=100.0,
            )
        },
    )
    dec_skew = evaluate_admission(topo, snap_skew, (), cand, now_epoch=NOW)
    assert dec_skew.decision == AdmissionVerdict.DEFER
    assert "telemetry_stale_fail_closed:circuit_a_15a" in dec_skew.reasons

    # STALE_STORM (>= 10 recent stale events)
    snap_storm = TelemetrySnapshot(
        generated_epoch=NOW,
        ups={
            "ups_primary_1500va": UPSTelemetry(
                ups_id="ups_primary_1500va",
                timestamp_epoch=NOW,
                status_flags=("OL",),
                realpower_w=100.0,
                recent_stale_events=12,
            )
        },
    )
    a_storm = assess_circuit(topo, "circuit_a_15a", snap_storm, ())
    assert a_storm.state == GridState.FAIL_CLOSED_UNKNOWN
    assert "ups_primary_1500va" in a_storm.stale_storm_collectors

    # Frozen gauge fallback uses max(ups_w, downstream_scaled)
    snap_frozen = TelemetrySnapshot(
        generated_epoch=NOW,
        ups={
            "ups_primary_1500va": UPSTelemetry(
                ups_id="ups_primary_1500va",
                timestamp_epoch=NOW,
                status_flags=("OL",),
                realpower_w=150.0,
                frozen_flag=True,
            )
        },
        nodes={
            "node_svc_1": NodeTelemetry(
                node_id="node_svc_1", timestamp_epoch=NOW, redfish_psu_w=150.0
            ),
            "node_arl_1": NodeTelemetry(
                node_id="node_arl_1", timestamp_epoch=NOW, redfish_psu_w=200.0
            ),
        },
    )
    a_frozen = assess_circuit(topo, "circuit_a_15a", snap_frozen, ())
    assert "ups_primary_1500va" in a_frozen.frozen_collectors
    assert a_frozen.measured_total_w > 400.0  # > frozen 150 W


def test_stagger_token_bucket_and_unknown_refs() -> None:
    topo = load_policy(EXAMPLE_POLICY)
    snap = TelemetrySnapshot(
        generated_epoch=NOW,
        ups={
            "ups_primary_1500va": UPSTelemetry(
                ups_id="ups_primary_1500va",
                timestamp_epoch=NOW,
                status_flags=("OL",),
                realpower_w=120.0,
                input_voltage_v=120.0,
            )
        },
    )
    cand = CandidateJob(job_id="stagger_j", node_id="node_arl_1", workload_class="soc_npu_embed")
    dec = evaluate_admission(
        topo,
        snap,
        (),
        cand,
        active_starts_on_circuit={"circuit_a_15a": 1},
    )
    assert dec.decision == AdmissionVerdict.DEFER
    assert "stagger_token_bucket_full:circuit_a_15a" in dec.reasons
    assert dec.retry_after_s == pytest.approx(12.0)

    dec_unk_node = evaluate_admission(
        topo,
        snap,
        (),
        CandidateJob(job_id="x", node_id="ghost", workload_class="soc_npu_embed"),
    )
    dec_unk_wc = evaluate_admission(
        topo,
        snap,
        (),
        CandidateJob(job_id="y", node_id="node_arl_1", workload_class="ghost_wc"),
    )
    assert dec_unk_node.decision == AdmissionVerdict.DENY
    assert dec_unk_wc.decision == AdmissionVerdict.DENY
