"""Deterministic pre-dispatch admission and priority-ordered shedding solver."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from grid.model import (
    STATE_SEVERITY,
    AdmissionVerdict,
    CandidateJob,
    CircuitLimits,
    CoverageLevel,
    GridState,
    NodePowerEstimate,
    NodeSpec,
    Provenance,
    RunningJob,
    TelemetryHistory,
    TelemetrySnapshot,
    Topology,
    UPSSpec,
    UPSTelemetry,
    WorkloadClassSpec,
    detect_frozen_gauge,
    estimate_node_wall_power,
    ups_input_power_w,
)

FLOAT_EPS = 1e-6


@dataclass(frozen=True, slots=True)
class UPSHealthStatus:
    """Evaluated freshness, battery, and metered-power state for one UPS."""

    ups_id: str
    circuit_id: str
    fresh: bool
    stale_storm: bool
    frozen: bool
    on_battery: bool
    low_battery: bool
    meter_w: float | None
    provenance: Provenance
    input_voltage_v: float | None
    battery_charge_pct: float | None
    battery_runtime_s: float | None
    stale_reasons: tuple[str, ...]
    critical_flag: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ups_id": self.ups_id,
            "circuit_id": self.circuit_id,
            "fresh": self.fresh,
            "stale_storm": self.stale_storm,
            "frozen": self.frozen,
            "on_battery": self.on_battery,
            "low_battery": self.low_battery,
            "meter_w": round(self.meter_w, 3) if self.meter_w is not None else None,
            "provenance": self.provenance.value,
            "input_voltage_v": (
                round(self.input_voltage_v, 3) if self.input_voltage_v is not None else None
            ),
            "battery_charge_pct": (
                round(self.battery_charge_pct, 3) if self.battery_charge_pct is not None else None
            ),
            "battery_runtime_s": (
                round(self.battery_runtime_s, 3) if self.battery_runtime_s is not None else None
            ),
            "stale_reasons": list(self.stale_reasons),
        }


@dataclass(frozen=True, slots=True)
class CircuitAssessment:
    """Aggregated non-double-counted telemetry, limits, and FSM state for one circuit."""

    circuit_id: str
    limits: CircuitLimits
    state: GridState
    state_reasons: tuple[str, ...]
    coverage: CoverageLevel
    measured_total_w: float
    ups_metered_w: float
    host_estimated_w: float
    unmeasured_allowance_w: float
    missing_reserve_w: float
    background_w: float
    failover_reserve_w: float
    baseline_plus_jobs_w: float
    occupied_w: float
    utilization_eff_pct: float
    utilization_trip_pct: float
    uncertainty_margin_w: float
    used_non_wall_fallback: bool
    unmeasured_members: tuple[str, ...]
    stale_reasons: tuple[str, ...]
    frozen_collectors: tuple[str, ...]
    stale_storm_collectors: tuple[str, ...]
    ups_statuses: tuple[UPSHealthStatus, ...]
    node_estimates: tuple[NodePowerEstimate, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "circuit_id": self.circuit_id,
            "state": self.state.value,
            "state_reasons": list(self.state_reasons),
            "coverage": self.coverage.value,
            "limits": self.limits.to_dict(),
            "measured_total_w": round(self.measured_total_w, 3),
            "ups_metered_w": round(self.ups_metered_w, 3),
            "host_estimated_w": round(self.host_estimated_w, 3),
            "unmeasured_allowance_w": round(self.unmeasured_allowance_w, 3),
            "missing_reserve_w": round(self.missing_reserve_w, 3),
            "background_w": round(self.background_w, 3),
            "failover_reserve_w": round(self.failover_reserve_w, 3),
            "baseline_plus_jobs_w": round(self.baseline_plus_jobs_w, 3),
            "occupied_w": round(self.occupied_w, 3),
            "utilization_eff_pct": round(self.utilization_eff_pct, 2),
            "utilization_trip_pct": round(self.utilization_trip_pct, 2),
            "uncertainty_margin_w": round(self.uncertainty_margin_w, 3),
            "used_non_wall_fallback": self.used_non_wall_fallback,
            "unmeasured_members": list(self.unmeasured_members),
            "stale_reasons": list(self.stale_reasons),
            "frozen_collectors": list(self.frozen_collectors),
            "stale_storm_collectors": list(self.stale_storm_collectors),
            "ups_statuses": [u.to_dict() for u in self.ups_statuses],
            "node_estimates": [n.to_dict() for n in self.node_estimates],
        }


@dataclass(frozen=True, slots=True)
class CircuitAdmissionCheck:
    """Per-circuit check trace embedded in an AdmissionDecision."""

    circuit_id: str
    state: GridState
    coverage: CoverageLevel
    effective_limit_w: float
    trip_limit_w: float
    occupied_w: float
    tier_reserve_w: float
    available_headroom_w: float
    projected_w: float
    passed: bool
    verdict: AdmissionVerdict
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "circuit_id": self.circuit_id,
            "state": self.state.value,
            "coverage": self.coverage.value,
            "effective_limit_w": round(self.effective_limit_w, 3),
            "trip_limit_w": round(self.trip_limit_w, 3),
            "occupied_w": round(self.occupied_w, 3),
            "tier_reserve_w": round(self.tier_reserve_w, 3),
            "available_headroom_w": round(self.available_headroom_w, 3),
            "projected_w": round(self.projected_w, 3),
            "passed": self.passed,
            "verdict": self.verdict.value,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class AdmissionDecision:
    """Structured result of pre-dispatch admission evaluation."""

    decision: AdmissionVerdict
    job_id: str
    node_id: str
    workload_class: str
    priority_tier: int
    circuits_checked: tuple[str, ...]
    ups_units_checked: tuple[str, ...]
    candidate_steady_w: float
    candidate_inrush_w: float
    candidate_reserved_w: float
    provenance: str
    uncertainty_margin_w: float
    bottleneck_id: str | None
    bottleneck_kind: str | None
    circuit_state: str | None
    available_headroom_w: float | None
    required_headroom_w: float | None
    retry_after_s: float | None
    earliest_safe_recommendation: str | None
    reasons: tuple[str, ...]
    per_circuit_audit: tuple[CircuitAdmissionCheck, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.value,
            "job_id": self.job_id,
            "node_id": self.node_id,
            "workload_class": self.workload_class,
            "priority_tier": self.priority_tier,
            "circuits_checked": list(self.circuits_checked),
            "ups_units_checked": list(self.ups_units_checked),
            "candidate_steady_w": round(self.candidate_steady_w, 3),
            "candidate_inrush_w": round(self.candidate_inrush_w, 3),
            "candidate_reserved_w": round(self.candidate_reserved_w, 3),
            "provenance": self.provenance,
            "uncertainty_margin_w": round(self.uncertainty_margin_w, 3),
            "bottleneck_id": self.bottleneck_id,
            "bottleneck_kind": self.bottleneck_kind,
            "circuit_state": self.circuit_state,
            "available_headroom_w": (
                round(self.available_headroom_w, 3)
                if self.available_headroom_w is not None
                else None
            ),
            "required_headroom_w": (
                round(self.required_headroom_w, 3) if self.required_headroom_w is not None else None
            ),
            "retry_after_s": (
                round(self.retry_after_s, 3) if self.retry_after_s is not None else None
            ),
            "earliest_safe_recommendation": self.earliest_safe_recommendation,
            "reasons": list(self.reasons),
            "per_circuit_audit": [item.to_dict() for item in self.per_circuit_audit],
        }


@dataclass(frozen=True, slots=True)
class ShedAction:
    """One prioritized job-shedding step inside a ShedPlan."""

    order: int
    job_id: str
    node_id: str
    workload_class: str
    circuit_id: str
    ups_id: str | None
    priority_tier: int
    drain_order: int
    checkpoint_supported: bool
    action_kind: str
    hard_kill_after_s: float | None
    estimated_freed_w: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "order": self.order,
            "job_id": self.job_id,
            "node_id": self.node_id,
            "workload_class": self.workload_class,
            "circuit_id": self.circuit_id,
            "ups_id": self.ups_id,
            "priority_tier": self.priority_tier,
            "drain_order": self.drain_order,
            "checkpoint_supported": self.checkpoint_supported,
            "action_kind": self.action_kind,
            "hard_kill_after_s": self.hard_kill_after_s,
            "estimated_freed_w": round(self.estimated_freed_w, 3),
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class CircuitShedPlan:
    """Per-circuit shedding outcome and residual deficit report."""

    circuit_id: str
    state: GridState
    target_w: float
    starting_w: float
    projected_post_shed_w: float
    freed_w: float
    residual_deficit_w: float
    shed_triggered: bool
    victims: tuple[ShedAction, ...]
    protected_jobs: tuple[str, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "circuit_id": self.circuit_id,
            "state": self.state.value,
            "target_w": round(self.target_w, 3),
            "starting_w": round(self.starting_w, 3),
            "projected_post_shed_w": round(self.projected_post_shed_w, 3),
            "freed_w": round(self.freed_w, 3),
            "residual_deficit_w": round(self.residual_deficit_w, 3),
            "shed_triggered": self.shed_triggered,
            "victims": [v.to_dict() for v in self.victims],
            "protected_jobs": list(self.protected_jobs),
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True, slots=True)
class ShedPlan:
    """Global shedding plan across evaluated circuits."""

    generated_epoch: float | None
    shed_required: bool
    total_jobs_shed: int
    total_freed_w: float
    victims: tuple[ShedAction, ...]
    protected_jobs: tuple[str, ...]
    circuits: tuple[CircuitShedPlan, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_epoch": self.generated_epoch,
            "shed_required": self.shed_required,
            "total_jobs_shed": self.total_jobs_shed,
            "total_freed_w": round(self.total_freed_w, 3),
            "victims": [v.to_dict() for v in self.victims],
            "protected_jobs": list(self.protected_jobs),
            "circuits": [c.to_dict() for c in self.circuits],
        }


def _check_timestamp_freshness(
    sample_epoch: float | None,
    ref_now: float | None,
    *,
    max_stale_s: float,
    max_future_skew_s: float,
) -> tuple[bool, tuple[str, ...]]:
    if ref_now is None or sample_epoch is None:
        return False, ("missing_timestamp",)
    if sample_epoch - ref_now > max_future_skew_s:
        return False, ("future_clock_skew",)
    if ref_now - sample_epoch > max_stale_s:
        return False, ("age_exceeded",)
    return True, ()


def evaluate_ups_health(
    topology: Topology,
    spec: UPSSpec,
    sample: UPSTelemetry | None,
    *,
    snapshot_epoch: float | None,
    ref_now: float | None,
    history: TelemetryHistory | None = None,
    curr_downstream_w: float | None = None,
) -> UPSHealthStatus:
    """Evaluate freshness, DATASTALE storm, frozen gauge, battery, and load watts for a UPS."""
    del snapshot_epoch  # Per-sample timestamp is required; never inherit snapshot epoch.
    if sample is None:
        return UPSHealthStatus(
            ups_id=spec.id,
            circuit_id=spec.circuit_id,
            fresh=False,
            stale_storm=False,
            frozen=False,
            on_battery=False,
            low_battery=False,
            meter_w=None,
            provenance=Provenance.TDP_FALLBACK,
            input_voltage_v=None,
            battery_charge_pct=None,
            battery_runtime_s=None,
            stale_reasons=(f"ups[{spec.id}]:missing_sample",),
        )

    reasons: list[str] = []
    ts_ok, ts_reasons = _check_timestamp_freshness(
        sample.timestamp_epoch,
        ref_now,
        max_stale_s=topology.max_stale_s_for_ups(spec.id),
        max_future_skew_s=topology.defaults.freshness.max_future_skew_s,
    )
    if not ts_ok:
        reasons.extend(f"ups[{spec.id}]:{r}" for r in ts_reasons)

    if sample.has_datastale:
        reasons.append(f"ups[{spec.id}]:datastale")
    if sample.error is not None:
        reasons.append(f"ups[{spec.id}]:error:{sample.error}")

    freshness_cfg = topology.defaults.freshness
    storm_threshold = topology.stale_storm_threshold_for_ups(spec.id)
    windowed_stale_count = 0
    if history is not None and ref_now is not None:
        win_start = ref_now - freshness_cfg.stale_event_window_s
        windowed_stale_count = sum(
            1
            for ev_ts in history.stale_event_epochs.get(spec.id, ())
            if win_start <= ev_ts <= ref_now
        )
    effective_stale_events = max(sample.recent_stale_events, windowed_stale_count)
    stale_storm = effective_stale_events >= storm_threshold
    if stale_storm:
        reasons.append(f"ups[{spec.id}]:stale_storm")

    meter_w, prov = sample.effective_meter_w(spec)
    if meter_w is None:
        reasons.append(f"ups[{spec.id}]:missing_power_reading")

    frozen = sample.frozen_flag
    if not frozen and history is not None and ref_now is not None and meter_w is not None:
        frozen_win_s = (
            spec.collector.frozen_gauge_window_s
            if spec.collector.frozen_gauge_window_s is not None
            else freshness_cfg.frozen_gauge_window_s
        )
        frozen_delta_w = (
            spec.collector.frozen_gauge_delta_w
            if spec.collector.frozen_gauge_delta_w is not None
            else freshness_cfg.frozen_gauge_delta_w
        )
        f_start = ref_now - frozen_win_s
        pts = [pt for pt in history.ups_samples.get(spec.id, ()) if f_start <= pt.epoch <= ref_now]
        if pts and curr_downstream_w is not None:
            if any(
                detect_frozen_gauge(
                    pt.ups_w, meter_w, pt.downstream_w, curr_downstream_w, frozen_delta_w
                )
                for pt in pts
            ):
                frozen = True
        elif len(pts) >= 2 and all(abs(pt.ups_w - meter_w) <= 1e-6 for pt in pts):
            ds_vals = [pt.downstream_w for pt in pts]
            if max(ds_vals) - min(ds_vals) >= frozen_delta_w:
                frozen = True

    if frozen:
        reasons.append(f"ups[{spec.id}]:frozen_gauge")

    low_battery = sample.is_low_battery
    if (
        sample.battery_charge_pct is not None
        and sample.battery_charge_pct <= spec.battery_policy.critical_battery_pct
    ):
        low_battery = True
    if (
        sample.battery_runtime_s is not None
        and sample.battery_runtime_s <= spec.battery_policy.critical_runtime_s
    ):
        low_battery = True

    fresh = (
        ts_ok
        and not sample.has_datastale
        and sample.error is None
        and not stale_storm
        and meter_w is not None
    )
    return UPSHealthStatus(
        ups_id=spec.id,
        circuit_id=spec.circuit_id,
        fresh=fresh,
        stale_storm=stale_storm,
        frozen=frozen,
        on_battery=sample.is_on_battery,
        low_battery=low_battery,
        meter_w=meter_w,
        provenance=prov,
        input_voltage_v=sample.input_voltage_v,
        battery_charge_pct=sample.battery_charge_pct,
        battery_runtime_s=sample.battery_runtime_s,
        stale_reasons=tuple(reasons),
        critical_flag=sample.is_critical_flag,
    )


def compute_node_jobs_power(
    topology: Topology,
    node_id: str,
    jobs: Sequence[RunningJob],
) -> float:
    """Compute steady incremental wall-watt draw for active jobs on a node.

    Applies sub-linear superposition damping for workloads sharing a SoC package
    envelope (shared_package_group) and caps at package_tdp_cap_w if declared.
    """
    node_jobs = [job for job in jobs if job.node_id == node_id]
    if not node_jobs:
        return 0.0
    node = topology.nodes[node_id]
    indep_w = 0.0
    pkg_groups: dict[str, list[tuple[float, float]]] = {}

    for job in node_jobs:
        wc = topology.workload_classes[job.workload_class]
        per_inst_w = job.delta_w_override if job.delta_w_override is not None else wc.base_delta_w
        if wc.shared_package_group is None:
            indep_w += per_inst_w * job.count
        else:
            entries = pkg_groups.setdefault(wc.shared_package_group, [])
            for _ in range(job.count):
                entries.append((per_inst_w, wc.superposition_factor))

    grouped_w = 0.0
    pkg_cap = node.power_domains.package_tdp_cap_w
    for entries in pkg_groups.values():
        ordered = sorted(entries, key=lambda pair: pair[0], reverse=True)
        group_total = ordered[0][0] + sum(w * factor for w, factor in ordered[1:])
        if pkg_cap is not None:
            group_total = min(pkg_cap, group_total)
        grouped_w += group_total

    return indep_w + grouped_w


def _effective_job_share(
    node: NodeSpec,
    circuit_id: str,
    *,
    failover_mode: bool,
) -> float:
    matching = [feed for feed in node.circuit_feeds if feed.circuit_id == circuit_id]
    if not matching:
        return 0.0
    if failover_mode and node.is_redundant_feed:
        return 1.0
    return sum(feed.feed_share for feed in matching)


def _node_feed_on_ups(node: NodeSpec, ups_id: str, topology: Topology) -> bool:
    for feed in node.circuit_feeds:
        direct = feed.ups_id
        if direct is None and feed.pdu_id is not None:
            direct = topology.pdus[feed.pdu_id].parent_ups_id
        if direct is None:
            continue
        if direct == ups_id or ups_id in topology.ups_ancestors(direct):
            return True
    return False


def _candidate_marginal_power(
    topology: Topology,
    node_id: str,
    running_jobs: Sequence[RunningJob],
    candidate: CandidateJob,
    wc: WorkloadClassSpec,
) -> tuple[float, float]:
    """Return (marginal_steady_w, marginal_inrush_w) for candidate on node."""
    steady_before = compute_node_jobs_power(topology, node_id, running_jobs)
    per_inst_steady = (
        candidate.delta_w_override if candidate.delta_w_override is not None else wc.base_delta_w
    )
    per_inst_inrush = (
        candidate.peak_inrush_w_override
        if candidate.peak_inrush_w_override is not None
        else max(per_inst_steady, wc.peak_inrush_w)
    )
    synth = RunningJob(
        job_id=candidate.job_id,
        node_id=candidate.node_id,
        workload_class=candidate.workload_class,
        priority_tier=(
            candidate.priority_tier if candidate.priority_tier is not None else wc.priority_tier
        ),
        owner=candidate.owner,
        count=candidate.count,
        delta_w_override=per_inst_steady,
    )
    steady_after = compute_node_jobs_power(topology, node_id, [*running_jobs, synth])
    marginal_steady = max(0.0, steady_after - steady_before)
    inrush_extra = max(0.0, per_inst_inrush - per_inst_steady) * candidate.count
    return marginal_steady, marginal_steady + inrush_extra


def _ups_downstream_totals(
    topology: Topology,
    ups_id: str,
    snapshot: TelemetrySnapshot,
    running_jobs: Sequence[RunningJob],
    *,
    ref_now: float | None,
) -> tuple[float, float, float, bool]:
    """Return (fresh_sum_w, fresh_or_jobs_sum_w, conservative_fallback_sum_w, has_fresh_node)."""
    freshness = topology.defaults.freshness
    fresh_sum_w = 0.0
    fresh_or_jobs_w = 0.0
    conservative_w = 0.0
    has_fresh = False

    for node in topology.nodes.values():
        if not _node_feed_on_ups(node, ups_id, topology):
            continue
        sample = snapshot.nodes.get(node.id)
        node_fresh = False
        if sample is not None and not sample.stale_flag and sample.error is None:
            ts_ok, _ = _check_timestamp_freshness(
                sample.timestamp_epoch,
                ref_now,
                max_stale_s=freshness.max_stale_s,
                max_future_skew_s=freshness.max_future_skew_s,
            )
            node_fresh = ts_ok and sample.has_any_power_reading
        idle_plus_jobs = node.idle_baseline_w + compute_node_jobs_power(
            topology, node.id, running_jobs
        )
        if node_fresh and sample is not None:
            has_fresh = True
            est_w = estimate_node_wall_power(node, sample).wall_conservative_w
            fresh_sum_w += est_w
            fresh_or_jobs_w += max(est_w, idle_plus_jobs)
            conservative_w += max(est_w, idle_plus_jobs)
        else:
            fresh_or_jobs_w += idle_plus_jobs
            conservative_w += max(node.tdp_fallback_w, idle_plus_jobs)
    return fresh_sum_w, fresh_or_jobs_w, conservative_w, has_fresh


def assess_circuit(
    topology: Topology,
    circuit_id: str,
    snapshot: TelemetrySnapshot,
    running_jobs: Sequence[RunningJob] = (),
    *,
    now_epoch: float | None = None,
    history: TelemetryHistory | None = None,
) -> CircuitAssessment:
    """Compute non-double-counted DAG aggregation, coverage, limits, and state for a circuit."""
    circuit = topology.circuits[circuit_id]
    ref_now = now_epoch if now_epoch is not None else snapshot.generated_epoch
    freshness = topology.defaults.freshness

    # Pre-evaluate UPS health across this circuit, passing live downstream sum for frozen checks.
    ups_ids = topology.circuit_ups_ids(circuit_id)
    ups_status_map: dict[str, UPSHealthStatus] = {}
    for uid in ups_ids:
        fresh_ds_w, _, _, has_fresh_ds = _ups_downstream_totals(
            topology, uid, snapshot, running_jobs, ref_now=ref_now
        )
        ups_status_map[uid] = evaluate_ups_health(
            topology,
            topology.ups_units[uid],
            snapshot.ups.get(uid),
            snapshot_epoch=snapshot.generated_epoch,
            ref_now=ref_now,
            history=history,
            curr_downstream_w=fresh_ds_w if has_fresh_ds else None,
        )

    def _peer_feed_faulted(node: NodeSpec) -> bool:
        if not node.is_redundant_feed:
            return False
        for feed in node.circuit_feeds:
            if feed.circuit_id == circuit_id:
                continue
            peer_ups = feed.ups_id
            if peer_ups is None and feed.pdu_id is not None:
                peer_ups = topology.pdus[feed.pdu_id].parent_ups_id
            if peer_ups is not None:
                peer_st = evaluate_ups_health(
                    topology,
                    topology.ups_units[peer_ups],
                    snapshot.ups.get(peer_ups),
                    snapshot_epoch=snapshot.generated_epoch,
                    ref_now=ref_now,
                    history=history,
                )
                if (
                    not peer_st.fresh
                    or peer_st.on_battery
                    or peer_st.low_battery
                    or peer_st.critical_flag
                ):
                    return True
            elif not topology.circuits[feed.circuit_id].enabled:
                return True
            else:
                peer_sample = snapshot.nodes.get(node.id)
                if peer_sample is None or peer_sample.stale_flag or peer_sample.error is not None:
                    return True
                ts_ok, _ = _check_timestamp_freshness(
                    peer_sample.timestamp_epoch,
                    ref_now,
                    max_stale_s=freshness.max_stale_s,
                    max_future_skew_s=freshness.max_future_skew_s,
                )
                if not ts_ok:
                    return True
        return False

    # Compute node estimates for nodes attached to this circuit.
    circuit_nodes = topology.circuit_nodes(circuit_id)
    node_est_map: dict[str, NodePowerEstimate] = {}
    node_fresh_map: dict[str, bool] = {}
    stale_reasons: list[str] = []
    for ust in ups_status_map.values():
        stale_reasons.extend(ust.stale_reasons)

    has_node_error = False
    for node in circuit_nodes:
        sample = snapshot.nodes.get(node.id)
        ts_ok = False
        if sample is not None:
            ts_ok, ts_reasons = _check_timestamp_freshness(
                sample.timestamp_epoch,
                ref_now,
                max_stale_s=freshness.max_stale_s,
                max_future_skew_s=freshness.max_future_skew_s,
            )
            if not ts_ok:
                stale_reasons.extend(f"node[{node.id}]:{r}" for r in ts_reasons)
            if sample.stale_flag:
                ts_ok = False
                has_node_error = True
                stale_reasons.append(f"node[{node.id}]:stale_flag")
            if sample.error is not None:
                ts_ok = False
                has_node_error = True
                stale_reasons.append(f"node[{node.id}]:error:{sample.error}")
        effective_sample = sample if ts_ok else None
        est = estimate_node_wall_power(node, effective_sample)
        node_est_map[node.id] = est
        node_fresh_map[node.id] = (
            ts_ok and effective_sample is not None and effective_sample.has_any_power_reading
        )

    # Determine conservative live line voltage from fresh online UPS units on this circuit.
    # Implausible voltages are NEVER silently dropped to nominal (monotonic fail-closed).
    observed_voltages: list[float] = []
    has_implausible_voltage = False
    vb = circuit.voltage_bounds_v
    for ust in ups_status_map.values():
        if ust.fresh and not ust.on_battery and ust.input_voltage_v is not None:
            v = ust.input_voltage_v
            if v < vb.min_plausible_v or v > vb.max_plausible_v:
                has_implausible_voltage = True
                stale_reasons.append(f"ups[{ust.ups_id}]:implausible_voltage:{v}")
            observed_voltages.append(v)
    live_voltage_v = min(observed_voltages) if observed_voltages else None
    limits = topology.limits_for_circuit(circuit_id, live_voltage_v=live_voltage_v)

    # Non-double-counted DAG roll-up (output-to-input unit consistent):
    # - Subtree(UPS) = ups_input_power_w(spec, max(direct_meter_w, sum(children))) when metered.
    # - Subtree(PDU) = max(direct_pdu_w, sum(children)) when direct meter exists.
    # - Direct node leaf = wall_conservative_w * feed_share (100% if peer feed faulted).
    ups_metered_total = 0.0
    host_est_total = 0.0
    fresh_source_count = 0
    covered_nodes: set[str] = set()
    used_non_wall_fallback = False
    uncertainty_margin_w = 0.0

    def _node_share_measured(node: NodeSpec) -> float:
        peer_fault = _peer_feed_faulted(node)
        return _effective_job_share(node, circuit_id, failover_mode=peer_fault)

    def _leaf_node_power(
        node: NodeSpec,
        *,
        covered_by_meter: bool,
        feed_share: float,
    ) -> float:
        nonlocal host_est_total, fresh_source_count, used_non_wall_fallback, uncertainty_margin_w
        est = node_est_map[node.id]
        eff_share = 1.0 if _peer_feed_faulted(node) else feed_share
        if node_fresh_map[node.id]:
            fresh_source_count += 1
            covered_nodes.add(node.id)
            if not covered_by_meter:
                host_est_total += est.wall_conservative_w * eff_share
                if not est.is_wall_direct:
                    used_non_wall_fallback = True
                    uncertainty_margin_w += (
                        max(0.0, est.wall_conservative_w - est.wall_estimated_w) * eff_share
                    )
            return est.wall_conservative_w * eff_share
        if covered_by_meter:
            covered_nodes.add(node.id)
        return 0.0

    def _pdu_subtree(pdu_id: str, *, ancestor_metered: bool) -> float:
        nonlocal fresh_source_count
        direct_w = snapshot.pdu_power_w.get(pdu_id)
        pdu_has_meter = direct_w is not None and snapshot.generated_epoch is not None
        if pdu_has_meter and ref_now is not None:
            ts_ok, _ = _check_timestamp_freshness(
                snapshot.generated_epoch,
                ref_now,
                max_stale_s=freshness.max_stale_s,
                max_future_skew_s=freshness.max_future_skew_s,
            )
            pdu_has_meter = ts_ok
        child_sum = 0.0
        for node in circuit_nodes:
            for feed in node.circuit_feeds:
                if feed.circuit_id == circuit_id and feed.pdu_id == pdu_id:
                    child_sum += _leaf_node_power(
                        node,
                        covered_by_meter=ancestor_metered or pdu_has_meter,
                        feed_share=feed.feed_share,
                    )
        if pdu_has_meter and direct_w is not None:
            fresh_source_count += 1
            return max(direct_w, child_sum)
        return child_sum

    def _ups_subtree(ups_id: str, *, ancestor_metered: bool) -> float:
        nonlocal ups_metered_total, fresh_source_count
        ust = ups_status_map[ups_id]
        ups_spec = topology.ups_units[ups_id]
        has_usable_meter = ust.fresh and not ust.frozen and ust.meter_w is not None
        frozen_with_meter = ust.frozen and ust.meter_w is not None
        covered_here = ancestor_metered or has_usable_meter

        child_sum = 0.0
        for child_uid in ups_ids:
            if topology.ups_units[child_uid].parent_ups_id == ups_id:
                child_sum += _ups_subtree(child_uid, ancestor_metered=covered_here)
        for pdu_id in topology.circuit_pdu_ids(circuit_id):
            if topology.pdus[pdu_id].parent_ups_id == ups_id:
                child_sum += _pdu_subtree(pdu_id, ancestor_metered=covered_here)
        for node in circuit_nodes:
            for feed in node.circuit_feeds:
                if feed.circuit_id == circuit_id and feed.ups_id == ups_id and feed.pdu_id is None:
                    child_sum += _leaf_node_power(
                        node,
                        covered_by_meter=covered_here,
                        feed_share=feed.feed_share,
                    )

        if has_usable_meter and ust.meter_w is not None:
            fresh_source_count += 1
            output_w = max(ust.meter_w, child_sum)
            input_w = ups_input_power_w(ups_spec, output_w)
            if not ancestor_metered:
                ups_metered_total += ust.meter_w
            return input_w
        if frozen_with_meter and ust.meter_w is not None:
            # Frozen gauge fallback: never trust a constant upstream reading below downstream draw!
            output_w = max(ust.meter_w, child_sum)
            input_w = ups_input_power_w(ups_spec, output_w)
            if not ancestor_metered:
                ups_metered_total += input_w
            return input_w
        return ups_input_power_w(ups_spec, child_sum)

    root_sum_w = 0.0
    for uid in ups_ids:
        if topology.ups_units[uid].parent_ups_id is None:
            root_sum_w += _ups_subtree(uid, ancestor_metered=False)
    for pdu_id in topology.circuit_pdu_ids(circuit_id):
        if topology.pdus[pdu_id].parent_ups_id is None:
            root_sum_w += _pdu_subtree(pdu_id, ancestor_metered=False)
    for node in circuit_nodes:
        for feed in node.circuit_feeds:
            if feed.circuit_id == circuit_id and feed.ups_id is None and feed.pdu_id is None:
                root_sum_w += _leaf_node_power(
                    node,
                    covered_by_meter=False,
                    feed_share=feed.feed_share,
                )

    unmeasured_members = sorted(node.id for node in circuit_nodes if node.id not in covered_nodes)
    missing_reserve_w = 0.0
    if circuit.unknown_member_policy == "reserve_tdp":
        for nid in unmeasured_members:
            node = topology.nodes[nid]
            share = _node_share_measured(node)
            missing_reserve_w += node.tdp_fallback_w * share

    background_w = snapshot.circuit_background_w.get(circuit_id, 0.0)
    measured_total_w = (
        root_sum_w + circuit.unmeasured_allowance_w + missing_reserve_w + background_w
    )

    frozen_collectors = tuple(sorted(u.ups_id for u in ups_status_map.values() if u.frozen))
    storm_collectors = tuple(sorted(u.ups_id for u in ups_status_map.values() if u.stale_storm))

    if fresh_source_count == 0 and (ups_ids or circuit_nodes):
        coverage = CoverageLevel.NONE
    elif (
        unmeasured_members
        or has_implausible_voltage
        or has_node_error
        or any(not u.fresh or u.frozen for u in ups_status_map.values())
    ):
        coverage = CoverageLevel.PARTIAL
    else:
        coverage = CoverageLevel.FULL

    # Single-fault 2N/N+1 failover reserve (covers measured/idle AND declared jobs!).
    failover_reserve_w = 0.0
    baseline_plus_jobs_w = circuit.unmeasured_allowance_w + missing_reserve_w + background_w
    for node in circuit_nodes:
        peer_fault = _peer_feed_faulted(node)
        job_share = _effective_job_share(node, circuit_id, failover_mode=True)
        measured_share = _effective_job_share(node, circuit_id, failover_mode=peer_fault)
        jobs_w = compute_node_jobs_power(topology, node.id, running_jobs)
        baseline_plus_jobs_w += node.idle_baseline_w * job_share + jobs_w * job_share
        if node.is_redundant_feed and not peer_fault:
            peer_share = max(0.0, 1.0 - measured_share)
            est = node_est_map[node.id]
            node_floor_w = max(
                est.wall_conservative_w if node_fresh_map[node.id] else 0.0,
                node.idle_baseline_w + jobs_w,
            )
            failover_reserve_w += node_floor_w * peer_share

    occupied_w = max(measured_total_w + failover_reserve_w, baseline_plus_jobs_w)
    util_eff_pct = (
        (occupied_w / limits.effective_limit_w * 100.0) if limits.effective_limit_w > 0 else 100.0
    )
    util_trip_pct = (occupied_w / limits.trip_limit_w * 100.0) if limits.trip_limit_w > 0 else 100.0

    # Classify state (fail-closed precedence).
    state = GridState.OK
    state_reasons: list[str] = []

    def _escalate(target: GridState, reason: str) -> None:
        nonlocal state
        if STATE_SEVERITY[target] > STATE_SEVERITY[state]:
            state = target
        state_reasons.append(reason)

    if coverage == CoverageLevel.NONE or storm_collectors:
        _escalate(
            GridState.FAIL_CLOSED_UNKNOWN,
            "stale_storm" if storm_collectors else "no_fresh_telemetry",
        )
    if any(u.low_battery for u in ups_status_map.values()):
        _escalate(GridState.CRITICAL, "ups_low_battery")
    if any(u.critical_flag for u in ups_status_map.values()):
        _escalate(GridState.CRITICAL, "ups_critical_status_flag")
    if occupied_w >= limits.trip_limit_w - FLOAT_EPS:
        _escalate(GridState.CRITICAL, "breaker_trip_limit_exceeded")
    elif occupied_w >= limits.fast_trip_w - FLOAT_EPS:
        _escalate(GridState.CRITICAL, "fast_trip_proximity")
    elif occupied_w >= limits.critical_w - FLOAT_EPS:
        _escalate(GridState.CRITICAL, "critical_threshold_exceeded")

    for uid, ust in ups_status_map.items():
        if ust.on_battery:
            bp = topology.ups_units[uid].battery_policy
            target = bp.on_battery_state
            if (
                (
                    ust.battery_charge_pct is not None
                    and ust.battery_charge_pct <= bp.low_battery_pct
                )
                or (
                    ust.battery_runtime_s is not None and ust.battery_runtime_s <= bp.shed_runtime_s
                )
            ) and STATE_SEVERITY[GridState.SHED] > STATE_SEVERITY[target]:
                target = GridState.SHED
            _escalate(target, f"ups[{uid}]:on_battery")

    if occupied_w >= limits.shed_w - FLOAT_EPS:
        _escalate(GridState.SHED, "shed_threshold_exceeded")
    if coverage == CoverageLevel.PARTIAL:
        if circuit.unknown_member_policy == "fail_closed_critical":
            _escalate(GridState.CRITICAL, "partial_coverage_fail_closed_critical")
        elif circuit.unknown_member_policy == "fail_closed_shed":
            _escalate(GridState.SHED, "partial_coverage_fail_closed_shed")
    if limits.brownout_active:
        _escalate(GridState.WARN, "brownout_voltage_sag")
    if limits.voltage_implausible:
        _escalate(GridState.WARN, "implausible_line_voltage")
    if occupied_w >= limits.warn_w - FLOAT_EPS:
        _escalate(GridState.WARN, "warn_threshold_exceeded")
    if frozen_collectors:
        _escalate(GridState.WARN, "frozen_gauge_fallback_active")

    return CircuitAssessment(
        circuit_id=circuit_id,
        limits=limits,
        state=state,
        state_reasons=tuple(dict.fromkeys(state_reasons)),
        coverage=coverage,
        measured_total_w=measured_total_w,
        ups_metered_w=ups_metered_total,
        host_estimated_w=host_est_total,
        unmeasured_allowance_w=circuit.unmeasured_allowance_w,
        missing_reserve_w=missing_reserve_w,
        background_w=background_w,
        failover_reserve_w=failover_reserve_w,
        baseline_plus_jobs_w=baseline_plus_jobs_w,
        occupied_w=occupied_w,
        utilization_eff_pct=util_eff_pct,
        utilization_trip_pct=util_trip_pct,
        uncertainty_margin_w=uncertainty_margin_w,
        used_non_wall_fallback=used_non_wall_fallback,
        unmeasured_members=tuple(unmeasured_members),
        stale_reasons=tuple(dict.fromkeys(stale_reasons)),
        frozen_collectors=frozen_collectors,
        stale_storm_collectors=storm_collectors,
        ups_statuses=tuple(ups_status_map[uid] for uid in sorted(ups_status_map)),
        node_estimates=tuple(node_est_map[nid] for nid in sorted(node_est_map)),
    )


def _ups_occupied_power(
    topology: Topology,
    ups_id: str,
    ups_status: UPSHealthStatus,
    snapshot: TelemetrySnapshot,
    running_jobs: Sequence[RunningJob],
    *,
    ref_now: float | None,
) -> float:
    _, fresh_or_jobs_w, conservative_w, _ = _ups_downstream_totals(
        topology, ups_id, snapshot, running_jobs, ref_now=ref_now
    )
    if ups_status.fresh and not ups_status.frozen and ups_status.meter_w is not None:
        return max(ups_status.meter_w, fresh_or_jobs_w)
    # Absent/stale/frozen UPS meter: NEVER fall back to 0 W! Roll up fresh node
    # estimates (with conservative multipliers) and TDP fallbacks for missing nodes.
    return max(ups_status.meter_w or 0.0, conservative_w)


def evaluate_admission(
    topology: Topology,
    live_telemetry: TelemetrySnapshot,
    running_jobs: Sequence[RunningJob],
    candidate_job: CandidateJob,
    *,
    now_epoch: float | None = None,
    active_starts_on_circuit: Mapping[str, int] | None = None,
    panel_limits_w: Mapping[str, float] | None = None,
    history: TelemetryHistory | None = None,
) -> AdmissionDecision:
    """Evaluate whether candidate_job can safely be admitted without tripping limits."""
    ref_now = now_epoch if now_epoch is not None else live_telemetry.generated_epoch

    if candidate_job.node_id not in topology.nodes:
        return AdmissionDecision(
            decision=AdmissionVerdict.DENY,
            job_id=candidate_job.job_id,
            node_id=candidate_job.node_id,
            workload_class=candidate_job.workload_class,
            priority_tier=candidate_job.priority_tier
            if candidate_job.priority_tier is not None
            else 4,
            circuits_checked=(),
            ups_units_checked=(),
            candidate_steady_w=0.0,
            candidate_inrush_w=0.0,
            candidate_reserved_w=0.0,
            provenance="unknown",
            uncertainty_margin_w=0.0,
            bottleneck_id=candidate_job.node_id,
            bottleneck_kind="policy",
            circuit_state=None,
            available_headroom_w=None,
            required_headroom_w=None,
            retry_after_s=None,
            earliest_safe_recommendation=(
                f"Declare node {candidate_job.node_id!r} in policy before dispatch."
            ),
            reasons=(f"unknown_node:{candidate_job.node_id}",),
            per_circuit_audit=(),
        )

    if candidate_job.workload_class not in topology.workload_classes:
        return AdmissionDecision(
            decision=AdmissionVerdict.DENY,
            job_id=candidate_job.job_id,
            node_id=candidate_job.node_id,
            workload_class=candidate_job.workload_class,
            priority_tier=candidate_job.priority_tier
            if candidate_job.priority_tier is not None
            else 4,
            circuits_checked=(),
            ups_units_checked=(),
            candidate_steady_w=0.0,
            candidate_inrush_w=0.0,
            candidate_reserved_w=0.0,
            provenance="unknown",
            uncertainty_margin_w=0.0,
            bottleneck_id=candidate_job.workload_class,
            bottleneck_kind="policy",
            circuit_state=None,
            available_headroom_w=None,
            required_headroom_w=None,
            retry_after_s=None,
            earliest_safe_recommendation=(
                f"Declare workload_class {candidate_job.workload_class!r} "
                "in policy before dispatch."
            ),
            reasons=(f"unknown_workload_class:{candidate_job.workload_class}",),
            per_circuit_audit=(),
        )

    node = topology.nodes[candidate_job.node_id]
    wc = topology.workload_classes[candidate_job.workload_class]
    tier_id = (
        candidate_job.priority_tier if candidate_job.priority_tier is not None else wc.priority_tier
    )
    if tier_id not in topology.priority_tiers:
        return AdmissionDecision(
            decision=AdmissionVerdict.DENY,
            job_id=candidate_job.job_id,
            node_id=candidate_job.node_id,
            workload_class=candidate_job.workload_class,
            priority_tier=tier_id,
            circuits_checked=(),
            ups_units_checked=(),
            candidate_steady_w=0.0,
            candidate_inrush_w=0.0,
            candidate_reserved_w=0.0,
            provenance="unknown",
            uncertainty_margin_w=0.0,
            bottleneck_id=str(tier_id),
            bottleneck_kind="policy",
            circuit_state=None,
            available_headroom_w=None,
            required_headroom_w=None,
            retry_after_s=None,
            earliest_safe_recommendation=f"Declare priority tier {tier_id} in policy.",
            reasons=(f"unknown_priority_tier:{tier_id}",),
            per_circuit_audit=(),
        )

    tier = topology.effective_priority_tier(tier_id)
    circuits_checked = tuple(sorted({feed.circuit_id for feed in node.circuit_feeds}))
    ups_checked = tuple(sorted(topology.node_ups_chain(node.id)))

    steady_w, inrush_w = _candidate_marginal_power(
        topology, node.id, running_jobs, candidate_job, wc
    )
    reserved_w = max(steady_w, inrush_w)

    # Check workload envelope hard cap.
    if wc.max_power_envelope_w is not None and reserved_w > wc.max_power_envelope_w + FLOAT_EPS:
        return AdmissionDecision(
            decision=AdmissionVerdict.DENY,
            job_id=candidate_job.job_id,
            node_id=node.id,
            workload_class=wc.id,
            priority_tier=tier_id,
            circuits_checked=circuits_checked,
            ups_units_checked=ups_checked,
            candidate_steady_w=steady_w,
            candidate_inrush_w=inrush_w,
            candidate_reserved_w=reserved_w,
            provenance="policy",
            uncertainty_margin_w=0.0,
            bottleneck_id=wc.id,
            bottleneck_kind="policy",
            circuit_state=None,
            available_headroom_w=wc.max_power_envelope_w,
            required_headroom_w=reserved_w - wc.max_power_envelope_w,
            retry_after_s=None,
            earliest_safe_recommendation=(
                f"Reduce job draw by {reserved_w - wc.max_power_envelope_w:.1f} W to stay within "
                f"max_power_envelope_w ({wc.max_power_envelope_w:.1f} W)."
            ),
            reasons=("exceeds_workload_max_power_envelope",),
            per_circuit_audit=(),
        )

    assessments: dict[str, CircuitAssessment] = {
        cid: assess_circuit(
            topology,
            cid,
            live_telemetry,
            running_jobs,
            now_epoch=ref_now,
            history=history,
        )
        for cid in circuits_checked
    }

    # Determine telemetry provenance for this candidate node.
    node_est = estimate_node_wall_power(node, live_telemetry.nodes.get(node.id))
    has_fresh_direct_ups = any(
        u.ups_id in ups_checked
        and u.fresh
        and not u.frozen
        and u.provenance == Provenance.WALL_UPS_W
        for a in assessments.values()
        for u in a.ups_statuses
    )
    if node_est.is_wall_direct:
        decision_provenance = node_est.provenance.value
    elif has_fresh_direct_ups:
        decision_provenance = Provenance.WALL_UPS_W.value
    else:
        decision_provenance = node_est.provenance.value
    total_uncertainty_w = sum(a.uncertainty_margin_w for a in assessments.values())

    reasons: list[str] = []
    audits: list[CircuitAdmissionCheck] = []
    final_verdict = AdmissionVerdict.ALLOW
    bottleneck_id: str | None = None
    bottleneck_kind: str | None = None
    bottleneck_state: str | None = None
    bottleneck_avail_w: float | None = None
    bottleneck_req_w: float | None = None
    retry_after_s: float | None = None
    recommendation: str | None = None

    def _record_issue(
        verdict: AdmissionVerdict,
        *,
        b_id: str,
        b_kind: str,
        b_state: str | None,
        avail_w: float | None,
        deficit_w: float | None,
        reason: str,
        retry_s: float | None,
        rec: str,
    ) -> None:
        nonlocal final_verdict, bottleneck_id, bottleneck_kind, bottleneck_state
        nonlocal bottleneck_avail_w, bottleneck_req_w, retry_after_s, recommendation
        reasons.append(reason)
        rank = {AdmissionVerdict.ALLOW: 0, AdmissionVerdict.DEFER: 1, AdmissionVerdict.DENY: 2}
        if rank[verdict] > rank[final_verdict]:
            final_verdict = verdict
            bottleneck_id = b_id
            bottleneck_kind = b_kind
            bottleneck_state = b_state
            bottleneck_avail_w = avail_w
            bottleneck_req_w = deficit_w
            retry_after_s = retry_s
            recommendation = rec

    # 1. Check disabled circuits and per-UPS hard rules (on-battery, low-battery, rated watts).
    for cid in circuits_checked:
        if not topology.circuits[cid].enabled:
            _record_issue(
                AdmissionVerdict.DENY,
                b_id=cid,
                b_kind="circuit",
                b_state=assessments[cid].state.value,
                avail_w=0.0,
                deficit_w=reserved_w,
                reason=f"circuit_disabled:{cid}",
                retry_s=None,
                rec=f"Circuit {cid} is disabled in policy; reschedule to an enabled circuit.",
            )

    for uid in ups_checked:
        ups_spec = topology.ups_units[uid]
        fresh_ds_w, _, _, has_fresh_ds = _ups_downstream_totals(
            topology, uid, live_telemetry, running_jobs, ref_now=ref_now
        )
        ust = evaluate_ups_health(
            topology,
            ups_spec,
            live_telemetry.ups.get(uid),
            snapshot_epoch=live_telemetry.generated_epoch,
            ref_now=ref_now,
            history=history,
            curr_downstream_w=fresh_ds_w if has_fresh_ds else None,
        )
        if ust.low_battery and tier_id > 0:
            _record_issue(
                AdmissionVerdict.DENY,
                b_id=uid,
                b_kind="ups",
                b_state=GridState.CRITICAL.value,
                avail_w=0.0,
                deficit_w=reserved_w,
                reason=f"ups_low_battery:{uid}",
                retry_s=None,
                rec=f"UPS {uid} is low battery; deny non-P0 dispatch until utility power recovers.",
            )
        elif ust.on_battery and (not wc.allow_on_battery or wc.requires_ups_online):
            _record_issue(
                AdmissionVerdict.DENY,
                b_id=uid,
                b_kind="ups",
                b_state=ups_spec.battery_policy.on_battery_state.value,
                avail_w=0.0,
                deficit_w=reserved_w,
                reason=f"ups_on_battery_policy:{uid}",
                retry_s=None,
                rec=(
                    f"UPS {uid} is on battery (OB) and workload {wc.id!r} requires online "
                    "utility power; wait for OL transition and recharge hold."
                ),
            )
        elif (
            ust.on_battery
            and ups_spec.battery_policy.on_battery_state == GridState.CRITICAL
            and tier_id > 0
        ):
            _record_issue(
                AdmissionVerdict.DENY,
                b_id=uid,
                b_kind="ups",
                b_state=GridState.CRITICAL.value,
                avail_w=0.0,
                deficit_w=reserved_w,
                reason=f"ups_on_battery_critical:{uid}",
                retry_s=None,
                rec=f"UPS {uid} policy enforces CRITICAL on battery; block non-P0 jobs.",
            )

        ups_ceiling_w = ups_spec.rated_active_ceiling_w
        ups_occ_w = _ups_occupied_power(
            topology, uid, ust, live_telemetry, running_jobs, ref_now=ref_now
        )
        ups_proj_w = ups_occ_w + reserved_w
        ups_avail_w = ups_ceiling_w - ups_occ_w
        if ups_proj_w > ups_ceiling_w + FLOAT_EPS:
            deficit = ups_proj_w - ups_ceiling_w
            has_live_evidence = ust.fresh or ust.frozen or has_fresh_ds
            ups_verdict = AdmissionVerdict.DENY if has_live_evidence else AdmissionVerdict.DEFER
            ups_reason = (
                f"exceeds_ups_hard_rating:{uid}"
                if has_live_evidence
                else f"telemetry_stale_ups_fallback_exceeds_rating:{uid}"
            )
            ups_retry_s = None if has_live_evidence else topology.defaults.freshness.max_stale_s
            _record_issue(
                ups_verdict,
                b_id=uid,
                b_kind="ups" if has_live_evidence else "telemetry",
                b_state=assessments[ups_spec.circuit_id].state.value,
                avail_w=ups_avail_w,
                deficit_w=deficit,
                reason=ups_reason,
                retry_s=ups_retry_s,
                rec=(
                    f"Exceeds UPS {uid} rated ceiling ({ups_ceiling_w:.1f} W) by {deficit:.1f} W "
                    f"(free >= {deficit:.1f} W or move workload off {uid})."
                    if has_live_evidence
                    else f"Restore fresh telemetry on UPS {uid} before retrying admission."
                ),
            )

    # 2. Check every circuit feeding the node (100% single-fault reserve on redundant feeds).
    for cid in circuits_checked:
        c_spec = topology.circuits[cid]
        assessment = assessments[cid]
        limits = assessment.limits
        higher_priority_reserve_pct = sum(
            spec.reserve_pct_of_continuous
            for tid, spec in topology.priority_tiers.items()
            if tid < tier_id
        )
        tier_reserve_w = (
            0.0
            if tier_id == 0
            else limits.effective_limit_w * (min(99.0, higher_priority_reserve_pct) / 100.0)
        )
        effective_ceiling_w = max(0.0, limits.effective_limit_w - tier_reserve_w)
        avail_w = effective_ceiling_w - assessment.occupied_w
        proj_w = assessment.occupied_w + reserved_w
        req_with_margin = reserved_w + wc.min_headroom_w

        c_verdict = AdmissionVerdict.ALLOW
        c_reason = "ok"

        if not assessment.stale_reasons and assessment.coverage == CoverageLevel.NONE:
            c_verdict = AdmissionVerdict.DEFER
            c_reason = f"telemetry_missing_fail_closed:{cid}"
        elif assessment.state == GridState.FAIL_CLOSED_UNKNOWN and (
            GridState.FAIL_CLOSED_UNKNOWN not in tier.admit_in_states
            or assessment.coverage == CoverageLevel.NONE
        ):
            c_verdict = AdmissionVerdict.DEFER
            c_reason = f"telemetry_stale_fail_closed:{cid}"
        elif (
            assessment.coverage == CoverageLevel.PARTIAL
            and not wc.allow_partial_coverage
            and tier_id > 0
            and c_spec.unknown_member_policy != "reserve_tdp"
        ):
            c_verdict = AdmissionVerdict.DEFER
            c_reason = f"partial_telemetry_coverage:{cid}"

        if reserved_w > effective_ceiling_w + FLOAT_EPS:
            c_verdict = AdmissionVerdict.DENY
            c_reason = f"exceeds_empty_circuit_continuous_limit:{cid}"
            deficit = reserved_w - effective_ceiling_w
            _record_issue(
                c_verdict,
                b_id=cid,
                b_kind="circuit",
                b_state=assessment.state.value,
                avail_w=avail_w,
                deficit_w=deficit,
                reason=c_reason,
                retry_s=None,
                rec=(
                    f"Job alone ({reserved_w:.1f} W) exceeds {cid} continuous limit "
                    f"({effective_ceiling_w:.1f} W) by {deficit:.1f} W."
                ),
            )
        elif proj_w > limits.trip_limit_w + FLOAT_EPS:
            c_verdict = AdmissionVerdict.DENY
            c_reason = f"exceeds_circuit_trip_ceiling:{cid}"
            deficit = proj_w - limits.trip_limit_w
            _record_issue(
                c_verdict,
                b_id=cid,
                b_kind="circuit",
                b_state=assessment.state.value,
                avail_w=limits.trip_limit_w - assessment.occupied_w,
                deficit_w=deficit,
                reason=c_reason,
                retry_s=None,
                rec=(
                    f"Projected load ({proj_w:.1f} W) exceeds {cid} hard trip ceiling "
                    f"({limits.trip_limit_w:.1f} W) by {deficit:.1f} W."
                ),
            )
        elif c_verdict != AdmissionVerdict.ALLOW:
            wait_s = topology.defaults.freshness.max_stale_s
            _record_issue(
                c_verdict,
                b_id=cid,
                b_kind="telemetry",
                b_state=assessment.state.value,
                avail_w=avail_w,
                deficit_w=max(0.0, req_with_margin - avail_w),
                reason=c_reason,
                retry_s=wait_s,
                rec=f"Restore fresh complete telemetry on {cid} before retrying admission.",
            )
        elif req_with_margin > avail_w + FLOAT_EPS:
            c_verdict = AdmissionVerdict.DEFER
            deficit = req_with_margin - avail_w
            c_reason = f"insufficient_continuous_headroom:{cid}"
            _record_issue(
                c_verdict,
                b_id=cid,
                b_kind="circuit",
                b_state=assessment.state.value,
                avail_w=avail_w,
                deficit_w=deficit,
                reason=c_reason,
                retry_s=topology.defaults.state_machine.exit_dwell_s,
                rec=(
                    f"Free >= {deficit:.1f} W on {cid} (available {avail_w:.1f} W, "
                    f"required {req_with_margin:.1f} W against {effective_ceiling_w:.1f} W "
                    "continuous limit)."
                ),
            )
        elif assessment.state not in tier.admit_in_states:
            c_verdict = AdmissionVerdict.DEFER
            c_reason = f"circuit_state_blocks_tier:{cid}:{assessment.state.value}"
            _record_issue(
                c_verdict,
                b_id=cid,
                b_kind="circuit",
                b_state=assessment.state.value,
                avail_w=avail_w,
                deficit_w=max(0.0, req_with_margin - avail_w),
                reason=c_reason,
                retry_s=topology.defaults.state_machine.exit_dwell_s,
                rec=(
                    f"Wait for {cid} to recover from {assessment.state.value} "
                    f"(dwell {topology.defaults.state_machine.exit_dwell_s:.0f}s) "
                    f"before admitting tier P{tier_id}."
                ),
            )
        else:
            max_starts = (
                c_spec.max_concurrent_starts
                if c_spec.max_concurrent_starts is not None
                else topology.defaults.stagger.max_concurrent_starts
            )
            active_starts = active_starts_on_circuit.get(cid, 0) if active_starts_on_circuit else 0
            if active_starts >= max_starts:
                inrush_win = (
                    c_spec.inrush_window_s
                    if c_spec.inrush_window_s is not None
                    else topology.defaults.stagger.inrush_window_s
                )
                c_verdict = AdmissionVerdict.DEFER
                c_reason = f"stagger_token_bucket_full:{cid}"
                _record_issue(
                    c_verdict,
                    b_id=cid,
                    b_kind="circuit",
                    b_state=assessment.state.value,
                    avail_w=avail_w,
                    deficit_w=0.0,
                    reason=c_reason,
                    retry_s=inrush_win,
                    rec=(
                        f"Wait {inrush_win:.1f}s for inrush stagger slot on {cid} "
                        f"({active_starts}/{max_starts} active starts)."
                    ),
                )

        audits.append(
            CircuitAdmissionCheck(
                circuit_id=cid,
                state=assessment.state,
                coverage=assessment.coverage,
                effective_limit_w=limits.effective_limit_w,
                trip_limit_w=limits.trip_limit_w,
                occupied_w=assessment.occupied_w,
                tier_reserve_w=tier_reserve_w,
                available_headroom_w=avail_w,
                projected_w=proj_w,
                passed=c_verdict == AdmissionVerdict.ALLOW,
                verdict=c_verdict,
                reason=c_reason,
            )
        )

    # 3. Check shared upstream panel group cap only when explicitly declared.
    if panel_limits_w:
        checked_panels: set[str] = set()
        for cid in circuits_checked:
            panel_group = topology.circuits[cid].shared_panel_group
            if panel_group is None or panel_group in checked_panels:
                continue
            if panel_group not in panel_limits_w:
                continue
            checked_panels.add(panel_group)
            cap_w = float(panel_limits_w[panel_group])
            group_circuits = topology.panel_group_circuits(panel_group)
            group_occ = sum(
                (
                    assessments[gcid]
                    if gcid in assessments
                    else assess_circuit(
                        topology, gcid, live_telemetry, running_jobs, now_epoch=ref_now
                    )
                ).occupied_w
                for gcid in group_circuits
            )
            group_avail = cap_w - group_occ
            if reserved_w > cap_w + FLOAT_EPS:
                deficit = reserved_w - cap_w
                _record_issue(
                    AdmissionVerdict.DENY,
                    b_id=panel_group,
                    b_kind="panel",
                    b_state=None,
                    avail_w=group_avail,
                    deficit_w=deficit,
                    reason=f"exceeds_empty_panel_limit:{panel_group}",
                    retry_s=None,
                    rec=(
                        f"Job alone ({reserved_w:.1f} W) exceeds shared panel "
                        f"{panel_group} cap ({cap_w:.1f} W)."
                    ),
                )
            elif group_occ + reserved_w > cap_w + FLOAT_EPS:
                deficit = (group_occ + reserved_w) - cap_w
                _record_issue(
                    AdmissionVerdict.DEFER,
                    b_id=panel_group,
                    b_kind="panel",
                    b_state=None,
                    avail_w=group_avail,
                    deficit_w=deficit,
                    reason=f"insufficient_panel_headroom:{panel_group}",
                    retry_s=topology.defaults.state_machine.exit_dwell_s,
                    rec=(
                        f"Free >= {deficit:.1f} W across shared panel {panel_group} "
                        f"(occupied {group_occ:.1f} W / cap {cap_w:.1f} W)."
                    ),
                )

    if final_verdict == AdmissionVerdict.ALLOW and node_est.thermal_throttled:
        reasons.append("warning_node_thermal_throttling_observed")

    if final_verdict == AdmissionVerdict.ALLOW and not reasons:
        reasons.append("admitted_within_all_constraints")
    if final_verdict == AdmissionVerdict.ALLOW and bottleneck_avail_w is None and audits:
        bottleneck_avail_w = min(a.available_headroom_w for a in audits)

    return AdmissionDecision(
        decision=final_verdict,
        job_id=candidate_job.job_id,
        node_id=node.id,
        workload_class=wc.id,
        priority_tier=tier_id,
        circuits_checked=circuits_checked,
        ups_units_checked=ups_checked,
        candidate_steady_w=steady_w,
        candidate_inrush_w=inrush_w,
        candidate_reserved_w=reserved_w,
        provenance=decision_provenance,
        uncertainty_margin_w=total_uncertainty_w,
        bottleneck_id=bottleneck_id,
        bottleneck_kind=bottleneck_kind,
        circuit_state=bottleneck_state,
        available_headroom_w=bottleneck_avail_w,
        required_headroom_w=bottleneck_req_w,
        retry_after_s=retry_after_s,
        earliest_safe_recommendation=recommendation,
        reasons=tuple(dict.fromkeys(reasons)),
        per_circuit_audit=tuple(audits),
    )


def _job_is_protected(job: RunningJob, wc: WorkloadClassSpec) -> bool:
    tier_id = job.priority_tier if job.priority_tier is not None else wc.priority_tier
    if tier_id == 0:
        return True
    if job.protected_reservation:
        return True
    preemptible = job.preemptible if job.preemptible is not None else wc.preemptible
    return not preemptible


def _job_ups_on_circuit(node: NodeSpec, circuit_id: str, topology: Topology) -> str | None:
    for feed in node.circuit_feeds:
        if feed.circuit_id != circuit_id:
            continue
        if feed.ups_id is not None:
            return feed.ups_id
        if feed.pdu_id is not None:
            return topology.pdus[feed.pdu_id].parent_ups_id
    return None


def _fail_closed_tier_shed_eligible(
    mode: str, tier_id: int, shed_in_states: frozenset[GridState]
) -> bool:
    if tier_id == 0:
        return False
    if mode == "freeze_admissions":
        return False
    if mode == "critical_drain":
        return True
    # shed_non_critical: obey declared shed_in_states and always cover P3/P4
    return GridState.FAIL_CLOSED_UNKNOWN in shed_in_states or tier_id >= 3


def plan_shedding(
    topology: Topology,
    live_telemetry: TelemetrySnapshot,
    running_jobs: Sequence[RunningJob],
    *,
    now_epoch: float | None = None,
    circuit_ids: Sequence[str] | None = None,
    history: TelemetryHistory | None = None,
) -> ShedPlan:
    """Compute a deterministic minimum-disruption priority-ordered shedding plan."""
    ref_now = now_epoch if now_epoch is not None else live_telemetry.generated_epoch
    selected_circuits = (
        tuple(sorted(circuit_ids)) if circuit_ids is not None else tuple(sorted(topology.circuits))
    )

    active_jobs = list(running_jobs)
    already_shed_ids: set[str] = set()
    circuit_plans: list[CircuitShedPlan] = []
    all_actions: list[ShedAction] = []
    global_protected: set[str] = set()
    order_counter = 1

    for cid in selected_circuits:
        c_spec = topology.circuits[cid]
        assessment = assess_circuit(
            topology, cid, live_telemetry, active_jobs, now_epoch=ref_now, history=history
        )
        state = assessment.state
        margin = topology.recovery_margin_pct(cid)
        th = c_spec.thresholds_pct
        eff_w = assessment.limits.effective_limit_w

        def _peer_faulted_shed(node: NodeSpec, target_cid: str = cid) -> bool:
            if not node.is_redundant_feed:
                return False
            for feed in node.circuit_feeds:
                if feed.circuit_id == target_cid:
                    continue
                peer_ups = feed.ups_id
                if peer_ups is None and feed.pdu_id is not None:
                    peer_ups = topology.pdus[feed.pdu_id].parent_ups_id
                if peer_ups is not None:
                    peer_st = evaluate_ups_health(
                        topology,
                        topology.ups_units[peer_ups],
                        live_telemetry.ups.get(peer_ups),
                        snapshot_epoch=live_telemetry.generated_epoch,
                        ref_now=ref_now,
                        history=history,
                    )
                    if (
                        not peer_st.fresh
                        or peer_st.on_battery
                        or peer_st.low_battery
                        or peer_st.critical_flag
                    ):
                        return True
            return False

        # Identify UPS states on this circuit.
        ob_ups_ids = {u.ups_id for u in assessment.ups_statuses if u.on_battery}
        lb_ups_ids = {u.ups_id for u in assessment.ups_statuses if u.low_battery}
        overloaded_ups: dict[str, float] = {}
        target_w = eff_w

        if state == GridState.OK and not ob_ups_ids and not lb_ups_ids:
            # Check whether any individual UPS exceeds 90% rated active watts.
            for ust in assessment.ups_statuses:
                spec = topology.ups_units[ust.ups_id]
                occ = _ups_occupied_power(
                    topology, ust.ups_id, ust, live_telemetry, active_jobs, ref_now=ref_now
                )
                if occ > spec.rated_active_ceiling_w * 0.90 + FLOAT_EPS:
                    overloaded_ups[ust.ups_id] = spec.rated_active_ceiling_w * max(
                        0.50, (85.0 - margin) / 100.0
                    )
            if not overloaded_ups:
                circuit_plans.append(
                    CircuitShedPlan(
                        circuit_id=cid,
                        state=state,
                        target_w=eff_w,
                        starting_w=assessment.occupied_w,
                        projected_post_shed_w=assessment.occupied_w,
                        freed_w=0.0,
                        residual_deficit_w=0.0,
                        shed_triggered=False,
                        victims=(),
                        protected_jobs=(),
                        reasons=("circuit_ok_no_shed_needed",),
                    )
                )
                continue
        elif state == GridState.WARN:
            target_w = eff_w * (max(10.0, th.warn_pct - margin) / 100.0)
        elif state == GridState.SHED:
            target_w = eff_w * (max(10.0, th.shed_pct - margin) / 100.0)
        elif state in {GridState.CRITICAL, GridState.FAIL_CLOSED_UNKNOWN}:
            target_w = eff_w * (max(10.0, th.warn_pct - margin) / 100.0)

        for uid in ob_ups_ids:
            spec = topology.ups_units[uid]
            overloaded_ups[uid] = 0.0 if uid in lb_ups_ids else spec.rated_active_ceiling_w * 0.50
        for ust in assessment.ups_statuses:
            if ust.ups_id not in overloaded_ups:
                spec = topology.ups_units[ust.ups_id]
                occ = _ups_occupied_power(
                    topology, ust.ups_id, ust, live_telemetry, active_jobs, ref_now=ref_now
                )
                if occ > spec.rated_active_ceiling_w * 0.90 + FLOAT_EPS:
                    overloaded_ups[ust.ups_id] = spec.rated_active_ceiling_w * max(
                        0.50, (85.0 - margin) / 100.0
                    )

        plan_reasons = list(assessment.state_reasons)
        for uid in sorted(overloaded_ups):
            if uid not in ob_ups_ids and uid not in lb_ups_ids:
                plan_reasons.append(f"ups[{uid}]:above_90pct_rating")

        circuit_jobs = [
            job
            for job in active_jobs
            if job.job_id not in already_shed_ids
            and job.node_id in topology.nodes
            and any(f.circuit_id == cid for f in topology.nodes[job.node_id].circuit_feeds)
        ]

        protected_here: list[str] = []
        eligible: list[
            tuple[
                tuple[int, int, int, float, float, str], RunningJob, WorkloadClassSpec, bool, float
            ]
        ] = []

        measured_with_failover_w = assessment.measured_total_w + assessment.failover_reserve_w
        measured_dominant = measured_with_failover_w >= assessment.baseline_plus_jobs_w

        for job in circuit_jobs:
            if job.workload_class not in topology.workload_classes:
                continue
            wc = topology.workload_classes[job.workload_class]
            tier_id = job.priority_tier if job.priority_tier is not None else wc.priority_tier
            if _job_is_protected(job, wc):
                protected_here.append(job.job_id)
                global_protected.add(job.job_id)
                continue

            tier = topology.effective_priority_tier(tier_id)
            node = topology.nodes[job.node_id]
            job_ups_id = _job_ups_on_circuit(node, cid, topology)
            node_ups_set = set(topology.node_ups_chain(node.id))
            ups_is_ob = bool(
                (job_ups_id is not None and (job_ups_id in ob_ups_ids or job_ups_id in lb_ups_ids))
                or (ob_ups_ids & node_ups_set)
            )
            on_overloaded_ups = bool(set(overloaded_ups) & node_ups_set)
            mandatory_ob = ups_is_ob and (not wc.allow_on_battery or wc.requires_ups_online)

            if state == GridState.FAIL_CLOSED_UNKNOWN:
                state_eligible = _fail_closed_tier_shed_eligible(
                    topology.defaults.fail_closed_mode, tier_id, tier.shed_in_states
                )
            else:
                state_eligible = (
                    state in tier.shed_in_states
                    or mandatory_ob
                    or (bool(lb_ups_ids) and tier_id > 0)
                    or (on_overloaded_ups and tier_id >= 2)
                )

            if not state_eligible:
                continue

            checkpoint = (
                job.checkpoint_supported
                if job.checkpoint_supported is not None
                else wc.checkpoint_supported
            )
            before_node = compute_node_jobs_power(topology, node.id, active_jobs)
            after_node = compute_node_jobs_power(
                topology, node.id, [j for j in active_jobs if j.job_id != job.job_id]
            )
            peer_fault = _peer_faulted_shed(node)
            credit_share = _effective_job_share(
                node, cid, failover_mode=peer_fault or not measured_dominant
            )
            solo_freed_w = max(0.0, (before_node - after_node) * credit_share)

            sort_key = (
                -tier.drain_order,
                -tier_id,
                0 if checkpoint else 1,
                -round(solo_freed_w, 6),
                -job.started_epoch,
                job.job_id,
            )
            eligible.append((sort_key, job, wc, mandatory_ob, solo_freed_w))

        eligible.sort(key=lambda item: item[0])

        # Track steady measured, failover reserve, and reserved ledgers separately on the
        # exact same occupied_w basis used by assess_circuit so R2-B1/B5 stay consistent.
        steady_measured_w = assessment.measured_total_w
        failover_reserve_ledger_w = assessment.failover_reserve_w
        measured_ledger_w = steady_measured_w + failover_reserve_ledger_w
        reserved_ledger_w = assessment.baseline_plus_jobs_w
        starting_w = assessment.occupied_w
        freed_total = 0.0
        victims: list[ShedAction] = []
        fast_kill = state == GridState.CRITICAL and (
            assessment.occupied_w >= assessment.limits.fast_trip_w - FLOAT_EPS or bool(lb_ups_ids)
        )

        # Compute current UPS occupied watt estimates for target tracking.
        ups_occ_map: dict[str, float] = {}
        for uid in overloaded_ups:
            ust_opt = next((u for u in assessment.ups_statuses if u.ups_id == uid), None)
            if ust_opt is not None:
                ups_occ_map[uid] = _ups_occupied_power(
                    topology, uid, ust_opt, live_telemetry, active_jobs, ref_now=ref_now
                )

        def _ups_needs_shed(uid_map: Mapping[str, float], target_map: Mapping[str, float]) -> bool:
            return any(uid_map.get(uid, 0.0) > tgt + FLOAT_EPS for uid, tgt in target_map.items())

        for _, job, wc, mandatory_ob, _ in eligible:
            need_more_circuit_w = (
                measured_ledger_w > target_w + FLOAT_EPS or reserved_ledger_w > target_w + FLOAT_EPS
            )
            need_more_ups_w = _ups_needs_shed(ups_occ_map, overloaded_ups)
            if not need_more_circuit_w and not need_more_ups_w and not mandatory_ob:
                continue

            node = topology.nodes[job.node_id]
            tier_id = job.priority_tier if job.priority_tier is not None else wc.priority_tier
            tier = topology.effective_priority_tier(tier_id)
            checkpoint = (
                job.checkpoint_supported
                if job.checkpoint_supported is not None
                else wc.checkpoint_supported
            )

            before_node = compute_node_jobs_power(topology, node.id, active_jobs)
            remaining = [j for j in active_jobs if j.job_id != job.job_id]
            after_node = compute_node_jobs_power(topology, node.id, remaining)
            node_freed_w = max(0.0, before_node - after_node)

            peer_fault = _peer_faulted_shed(node)
            measured_share = _effective_job_share(node, cid, failover_mode=peer_fault)
            failover_share = _effective_job_share(node, cid, failover_mode=True)
            measured_freed_w = node_freed_w * measured_share
            reserved_freed_w = node_freed_w * failover_share
            failover_freed_w = 0.0
            if node.is_redundant_feed and not peer_fault:
                peer_share = max(0.0, 1.0 - measured_share)
                node_est = next(
                    (ne for ne in assessment.node_estimates if ne.node_id == node.id), None
                )
                wall_floor = (
                    node_est.wall_conservative_w
                    if (node_est is not None and node_est.provenance != Provenance.TDP_FALLBACK)
                    else 0.0
                )
                floor_before = max(wall_floor, node.idle_baseline_w + before_node)
                floor_after = max(wall_floor, node.idle_baseline_w + after_node)
                failover_freed_w = max(0.0, floor_before - floor_after) * peer_share
            reported_freed_w = measured_freed_w if measured_dominant else reserved_freed_w

            active_jobs = remaining
            already_shed_ids.add(job.job_id)
            steady_measured_w = max(0.0, steady_measured_w - measured_freed_w)
            failover_reserve_ledger_w = max(0.0, failover_reserve_ledger_w - failover_freed_w)
            measured_ledger_w = steady_measured_w + failover_reserve_ledger_w
            reserved_ledger_w = max(0.0, reserved_ledger_w - reserved_freed_w)
            freed_total += reported_freed_w
            for uid in list(ups_occ_map):
                if _node_feed_on_ups(node, uid, topology):
                    ups_occ_map[uid] = max(0.0, ups_occ_map[uid] - measured_freed_w)

            if fast_kill and tier.hard_kill_after_s is not None:
                action_kind = "immediate_kill"
            elif checkpoint:
                action_kind = "checkpoint_drain"
            else:
                action_kind = "graceful_drain"

            if mandatory_ob:
                action_reason = "ups_on_battery_disallow_policy"
            elif lb_ups_ids:
                action_reason = "ups_low_battery_preservation"
            elif state == GridState.FAIL_CLOSED_UNKNOWN:
                action_reason = "fail_closed_unknown_telemetry"
            elif state == GridState.CRITICAL:
                action_reason = "critical_breaker_protection"
            elif state == GridState.SHED:
                action_reason = "shed_threshold_relief"
            elif state == GridState.WARN:
                action_reason = "warn_opportunistic_shed"
            else:
                action_reason = "ups_overload_relief"

            victims.append(
                ShedAction(
                    order=order_counter,
                    job_id=job.job_id,
                    node_id=node.id,
                    workload_class=wc.id,
                    circuit_id=cid,
                    ups_id=_job_ups_on_circuit(node, cid, topology),
                    priority_tier=tier_id,
                    drain_order=tier.drain_order,
                    checkpoint_supported=checkpoint,
                    action_kind=action_kind,
                    hard_kill_after_s=tier.hard_kill_after_s,
                    estimated_freed_w=reported_freed_w,
                    reason=action_reason,
                )
            )
            order_counter += 1

        all_actions.extend(victims)
        post_assessment = assess_circuit(
            topology, cid, live_telemetry, active_jobs, now_epoch=ref_now, history=history
        )
        current_w = max(measured_ledger_w, reserved_ledger_w, post_assessment.occupied_w)
        residual_w = max(0.0, current_w - target_w)
        circuit_plans.append(
            CircuitShedPlan(
                circuit_id=cid,
                state=state,
                target_w=target_w,
                starting_w=starting_w,
                projected_post_shed_w=current_w,
                freed_w=freed_total,
                residual_deficit_w=residual_w,
                shed_triggered=bool(victims),
                victims=tuple(victims),
                protected_jobs=tuple(sorted(set(protected_here))),
                reasons=tuple(dict.fromkeys(plan_reasons)),
            )
        )

    total_freed = sum(v.estimated_freed_w for v in all_actions)
    return ShedPlan(
        generated_epoch=ref_now,
        shed_required=bool(all_actions),
        total_jobs_shed=len(all_actions),
        total_freed_w=total_freed,
        victims=tuple(all_actions),
        protected_jobs=tuple(sorted(global_protected)),
        circuits=tuple(circuit_plans),
    )
