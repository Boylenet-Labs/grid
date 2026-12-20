"""Deterministic discrete-event power-aware trace simulator for Boylenet Grid."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from grid.model import (
    STATE_SEVERITY,
    AdmissionVerdict,
    CandidateJob,
    GridState,
    GridValueError,
    NodeTelemetry,
    RunningJob,
    TelemetryHistory,
    TelemetrySnapshot,
    Topology,
    UPSHistoryPoint,
    UPSTelemetry,
    estimate_node_wall_power,
    optional_finite,
    require_finite,
    ups_input_power_w,
)
from grid.solver import (
    assess_circuit,
    compute_node_jobs_power,
    evaluate_admission,
    plan_shedding,
)


@dataclass(slots=True)
class _CircuitFSM:
    state: GridState = GridState.OK
    candidate_state: GridState | None = None
    candidate_since_s: float = 0.0
    last_transition_s: float = 0.0
    recharge_since_s: float | None = None


@dataclass(slots=True)
class _SimJob:
    job: RunningJob
    ends_at_s: float | None
    inrush_expires_s: float


@dataclass(frozen=True, slots=True)
class SimulationReport:
    """Summary metrics, invariants, and step log produced by simulate_scenario."""

    scenario_id: str
    policy_id: str
    duration_s: float
    breaker_trips: int
    ups_overloads: int
    max_circuit_util_pct: dict[str, float]
    max_circuit_trip_pct: dict[str, float]
    max_ups_util_pct: dict[str, float]
    decisions_allow: int
    decisions_defer: int
    decisions_deny: int
    jobs_completed: int
    jobs_shed: int
    protected_jobs_preserved: tuple[str, ...]
    state_transitions: tuple[dict[str, Any], ...]
    decisions: tuple[dict[str, Any], ...]
    shed_events: tuple[dict[str, Any], ...]
    timeline: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "policy_id": self.policy_id,
            "duration_s": round(self.duration_s, 3),
            "breaker_trips": self.breaker_trips,
            "ups_overloads": self.ups_overloads,
            "max_circuit_util_pct": {
                k: round(v, 2) for k, v in sorted(self.max_circuit_util_pct.items())
            },
            "max_circuit_trip_pct": {
                k: round(v, 2) for k, v in sorted(self.max_circuit_trip_pct.items())
            },
            "max_ups_util_pct": {k: round(v, 2) for k, v in sorted(self.max_ups_util_pct.items())},
            "decisions_allow": self.decisions_allow,
            "decisions_defer": self.decisions_defer,
            "decisions_deny": self.decisions_deny,
            "jobs_completed": self.jobs_completed,
            "jobs_shed": self.jobs_shed,
            "protected_jobs_preserved": list(self.protected_jobs_preserved),
            "state_transitions": list(self.state_transitions),
            "decisions": list(self.decisions),
            "shed_events": list(self.shed_events),
            "timeline": list(self.timeline),
        }


def _step_down_one(current: GridState, target: GridState) -> GridState:
    order = (GridState.OK, GridState.WARN, GridState.SHED, GridState.CRITICAL)
    if current == GridState.FAIL_CLOSED_UNKNOWN:
        return target
    if current in order and target in order:
        curr_idx = order.index(current)
        tgt_idx = order.index(target)
        if tgt_idx < curr_idx:
            return order[curr_idx - 1]
    return target


def _update_fsm(
    topology: Topology,
    fsm: _CircuitFSM,
    *,
    circuit_id: str,
    observed_state: GridState,
    occupied_w: float,
    effective_limit_w: float,
    trip_limit_w: float,
    has_ob: bool,
    has_lb: bool,
    t_s: float,
    transitions: list[dict[str, Any]],
) -> GridState:
    sm = topology.defaults.state_machine
    c_spec = topology.circuits[circuit_id]
    margin = topology.recovery_margin_pct(circuit_id)
    th = c_spec.thresholds_pct
    util_pct = (occupied_w / effective_limit_w * 100.0) if effective_limit_w > 0 else 100.0
    trip_pct = (occupied_w / trip_limit_w * 100.0) if trip_limit_w > 0 else 100.0

    # Immediate (0 s dwell) escalations: fail-closed unknown, OB, LB, and fast-trip.
    immediate = (
        observed_state == GridState.FAIL_CLOSED_UNKNOWN
        or has_lb
        or has_ob
        or trip_pct >= sm.fast_trip_pct_of_trip_limit
    )

    if STATE_SEVERITY[observed_state] > STATE_SEVERITY[fsm.state]:
        if immediate:
            prev = fsm.state
            fsm.state = observed_state
            fsm.candidate_state = None
            fsm.last_transition_s = t_s
            transitions.append(
                {
                    "t_s": round(t_s, 3),
                    "circuit_id": circuit_id,
                    "from_state": prev.value,
                    "to_state": fsm.state.value,
                    "mode": "immediate",
                }
            )
            return fsm.state

        if observed_state == GridState.CRITICAL:
            dwell = sm.enter_critical_dwell_s
        elif observed_state == GridState.SHED:
            dwell = sm.enter_shed_dwell_s
        else:
            dwell = sm.enter_warn_dwell_s

        if fsm.candidate_state != observed_state:
            fsm.candidate_state = observed_state
            fsm.candidate_since_s = t_s
        if t_s - fsm.candidate_since_s >= dwell:
            prev = fsm.state
            fsm.state = observed_state
            fsm.candidate_state = None
            fsm.last_transition_s = t_s
            transitions.append(
                {
                    "t_s": round(t_s, 3),
                    "circuit_id": circuit_id,
                    "from_state": prev.value,
                    "to_state": fsm.state.value,
                    "mode": "dwell_enter",
                }
            )
        return fsm.state

    if STATE_SEVERITY[observed_state] < STATE_SEVERITY[fsm.state]:
        # Enforce recovery hysteresis gap and minimum hold before stepping down.
        if fsm.state == GridState.CRITICAL:
            exit_cap_pct = th.critical_pct - margin
        elif fsm.state == GridState.SHED:
            exit_cap_pct = th.shed_pct - margin
        elif fsm.state == GridState.WARN:
            exit_cap_pct = th.warn_pct - margin
        else:
            exit_cap_pct = th.warn_pct - margin

        below_exit = util_pct < exit_cap_pct
        held_enough = (t_s - fsm.last_transition_s) >= sm.min_state_hold_s
        if below_exit and held_enough:
            next_state = _step_down_one(fsm.state, observed_state)
            if fsm.candidate_state != next_state:
                fsm.candidate_state = next_state
                fsm.candidate_since_s = t_s
            if t_s - fsm.candidate_since_s >= sm.exit_dwell_s:
                prev = fsm.state
                fsm.state = next_state
                fsm.candidate_state = None
                fsm.last_transition_s = t_s
                transitions.append(
                    {
                        "t_s": round(t_s, 3),
                        "circuit_id": circuit_id,
                        "from_state": prev.value,
                        "to_state": fsm.state.value,
                        "mode": "hysteresis_exit",
                    }
                )
        else:
            fsm.candidate_state = None
        return fsm.state

    fsm.candidate_state = None
    return fsm.state


def _recompute_ups_power(
    topology: Topology,
    ups_id: str,
    active_jobs: list[RunningJob],
    extra_w: float,
) -> float:
    """Return UPS output active watts (matching ups.realpower output-side semantics)."""
    downstream = 0.0
    for node in topology.nodes.values():
        matched = False
        share = 0.0
        for feed in node.circuit_feeds:
            direct = feed.ups_id
            if direct is None and feed.pdu_id is not None:
                direct = topology.pdus[feed.pdu_id].parent_ups_id
            if direct is None:
                continue
            if direct == ups_id or ups_id in topology.ups_ancestors(direct):
                matched = True
                share += feed.feed_share
        if matched:
            eff_share = 1.0 if not node.is_redundant_feed else min(1.0, share)
            downstream += (
                node.idle_baseline_w + compute_node_jobs_power(topology, node.id, active_jobs)
            ) * eff_share
    return downstream + extra_w


def simulate_scenario(topology: Topology, scenario: dict[str, Any]) -> SimulationReport:
    """Replay a deterministic multi-job / fault scenario against Boylenet Grid."""
    scenario_id = str(scenario.get("scenario_id", "unnamed_scenario"))
    start_epoch = require_finite(
        scenario.get("start_epoch", 1766260800.0), "start_epoch", min_value=0.0
    )
    step_s = require_finite(scenario.get("step_s", 1.0), "step_s", min_value=0.1, max_value=60.0)

    raw_events = scenario.get("events", [])
    if not isinstance(raw_events, list):
        raise GridValueError("scenario.events must be a list")

    max_event_t = 0.0
    for ev in raw_events:
        if not isinstance(ev, dict):
            raise GridValueError("Each scenario event must be an object")
        max_event_t = max(
            max_event_t, require_finite(ev.get("t_s", 0.0), "event.t_s", min_value=0.0)
        )

    duration_s = (
        require_finite(scenario["duration_s"], "duration_s", min_value=0.0)
        if scenario.get("duration_s") is not None
        else max_event_t + 30.0
    )

    panel_limits_raw = scenario.get("panel_limits_w")
    panel_limits_w: dict[str, float] | None = None
    if isinstance(panel_limits_raw, dict):
        panel_limits_w = {
            str(k): require_finite(v, f"panel_limits_w[{k}]", min_value=0.0)
            for k, v in panel_limits_raw.items()
        }

    # Initialize telemetry state from initial_telemetry.
    init_snap_raw = scenario.get("initial_telemetry", {"generated_epoch": start_epoch})
    if not isinstance(init_snap_raw, dict):
        raise GridValueError("scenario.initial_telemetry must be an object")
    init_snap_copy = dict(init_snap_raw)
    init_snap_copy.setdefault("generated_epoch", start_epoch)
    init_snap = TelemetrySnapshot.from_dict(init_snap_copy)

    ups_state: dict[str, UPSTelemetry] = {}
    ups_pinned_power: dict[str, float | None] = {}
    ups_extra_w: dict[str, float] = {}
    ups_freeze_ts: dict[str, bool] = {}

    for uid in topology.ups_units:
        if uid in init_snap.ups:
            ups_state[uid] = init_snap.ups[uid]
            ups_pinned_power[uid] = None
        else:
            ups_state[uid] = UPSTelemetry(
                ups_id=uid,
                timestamp_epoch=start_epoch,
                status_flags=("OL",),
                realpower_w=0.0,
                input_voltage_v=topology.circuits[
                    topology.ups_units[uid].circuit_id
                ].nominal_voltage_v,
                battery_charge_pct=100.0,
                battery_runtime_s=1800.0,
            )
            ups_pinned_power[uid] = None
        ups_extra_w[uid] = 0.0
        ups_freeze_ts[uid] = False

    node_state: dict[str, NodeTelemetry] = dict(init_snap.nodes)
    circuit_bg_w: dict[str, float] = dict(init_snap.circuit_background_w)

    # Active jobs table.
    sim_jobs: dict[str, _SimJob] = {}
    init_jobs_raw = scenario.get("initial_running_jobs", ())
    if not isinstance(init_jobs_raw, (list, tuple)):
        raise GridValueError("scenario.initial_running_jobs must be a list")
    for idx, raw_job in enumerate(init_jobs_raw):
        if not isinstance(raw_job, dict):
            raise GridValueError(f"scenario.initial_running_jobs[{idx}] must be an object")
        rj = RunningJob.from_dict(raw_job)
        dur = optional_finite(
            raw_job.get("duration_s"),
            f"initial_running_jobs[{rj.job_id}].duration_s",
            min_value=0.0,
        )
        sim_jobs[rj.job_id] = _SimJob(
            job=rj,
            ends_at_s=dur,
            inrush_expires_s=0.0,
        )

    # Build deterministic event queue (t_s, seq, event_dict).
    queue: list[tuple[float, int, dict[str, Any]]] = [
        (float(ev.get("t_s", 0.0)), seq, ev) for seq, ev in enumerate(raw_events)
    ]
    queue.sort(key=lambda item: (item[0], item[1]))

    fsm_map: dict[str, _CircuitFSM] = {cid: _CircuitFSM() for cid in topology.circuits}
    max_circuit_util: dict[str, float] = dict.fromkeys(topology.circuits, 0.0)
    max_circuit_trip: dict[str, float] = dict.fromkeys(topology.circuits, 0.0)
    max_ups_util: dict[str, float] = dict.fromkeys(topology.ups_units, 0.0)

    transitions: list[dict[str, Any]] = []
    decision_log: list[dict[str, Any]] = []
    shed_log: list[dict[str, Any]] = []
    timeline: list[dict[str, Any]] = []

    allow_count = 0
    defer_count = 0
    deny_count = 0
    completed_count = 0
    shed_count = 0
    breaker_trips = 0
    ups_overloads = 0
    protected_seen: set[str] = set()
    protected_shed: set[str] = set()

    for sj in sim_jobs.values():
        wc = topology.workload_classes.get(sj.job.workload_class)
        tier_id = (
            sj.job.priority_tier
            if sj.job.priority_tier is not None
            else (wc.priority_tier if wc is not None else 4)
        )
        if tier_id == 0 or sj.job.protected_reservation:
            protected_seen.add(sj.job.job_id)

    def _build_snapshot(t_s: float) -> TelemetrySnapshot:
        sim_epoch = start_epoch + t_s
        active = [sj.job for sj in sim_jobs.values()]
        ups_out: dict[str, UPSTelemetry] = {}
        for uid, ust in ups_state.items():
            ts = ust.timestamp_epoch if ups_freeze_ts[uid] else sim_epoch
            pinned = ups_pinned_power[uid]
            power_w = (
                pinned
                if pinned is not None
                else _recompute_ups_power(topology, uid, active, ups_extra_w[uid])
            )
            spec = topology.ups_units[uid]
            nom = spec.rated_active_ceiling_w
            load_pct = min(250.0, (power_w / nom * 100.0)) if nom > 0 else ust.load_pct
            ups_out[uid] = replace(
                ust,
                timestamp_epoch=ts,
                realpower_w=power_w,
                load_pct=load_pct,
            )
        nodes_out: dict[str, NodeTelemetry] = {}
        for nid, nst in node_state.items():
            nodes_out[nid] = replace(nst, timestamp_epoch=sim_epoch)
        return TelemetrySnapshot(
            generated_epoch=sim_epoch,
            ups=ups_out,
            nodes=nodes_out,
            pdu_power_w=dict(init_snap.pdu_power_w),
            circuit_background_w=dict(circuit_bg_w),
        )

    def _active_starts_by_circuit(t_s: float) -> dict[str, int]:
        counts: dict[str, int] = dict.fromkeys(topology.circuits, 0)
        for sj in sim_jobs.values():
            if t_s < sj.inrush_expires_s and sj.job.node_id in topology.nodes:
                for feed in topology.nodes[sj.job.node_id].circuit_feeds:
                    counts[feed.circuit_id] = counts.get(feed.circuit_id, 0) + 1
        return counts

    ups_history_buf: dict[str, list[UPSHistoryPoint]] = {uid: [] for uid in topology.ups_units}
    stale_epochs_buf: dict[str, list[float]] = {uid: [] for uid in topology.ups_units}

    def _build_history() -> TelemetryHistory:
        return TelemetryHistory(
            ups_samples={uid: tuple(pts) for uid, pts in ups_history_buf.items()},
            stale_event_epochs={uid: tuple(evs) for uid, evs in stale_epochs_buf.items()},
        )

    def _record_history(t_s: float, snap: TelemetrySnapshot) -> None:
        sim_epoch = start_epoch + t_s
        active = [sj.job for sj in sim_jobs.values()]
        fresh_cfg = topology.defaults.freshness
        for uid, ust in snap.ups.items():
            if ust.has_datastale or ust.error is not None:
                stale_epochs_buf[uid].append(sim_epoch)
            win_s = max(
                fresh_cfg.stale_event_window_s,
                fresh_cfg.frozen_gauge_window_s,
                topology.ups_units[uid].collector.frozen_gauge_window_s or 0.0,
            )
            cutoff = sim_epoch - win_s
            stale_epochs_buf[uid] = [ts for ts in stale_epochs_buf[uid] if ts >= cutoff]
            # Track paired UPS reading vs live node telemetry downstream draw (for frozen-gauge).
            if ust.realpower_w is not None:
                ds_w = 0.0
                has_ds = False
                for node in topology.nodes.values():
                    if any(
                        f.ups_id == uid
                        or (f.pdu_id is not None and topology.pdus[f.pdu_id].parent_ups_id == uid)
                        for f in node.circuit_feeds
                    ):
                        ns = snap.nodes.get(node.id)
                        if ns is not None and not ns.stale_flag and ns.error is None:
                            has_ds = True
                            ds_w += estimate_node_wall_power(node, ns).wall_conservative_w
                if not has_ds:
                    ds_w = _recompute_ups_power(topology, uid, active, ups_extra_w[uid])
                ups_history_buf[uid].append(
                    UPSHistoryPoint(epoch=sim_epoch, ups_w=ust.realpower_w, downstream_w=ds_w)
                )
                ups_history_buf[uid] = [pt for pt in ups_history_buf[uid] if pt.epoch >= cutoff]

    # Collect unique evaluation times: grid ticks + exact event timestamps.
    retry_cursor = 0
    t_now = 0.0
    max_iters = int(duration_s / step_s) + len(raw_events) + 1000
    iters = 0

    while t_now <= duration_s + 1e-9:
        if iters >= max_iters:
            raise GridValueError(
                f"Simulation exceeded iteration budget ({max_iters}) before duration_s={duration_s}"
            )
        iters += 1
        # Advance to earliest of (next scheduled event <= next tick, next tick).
        t_cur = queue[0][0] if queue and queue[0][0] <= t_now + 1e-9 else t_now

        # 1. Complete finished jobs.
        finished = [
            jid
            for jid, sj in sim_jobs.items()
            if sj.ends_at_s is not None and t_cur >= sj.ends_at_s - 1e-9
        ]
        for jid in sorted(finished):
            del sim_jobs[jid]
            completed_count += 1

        # 2. Drain all events at t_cur.
        due_events: list[dict[str, Any]] = []
        while queue and queue[0][0] <= t_cur + 1e-9:
            _, _, ev = queue.pop(0)
            due_events.append(ev)

        had_action = bool(due_events)
        for ev in due_events:
            ev_type = str(ev.get("type", "tick"))
            if ev_type == "job_complete":
                jid = str(ev["job_id"])
                if jid in sim_jobs:
                    del sim_jobs[jid]
                    completed_count += 1
            elif ev_type == "ups_update":
                uid = str(ev["ups_id"])
                if uid not in ups_state:
                    raise GridValueError(f"scenario references unknown ups_id {uid!r}")
                curr = ups_state[uid]
                if "freeze_timestamp" in ev:
                    ups_freeze_ts[uid] = bool(ev["freeze_timestamp"])
                if "extra_w" in ev:
                    ups_extra_w[uid] = require_finite(
                        ev["extra_w"], "ups_update.extra_w", min_value=0.0
                    )
                if "pinned_realpower_w" in ev:
                    ups_pinned_power[uid] = optional_finite(
                        ev["pinned_realpower_w"], "ups_update.pinned_realpower_w", min_value=0.0
                    )
                if "realpower_w" in ev:
                    ups_pinned_power[uid] = optional_finite(
                        ev["realpower_w"], "ups_update.realpower_w", min_value=0.0
                    )
                raw_flags = ev.get("status_flags")
                flags = (
                    tuple(str(f) for f in raw_flags)
                    if isinstance(raw_flags, list)
                    else curr.status_flags
                )
                ups_state[uid] = UPSTelemetry(
                    ups_id=uid,
                    timestamp_epoch=(
                        optional_finite(
                            ev["timestamp_epoch"], "ups_update.timestamp_epoch", min_value=0.0
                        )
                        if "timestamp_epoch" in ev
                        else curr.timestamp_epoch
                    ),
                    status_flags=flags,
                    realpower_w=curr.realpower_w,
                    load_pct=(
                        optional_finite(
                            ev["load_pct"], "ups_update.load_pct", min_value=0.0, max_value=250.0
                        )
                        if "load_pct" in ev
                        else curr.load_pct
                    ),
                    input_voltage_v=(
                        optional_finite(
                            ev["input_voltage_v"], "ups_update.input_voltage_v", min_value=0.0
                        )
                        if "input_voltage_v" in ev
                        else curr.input_voltage_v
                    ),
                    battery_charge_pct=(
                        optional_finite(
                            ev["battery_charge_pct"],
                            "ups_update.battery_charge_pct",
                            min_value=0.0,
                            max_value=100.0,
                        )
                        if "battery_charge_pct" in ev
                        else curr.battery_charge_pct
                    ),
                    battery_runtime_s=(
                        optional_finite(
                            ev["battery_runtime_s"],
                            "ups_update.battery_runtime_s",
                            min_value=0.0,
                        )
                        if "battery_runtime_s" in ev
                        else curr.battery_runtime_s
                    ),
                    stale_flag=bool(ev.get("stale_flag", curr.stale_flag)),
                    error=(
                        str(ev["error"])
                        if "error" in ev and ev["error"] is not None
                        else (None if "error" in ev else curr.error)
                    ),
                    recent_stale_events=int(
                        ev.get("recent_stale_events", curr.recent_stale_events)
                    ),
                    frozen_flag=bool(ev.get("frozen_flag", curr.frozen_flag)),
                )
            elif ev_type == "node_update":
                nid = str(ev["node_id"])
                existing = node_state.get(nid, NodeTelemetry(node_id=nid))
                node_state[nid] = NodeTelemetry(
                    node_id=nid,
                    timestamp_epoch=start_epoch + t_cur,
                    wall_ups_w=optional_finite(
                        ev.get("wall_ups_w", existing.wall_ups_w), "wall_ups_w", min_value=0.0
                    ),
                    pdu_outlet_w=optional_finite(
                        ev.get("pdu_outlet_w", existing.pdu_outlet_w), "pdu_outlet_w", min_value=0.0
                    ),
                    redfish_psu_w=optional_finite(
                        ev.get("redfish_psu_w", existing.redfish_psu_w),
                        "redfish_psu_w",
                        min_value=0.0,
                    ),
                    ipmi_dcmi_w=optional_finite(
                        ev.get("ipmi_dcmi_w", existing.ipmi_dcmi_w), "ipmi_dcmi_w", min_value=0.0
                    ),
                    rapl_psys_w=optional_finite(
                        ev.get("rapl_psys_w", existing.rapl_psys_w), "rapl_psys_w", min_value=0.0
                    ),
                    rapl_pkg_w=optional_finite(
                        ev.get("rapl_pkg_w", existing.rapl_pkg_w), "rapl_pkg_w", min_value=0.0
                    ),
                    nvml_board_w=optional_finite(
                        ev.get("nvml_board_w", existing.nvml_board_w), "nvml_board_w", min_value=0.0
                    ),
                    temperature_c=optional_finite(
                        ev.get("temperature_c", existing.temperature_c),
                        "temperature_c",
                        min_value=-40.0,
                        max_value=200.0,
                    ),
                    clock_ratio=optional_finite(
                        ev.get("clock_ratio", existing.clock_ratio),
                        "clock_ratio",
                        min_value=0.0,
                        max_value=2.0,
                    ),
                    stale_flag=bool(ev.get("stale_flag", existing.stale_flag)),
                )
            elif ev_type == "power_spike":
                if "circuit_id" in ev:
                    cid = str(ev["circuit_id"])
                    if "background_w" in ev:
                        circuit_bg_w[cid] = require_finite(
                            ev["background_w"], "power_spike.background_w", min_value=0.0
                        )
                    elif "delta_w" in ev:
                        circuit_bg_w[cid] = max(
                            0.0,
                            circuit_bg_w.get(cid, 0.0)
                            + require_finite(ev["delta_w"], "power_spike.delta_w"),
                        )
                elif "ups_id" in ev:
                    uid = str(ev["ups_id"])
                    if "extra_w" in ev:
                        ups_extra_w[uid] = require_finite(
                            ev["extra_w"], "power_spike.extra_w", min_value=0.0
                        )
                    elif "delta_w" in ev:
                        ups_extra_w[uid] = max(
                            0.0,
                            ups_extra_w.get(uid, 0.0)
                            + require_finite(ev["delta_w"], "power_spike.delta_w"),
                        )
            elif ev_type == "job_submit":
                raw_cand = ev.get("job")
                if not isinstance(raw_cand, dict):
                    raise GridValueError("job_submit.job must be an object")
                cand = CandidateJob.from_dict(raw_cand)
                snap = _build_snapshot(t_cur)
                _record_history(t_cur, snap)
                hist = _build_history()
                active_list = [sj.job for sj in sim_jobs.values()]
                decision = evaluate_admission(
                    topology,
                    snap,
                    active_list,
                    cand,
                    now_epoch=start_epoch + t_cur,
                    active_starts_on_circuit=_active_starts_by_circuit(t_cur),
                    panel_limits_w=panel_limits_w,
                    history=hist,
                )
                dec_entry = decision.to_dict()
                dec_entry["t_s"] = round(t_cur, 3)
                decision_log.append(dec_entry)

                if decision.decision == AdmissionVerdict.ALLOW:
                    allow_count += 1
                    wc = topology.workload_classes[cand.workload_class]
                    dur = optional_finite(
                        ev.get("duration_s"), "job_submit.duration_s", min_value=0.0
                    )
                    if dur is None:
                        dur = cand.expected_duration_s
                    rj = RunningJob(
                        job_id=cand.job_id,
                        node_id=cand.node_id,
                        workload_class=cand.workload_class,
                        priority_tier=decision.priority_tier,
                        owner=cand.owner,
                        count=cand.count,
                        delta_w_override=cand.delta_w_override,
                        started_epoch=start_epoch + t_cur,
                        protected_reservation=cand.protected_reservation,
                        tags=cand.tags,
                    )
                    sim_jobs[rj.job_id] = _SimJob(
                        job=rj,
                        ends_at_s=t_cur + dur if dur > 0 else None,
                        inrush_expires_s=t_cur + wc.inrush_duration_s,
                    )
                    if decision.priority_tier == 0 or cand.protected_reservation:
                        protected_seen.add(rj.job_id)
                elif decision.decision == AdmissionVerdict.DEFER:
                    defer_count += 1
                    raw_retries = ev.get("max_retries", 0)
                    if isinstance(raw_retries, bool) or not isinstance(raw_retries, int):
                        raise GridValueError("job_submit.max_retries must be an integer")
                    if raw_retries < 0 or raw_retries > 1000:
                        raise GridValueError("job_submit.max_retries must be in [0, 1000]")
                    attempt = int(ev.get("_attempt", 0))
                    if attempt < raw_retries:
                        retry_dt = require_finite(
                            ev.get("retry_interval_s", 10.0),
                            "job_submit.retry_interval_s",
                            min_value=0.1,
                        )
                        next_t = t_cur + max(step_s, retry_dt)
                        if next_t <= duration_s:
                            retry_ev = dict(ev)
                            retry_ev["t_s"] = next_t
                            retry_ev["_attempt"] = attempt + 1
                            retry_cursor += 1
                            max_iters += 1
                            queue.append((next_t, 1_000_000 + retry_cursor, retry_ev))
                            queue.sort(key=lambda item: (item[0], item[1]))
                else:
                    deny_count += 1
            elif ev_type == "tick":
                pass
            else:
                raise GridValueError(f"Unknown scenario event type: {ev_type!r}")

        # 3. Assess telemetry, record history, update FSM, and run shedding planner.
        snap = _build_snapshot(t_cur)
        _record_history(t_cur, snap)
        hist = _build_history()
        active_list = [sj.job for sj in sim_jobs.values()]
        shed_plan = plan_shedding(
            topology, snap, active_list, now_epoch=start_epoch + t_cur, history=hist
        )
        if shed_plan.shed_required:
            had_action = True
            for action in shed_plan.victims:
                if action.job_id in sim_jobs:
                    if action.job_id in protected_seen:
                        protected_shed.add(action.job_id)
                    del sim_jobs[action.job_id]
                    shed_count += 1
                    ev_dict = action.to_dict()
                    ev_dict["t_s"] = round(t_cur, 3)
                    shed_log.append(ev_dict)
            # Rebuild snapshot post-shed so metrics reflect immediate relief.
            snap = _build_snapshot(t_cur)
            active_list = [sj.job for sj in sim_jobs.values()]

        circuit_snap: dict[str, dict[str, Any]] = {}
        for cid in sorted(topology.circuits):
            assessment = assess_circuit(
                topology,
                cid,
                snap,
                active_list,
                now_epoch=start_epoch + t_cur,
                history=hist,
            )
            has_ob = any(u.on_battery for u in assessment.ups_statuses)
            has_lb = any(u.low_battery for u in assessment.ups_statuses)
            before_fsm = fsm_map[cid].state
            fsm_state = _update_fsm(
                topology,
                fsm_map[cid],
                circuit_id=cid,
                observed_state=assessment.state,
                occupied_w=assessment.occupied_w,
                effective_limit_w=assessment.limits.effective_limit_w,
                trip_limit_w=assessment.limits.trip_limit_w,
                has_ob=has_ob,
                has_lb=has_lb,
                t_s=t_cur,
                transitions=transitions,
            )
            if fsm_state != before_fsm:
                had_action = True
            # Independent physical plant ground-truth check (non-circular oracle).
            plant_circuit_w = (
                circuit_bg_w.get(cid, 0.0) + topology.circuits[cid].unmeasured_allowance_w
            )
            for uid in topology.circuit_ups_ids(cid):
                ups_spec = topology.ups_units[uid]
                if ups_spec.parent_ups_id is None:
                    plant_out_w = _recompute_ups_power(topology, uid, active_list, ups_extra_w[uid])
                    plant_circuit_w += ups_input_power_w(ups_spec, plant_out_w)
                    nom = ups_spec.rated_active_ceiling_w
                    u_pct = (plant_out_w / nom * 100.0) if nom > 0 else 0.0
                    max_ups_util[uid] = max(max_ups_util[uid], u_pct)
                    if plant_out_w > nom + 1e-6:
                        ups_overloads += 1
            plant_eff_pct = (
                plant_circuit_w / assessment.limits.effective_limit_w * 100.0
                if assessment.limits.effective_limit_w > 0
                else 100.0
            )
            plant_trip_pct = (
                plant_circuit_w / assessment.limits.trip_limit_w * 100.0
                if assessment.limits.trip_limit_w > 0
                else 100.0
            )
            max_circuit_util[cid] = max(
                max_circuit_util[cid], assessment.utilization_eff_pct, plant_eff_pct
            )
            max_circuit_trip[cid] = max(
                max_circuit_trip[cid], assessment.utilization_trip_pct, plant_trip_pct
            )
            if plant_circuit_w >= assessment.limits.trip_limit_w - 1e-6:
                breaker_trips += 1
            circuit_snap[cid] = {
                "state": fsm_state.value,
                "observed_state": assessment.state.value,
                "occupied_w": round(assessment.occupied_w, 2),
                "effective_limit_w": round(assessment.limits.effective_limit_w, 2),
                "util_eff_pct": round(assessment.utilization_eff_pct, 2),
                "util_trip_pct": round(assessment.utilization_trip_pct, 2),
                "coverage": assessment.coverage.value,
            }

        if had_action or t_cur == 0.0 or t_cur >= duration_s - 1e-9:
            timeline.append(
                {
                    "t_s": round(t_cur, 3),
                    "active_jobs": sorted(sim_jobs),
                    "circuits": circuit_snap,
                }
            )

        if abs(t_cur - t_now) <= 1e-9:
            t_now = round(t_now + step_s, 6)

    preserved = tuple(sorted(protected_seen - protected_shed))
    return SimulationReport(
        scenario_id=scenario_id,
        policy_id=topology.policy_id,
        duration_s=duration_s,
        breaker_trips=breaker_trips,
        ups_overloads=ups_overloads,
        max_circuit_util_pct=max_circuit_util,
        max_circuit_trip_pct=max_circuit_trip,
        max_ups_util_pct=max_ups_util,
        decisions_allow=allow_count,
        decisions_defer=defer_count,
        decisions_deny=deny_count,
        jobs_completed=completed_count,
        jobs_shed=shed_count,
        protected_jobs_preserved=preserved,
        state_transitions=tuple(transitions),
        decisions=tuple(decision_log),
        shed_events=tuple(shed_log),
        timeline=tuple(timeline),
    )
