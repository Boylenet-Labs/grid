"""Command-line interface for Boylenet Grid (strictly offline / dry-run)."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from grid.adapters import AdapterParseError, load_telemetry_snapshot
from grid.model import AdmissionVerdict, CandidateJob, GridValueError, RunningJob, require_finite
from grid.rebalancer import RackTopology, RebalancePlan, plan_rebalance
from grid.schema import (
    SchemaValidationError,
    dumps_strict_json,
    load_policy,
    load_strict_json_file,
)
from grid.simulator import simulate_scenario
from grid.solver import evaluate_admission, plan_shedding

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_USAGE = 2
EXIT_DEFER = 75  # EX_TEMPFAIL matching spec §6.5


def _load_running_jobs(
    snapshot_jobs: tuple[RunningJob, ...],
    running_path: str | None,
) -> tuple[RunningJob, ...]:
    if running_path is None:
        return snapshot_jobs
    raw = load_strict_json_file(running_path)
    if not isinstance(raw, list):
        raise GridValueError(f"{running_path}: running jobs file must be a JSON array")
    parsed: list[RunningJob] = list(snapshot_jobs)
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise GridValueError(f"{running_path}[{idx}]: job entry must be a JSON object")
        parsed.append(RunningJob.from_dict(item))
    return tuple(parsed)


def _cmd_validate(args: argparse.Namespace) -> int:
    topology = load_policy(args.policy)
    circuit_summary: list[dict[str, Any]] = []
    for cid in sorted(topology.circuits):
        limits = topology.limits_for_circuit(cid)
        circuit_summary.append(
            {
                "circuit_id": cid,
                "nominal_continuous_w": round(limits.nominal_continuous_w, 2),
                "nominal_trip_w": round(limits.nominal_trip_w, 2),
                "warn_w": round(limits.warn_w, 2),
                "shed_w": round(limits.shed_w, 2),
                "critical_w": round(limits.critical_w, 2),
            }
        )
    output = {
        "valid": True,
        "policy_id": topology.policy_id,
        "schema_version": topology.schema_version,
        "counts": {
            "circuits": len(topology.circuits),
            "ups_units": len(topology.ups_units),
            "pdus": len(topology.pdus),
            "nodes": len(topology.nodes),
            "workload_classes": len(topology.workload_classes),
            "priority_tiers": len(topology.priority_tiers),
        },
        "circuits": circuit_summary,
    }
    sys.stdout.write(dumps_strict_json(output))
    return EXIT_OK


def _resolve_now_epoch(raw_now: float | None) -> float:
    return (
        require_finite(raw_now, "--now-epoch", min_value=0.0)
        if raw_now is not None
        else time.time()
    )


def _cmd_admit(args: argparse.Namespace) -> int:
    topology = load_policy(args.policy)
    snapshot = load_telemetry_snapshot(args.telemetry)
    job_raw = load_strict_json_file(args.job)
    if not isinstance(job_raw, dict):
        raise GridValueError(f"{args.job}: job specification must be a JSON object")
    candidate = CandidateJob.from_dict(job_raw)
    running = _load_running_jobs(snapshot.running_jobs, args.running)
    now_epoch = _resolve_now_epoch(args.now_epoch)
    decision = evaluate_admission(topology, snapshot, running, candidate, now_epoch=now_epoch)
    sys.stdout.write(dumps_strict_json(decision.to_dict()))
    if decision.decision == AdmissionVerdict.ALLOW:
        return EXIT_OK
    if decision.decision == AdmissionVerdict.DEFER:
        return EXIT_DEFER
    return EXIT_FAIL


def _cmd_shed(args: argparse.Namespace) -> int:
    topology = load_policy(args.policy)
    snapshot = load_telemetry_snapshot(args.telemetry)
    running = _load_running_jobs(snapshot.running_jobs, args.running)
    now_epoch = _resolve_now_epoch(args.now_epoch)
    plan = plan_shedding(topology, snapshot, running, now_epoch=now_epoch)
    sys.stdout.write(dumps_strict_json(plan.to_dict()))
    return EXIT_OK


def _cmd_simulate(args: argparse.Namespace) -> int:
    topology = load_policy(args.policy)
    scenario_raw = load_strict_json_file(args.scenario)
    if not isinstance(scenario_raw, dict):
        raise GridValueError(f"{args.scenario}: scenario must be a JSON object")
    report = simulate_scenario(topology, scenario_raw)
    payload = report.to_dict()
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(dumps_strict_json(payload), encoding="utf-8")
    summary = {
        "scenario_id": report.scenario_id,
        "policy_id": report.policy_id,
        "duration_s": round(report.duration_s, 3),
        "breaker_trips": report.breaker_trips,
        "ups_overloads": report.ups_overloads,
        "max_circuit_util_pct": payload["max_circuit_util_pct"],
        "max_circuit_trip_pct": payload["max_circuit_trip_pct"],
        "max_ups_util_pct": payload["max_ups_util_pct"],
        "decisions_allow": report.decisions_allow,
        "decisions_defer": report.decisions_defer,
        "decisions_deny": report.decisions_deny,
        "jobs_completed": report.jobs_completed,
        "jobs_shed": report.jobs_shed,
        "protected_jobs_preserved": list(report.protected_jobs_preserved),
        "state_transitions": len(report.state_transitions),
    }
    sys.stdout.write(dumps_strict_json(summary))
    return EXIT_OK if report.breaker_trips == 0 else EXIT_FAIL


def _render_rebalance_text(plan: RebalancePlan) -> str:
    lines = [f"feasible: {'yes' if plan.feasible else 'no'} ({plan.status.value})"]
    lines.append(f"moves: {len(plan.moves)}")
    lines.extend(
        f"  {move.step}. {move.load_id}: {move.from_ups_id} -> {move.to_ups_id} "
        f"[{move.move_mode.value}]"
        for move in plan.moves
    )
    lines.append("peak load, before -> after:")
    lines.extend(
        f"  {ups.ups_id}: {ups.before.peak_w:.0f} -> {ups.after.peak_w:.0f} W of "
        f"{ups.usable_watts:.0f} W; surge runtime {ups.before.runtime_surge_sec:.0f} -> "
        f"{ups.after.runtime_surge_sec:.0f} s"
        for ups in plan.ups
    )
    lines.extend(
        f"  {circuit.circuit_id}: {circuit.before.peak_w:.0f} -> {circuit.after.peak_w:.0f} W of "
        f"{circuit.continuous_limit_w:.0f} W"
        for circuit in plan.circuits
    )
    for item in plan.bottlenecks:
        joint = "".join(f" + {kind.value}" for kind in item.joint_with)
        lines.append(f"bottleneck: {item.constraint.value}{joint}")
        lines.extend(
            f"  {breach.entity_id}: {breach.observed:.1f} {breach.unit} against limit "
            f"{breach.limit:.1f} {breach.unit}"
            for breach in item.witnesses
        )
    lines.extend(f"warning: {text}" for text in plan.warnings)
    return "\n".join(lines) + "\n"


def _cmd_rebalance(args: argparse.Namespace) -> int:
    topology = RackTopology.from_dict(load_strict_json_file(args.topology))
    plan = plan_rebalance(
        topology.circuits,
        topology.ups_units,
        topology.loads,
        telemetry_age_sec=topology.telemetry_age_sec(_resolve_now_epoch(args.now_epoch)),
        max_telemetry_age_sec=topology.max_telemetry_age_sec,
    )
    if args.json:
        payload = {"topology_id": topology.topology_id, **plan.to_dict()}
        sys.stdout.write(dumps_strict_json(payload))
    else:
        sys.stdout.write(_render_rebalance_text(plan))
    return EXIT_OK if plan.feasible else EXIT_USAGE


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grid",
        description=(
            "Boylenet Grid v0.1 — offline electrical-graph constraint solver and "
            "dry-run power-aware admission/shedding simulator."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate policy JSON against schema and DAG rules.")
    p_val.add_argument("policy", help="Path to grid policy JSON file.")
    p_val.set_defaults(func=_cmd_validate)

    p_admit = sub.add_parser(
        "admit",
        help="Evaluate pre-dispatch admission (exit 0=ALLOW, 75=DEFER, 1=DENY, 2=error).",
    )
    p_admit.add_argument("--policy", required=True, help="Path to grid policy JSON file.")
    p_admit.add_argument("--telemetry", required=True, help="Path to telemetry snapshot JSON.")
    p_admit.add_argument("--job", required=True, help="Path to candidate job JSON.")
    p_admit.add_argument("--running", default=None, help="Optional JSON array of running jobs.")
    p_admit.add_argument(
        "--now-epoch",
        "--now",
        dest="now_epoch",
        type=float,
        default=None,
        help="Override reference wall-clock Unix epoch (defaults to live time.time()).",
    )
    p_admit.set_defaults(func=_cmd_admit)

    p_shed = sub.add_parser("shed", help="Compute deterministic priority-ordered shedding plan.")
    p_shed.add_argument("--policy", required=True, help="Path to grid policy JSON file.")
    p_shed.add_argument("--telemetry", required=True, help="Path to telemetry snapshot JSON.")
    p_shed.add_argument("--running", default=None, help="Optional JSON array of running jobs.")
    p_shed.add_argument(
        "--now-epoch",
        "--now",
        dest="now_epoch",
        type=float,
        default=None,
        help="Override reference wall-clock Unix epoch (defaults to live time.time()).",
    )
    p_shed.set_defaults(func=_cmd_shed)

    p_sim = sub.add_parser("simulate", help="Replay a discrete-event scenario trace offline.")
    p_sim.add_argument("--policy", required=True, help="Path to grid policy JSON file.")
    p_sim.add_argument(
        "--scenario",
        "--trace",
        dest="scenario",
        required=True,
        help="Path to scenario/trace JSON file.",
    )
    p_sim.add_argument("--json-out", default=None, help="Write full simulation report JSON here.")
    p_sim.set_defaults(func=_cmd_simulate)

    p_reb = sub.add_parser(
        "rebalance",
        help="Plan UPS/circuit cord moves offline (exit 0=feasible, 2=infeasible or error).",
    )
    p_reb.add_argument("--topology", required=True, help="Path to rack topology JSON file.")
    p_reb.add_argument("--json", action="store_true", help="Write the full plan as JSON.")
    p_reb.add_argument(
        "--now-epoch",
        "--now",
        dest="now_epoch",
        type=float,
        default=None,
        help="Override reference wall-clock Unix epoch (defaults to live time.time()).",
    )
    p_reb.set_defaults(func=_cmd_rebalance)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result: int = args.func(args)
        return result
    except SchemaValidationError as exc:
        err_payload = {"valid": False, "error": str(exc), "details": list(exc.errors)}
        sys.stderr.write(dumps_strict_json(err_payload))
        return EXIT_FAIL if args.command == "validate" else EXIT_USAGE
    except (
        AdapterParseError,
        GridValueError,
        KeyError,
        OSError,
        UnicodeDecodeError,
        RecursionError,
        ValueError,
        OverflowError,
        AttributeError,
    ) as exc:
        err_payload = {"error": str(exc)}
        sys.stderr.write(dumps_strict_json(err_payload))
        return EXIT_USAGE


if __name__ == "__main__":
    raise SystemExit(main())
