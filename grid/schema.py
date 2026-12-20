"""Strict RFC 8259 JSON loading, Draft 2020-12 schema validation, and DAG invariants."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from grid.model import Topology

SCHEMA_FILENAME = "grid_policy.schema.json"


class SchemaValidationError(ValueError):
    """Raised on malformed RFC 8259 JSON, schema violation, or broken DAG invariant."""

    def __init__(self, message: str, errors: tuple[str, ...] = ()) -> None:
        self.errors = errors or (message,)
        super().__init__(message)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise SchemaValidationError(f"Duplicate JSON object key: {key!r}")
        obj[key] = value
    return obj


def _reject_non_finite_constant(token: str) -> Any:
    raise SchemaValidationError(f"Non-RFC-8259 JSON numeric constant rejected: {token!r}")


def loads_strict_json(raw_text: str, *, source: str = "<string>") -> Any:
    """Parse JSON strictly under RFC 8259 (no NaN/Inf, no duplicate keys)."""
    try:
        return json.loads(
            raw_text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_finite_constant,
        )
    except SchemaValidationError as exc:
        raise SchemaValidationError(f"{source}: {exc}", errors=(f"{source}: {exc}",)) from exc
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        if isinstance(exc, json.JSONDecodeError):
            msg = f"{source}: invalid JSON at line {exc.lineno} col {exc.colno}: {exc.msg}"
        else:
            msg = f"{source}: invalid JSON payload: {exc}"
        raise SchemaValidationError(msg, errors=(msg,)) from exc


def load_strict_json_file(path: Path | str) -> Any:
    """Read UTF-8 JSON file strictly under RFC 8259."""
    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        msg = f"{file_path}: failed to read UTF-8 file: {exc}"
        raise SchemaValidationError(msg, errors=(msg,)) from exc
    return loads_strict_json(text, source=str(file_path))


def dumps_strict_json(payload: Any, *, indent: int = 2) -> str:
    """Serialize JSON strictly under RFC 8259 (allow_nan=False)."""
    return json.dumps(payload, indent=indent, allow_nan=False) + "\n"


def schema_path() -> Path:
    """Locate the bundled canonical Draft 2020-12 policy schema."""
    candidates = (
        Path(__file__).resolve().parent.parent / "schemas" / SCHEMA_FILENAME,
        Path(sys.prefix) / "schemas" / SCHEMA_FILENAME,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise SchemaValidationError(f"Bundled policy schema not found: {SCHEMA_FILENAME}")


def load_policy_schema(path: Path | str | None = None) -> dict[str, Any]:
    """Load and meta-validate the Boylenet Grid Draft 2020-12 JSON schema."""
    target = Path(path) if path is not None else schema_path()
    data = load_strict_json_file(target)
    if not isinstance(data, dict):
        raise SchemaValidationError(f"{target}: policy schema must be a JSON object")
    Draft202012Validator.check_schema(data)
    return data


def _check_efficiency_curve(raw_curve: Any, label: str, errors: list[str]) -> None:
    if not raw_curve:
        return
    prev_load: float | None = None
    for idx, point in enumerate(raw_curve):
        load = float(point["load_pct"])
        if prev_load is not None and load <= prev_load:
            errors.append(
                f"{label}.efficiency_curve[{idx}].load_pct ({load}) must strictly exceed "
                f"previous point ({prev_load})"
            )
        prev_load = load


def validate_topology_invariants(policy: dict[str, Any]) -> list[str]:
    """Enforce semantic, ordering, referential, and acyclicity invariants beyond JSON Schema."""
    errors: list[str] = []

    cal = policy["defaults"]["calibration"]
    if float(cal["ewma_slow_alpha"]) > float(cal["ewma_fast_alpha"]):
        errors.append("defaults.calibration.ewma_slow_alpha must be <= ewma_fast_alpha")

    # Unique IDs & circuit ordering invariants
    circuit_ids: set[str] = set()
    for idx, circuit in enumerate(policy["circuits"]):
        cid = str(circuit["id"])
        if cid in circuit_ids:
            errors.append(f"circuits[{idx}]: duplicate circuit id {cid!r}")
        circuit_ids.add(cid)
        th = circuit["thresholds_pct"]
        if not (float(th["warn_pct"]) < float(th["shed_pct"]) < float(th["critical_pct"])):
            errors.append(
                f"circuits[{cid}]: thresholds_pct must satisfy warn_pct < shed_pct < critical_pct"
            )
        vb = circuit["voltage_bounds_v"]
        min_v = float(vb["min_plausible_v"])
        brown_v = float(vb["brownout_derate_v"])
        nom_v = float(circuit["nominal_voltage_v"])
        max_v = float(vb["max_plausible_v"])
        if not (min_v < brown_v <= nom_v < max_v):
            errors.append(
                f"circuits[{cid}]: voltage_bounds_v must satisfy "
                "min_plausible_v < brownout_derate_v <= nominal_voltage_v < max_plausible_v"
            )

    # UPS invariants & cycle detection
    ups_by_id: dict[str, dict[str, Any]] = {}
    for idx, ups in enumerate(policy["ups_units"]):
        uid = str(ups["id"])
        if uid in ups_by_id:
            errors.append(f"ups_units[{idx}]: duplicate ups id {uid!r}")
        ups_by_id[uid] = ups
        if str(ups["circuit_id"]) not in circuit_ids:
            errors.append(f"ups_units[{uid}]: unknown circuit_id {ups['circuit_id']!r}")
        nom_w = ups.get("nominal_watts")
        if nom_w is not None and float(nom_w) > float(ups["rated_va"]) + 1e-6:
            errors.append(
                f"ups_units[{uid}]: nominal_watts ({nom_w}) cannot exceed rated_va "
                f"({ups['rated_va']})"
            )
        bp = ups["battery_policy"]
        if not (
            float(bp["critical_battery_pct"])
            < float(bp["low_battery_pct"])
            < float(bp["recharge_restore_pct"])
        ):
            errors.append(
                f"ups_units[{uid}].battery_policy: must satisfy "
                "critical_battery_pct < low_battery_pct < recharge_restore_pct"
            )
        if not (float(bp["critical_runtime_s"]) < float(bp["shed_runtime_s"])):
            errors.append(
                f"ups_units[{uid}].battery_policy: critical_runtime_s must be < shed_runtime_s"
            )
        _check_efficiency_curve(ups.get("efficiency_curve"), f"ups_units[{uid}]", errors)

    for uid, ups in ups_by_id.items():
        parent_id = ups.get("parent_ups_id")
        if parent_id is None:
            continue
        pid = str(parent_id)
        if pid not in ups_by_id:
            errors.append(f"ups_units[{uid}]: unknown parent_ups_id {pid!r}")
        elif str(ups_by_id[pid]["circuit_id"]) != str(ups["circuit_id"]):
            errors.append(
                f"ups_units[{uid}]: parent_ups_id {pid!r} belongs to circuit "
                f"{ups_by_id[pid]['circuit_id']!r}, expected {ups['circuit_id']!r}"
            )

    # 3-color DFS cycle detection for UPS parent graph
    visit_state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done

    def _visit_ups(node_id: str) -> None:
        state = visit_state.get(node_id, 0)
        if state == 2:
            return
        if state == 1:
            errors.append(f"ups_units[{node_id}]: cycle detected in parent_ups_id graph")
            return
        visit_state[node_id] = 1
        parent_id = ups_by_id[node_id].get("parent_ups_id")
        if parent_id is not None and str(parent_id) in ups_by_id:
            _visit_ups(str(parent_id))
        visit_state[node_id] = 2

    for uid in sorted(ups_by_id):
        _visit_ups(uid)

    # PDU invariants
    pdu_by_id: dict[str, dict[str, Any]] = {}
    for idx, pdu in enumerate(policy.get("pdus", ())):
        pid = str(pdu["id"])
        if pid in pdu_by_id:
            errors.append(f"pdus[{idx}]: duplicate pdu id {pid!r}")
        pdu_by_id[pid] = pdu
        if str(pdu["circuit_id"]) not in circuit_ids:
            errors.append(f"pdus[{pid}]: unknown circuit_id {pdu['circuit_id']!r}")
        parent_ups = pdu.get("parent_ups_id")
        if parent_ups is not None:
            puid = str(parent_ups)
            if puid not in ups_by_id:
                errors.append(f"pdus[{pid}]: unknown parent_ups_id {puid!r}")
            elif str(ups_by_id[puid]["circuit_id"]) != str(pdu["circuit_id"]):
                errors.append(
                    f"pdus[{pid}]: parent_ups_id {puid!r} belongs to circuit "
                    f"{ups_by_id[puid]['circuit_id']!r}, expected {pdu['circuit_id']!r}"
                )

    # Node invariants
    node_ids: set[str] = set()
    for idx, node in enumerate(policy["nodes"]):
        nid = str(node["id"])
        if nid in node_ids:
            errors.append(f"nodes[{idx}]: duplicate node id {nid!r}")
        node_ids.add(nid)
        tp = node["thermal_profile"]
        if not (
            float(tp["warn_temp_c"]) < float(tp["throttle_onset_c"]) < float(tp["critical_temp_c"])
        ):
            errors.append(
                f"nodes[{nid}].thermal_profile: must satisfy "
                "warn_temp_c < throttle_onset_c < critical_temp_c"
            )
        _check_efficiency_curve(node["psu"].get("efficiency_curve"), f"nodes[{nid}].psu", errors)
        feeds = node["circuit_feeds"]
        redundancy = str(node["psu"]["redundancy"])
        if redundancy in {"n_plus_1", "2n"} and len(feeds) < 2:
            errors.append(
                f"nodes[{nid}]: redundancy {redundancy!r} requires at least 2 circuit_feeds"
            )
        share_sum = 0.0
        for f_idx, feed in enumerate(feeds):
            cid = str(feed["circuit_id"])
            share_sum += float(feed["feed_share"])
            if cid not in circuit_ids:
                errors.append(f"nodes[{nid}].circuit_feeds[{f_idx}]: unknown circuit_id {cid!r}")
            f_ups = feed.get("ups_id")
            if f_ups is not None:
                fuid = str(f_ups)
                if fuid not in ups_by_id:
                    errors.append(f"nodes[{nid}].circuit_feeds[{f_idx}]: unknown ups_id {fuid!r}")
                elif str(ups_by_id[fuid]["circuit_id"]) != cid:
                    errors.append(
                        f"nodes[{nid}].circuit_feeds[{f_idx}]: ups_id {fuid!r} is on circuit "
                        f"{ups_by_id[fuid]['circuit_id']!r}, expected {cid!r}"
                    )
            f_pdu = feed.get("pdu_id")
            if f_pdu is not None:
                fpid = str(f_pdu)
                if fpid not in pdu_by_id:
                    errors.append(f"nodes[{nid}].circuit_feeds[{f_idx}]: unknown pdu_id {fpid!r}")
                elif str(pdu_by_id[fpid]["circuit_id"]) != cid:
                    errors.append(
                        f"nodes[{nid}].circuit_feeds[{f_idx}]: pdu_id {fpid!r} is on circuit "
                        f"{pdu_by_id[fpid]['circuit_id']!r}, expected {cid!r}"
                    )
                elif (
                    f_ups is not None
                    and pdu_by_id[fpid].get("parent_ups_id") is not None
                    and str(pdu_by_id[fpid]["parent_ups_id"]) != str(f_ups)
                ):
                    errors.append(
                        f"nodes[{nid}].circuit_feeds[{f_idx}]: pdu_id {fpid!r} parent UPS does "
                        f"not match ups_id {f_ups!r}"
                    )
        if abs(share_sum - 1.0) > 1e-6:
            errors.append(
                f"nodes[{nid}]: sum of circuit_feeds feed_share ({share_sum}) must equal 1.0"
            )

    # Priority tiers
    declared_tiers: set[int] = set()
    for idx, tier_raw in enumerate(policy["priority_tiers"]):
        t_val = int(tier_raw["tier"])
        if t_val in declared_tiers:
            errors.append(f"priority_tiers[{idx}]: duplicate tier {t_val}")
        declared_tiers.add(t_val)

    # Workload classes
    workload_ids: set[str] = set()
    for idx, wc in enumerate(policy["workload_classes"]):
        wid = str(wc["id"])
        if wid in workload_ids:
            errors.append(f"workload_classes[{idx}]: duplicate workload class id {wid!r}")
        workload_ids.add(wid)
        if int(wc["priority_tier"]) not in declared_tiers:
            errors.append(
                f"workload_classes[{wid}]: priority_tier {wc['priority_tier']} not declared "
                "in priority_tiers"
            )

    return errors


def validate_policy_dict(
    policy: Any,
    *,
    schema: dict[str, Any] | None = None,
) -> list[str]:
    """Validate a policy dictionary against Draft 2020-12 schema and DAG invariants."""
    if not isinstance(policy, dict):
        return ["Policy root must be a JSON object"]
    active_schema = schema if schema is not None else load_policy_schema()
    validator = Draft202012Validator(active_schema)
    schema_errors = sorted(
        validator.iter_errors(policy),
        key=lambda err: ([str(p) for p in err.absolute_path], err.message),
    )
    if schema_errors:
        formatted: list[str] = []
        for err in schema_errors:
            loc = ".".join(str(p) for p in err.absolute_path) or "<root>"
            formatted.append(f"{loc}: {err.message}")
        return formatted
    return validate_topology_invariants(policy)


def load_policy(path: Path | str, *, schema_file: Path | str | None = None) -> Topology:
    """Load, strictly validate, and compile a policy JSON file into a Topology."""
    policy_data = load_strict_json_file(path)
    active_schema = load_policy_schema(schema_file)
    errors = validate_policy_dict(policy_data, schema=active_schema)
    if errors:
        summary = "; ".join(errors[:5])
        raise SchemaValidationError(f"Policy validation failed: {summary}", errors=tuple(errors))
    return Topology.from_policy_dict(policy_data)
