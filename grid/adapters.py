"""Read-only offline telemetry adapters for NUT (upsc) and Prometheus exports.

No network sockets, HTTP clients, or subprocesses are invoked anywhere in this module.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from grid.model import (
    GridValueError,
    NodeTelemetry,
    TelemetrySnapshot,
    UPSTelemetry,
)
from grid.schema import load_strict_json_file, loads_strict_json

_PROM_LINE_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)"
    r"(?:\{(?P<labels>.*)\})?"
    r"\s+(?P<value>[^\s]+)"
    r"(?:\s+(?P<ts>[^\s]+))?$"
)
_PROM_LABEL_RE = re.compile(
    r'\s*(?P<key>[a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*"(?P<val>(?:\\.|[^"\\])*)"\s*(?:,|$)'
)


class AdapterParseError(GridValueError):
    """Raised when an offline telemetry fixture cannot be parsed safely."""


def _parse_float_token(raw: str, field_name: str, *, allow_non_finite: bool = False) -> float:
    token = raw.strip()
    lowered = token.lower()
    if lowered in {"nan", "+nan", "-nan"}:
        if allow_non_finite:
            return math.nan
        raise AdapterParseError(f"{field_name}: non-finite value {raw!r} rejected")
    if lowered in {"inf", "+inf", "infinity", "+infinity"}:
        if allow_non_finite:
            return math.inf
        raise AdapterParseError(f"{field_name}: non-finite value {raw!r} rejected")
    if lowered in {"-inf", "-infinity"}:
        if allow_non_finite:
            return -math.inf
        raise AdapterParseError(f"{field_name}: non-finite value {raw!r} rejected")
    try:
        value = float(token)
    except ValueError as exc:
        raise AdapterParseError(f"{field_name}: invalid numeric value {raw!r}") from exc
    if not allow_non_finite and not math.isfinite(value):
        raise AdapterParseError(f"{field_name}: non-finite value {raw!r} rejected")
    return value


def _unescape_prom_label(raw: str) -> str:
    out: list[str] = []
    idx = 0
    while idx < len(raw):
        ch = raw[idx]
        if ch == "\\" and idx + 1 < len(raw):
            nxt = raw[idx + 1]
            if nxt == "n":
                out.append("\n")
            elif nxt == '"':
                out.append('"')
            elif nxt == "\\":
                out.append("\\")
            else:
                out.append(nxt)
            idx += 2
        else:
            out.append(ch)
            idx += 1
    return "".join(out)


def _parse_prom_labels(raw: str, line_no: int) -> dict[str, str]:
    labels: dict[str, str] = {}
    pos = 0
    stripped = raw.strip()
    if not stripped:
        return labels
    while pos < len(stripped):
        match = _PROM_LABEL_RE.match(stripped, pos)
        if match is None:
            raise AdapterParseError(f"prometheus line {line_no}: malformed label selector")
        key = match.group("key")
        if key in labels:
            raise AdapterParseError(f"prometheus line {line_no}: duplicate label {key!r}")
        labels[key] = _unescape_prom_label(match.group("val"))
        pos = match.end()
    return labels


def parse_nut_upsc(
    raw_text: str,
    *,
    ups_id: str,
    generated_epoch: float | None = None,
    recent_stale_events: int = 0,
) -> UPSTelemetry:
    """Parse read-only NUT `upsc <target>` key-value output into UPSTelemetry."""
    if not ups_id:
        raise AdapterParseError("ups_id must be non-empty")

    kv: dict[str, str] = {}
    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        upper = line.upper()
        if upper.startswith("ERROR:"):
            if "STALE" in upper:
                flags_err: tuple[str, ...] = ("DATASTALE", "ERROR")
            elif "NOCOMM" in upper:
                flags_err = ("NOCOMM", "ERROR")
            elif "COMMLOST" in upper:
                flags_err = ("COMMLOST", "ERROR")
            else:
                flags_err = ("ERROR",)
            return UPSTelemetry(
                ups_id=ups_id,
                timestamp_epoch=generated_epoch,
                status_flags=flags_err,
                stale_flag=True,
                error=line,
                recent_stale_events=max(1, recent_stale_events),
            )
        if ":" not in line:
            raise AdapterParseError(f"NUT line {line_no}: expected 'key: value' pair")
        key, val = line.split(":", 1)
        clean_key = key.strip()
        if not clean_key:
            raise AdapterParseError(f"NUT line {line_no}: empty key")
        if clean_key in kv:
            raise AdapterParseError(f"NUT line {line_no}: duplicate key {clean_key!r}")
        kv[clean_key] = val.strip()

    if not kv:
        raise AdapterParseError("NUT snapshot is empty")

    status_raw = kv.get("ups.status", "")
    flags = tuple(tok.upper() for tok in status_raw.split() if tok)
    stale_flag = any(f in {"DATASTALE", "NOCOMM", "COMMLOST"} for f in flags)

    def _opt_nonneg(key: str, *, max_value: float | None = None) -> float | None:
        if key not in kv:
            return None
        val = _parse_float_token(kv[key], f"nut[{ups_id}].{key}")
        if val < 0.0:
            raise AdapterParseError(f"nut[{ups_id}].{key}: negative value {val} rejected")
        if max_value is not None and val > max_value:
            raise AdapterParseError(f"nut[{ups_id}].{key}: value {val} exceeds {max_value}")
        return val

    realpower_w = _opt_nonneg("ups.realpower")
    nominal_w = _opt_nonneg("ups.realpower.nominal")
    load_pct = _opt_nonneg("ups.load", max_value=250.0)
    input_v = _opt_nonneg("input.voltage")
    output_v = _opt_nonneg("output.voltage")
    batt_charge = _opt_nonneg("battery.charge", max_value=100.0)
    batt_runtime = _opt_nonneg("battery.runtime")

    return UPSTelemetry(
        ups_id=ups_id,
        timestamp_epoch=generated_epoch,
        status_flags=flags or ("UNKNOWN",),
        realpower_w=realpower_w,
        load_pct=load_pct,
        nominal_watts_reported=nominal_w,
        input_voltage_v=input_v,
        output_voltage_v=output_v,
        battery_charge_pct=batt_charge,
        battery_runtime_s=batt_runtime,
        stale_flag=stale_flag,
        error="datastale" if stale_flag else None,
        recent_stale_events=(max(1, recent_stale_events) if stale_flag else recent_stale_events),
    )


def parse_nut_upsc_file(
    path: Path | str,
    *,
    ups_id: str,
    generated_epoch: float | None = None,
    recent_stale_events: int = 0,
) -> UPSTelemetry:
    """Read an offline NUT upsc text snapshot file without invoking upsc."""
    text = Path(path).read_text(encoding="utf-8")
    return parse_nut_upsc(
        text,
        ups_id=ups_id,
        generated_epoch=generated_epoch,
        recent_stale_events=recent_stale_events,
    )


@dataclass(frozen=True, slots=True)
class PrometheusSample:
    """Single metric sample parsed from Prometheus text or JSON export."""

    name: str
    labels: dict[str, str]
    value: float
    timestamp_epoch: float | None = None


def parse_prometheus_text(
    raw_text: str,
    *,
    default_epoch: float | None = None,
    reject_non_finite: bool = True,
) -> tuple[PrometheusSample, ...]:
    """Parse Prometheus exposition text format into typed samples (offline only)."""
    samples: list[PrometheusSample] = []
    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROM_LINE_RE.match(line)
        if match is None:
            raise AdapterParseError(f"prometheus line {line_no}: malformed metric line")
        name = match.group("name")
        labels_raw = match.group("labels")
        labels = _parse_prom_labels(labels_raw, line_no) if labels_raw is not None else {}
        value = _parse_float_token(
            match.group("value"),
            f"prometheus[{name}]",
            allow_non_finite=not reject_non_finite,
        )
        ts_raw = match.group("ts")
        if ts_raw is not None:
            ts_ms = _parse_float_token(ts_raw, f"prometheus[{name}].timestamp")
            ts_epoch: float | None = ts_ms / 1000.0
        else:
            ts_epoch = default_epoch
        samples.append(
            PrometheusSample(name=name, labels=labels, value=value, timestamp_epoch=ts_epoch)
        )
    return tuple(samples)


def parse_prometheus_json(
    payload: str | dict[str, Any],
    *,
    default_epoch: float | None = None,
    reject_non_finite: bool = True,
) -> tuple[PrometheusSample, ...]:
    """Parse Prometheus HTTP API `/api/v1/query` vector JSON offline."""
    data_obj: Any = loads_strict_json(payload) if isinstance(payload, str) else payload
    if not isinstance(data_obj, dict):
        raise AdapterParseError("Prometheus JSON root must be an object")
    if data_obj.get("status") != "success":
        raise AdapterParseError(
            f"Prometheus JSON status is not 'success': {data_obj.get('status')!r}"
        )
    data = data_obj.get("data")
    if not isinstance(data, dict) or data.get("resultType") != "vector":
        raise AdapterParseError("Prometheus JSON data.resultType must be 'vector'")
    results = data.get("result")
    if not isinstance(results, list):
        raise AdapterParseError("Prometheus JSON data.result must be a list")

    samples: list[PrometheusSample] = []
    for idx, entry in enumerate(results):
        if not isinstance(entry, dict):
            raise AdapterParseError(f"Prometheus JSON result[{idx}] must be an object")
        metric = entry.get("metric")
        val_pair = entry.get("value")
        if not isinstance(metric, dict) or "__name__" not in metric:
            raise AdapterParseError(f"Prometheus JSON result[{idx}].metric missing '__name__'")
        if not isinstance(val_pair, list) or len(val_pair) != 2:
            raise AdapterParseError(f"Prometheus JSON result[{idx}].value must be [ts, val]")
        name = str(metric["__name__"])
        labels = {str(k): str(v) for k, v in metric.items() if k != "__name__"}
        ts_raw = val_pair[0]
        ts_epoch = (
            _parse_float_token(str(ts_raw), f"prometheus_json[{idx}].timestamp")
            if ts_raw is not None
            else default_epoch
        )
        value = _parse_float_token(
            str(val_pair[1]),
            f"prometheus_json[{name}]",
            allow_non_finite=not reject_non_finite,
        )
        samples.append(
            PrometheusSample(name=name, labels=labels, value=value, timestamp_epoch=ts_epoch)
        )
    return tuple(samples)


def samples_to_snapshot(
    samples: tuple[PrometheusSample, ...],
    *,
    generated_epoch: float | None = None,
) -> TelemetrySnapshot:
    """Convert canonical Boylenet Grid or NUT Prometheus samples into TelemetrySnapshot."""
    ups_fields: dict[str, dict[str, Any]] = {}
    ups_flags: dict[str, set[str]] = {}
    node_fields: dict[str, dict[str, Any]] = {}
    timestamps: list[float] = []

    def _ups_bucket(uid: str, ts: float | None) -> dict[str, Any]:
        bucket = ups_fields.setdefault(uid, {})
        ups_flags.setdefault(uid, set())
        if ts is not None:
            timestamps.append(ts)
            prev = bucket.get("timestamp_epoch")
            # Keep oldest per-device timestamp so a fresh metric cannot mask a stale power sample.
            if prev is None or ts < prev:
                bucket["timestamp_epoch"] = ts
        return bucket

    def _node_bucket(nid: str, ts: float | None) -> dict[str, Any]:
        bucket = node_fields.setdefault(nid, {})
        if ts is not None:
            timestamps.append(ts)
            prev = bucket.get("timestamp_epoch")
            if prev is None or ts < prev:
                bucket["timestamp_epoch"] = ts
        return bucket

    for s in samples:
        uid = s.labels.get("ups")
        nid = s.labels.get("node")

        if s.name in {"boylenet_grid_ups_power_watts", "nut_ups_realpower_watts"} and uid:
            bucket = _ups_bucket(uid, s.timestamp_epoch)
            if not math.isfinite(s.value) or s.value < 0.0:
                bucket["stale_flag"] = True
                bucket["error"] = "non_finite_or_negative_value"
            else:
                bucket["realpower_w"] = s.value
        elif s.name == "boylenet_grid_ups_load_ratio" and uid:
            bucket = _ups_bucket(uid, s.timestamp_epoch)
            if not math.isfinite(s.value) or s.value < 0.0:
                bucket["stale_flag"] = True
                bucket["error"] = "non_finite_or_negative_value"
            else:
                bucket["load_pct"] = s.value * 100.0
        elif s.name == "nut_ups_load_percent" and uid:
            bucket = _ups_bucket(uid, s.timestamp_epoch)
            if not math.isfinite(s.value) or s.value < 0.0:
                bucket["stale_flag"] = True
                bucket["error"] = "non_finite_or_negative_value"
            else:
                bucket["load_pct"] = s.value
        elif s.name == "boylenet_grid_ups_on_battery" and uid:
            bucket = _ups_bucket(uid, s.timestamp_epoch)
            if not math.isfinite(s.value):
                bucket["stale_flag"] = True
                bucket["error"] = "non_finite_on_battery"
            elif s.value >= 0.5:
                ups_flags[uid].add("OB")
                ups_flags[uid].discard("OL")
            else:
                ups_flags[uid].add("OL")
        elif s.name == "boylenet_grid_ups_low_battery" and uid:
            bucket = _ups_bucket(uid, s.timestamp_epoch)
            if not math.isfinite(s.value):
                bucket["stale_flag"] = True
                bucket["error"] = "non_finite_low_battery"
            elif s.value >= 0.5:
                ups_flags[uid].add("LB")
        elif (
            s.name in {"boylenet_grid_ups_input_voltage_volts", "nut_ups_input_voltage_volts"}
            and uid
        ):
            bucket = _ups_bucket(uid, s.timestamp_epoch)
            if math.isfinite(s.value) and s.value >= 0.0:
                bucket["input_voltage_v"] = s.value
            else:
                bucket["stale_flag"] = True
                bucket["error"] = "non_finite_or_negative_value"
        elif (
            s.name in {"boylenet_grid_ups_battery_charge_ratio", "nut_ups_battery_charge_ratio"}
            and uid
        ):
            bucket = _ups_bucket(uid, s.timestamp_epoch)
            if math.isfinite(s.value) and 0.0 <= s.value <= 1.0:
                bucket["battery_charge_pct"] = s.value * 100.0
            else:
                bucket["stale_flag"] = True
                bucket["error"] = "invalid_battery_charge_ratio"
        elif (
            s.name
            in {"boylenet_grid_ups_battery_runtime_seconds", "nut_ups_battery_runtime_seconds"}
            and uid
        ):
            bucket = _ups_bucket(uid, s.timestamp_epoch)
            if math.isfinite(s.value) and s.value >= 0.0:
                bucket["battery_runtime_s"] = s.value
            else:
                bucket["stale_flag"] = True
                bucket["error"] = "invalid_battery_runtime"
        elif s.name == "boylenet_grid_node_power_watts" and nid:
            bucket = _node_bucket(nid, s.timestamp_epoch)
            if not math.isfinite(s.value) or s.value < 0.0:
                bucket["stale_flag"] = True
                bucket["error"] = "non_finite_or_negative_value"
                continue
            prov = s.labels.get("provenance")
            field_map = {
                "wall_ups_w": "wall_ups_w",
                "ups_direct": "wall_ups_w",
                "pdu_outlet_w": "pdu_outlet_w",
                "redfish_psu_w": "redfish_psu_w",
                "redfish_psu": "redfish_psu_w",
                "ipmi_dcmi_w": "ipmi_dcmi_w",
                "ipmi_dcmi": "ipmi_dcmi_w",
                "rapl_psys_w": "rapl_psys_w",
                "rapl_psys": "rapl_psys_w",
                "rapl_pkg_w": "rapl_pkg_w",
                "rapl_pkg": "rapl_pkg_w",
                "nvml_board_w": "nvml_board_w",
                "nvml_board": "nvml_board_w",
            }
            if prov is None or prov not in field_map:
                # Fail closed: never assume missing or unknown provenance is direct wall power.
                bucket["stale_flag"] = True
                bucket["error"] = "missing_or_unknown_provenance"
                continue
            bucket[field_map[prov]] = s.value
        elif s.name == "boylenet_grid_node_temperature_celsius" and nid:
            bucket = _node_bucket(nid, s.timestamp_epoch)
            if math.isfinite(s.value):
                prev_t = bucket.get("temperature_c")
                bucket["temperature_c"] = s.value if prev_t is None else max(prev_t, s.value)
        elif s.name == "boylenet_grid_node_clock_ratio" and nid:
            bucket = _node_bucket(nid, s.timestamp_epoch)
            if math.isfinite(s.value):
                prev_r = bucket.get("clock_ratio")
                bucket["clock_ratio"] = s.value if prev_r is None else min(prev_r, s.value)

    ups_map: dict[str, UPSTelemetry] = {}
    for uid, fields in ups_fields.items():
        flags = ups_flags.get(uid) or {"UNKNOWN"}
        fields["status_flags"] = tuple(sorted(flags))
        ups_map[uid] = UPSTelemetry.from_dict(uid, fields)

    node_map: dict[str, NodeTelemetry] = {
        nid: NodeTelemetry.from_dict(nid, fields) for nid, fields in node_fields.items()
    }

    eff_epoch = (
        generated_epoch
        if generated_epoch is not None
        else (max(timestamps) if timestamps else None)
    )
    return TelemetrySnapshot(generated_epoch=eff_epoch, ups=ups_map, nodes=node_map)


def parse_prometheus_text_to_snapshot(
    raw_text: str,
    *,
    generated_epoch: float | None = None,
    reject_non_finite: bool = True,
) -> TelemetrySnapshot:
    """Parse Prometheus exposition text directly into a TelemetrySnapshot."""
    samples = parse_prometheus_text(
        raw_text, default_epoch=generated_epoch, reject_non_finite=reject_non_finite
    )
    return samples_to_snapshot(samples, generated_epoch=generated_epoch)


def parse_prometheus_json_to_snapshot(
    payload: str | dict[str, Any],
    *,
    generated_epoch: float | None = None,
    reject_non_finite: bool = True,
) -> TelemetrySnapshot:
    """Parse Prometheus JSON API vector export directly into a TelemetrySnapshot."""
    samples = parse_prometheus_json(
        payload, default_epoch=generated_epoch, reject_non_finite=reject_non_finite
    )
    return samples_to_snapshot(samples, generated_epoch=generated_epoch)


def load_telemetry_snapshot(path: Path | str) -> TelemetrySnapshot:
    """Strictly load a TelemetrySnapshot JSON file under RFC 8259."""
    data = load_strict_json_file(path)
    if not isinstance(data, dict):
        raise AdapterParseError(f"{path}: telemetry snapshot root must be a JSON object")
    return TelemetrySnapshot.from_dict(data)
