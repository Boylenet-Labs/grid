"""Tests for offline read-only NUT (upsc) and Prometheus adapters."""

from __future__ import annotations

from pathlib import Path

import pytest

from grid.adapters import (
    AdapterParseError,
    parse_nut_upsc,
    parse_nut_upsc_file,
    parse_prometheus_json,
    parse_prometheus_json_to_snapshot,
    parse_prometheus_text,
    parse_prometheus_text_to_snapshot,
)
from grid.ecosystem import get_capability
from grid.model import Provenance
from grid.schema import SchemaValidationError

REPO_ROOT = Path(__file__).resolve().parent.parent
NUT_FIXTURE = REPO_ROOT / "examples" / "nut_upsc_sample.txt"
PROM_TEXT_FIXTURE = REPO_ROOT / "examples" / "prometheus_sample.prom"
PROM_JSON_FIXTURE = REPO_ROOT / "examples" / "prometheus_sample.json"


def test_parse_nut_upsc_fixture() -> None:
    sample = parse_nut_upsc_file(
        NUT_FIXTURE, ups_id="ups_primary_1500va", generated_epoch=1766260800.0
    )
    assert sample.realpower_w == pytest.approx(242.5)
    assert sample.load_pct == pytest.approx(28.0)
    assert sample.input_voltage_v == pytest.approx(120.1)
    assert sample.battery_charge_pct == pytest.approx(100.0)
    assert sample.battery_runtime_s == pytest.approx(2160.0)
    assert not sample.stale_flag
    assert not sample.is_on_battery


def test_parse_nut_upsc_datastale_and_ob_lb() -> None:
    err_sample = parse_nut_upsc("Error: Data stale\n", ups_id="ups_secondary_1500va")
    assert err_sample.has_datastale
    assert err_sample.recent_stale_events == 1

    # B2: any NUT ERROR: line (e.g., Driver not connected) must fail closed.
    drv_err = parse_nut_upsc("Error: Driver not connected\n", ups_id="ups_secondary_1500va")
    assert drv_err.stale_flag
    assert drv_err.has_datastale
    assert drv_err.error == "Error: Driver not connected"

    flag_sample = parse_nut_upsc(
        "ups.status: OB LB DISCHRG\nups.load: 65\nbattery.charge: 12\nbattery.runtime: 95\n",
        ups_id="ups_secondary_1500va",
    )
    assert flag_sample.is_on_battery
    assert flag_sample.is_low_battery
    assert flag_sample.realpower_w is None
    assert flag_sample.load_pct == pytest.approx(65.0)


def test_prometheus_missing_provenance_and_min_timestamp() -> None:
    """B7 & N6: missing provenance fails closed; per-device ts uses min (oldest)."""
    missing_prov = (
        'boylenet_grid_node_power_watts{node="node_build_1"} 180.0 1766260800000\n'
        'boylenet_grid_ups_power_watts{ups="ups_primary_1500va"} 250.0 1766260700000\n'
        'boylenet_grid_ups_on_battery{ups="ups_primary_1500va"} 0 1766260800000\n'
    )
    snap = parse_prometheus_text_to_snapshot(missing_prov)
    node = snap.nodes["node_build_1"]
    assert node.stale_flag
    assert node.wall_ups_w is None
    assert node.error == "missing_or_unknown_provenance"
    assert snap.ups["ups_primary_1500va"].timestamp_epoch == pytest.approx(1766260700.0)


@pytest.mark.parametrize(
    "bad_text",
    [
        "",
        "ups.realpower: NaN\n",
        "ups.realpower: Inf\n",
        "ups.realpower: -12.0\n",
        "ups.load: 999\n",
        "not_a_kv_line\n",
    ],
)
def test_parse_nut_upsc_rejects_invalid_inputs(bad_text: str) -> None:
    with pytest.raises(AdapterParseError):
        parse_nut_upsc(bad_text, ups_id="ups_a")


@pytest.mark.parametrize(
    ("dup_text", "expected_msg"),
    [
        (
            "battery.charge: 100\nbattery.charge: 100\n",
            "NUT line 2: duplicate key 'battery.charge'",
        ),
        (
            "battery.charge: 100\nbattery.charge: 12\n",
            "NUT line 2: duplicate key 'battery.charge'",
        ),
        (
            "ups.status: OL\nups.status: OL\n",
            "NUT line 2: duplicate key 'ups.status'",
        ),
        (
            "ups.status: OL\nups.status: OB LB\n",
            "NUT line 2: duplicate key 'ups.status'",
        ),
        (
            "# header comment\nbattery.charge: 80\n\n  battery.charge : 80\n",
            "NUT line 4: duplicate key 'battery.charge'",
        ),
    ],
)
def test_parse_nut_upsc_rejects_duplicate_keys(dup_text: str, expected_msg: str) -> None:
    with pytest.raises(AdapterParseError) as exc_info:
        parse_nut_upsc(dup_text, ups_id="ups_a")
    assert str(exc_info.value) == expected_msg


def test_parse_nut_upsc_unique_keys_with_comments_and_blanks() -> None:
    raw = (
        "# Offline NUT snapshot\n"
        "\n"
        "ups.status: OL\n"
        "ups.realpower: 242.5\n"
        "ups.realpower.nominal: 900.0\n"
        "ups.load: 28.0\n"
        "input.voltage: 120.1\n"
        "output.voltage: 120.0\n"
        "battery.charge: 100.0\n"
        "battery.runtime: 2160.0\n"
    )
    sample = parse_nut_upsc(raw, ups_id="ups_unique", generated_epoch=1766260800.0)
    assert sample.ups_id == "ups_unique"
    assert sample.timestamp_epoch == pytest.approx(1766260800.0)
    assert sample.status_flags == ("OL",)
    assert sample.realpower_w == pytest.approx(242.5)
    assert sample.nominal_watts_reported == pytest.approx(900.0)
    assert sample.load_pct == pytest.approx(28.0)
    assert sample.input_voltage_v == pytest.approx(120.1)
    assert sample.output_voltage_v == pytest.approx(120.0)
    assert sample.battery_charge_pct == pytest.approx(100.0)
    assert sample.battery_runtime_s == pytest.approx(2160.0)
    assert not sample.stale_flag
    assert sample.error is None

    cap = get_capability()
    assert cap["execution_mode"] == "simulation_only"
    assert cap["side_effects"] == {
        "network_egress": False,
        "live_hardware_mutation": False,
        "subprocess_execution": False,
    }


def test_parse_prometheus_text_fixture_and_provenance() -> None:
    snap = parse_prometheus_text_to_snapshot(PROM_TEXT_FIXTURE.read_text(encoding="utf-8"))
    assert snap.generated_epoch == pytest.approx(1766260800.0)
    ups = snap.ups["ups_primary_1500va"]
    assert ups.realpower_w == pytest.approx(242.5)
    assert ups.input_voltage_v == pytest.approx(120.1)
    assert ups.battery_charge_pct == pytest.approx(100.0)
    arl = snap.nodes["node_arl_1"]
    assert arl.rapl_psys_w == pytest.approx(32.4)
    assert arl.rapl_pkg_w == pytest.approx(10.9)
    gpu = snap.nodes["node_gpu_a"]
    assert gpu.temperature_c == pytest.approx(78.5)
    assert gpu.clock_ratio == pytest.approx(0.87)


def test_parse_prometheus_text_non_finite_handling() -> None:
    bad = 'boylenet_grid_ups_power_watts{ups="ups_a"} NaN 1766260800000\n'
    with pytest.raises(AdapterParseError):
        parse_prometheus_text(bad, reject_non_finite=True)

    snap = parse_prometheus_text_to_snapshot(bad, reject_non_finite=False)
    assert snap.ups["ups_a"].stale_flag
    assert snap.ups["ups_a"].realpower_w is None


def test_parse_prometheus_text_escaped_labels_and_errors() -> None:
    text = r'boylenet_grid_ups_power_watts{ups="ups_\"a\\1",circuit="c1"} 123.0 1766260800000'
    samples = parse_prometheus_text(text)
    assert samples[0].labels["ups"] == 'ups_"a\\1'

    with pytest.raises(AdapterParseError):
        parse_prometheus_text('bad{a="1",a="2"} 1.0\n')


def test_parse_prometheus_json_fixture_and_errors() -> None:
    snap = parse_prometheus_json_to_snapshot(PROM_JSON_FIXTURE.read_text(encoding="utf-8"))
    assert snap.ups["ups_secondary_1500va"].realpower_w == pytest.approx(495.0)
    assert snap.nodes["node_gpu_a"].nvml_board_w == pytest.approx(68.5)
    assert Provenance.NVML_BOARD_W.value == "nvml_board_w"

    with pytest.raises(AdapterParseError):
        parse_prometheus_json('{"status": "error", "data": {}}')
    with pytest.raises(AdapterParseError):
        parse_prometheus_json(
            '{"status": "success", "data": {"resultType": "matrix", "result": []}}'
        )
    with pytest.raises(SchemaValidationError):
        parse_prometheus_json('{"status": "success", "status": "success"}')
    nan_json = (
        '{"status":"success","data":{"resultType":"vector","result":['
        '{"metric":{"__name__":"boylenet_grid_ups_power_watts","ups":"ups_a"},'
        '"value":[1766260800.0,"NaN"]}]}}'
    )
    with pytest.raises(AdapterParseError):
        parse_prometheus_json(nan_json, reject_non_finite=True)
    snap_nan = parse_prometheus_json_to_snapshot(nan_json, reject_non_finite=False)
    assert snap_nan.ups["ups_a"].stale_flag
