"""End-to-end smoke tests for the `grid` CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
POLICY = REPO_ROOT / "examples" / "policy_dual_circuit.json"
TELEM_NORMAL = REPO_ROOT / "examples" / "telemetry_normal.json"
TELEM_HIGH = REPO_ROOT / "examples" / "telemetry_high_load.json"
TELEM_OB = REPO_ROOT / "examples" / "telemetry_on_battery.json"
JOB_COMPILE = REPO_ROOT / "examples" / "job_rust_compile.json"
SCENARIO = REPO_ROOT / "examples" / "scenario_dual_t4_compile_spike.json"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "grid.cli", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_validate_ok_and_bad(tmp_path: Path) -> None:
    res = _run_cli("validate", str(POLICY))
    assert res.returncode == 0
    payload = json.loads(res.stdout)
    assert payload["valid"] is True
    assert payload["counts"]["circuits"] == 2

    bad_policy = tmp_path / "bad.json"
    bad_policy.write_text('{"schema_version": "1.0.0", "bad": NaN}', encoding="utf-8")
    bad_res = _run_cli("validate", str(bad_policy))
    assert bad_res.returncode == 1
    assert json.loads(bad_res.stderr)["valid"] is False


def test_cli_admit_stale_without_now_epoch_fails_closed() -> None:
    """B1: CLI defaults to live wall clock so historical 2025 snapshots DEFER (exit 75)."""
    res = _run_cli(
        "admit",
        "--policy",
        str(POLICY),
        "--telemetry",
        str(TELEM_NORMAL),
        "--job",
        str(JOB_COMPILE),
    )
    assert res.returncode == 75
    data = json.loads(res.stdout)
    assert data["decision"] == "DEFER"
    assert "telemetry_stale_fail_closed:circuit_b_20a" in data["reasons"]


def test_cli_admit_allow_and_deny() -> None:
    ok_res = _run_cli(
        "admit",
        "--policy",
        str(POLICY),
        "--telemetry",
        str(TELEM_NORMAL),
        "--job",
        str(JOB_COMPILE),
        "--now-epoch",
        "1766260800.0",
    )
    assert ok_res.returncode == 0
    ok_data = json.loads(ok_res.stdout)
    assert ok_data["decision"] == "ALLOW"

    high_res = _run_cli(
        "admit",
        "--policy",
        str(POLICY),
        "--telemetry",
        str(TELEM_HIGH),
        "--job",
        str(JOB_COMPILE),
        "--now-epoch",
        "1766260800.0",
    )
    assert high_res.returncode == 1
    high_data = json.loads(high_res.stdout)
    assert high_data["decision"] == "DENY"
    assert high_data["bottleneck_id"] == "ups_secondary_1500va"


def test_cli_admit_defer_exit_75(tmp_path: Path) -> None:
    stale_snap = tmp_path / "stale.json"
    stale_snap.write_text(
        json.dumps(
            {
                "generated_epoch": 1766260800.0,
                "ups": {
                    "ups_secondary_1500va": {
                        "timestamp_epoch": 1766260600.0,
                        "status_flags": ["DATASTALE"],
                        "stale_flag": True,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    res = _run_cli(
        "admit",
        "--policy",
        str(POLICY),
        "--telemetry",
        str(stale_snap),
        "--job",
        str(JOB_COMPILE),
        "--now-epoch",
        "1766260800.0",
    )
    assert res.returncode == 75
    assert json.loads(res.stdout)["decision"] == "DEFER"


def test_cli_shed_on_battery() -> None:
    res = _run_cli(
        "shed",
        "--policy",
        str(POLICY),
        "--telemetry",
        str(TELEM_OB),
        "--now-epoch",
        "1766260800.0",
    )
    assert res.returncode == 0
    data = json.loads(res.stdout)
    assert data["shed_required"] is True
    victims = [v["job_id"] for v in data["victims"]]
    assert victims == ["codec_bg_opportunistic", "compile_rust_batch"]
    assert "control_core_p0" not in victims
    assert "bench_dual_t4_active" in data["protected_jobs"]


def test_cli_non_utf8_and_bad_json_exit_2(tmp_path: Path) -> None:
    bad_bytes = tmp_path / "bad_utf8.json"
    bad_bytes.write_bytes(b"\xff\xfe\x00\x01")
    res = _run_cli(
        "admit",
        "--policy",
        str(POLICY),
        "--telemetry",
        str(bad_bytes),
        "--job",
        str(JOB_COMPILE),
    )
    assert res.returncode == 2
    assert "error" in json.loads(res.stderr)


def test_cli_simulate_json_out(tmp_path: Path) -> None:
    out_file = tmp_path / "sim_report.json"
    res = _run_cli(
        "simulate",
        "--policy",
        str(POLICY),
        "--scenario",
        str(SCENARIO),
        "--json-out",
        str(out_file),
    )
    assert res.returncode == 0
    summary = json.loads(res.stdout)
    assert summary["breaker_trips"] == 0
    assert summary["ups_overloads"] == 0
    assert out_file.is_file()
    full_report = json.loads(out_file.read_text(encoding="utf-8"))
    assert full_report["timeline"]
