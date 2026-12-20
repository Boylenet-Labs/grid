"""Tests for strict RFC 8259 JSON parsing, Draft 2020-12 schema, and DAG invariants."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from grid.schema import (
    SchemaValidationError,
    dumps_strict_json,
    load_policy,
    load_policy_schema,
    load_strict_json_file,
    loads_strict_json,
    validate_policy_dict,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_POLICY = REPO_ROOT / "examples" / "policy_dual_circuit.json"


def _base_policy() -> dict[str, Any]:
    data = load_strict_json_file(EXAMPLE_POLICY)
    assert isinstance(data, dict)
    return data


def test_bundled_schema_and_example_policy_valid() -> None:
    schema = load_policy_schema()
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    topo = load_policy(EXAMPLE_POLICY)
    assert topo.policy_id == "boylenet_grid_dual_circuit_lab"
    assert set(topo.circuits) == {"circuit_a_15a", "circuit_b_20a"}
    assert set(topo.ups_units) == {"ups_primary_1500va", "ups_secondary_1500va"}


@pytest.mark.parametrize(
    "bad_json",
    [
        '{"a": 1, "a": 2}',
        '{"nested": {"x": 1, "x": 1}}',
        '{"val": NaN}',
        '{"val": Infinity}',
        '{"val": -Infinity}',
        "{unquoted: 1}",
    ],
)
def test_strict_rfc8259_rejects_bad_json(bad_json: str) -> None:
    with pytest.raises(SchemaValidationError):
        loads_strict_json(bad_json)


def test_dumps_strict_json_rejects_nan() -> None:
    with pytest.raises(ValueError):
        dumps_strict_json({"bad": float("nan")})


def test_schema_rejects_additional_property() -> None:
    policy = _base_policy()
    policy["unexpected_field"] = True
    errors = validate_policy_dict(policy)
    assert errors
    assert any("unexpected_field" in e or "Additional properties" in e for e in errors)


def test_schema_rejects_embedded_uri_credentials() -> None:
    policy = _base_policy()
    policy["ups_units"][0]["collector"]["endpoint_ref"] = (
        "nut://demo_user:demo_secret@localhost:3493"
    )
    errors = validate_policy_dict(policy)
    assert errors
    assert any("endpoint_ref" in e for e in errors)


def test_schema_rejects_chaos_without_shadow_mode() -> None:
    policy = _base_policy()
    policy["chaos_profile"]["shadow_mode_only"] = False
    errors = validate_policy_dict(policy)
    assert errors
    assert any("shadow_mode_only" in e for e in errors)


def test_dag_rejects_ups_cycle() -> None:
    policy = _base_policy()
    ups_a = copy.deepcopy(policy["ups_units"][0])
    ups_b = copy.deepcopy(ups_a)
    ups_b["id"] = "ups_primary_child"
    ups_a["parent_ups_id"] = "ups_primary_child"
    ups_b["parent_ups_id"] = ups_a["id"]
    policy["ups_units"] = [ups_a, ups_b, policy["ups_units"][1]]
    errors = validate_policy_dict(policy)
    assert any("cycle detected" in e for e in errors)


def test_dag_rejects_dangling_circuit_ref() -> None:
    policy = _base_policy()
    policy["ups_units"][0]["circuit_id"] = "circuit_missing"
    errors = validate_policy_dict(policy)
    assert any("unknown circuit_id" in e for e in errors)


def test_dag_rejects_cross_circuit_ups_feed() -> None:
    policy = _base_policy()
    policy["nodes"][0]["circuit_feeds"][0]["ups_id"] = "ups_secondary_1500va"
    errors = validate_policy_dict(policy)
    assert any("is on circuit" in e for e in errors)


def test_semantic_rejects_unordered_thresholds() -> None:
    policy = _base_policy()
    policy["circuits"][0]["thresholds_pct"]["warn_pct"] = 90.0
    policy["circuits"][0]["thresholds_pct"]["shed_pct"] = 85.0
    errors = validate_policy_dict(policy)
    assert any("warn_pct < shed_pct < critical_pct" in e for e in errors)


def test_semantic_rejects_invalid_voltage_bounds() -> None:
    policy = _base_policy()
    policy["circuits"][0]["voltage_bounds_v"]["brownout_derate_v"] = 125.0
    errors = validate_policy_dict(policy)
    assert any("voltage_bounds_v" in e for e in errors)


def test_semantic_rejects_ups_nominal_watts_above_va() -> None:
    policy = _base_policy()
    policy["ups_units"][0]["nominal_watts"] = 1600.0
    errors = validate_policy_dict(policy)
    assert any("cannot exceed rated_va" in e for e in errors)


def test_semantic_rejects_unsorted_efficiency_curve() -> None:
    policy = _base_policy()
    policy["nodes"][1]["psu"]["efficiency_curve"] = [
        {"load_pct": 50.0, "efficiency": 0.89},
        {"load_pct": 20.0, "efficiency": 0.84},
    ]
    errors = validate_policy_dict(policy)
    assert any("efficiency_curve" in e for e in errors)


def test_semantic_rejects_redundant_node_single_feed() -> None:
    policy = _base_policy()
    policy["nodes"][0]["psu"]["redundancy"] = "2n"
    errors = validate_policy_dict(policy)
    assert any("requires at least 2 circuit_feeds" in e for e in errors)


def test_semantic_rejects_feed_share_sum_above_one() -> None:
    policy = _base_policy()
    policy["nodes"][0]["circuit_feeds"] = [
        {"circuit_id": "circuit_a_15a", "ups_id": "ups_primary_1500va", "feed_share": 0.6},
        {"circuit_id": "circuit_b_20a", "ups_id": "ups_secondary_1500va", "feed_share": 0.6},
    ]
    errors = validate_policy_dict(policy)
    assert any("must equal 1.0" in e for e in errors)


def test_semantic_rejects_single_psu_feed_share_below_one() -> None:
    """B11: single-PSU feed_share < 1.0 must fail validation (cannot silently halve load)."""
    policy = _base_policy()
    policy["nodes"][3]["circuit_feeds"][0]["feed_share"] = 0.5
    errors = validate_policy_dict(policy)
    assert any("must equal 1.0" in e for e in errors)


def test_semantic_rejects_duplicate_ids_and_unknown_tier() -> None:
    policy = _base_policy()
    policy["circuits"].append(copy.deepcopy(policy["circuits"][0]))
    policy["priority_tiers"] = [t for t in policy["priority_tiers"] if t["tier"] != 4]
    errors = validate_policy_dict(policy)
    assert any("duplicate circuit id" in e for e in errors)
    assert any("priority_tier 4 not declared" in e for e in errors)


def test_semantic_rejects_battery_and_thermal_and_ewma_ordering() -> None:
    policy = _base_policy()
    policy["defaults"]["calibration"]["ewma_slow_alpha"] = 0.4
    policy["defaults"]["calibration"]["ewma_fast_alpha"] = 0.2
    policy["ups_units"][0]["battery_policy"]["low_battery_pct"] = 10.0
    policy["ups_units"][0]["battery_policy"]["critical_battery_pct"] = 20.0
    policy["nodes"][0]["thermal_profile"]["warn_temp_c"] = 90.0
    errors = validate_policy_dict(policy)
    assert any("ewma_slow_alpha" in e for e in errors)
    assert any("critical_battery_pct" in e for e in errors)
    assert any("warn_temp_c" in e for e in errors)
