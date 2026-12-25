"""Tests for the simulation-only multi-UPS rebalancer and the ``grid rebalance`` command."""

from __future__ import annotations

import ast
import itertools
import json
import math
import random
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from typing import Any

import pytest

import grid
from grid.model import GridValueError
from grid.rebalancer import (
    CircuitSpec,
    ConstraintKind,
    MovableLoad,
    MoveMode,
    RackTopology,
    RebalancePlan,
    RebalanceStatus,
    UpsUnit,
    plan_rebalance,
)
from grid.schema import dumps_strict_json, loads_strict_json

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE = REPO_ROOT / "grid" / "rebalancer.py"
EXAMPLE = REPO_ROOT / "examples" / "rack_rebalance_dual_circuit.json"

BIG_CIRCUIT = CircuitSpec("circuit-20a", 100.0, 120.0)
BAD_NUMBERS = [math.nan, math.inf, -math.inf, True, "120", None, 10**400]


def _ups(ups_id: str, circuit_id: str = "circuit-20a", **overrides: Any) -> UpsUnit:
    params: dict[str, Any] = {
        "rated_watts": 1000.0,
        "ref_load_w": 1000.0,
        "ref_runtime_sec": 3600.0,
    }
    return UpsUnit(ups_id, circuit_id, **{**params, **overrides})


def _load(load_id: str, ups_id: str, peak: float, **overrides: Any) -> MovableLoad:
    return MovableLoad(load_id, ups_id, overrides.pop("idle", peak / 2), peak, **overrides)


def _kinds(plan: RebalancePlan) -> set[ConstraintKind]:
    return {item.constraint for item in plan.bottlenecks}


def _moved(plan: RebalancePlan) -> list[tuple[str, str, str]]:
    return [(m.load_id, m.from_ups_id, m.to_ups_id) for m in plan.moves]


def _replay(loads: Sequence[MovableLoad], plan: RebalancePlan) -> list[MovableLoad]:
    targets = {move.load_id: move.to_ups_id for move in plan.moves}
    return [replace(ld, current_ups_id=targets.get(ld.load_id, ld.current_ups_id)) for ld in loads]


# --- Electrical and battery math ---------------------------------------------------------


@pytest.mark.parametrize(
    ("measured", "expected"),
    [(None, 1920.0), (120.0, 1920.0), (109.0, 1744.0), (127.0, 1920.0)],
)
def test_circuit_limit_derates_on_sag_and_never_rises(
    measured: float | None, expected: float
) -> None:
    circuit = CircuitSpec("circuit-20a", 20.0, 120.0, measured_voltage_v=measured)
    assert circuit.continuous_limit_w == pytest.approx(expected)


def test_peukert_runtime_is_nonlinear_and_invertible() -> None:
    unit = _ups("ups-a", ref_load_w=500.0, ref_runtime_sec=1200.0)
    assert unit.runtime_sec(500.0) == pytest.approx(1200.0)
    assert unit.runtime_sec(1000.0) == pytest.approx(1200.0 * 0.5**1.15)
    assert unit.runtime_sec(1000.0) < 600.0
    assert unit.runtime_sec(250.0) == pytest.approx(1200.0 * 2.0**1.15)
    assert unit.max_load_for_runtime(unit.runtime_sec(730.0)) == pytest.approx(730.0)


def test_peukert_edge_loads_do_not_crash() -> None:
    unit = _ups("ups-a")
    assert unit.runtime_sec(0.0) == math.inf
    assert unit.runtime_sec(5e-324) == math.inf
    assert unit.runtime_sec(1e-280) == math.inf
    assert unit.max_load_for_runtime(0.0) == math.inf
    with pytest.raises(GridValueError):
        unit.runtime_sec(-1.0)


def test_capacity_only_battery_uses_20_hour_rate_and_conserves_energy() -> None:
    unit = UpsUnit("ups-a", "circuit-20a", 1000.0, battery_capacity_wh=400.0)
    assert unit.runtime_sec(20.0) == pytest.approx(72_000.0)
    assert unit.runtime_sec(500.0) == pytest.approx(72_000.0 * (20.0 / 500.0) ** 1.15)
    for load in (1.0, 20.0, 100.0, 900.0):
        assert unit.runtime_sec(load) * load / 3600.0 <= 400.0 + 1e-6


def test_capacity_caps_optimistic_extrapolation_from_reference_point() -> None:
    unit = _ups("ups-a", ref_load_w=500.0, ref_runtime_sec=720.0, battery_capacity_wh=100.0)
    assert unit.runtime_sec(500.0) == pytest.approx(720.0)
    assert unit.runtime_sec(50.0) == pytest.approx(7200.0)


# --- Input rejection ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        (field, bad)
        for field in (
            "breaker_amps",
            "nominal_voltage_v",
            "nec_continuous_factor",
            "measured_voltage_v",
        )
        for bad in BAD_NUMBERS
        if not (field == "measured_voltage_v" and bad is None)  # None means "not measured".
    ],
)
def test_circuit_rejects_non_numbers(field: str, bad: Any) -> None:
    params: dict[str, Any] = {"breaker_amps": 20.0, "nominal_voltage_v": 120.0, field: bad}
    with pytest.raises(GridValueError):
        CircuitSpec("circuit-20a", **params)


@pytest.mark.parametrize("bad", BAD_NUMBERS)
@pytest.mark.parametrize(
    "field",
    [
        "rated_watts",
        "max_utilization",
        "min_runtime_sec",
        "ref_load_w",
        "ref_runtime_sec",
        "peukert_k",
        "polling_lag_sec",
        "fixed_overhead_w",
    ],
)
def test_ups_rejects_non_numbers(field: str, bad: Any) -> None:
    with pytest.raises(GridValueError):
        _ups("ups-a", **{field: bad})


@pytest.mark.parametrize("bad", BAD_NUMBERS)
@pytest.mark.parametrize("field", ["idle_watts", "peak_watts"])
def test_load_rejects_non_numbers(field: str, bad: Any) -> None:
    params: dict[str, Any] = {"idle_watts": 10.0, "peak_watts": 20.0, field: bad}
    with pytest.raises(GridValueError):
        MovableLoad("node-01", "ups-a", **params)


@pytest.mark.parametrize(
    "params",
    [
        {"nominal_voltage_v": 0.0},
        {"nominal_voltage_v": -120.0},
        {"measured_voltage_v": 0.0},
        {"measured_voltage_v": -1.0},
        {"measured_voltage_v": 1e-6},
        {"breaker_amps": 0.0},
        {"nec_continuous_factor": 0.0},
        {"nec_continuous_factor": 1.01},
        {"circuit_id": ""},
        {"circuit_id": " circuit"},
        {"circuit_id": "a\nb"},
        {"circuit_id": 7},
    ],
)
def test_circuit_rejects_out_of_range(params: dict[str, Any]) -> None:
    base: dict[str, Any] = {
        "circuit_id": "circuit-20a",
        "breaker_amps": 20.0,
        "nominal_voltage_v": 120.0,
    }
    with pytest.raises(GridValueError):
        CircuitSpec(**{**base, **params})


@pytest.mark.parametrize(
    "params",
    [
        {"rated_watts": 0.0},
        {"rated_watts": -1.0},
        {"max_utilization": 0.0},
        {"max_utilization": 1.1},
        {"min_runtime_sec": -1.0},
        {"peukert_k": 0.99},
        {"polling_lag_sec": -1.0},
        {"fixed_overhead_w": -1.0},
        {"ref_load_w": 0.0},
        {"ref_runtime_sec": None},
        {"ref_load_w": None, "ref_runtime_sec": None},
        {"battery_capacity_wh": 0.0},
        {"battery_capacity_wh": 999.0},
    ],
)
def test_ups_rejects_out_of_range_or_uncalibrated(params: dict[str, Any]) -> None:
    with pytest.raises(GridValueError):
        _ups("ups-a", **params)


def test_load_rejects_negative_inverted_and_non_bool() -> None:
    with pytest.raises(GridValueError):
        MovableLoad("node-01", "ups-a", -1.0, 10.0)
    with pytest.raises(GridValueError, match="peak_watts must be >= idle_watts"):
        MovableLoad("node-01", "ups-a", 20.0, 10.0)
    bad_flag: Any = 1
    with pytest.raises(GridValueError, match="movable must be a boolean"):
        MovableLoad("node-01", "ups-a", 1.0, 10.0, movable=bad_flag)


def test_inputs_are_frozen() -> None:
    field = "rated_watts"
    with pytest.raises(FrozenInstanceError):
        setattr(_ups("ups-a"), field, 1.0)


def test_plan_rejects_broken_references() -> None:
    units = [_ups("ups-a"), _ups("ups-b")]
    load = _load("node-01", "ups-a", 100.0)
    paired = replace(load, redundant_psu_pair_id="host-dual-psu-a")
    bad_calls: list[tuple[list[Any], list[Any], list[Any], str]] = [
        ([], units, [load], "at least one circuit"),
        ([BIG_CIRCUIT], [], [load], "at least one circuit"),
        ([BIG_CIRCUIT, BIG_CIRCUIT], units, [load], "duplicate circuit_id"),
        ([BIG_CIRCUIT], [units[0], units[0]], [load], "duplicate ups_id"),
        ([BIG_CIRCUIT], units, [load, load], "duplicate load_id"),
        ([BIG_CIRCUIT], [_ups("ups-a", "circuit-x")], [load], "unknown circuit_id"),
        ([BIG_CIRCUIT], units, [_load("node-01", "ups-x", 1.0)], "unknown current_ups_id"),
        ([BIG_CIRCUIT], units, [paired], "exactly 2 loads"),
        ([BIG_CIRCUIT], units, [{"load_id": "node-01"}], "expected MovableLoad"),
    ]
    for circuits, ups_units, loads, message in bad_calls:
        with pytest.raises(GridValueError, match=message):
            plan_rebalance(circuits, ups_units, loads)


@pytest.mark.parametrize("budget", [0, -1, True, 1.5])
def test_plan_rejects_bad_node_budget(budget: Any) -> None:
    with pytest.raises(GridValueError, match="node_budget"):
        plan_rebalance([BIG_CIRCUIT], [_ups("ups-a")], [], node_budget=budget)


def test_stale_and_future_telemetry_fail_closed() -> None:
    units = [_ups("ups-a")]
    for age, message in ((121.0, "stale"), (-6.0, "future"), (math.nan, "finite")):
        with pytest.raises(GridValueError, match=message):
            plan_rebalance([BIG_CIRCUIT], units, [], telemetry_age_sec=age)
    assert plan_rebalance([BIG_CIRCUIT], units, [], telemetry_age_sec=120.0).feasible


def test_undated_measured_voltage_is_flagged() -> None:
    circuit = replace(BIG_CIRCUIT, measured_voltage_v=118.0)
    undated = plan_rebalance([circuit], [_ups("ups-a")], [])
    assert any(text.startswith("undated_voltage") for text in undated.warnings)
    assert plan_rebalance([circuit], [_ups("ups-a")], [], telemetry_age_sec=1.0).warnings == ()


# --- Planning ----------------------------------------------------------------------------


def test_compliant_rack_needs_no_moves() -> None:
    plan = plan_rebalance(
        [BIG_CIRCUIT], [_ups("ups-a"), _ups("ups-b")], [_load("node-01", "ups-a", 700.0)]
    )
    assert plan.feasible
    assert plan.status == RebalanceStatus.OPTIMAL
    assert plan.moves == ()
    assert plan.violations_before == plan.violations_after == ()


def test_exact_limit_is_accepted_and_one_milliwatt_more_is_not() -> None:
    units = [_ups("ups-a", rated_watts=700.0, max_utilization=0.7)]
    exact = [_load(f"node-{i:02d}", "ups-a", 4.9) for i in range(100)]
    assert plan_rebalance([BIG_CIRCUIT], units, exact).feasible
    over = [*exact, _load("node-extra", "ups-a", 0.001)]
    assert not plan_rebalance([BIG_CIRCUIT], units, over).feasible


def test_ups_overload_uses_fewest_moves_then_lowest_utilization() -> None:
    units = [_ups("ups-a"), _ups("ups-b", fixed_overhead_w=100.0), _ups("ups-c")]
    loads = [
        _load("node-01", "ups-a", 500.0),
        _load("node-02", "ups-a", 300.0),
        _load("node-03", "ups-a", 200.0),
    ]
    plan = plan_rebalance([BIG_CIRCUIT], units, loads)
    assert [v.kind for v in plan.violations_before] == [ConstraintKind.UPS_RATED_CEILING]
    assert _moved(plan) == [("node-01", "ups-a", "ups-c")]
    assert plan.objective_score is not None
    assert plan.objective_score.max_ups_utilization == pytest.approx(0.5)


def test_circuit_overload_with_every_ups_within_rating() -> None:
    circuits = [CircuitSpec("circuit-20a", 20.0, 120.0), CircuitSpec("circuit-15a", 15.0, 120.0)]
    units = [_ups(u, rated_watts=1500.0) for u in ("ups-a", "ups-b")]
    units.append(_ups("ups-c", "circuit-15a", rated_watts=1500.0))
    loads = [_load(f"node-0{i}", "ups-a" if i < 3 else "ups-b", 500.0) for i in range(1, 5)]
    plan = plan_rebalance(circuits, units, loads)
    assert [v.kind for v in plan.violations_before] == [ConstraintKind.CIRCUIT_CEILING]
    assert [m.to_ups_id for m in plan.moves] == ["ups-c"]
    by_id = {c.circuit_id: c for c in plan.circuits}
    assert by_id["circuit-20a"].before.peak_w == pytest.approx(2000.0)
    assert by_id["circuit-20a"].after.peak_w == pytest.approx(1500.0)
    assert by_id["circuit-15a"].after.peak_utilization_pct == pytest.approx(100 * 500 / 1440)


def test_voltage_sag_turns_a_compliant_circuit_into_a_move() -> None:
    circuits = [CircuitSpec("circuit-20a", 20.0, 120.0), CircuitSpec("circuit-15a", 15.0, 120.0)]
    units = [_ups("ups-a", rated_watts=3000.0), _ups("ups-b", "circuit-15a")]
    loads = [_load("node-01", "ups-a", 1500.0), _load("node-02", "ups-a", 300.0)]
    assert plan_rebalance(circuits, units, loads).moves == ()
    sagged = [replace(circuits[0], measured_voltage_v=109.0), circuits[1]]
    plan = plan_rebalance(sagged, units, loads, telemetry_age_sec=0.0)
    assert plan.circuits[1].continuous_limit_w == pytest.approx(1744.0)
    assert _moved(plan) == [("node-02", "ups-a", "ups-b")]


def test_runtime_floor_binds_below_the_watt_ceiling() -> None:
    weak = _ups("ups-a", ref_load_w=400.0, ref_runtime_sec=400.0)
    loads = [_load("node-01", "ups-a", 400.0), _load("node-02", "ups-a", 200.0)]
    plan = plan_rebalance([BIG_CIRCUIT], [weak, _ups("ups-b")], loads)
    assert [v.kind for v in plan.violations_before] == [ConstraintKind.BATTERY_RUNTIME_FLOOR]
    assert plan.violations_before[0].observed == pytest.approx(400.0 * (400.0 / 600.0) ** 1.15)
    assert plan.feasible
    for unit in plan.ups:
        assert unit.after.runtime_surge_sec >= 315.0


def test_polling_lag_consumes_surge_runtime() -> None:
    """305 s of surge runtime meets a 300 s floor, but not after 15 s of blind telemetry."""
    unit = _ups("ups-a", ref_load_w=600.0, ref_runtime_sec=305.0)
    load = [_load("node-01", "ups-a", 600.0, idle=100.0)]
    guarded = plan_rebalance([BIG_CIRCUIT], [unit], load)
    assert not guarded.feasible
    assert [v.kind for v in guarded.violations_after] == [ConstraintKind.SURGE_LAG_FLOOR]
    assert _kinds(guarded) == {ConstraintKind.BATTERY_RUNTIME_FLOOR}
    state = guarded.ups[0].after
    assert state.blind_burst_w == pytest.approx(500.0)
    assert state.surge_lag_margin_sec == pytest.approx(-10.0)
    assert state.surge_lag_margin_w < 0.0

    instant = plan_rebalance([BIG_CIRCUIT], [replace(unit, polling_lag_sec=0.0)], load)
    assert instant.feasible
    assert instant.ups[0].after.surge_lag_margin_sec == pytest.approx(5.0)


def test_idle_compliance_does_not_hide_simultaneous_burst() -> None:
    loads = [_load(f"node-0{i}", "ups-a", 450.0, idle=50.0) for i in range(1, 3)]
    plan = plan_rebalance([BIG_CIRCUIT], [_ups("ups-a"), _ups("ups-b")], loads)
    assert plan.ups[0].before.idle_w == pytest.approx(100.0)
    assert len(plan.moves) == 1


def test_fixed_overhead_counts_against_ups_and_circuit() -> None:
    plan = plan_rebalance([BIG_CIRCUIT], [_ups("ups-a", fixed_overhead_w=801.0)], [])
    assert not plan.feasible
    assert _kinds(plan) == {ConstraintKind.UPS_RATED_CEILING}
    assert plan.circuits[0].before.peak_w == pytest.approx(801.0)


# --- Redundancy and move modes -----------------------------------------------------------


def _pair(first_ups: str, second_ups: str, peak: float) -> list[MovableLoad]:
    return [
        _load(f"host-dual-psu-a-{idx}", ups, peak, redundant_psu_pair_id="host-dual-psu-a")
        for idx, ups in enumerate((first_ups, second_ups), start=1)
    ]


def test_live_move_preferred_over_cold_when_move_count_ties() -> None:
    units = [_ups("ups-a"), _ups("ups-b"), _ups("ups-c")]
    loads = [
        _load("a-cold-node", "ups-a", 300.0),
        _load("b-cold-node", "ups-a", 300.0),
        *_pair("ups-a", "ups-b", 300.0),
    ]
    plan = plan_rebalance([BIG_CIRCUIT], units, loads)
    assert _moved(plan) == [("host-dual-psu-a-1", "ups-a", "ups-c")]
    assert plan.moves[0].move_mode == "live_redundant_psu"


def test_fewer_moves_beats_avoiding_downtime() -> None:
    units = [_ups("ups-a"), _ups("ups-b"), _ups("ups-c")]
    loads = [
        _load("node-01", "ups-a", 500.0),
        *_pair("ups-a", "ups-b", 200.0),
        replace(_load("host-dual-psu-b-1", "ups-a", 200.0), redundant_psu_pair_id="b"),
        replace(_load("host-dual-psu-b-2", "ups-b", 200.0), redundant_psu_pair_id="b"),
        _load("node-02", "ups-a", 200.0),
    ]
    # 300 W must leave ups-a: one cold move of node-01, or two live cord moves.
    plan = plan_rebalance([BIG_CIRCUIT], units, loads)
    assert _moved(plan) == [("node-01", "ups-a", "ups-c")]


def test_anti_affinity_rejects_the_partner_ups() -> None:
    """ups-b is the emptiest target, but it already feeds the host's other cord."""
    units = [_ups("ups-a"), _ups("ups-b", rated_watts=5000.0), _ups("ups-c")]
    loads = [*_pair("ups-a", "ups-b", 300.0), _load("node-01", "ups-a", 600.0, movable=False)]
    plan = plan_rebalance([BIG_CIRCUIT], units, loads)
    assert _moved(plan) == [("host-dual-psu-a-1", "ups-a", "ups-c")]
    assert plan.warnings == ()


def test_already_colocated_pair_is_split() -> None:
    plan = plan_rebalance([BIG_CIRCUIT], [_ups("ups-a"), _ups("ups-b")], _pair("ups-a", "ups-a", 9))
    assert [v.kind for v in plan.violations_before] == [ConstraintKind.REDUNDANT_PSU_COLOCATED]
    assert len(plan.moves) == 1
    assert plan.violations_after == ()


def test_unavoidable_colocation_is_feasible_with_explicit_warning() -> None:
    units = [_ups("ups-a"), _ups("ups-b")]
    loads = [*_pair("ups-a", "ups-b", 300.0), _load("node-01", "ups-a", 600.0, movable=False)]
    plan = plan_rebalance([BIG_CIRCUIT], units, loads)
    assert plan.feasible
    assert _moved(plan) == [("host-dual-psu-a-1", "ups-a", "ups-b")]
    assert any(text.startswith("redundancy_warning") for text in plan.warnings)
    assert [(v.kind, v.hard) for v in plan.violations_after] == [
        (ConstraintKind.REDUNDANT_PSU_COLOCATED, False)
    ]


def test_ring_member_requires_coordinated_drain() -> None:
    loads = [
        _load("node-01", "ups-a", 500.0, ring_group="mesh-a"),
        _load("node-02", "ups-b", 100.0, ring_group="mesh-a"),
        _load("node-03", "ups-b", 100.0, ring_group="mesh-b"),
        _load("node-04", "ups-a", 400.0, movable=False),
    ]
    plan = plan_rebalance([BIG_CIRCUIT], [_ups("ups-a"), _ups("ups-b")], loads)
    move = plan.moves[0]
    assert move.move_mode == MoveMode.COORDINATED_RING_DRAIN
    assert (move.ring_group, move.coordinate_with) == ("mesh-a", ("node-02",))


def test_move_mode_classification() -> None:
    load = _load("node-01", "ups-a", 10.0)
    assert load.move_mode == "cold_drain"
    assert replace(load, ring_group="mesh-a").move_mode == "coordinated_ring_drain"
    both = replace(load, ring_group="mesh-a", redundant_psu_pair_id="host-dual-psu-a")
    assert both.move_mode == "live_redundant_psu"


def test_moves_are_ordered_so_no_step_overloads_its_destination() -> None:
    """node-01 only fits on ups-b after node-02 has left it."""
    units = [_ups("ups-a"), _ups("ups-b"), _ups("ups-c", rated_watts=500.0)]
    loads = [
        _load("node-01", "ups-a", 500.0),
        _load("pinned-a", "ups-a", 450.0, movable=False),
        _load("node-02", "ups-b", 400.0),
        _load("pinned-b", "ups-b", 300.0, movable=False),
    ]
    plan = plan_rebalance([BIG_CIRCUIT], units, loads)
    assert [m.load_id for m in plan.moves] == ["node-02", "node-01"]
    assert [m.step for m in plan.moves] == [1, 2]
    assert all(m.transient_safe for m in plan.moves)


def test_failover_risk_does_not_discard_destination_safe_ordering() -> None:
    """A flagged cord move must still wait until its destination has room."""
    units = [
        _ups("ups-a"),
        _ups("ups-b"),
        _ups("ups-c", rated_watts=500.0),
        _ups("ups-d", fixed_overhead_w=600.0),
        _ups("ups-e", rated_watts=400.0),
        _ups("ups-f", rated_watts=700.0, fixed_overhead_w=200.0),
    ]
    loads = [
        _load("node-01", "ups-a", 500.0),
        _load("pinned-a", "ups-a", 450.0, movable=False),
        _load("node-02", "ups-b", 400.0),
        _load("pinned-b", "ups-b", 300.0, movable=False),
        *_pair("ups-d", "ups-f", 300.0),
    ]
    plan = plan_rebalance([BIG_CIRCUIT], units, loads)
    assert [(m.load_id, m.transient_safe) for m in plan.moves] == [
        ("node-02", True),
        ("node-01", True),
        ("host-dual-psu-a-1", False),
    ]
    assert [text.split(":")[0] for text in plan.warnings] == ["transient_failover"]


def test_unavoidable_swap_overload_is_flagged() -> None:
    circuits = [CircuitSpec("circuit-20a", 100.0, 120.0)]
    units = [_ups("ups-a"), _ups("ups-b", rated_watts=2000.0)]
    loads = [
        _load("node-01", "ups-a", 900.0),
        _load("node-02", "ups-b", 750.0),
        _load("pinned-b", "ups-b", 600.0, movable=False),
    ]
    plan = plan_rebalance(circuits, units, loads)
    assert plan.feasible
    assert len(plan.moves) == 2
    assert not plan.moves[0].transient_safe
    assert any(text.startswith("transient_overload: step 1") for text in plan.warnings)


def test_live_move_flags_partner_that_cannot_carry_the_host() -> None:
    units = [_ups("ups-a"), _ups("ups-b", rated_watts=700.0), _ups("ups-c")]
    loads = [*_pair("ups-a", "ups-b", 500.0), _load("node-01", "ups-a", 400.0, movable=False)]
    plan = plan_rebalance([BIG_CIRCUIT], units, loads)
    assert _moved(plan) == [("host-dual-psu-a-1", "ups-a", "ups-c")]
    assert not plan.moves[0].transient_safe
    assert any(text.startswith("transient_failover") for text in plan.warnings)


# --- Infeasibility -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("circuit_amps", "unit_overrides", "expected"),
    [
        (5.0, {}, ConstraintKind.CIRCUIT_CEILING),
        (100.0, {"rated_watts": 600.0}, ConstraintKind.UPS_RATED_CEILING),
        (100.0, {"ref_runtime_sec": 60.0}, ConstraintKind.BATTERY_RUNTIME_FLOOR),
    ],
)
def test_infeasible_names_the_single_bottleneck(
    circuit_amps: float, unit_overrides: dict[str, Any], expected: ConstraintKind
) -> None:
    circuits = [CircuitSpec("circuit-20a", circuit_amps, 120.0)]
    units = [_ups("ups-a", **unit_overrides), _ups("ups-b", **unit_overrides)]
    loads = [_load("node-01", "ups-a", 600.0)]
    plan = plan_rebalance(circuits, units, loads)
    assert not plan.feasible
    assert plan.status == RebalanceStatus.INFEASIBLE
    assert plan.moves == ()
    assert plan.objective_score is None
    assert plan.violations_after == plan.violations_before != ()
    assert all(unit.before == unit.after for unit in plan.ups)
    assert [(b.constraint, b.joint_with) for b in plan.bottlenecks] == [(expected, ())]
    assert plan.bottlenecks[0].witnesses


def test_infeasible_reports_joint_bottlenecks() -> None:
    circuits = [CircuitSpec("circuit-20a", 5.0, 120.0)]
    plan = plan_rebalance(
        circuits, [_ups("ups-a", rated_watts=600.0)], [_load("node-01", "ups-a", 600.0)]
    )
    assert [(b.constraint, b.joint_with) for b in plan.bottlenecks] == [
        (ConstraintKind.CIRCUIT_CEILING, (ConstraintKind.UPS_RATED_CEILING,)),
        (ConstraintKind.UPS_RATED_CEILING, (ConstraintKind.CIRCUIT_CEILING,)),
    ]
    assert plan.bottlenecks[0].demand_w > plan.bottlenecks[0].limit_w


def test_indivisible_loads_are_infeasible_despite_spare_total_capacity() -> None:
    loads = [_load(f"node-0{i}", "ups-a", 500.0) for i in range(1, 4)]
    plan = plan_rebalance([BIG_CIRCUIT], [_ups("ups-a"), _ups("ups-b")], loads)
    assert not plan.feasible
    assert plan.bottlenecks[0].demand_w < plan.bottlenecks[0].limit_w


def test_exhausted_budget_never_claims_a_proof() -> None:
    loads = [_load(f"node-0{i}", "ups-a", 500.0) for i in range(1, 4)]
    units = [_ups("ups-a"), _ups("ups-b")]
    plan = plan_rebalance([BIG_CIRCUIT], units, loads, node_budget=1)
    assert plan.status == RebalanceStatus.UNDETERMINED
    assert not plan.feasible
    assert plan.moves == ()
    assert plan.bottlenecks == ()

    found = plan_rebalance([BIG_CIRCUIT], units, loads[:2], node_budget=1)
    assert found.feasible
    assert found.status == RebalanceStatus.FEASIBLE_NOT_PROVEN_OPTIMAL


# --- Solver correctness ------------------------------------------------------------------


def test_identical_loads_may_share_a_destination() -> None:
    """Greedy stalls here, so branch and bound must place both 300 W loads on ups-a."""
    units = [
        _ups("ups-a", rated_watts=600.0, max_utilization=1.0),
        _ups("ups-b", rated_watts=500.0, max_utilization=1.0),
    ]
    loads = [
        _load("node-01", "ups-b", 400.0),
        _load("node-02", "ups-b", 300.0),
        _load("node-03", "ups-b", 300.0),
    ]
    plan = plan_rebalance([BIG_CIRCUIT], units, loads)
    assert sorted(_moved(plan)) == [("node-02", "ups-b", "ups-a"), ("node-03", "ups-b", "ups-a")]


def _random_rack(
    rng: random.Random,
) -> tuple[list[CircuitSpec], list[UpsUnit], list[MovableLoad]]:
    circuits = [
        CircuitSpec(f"circuit-{i}", rng.choice([5.0, 10.0, 15.0]), 120.0)
        for i in range(rng.randint(1, 2))
    ]
    units = [
        _ups(
            f"ups-{i}",
            rng.choice(circuits).circuit_id,
            rated_watts=rng.choice([600.0, 900.0, 1200.0]),
            ref_load_w=400.0,
            ref_runtime_sec=rng.choice([330.0, 500.0, 900.0]),
            polling_lag_sec=rng.choice([0.0, 15.0, 60.0]),
            fixed_overhead_w=rng.choice([0.0, 50.0]),
        )
        for i in range(rng.randint(2, 3))
    ]
    count = rng.randint(2, 5)
    paired = rng.random() < 0.6
    loads = [
        _load(
            f"node-{i}",
            rng.choice(units).ups_id,
            rng.choice([100.0, 150.0, 200.0, 333.3, 400.0]),
            redundant_psu_pair_id="host-dual-psu-a" if paired and i < 2 else None,
            movable=rng.random() > 0.15,
        )
        for i in range(count)
    ]
    return circuits, units, loads


def _brute_force(
    circuits: list[CircuitSpec], units: list[UpsUnit], loads: list[MovableLoad]
) -> tuple[float, ...] | None:
    best: tuple[float, ...] | None = None
    choices = [[u.ups_id for u in units] if ld.movable else [ld.current_ups_id] for ld in loads]
    for placement in itertools.product(*choices):
        peak = {u.ups_id: u.fixed_overhead_w for u in units}
        for load, ups_id in zip(loads, placement, strict=True):
            peak[ups_id] += load.peak_watts
        if any(
            peak[u.ups_id] > u.usable_watts + 1e-6
            or u.runtime_sec(peak[u.ups_id]) < u.min_runtime_sec + u.polling_lag_sec - 1e-6
            for u in units
        ):
            continue
        circuit_use = [
            sum(peak[u.ups_id] for u in units if u.circuit_id == c.circuit_id)
            / c.continuous_limit_w
            for c in circuits
        ]
        if max(circuit_use) > 1.0 + 1e-9:
            continue
        moved = [
            ld for ld, ups_id in zip(loads, placement, strict=True) if ups_id != ld.current_ups_id
        ]
        score = (
            float(loads[0].redundant_psu_pair_id is not None and placement[0] == placement[1]),
            float(len(moved)),
            float(sum(ld.redundant_psu_pair_id is None for ld in moved)),
            round(max(peak[u.ups_id] / u.rated_watts for u in units), 9),
            round(max(circuit_use), 9),
        )
        best = score if best is None else min(best, score)
    return best


def test_solver_matches_brute_force_and_ignores_input_order() -> None:
    rng = random.Random(20)
    outcomes: set[tuple[bool, bool]] = set()
    for _ in range(400):
        circuits, units, loads = _random_rack(rng)
        plan = plan_rebalance(circuits, units, loads)
        expected = _brute_force(circuits, units, loads)
        outcomes.add((plan.feasible, bool(plan.moves)))
        assert plan.to_dict() == plan_rebalance(circuits[::-1], units[::-1], loads[::-1]).to_dict()
        if expected is None:
            assert plan.status == RebalanceStatus.INFEASIBLE
            assert plan.bottlenecks
            continue
        assert plan.status == RebalanceStatus.OPTIMAL
        score = plan.objective_score
        assert score is not None
        assert expected == (
            score.colocated_pairs,
            score.move_count,
            score.disruptive_moves,
            round(score.max_ups_utilization, 9),
            round(score.max_circuit_utilization, 9),
        )
        replayed = plan_rebalance(circuits, units, _replay(loads, plan))
        assert replayed.violations_before == plan.violations_after
        assert [u.before for u in replayed.ups] == [u.after for u in plan.ups]
    assert outcomes == {(True, True), (True, False), (False, False)}


# --- Serialization, CLI, and safety boundary ---------------------------------------------


def _example() -> dict[str, Any]:
    payload = loads_strict_json(EXAMPLE.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


def _run_cli(*args: str, optimize: bool = False) -> subprocess.CompletedProcess[str]:
    flags = ["-O"] if optimize else []
    return subprocess.run(
        [sys.executable, *flags, "-m", "grid.cli", "rebalance", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def _write(tmp_path: Path, payload: Any) -> str:
    path = tmp_path / "topology.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def test_topology_and_plan_json_round_trip() -> None:
    topology = RackTopology.from_dict(_example())
    assert RackTopology.from_dict(loads_strict_json(dumps_strict_json(topology.to_dict()))) == (
        topology
    )
    # An unloaded UPS has infinite runtime, which strict JSON must carry as null.
    plan = plan_rebalance([BIG_CIRCUIT], [_ups("ups-a")], [])
    payload = plan.to_dict()
    assert loads_strict_json(dumps_strict_json(payload)) == payload
    assert payload["ups"][0]["after"]["runtime_surge_sec"] is None


@pytest.mark.parametrize(
    "mutation",
    [
        {"circuits": None},
        {"circuits": {}},
        {"loads": ["node-01"]},
        {"loads": [{"load_id": "node-01"}]},
        {"surprise": 1},
        {"topology_id": 5},
        {"captured_at_epoch": True},
        {"max_telemetry_age_sec": -1},
    ],
)
def test_topology_rejects_malformed_documents(mutation: dict[str, Any]) -> None:
    with pytest.raises(GridValueError):
        RackTopology.from_dict({**_example(), **mutation})


def test_topology_rejects_misspelled_and_missing_fields() -> None:
    misspelled = _example()
    misspelled["loads"][0]["moveable"] = False
    with pytest.raises(GridValueError, match=r"loads\[0\]: unknown field\(s\): moveable"):
        RackTopology.from_dict(misspelled)
    missing = _example()
    del missing["circuits"]
    with pytest.raises(GridValueError, match="missing required"):
        RackTopology.from_dict(missing)
    with pytest.raises(GridValueError, match="JSON object"):
        RackTopology.from_dict([])


@pytest.mark.parametrize("optimize", [False, True])
def test_cli_feasible_example(optimize: bool) -> None:
    res = _run_cli("--topology", str(EXAMPLE), "--json", optimize=optimize)
    assert (res.returncode, res.stderr) == (0, "")
    payload = json.loads(res.stdout)
    assert payload["feasible"] is True
    assert [m["load_id"] for m in payload["moves"]] == ["host-dual-psu-a-cord-2"]
    assert payload["moves"][0]["move_mode"] == "live_redundant_psu"
    assert payload["violations_before"][0]["kind"] == "circuit_ceiling"


def test_cli_text_output() -> None:
    res = _run_cli("--topology", str(EXAMPLE))
    assert res.returncode == 0
    assert res.stdout.startswith("feasible: yes (optimal)\nmoves: 1\n")


def test_cli_infeasible_exits_2_with_diagnosis(tmp_path: Path) -> None:
    payload = _example()
    payload["circuits"][0]["breaker_amps"] = 5
    path = _write(tmp_path, payload)
    res = _run_cli("--topology", path, "--json")
    assert res.returncode == 2
    plan = json.loads(res.stdout)
    assert plan["feasible"] is False
    assert plan["bottlenecks"][0]["constraint"] == "circuit_ceiling"
    text = _run_cli("--topology", path)
    assert text.returncode == 2
    assert "bottleneck: circuit_ceiling" in text.stdout


def test_cli_invalid_input_exits_2_without_a_plan(tmp_path: Path) -> None:
    bad_json = tmp_path / "bad.json"
    bad_json.write_text('{"topology_id": NaN}', encoding="utf-8")
    zero_volts = _example()
    zero_volts["circuits"][0]["measured_voltage_v"] = 0
    for path in (str(bad_json), str(tmp_path / "absent.json"), _write(tmp_path, zero_volts)):
        res = _run_cli("--topology", path, "--json")
        assert (res.returncode, res.stdout) == (2, "")
        assert "error" in json.loads(res.stderr)


def test_cli_checks_capture_time(tmp_path: Path) -> None:
    path = _write(tmp_path, {**_example(), "captured_at_epoch": 1000.0})
    assert _run_cli("--topology", path, "--now-epoch", "1100").returncode == 0
    for extra in (["--now-epoch", "1121"], ["--now-epoch", "900"], ["--now-epoch", "nan"], []):
        res = _run_cli("--topology", path, *extra)
        assert (res.returncode, res.stdout) == (2, "")


def test_public_exports_leave_the_policy_circuit_spec_unambiguous() -> None:
    assert grid.plan_rebalance is plan_rebalance
    assert "RebalancePlan" in grid.__all__
    assert not hasattr(grid, "CircuitSpec")


def test_module_is_pure_stdlib_with_no_side_effects_or_asserts() -> None:
    tree = ast.parse(MODULE.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        assert not isinstance(node, ast.Assert), f"bare assert at line {node.lineno}"
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
    assert imported == {
        "__future__",
        "collections.abc",
        "dataclasses",
        "enum",
        "grid.model",
        "itertools",
        "math",
        "typing",
    }
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert called.isdisjoint({"open", "exec", "eval", "compile", "__import__", "print"})
