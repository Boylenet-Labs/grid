# Boylenet Grid (v0.1.0)

Offline, dry-run electrical-graph constraint solver and power-aware admission/shedding simulator for heterogeneous compute labs.

**Safety scope:** Strictly simulation and read-only parsing only. No live UPS/NUT mutations, no systemd/ESXi/BMC actions, no network sockets, and no GPU access.

## Features

- **Policy Schema & DAG Validation (`grid/schema.py`, `schemas/grid_policy.schema.json`):**
  - Strict RFC 8259 JSON parsing (`allow_nan=False`, duplicate-key rejection, non-finite constant rejection).
  - JSON Schema Draft 2020-12 validation using the bundled `schemas/grid_policy.schema.json`.
  - Referential integrity, threshold ordering, voltage/thermal bounds ordering, redundancy feed checks, and 3-color DFS cycle detection across cascaded `parent_ups_id` edges.
- **Electrical Graph & Provenance Model (`grid/model.py`):**
  - Branch circuits (`15A`/`20A`/`30A`, any `5..400A`) with NEC 80% continuous limits (`1,440 W` / `1,920 W` / `2,880 W` at `120 V` single-phase, `PF=1.0`), ambient derating, three-phase `sqrt(3)` scaling, brownout voltage derating, and hard trip ceilings.
  - UPS units (`VA`/`W` rating, power factor, passthrough efficiency, battery runtime and `OB`/`LB` policies), optional PDUs, and compute nodes (PSU efficiency curves, idle baseline, board overhead, `2n`/`n_plus_1` failover feeds, thermal/clock-ratio throttling detection).
  - Explicit telemetry provenance (`wall_ups_w`, `ups_load_pct`, `pdu_outlet_w`, `redfish_psu_w`, `ipmi_dcmi_w`, `rapl_psys_w`, `rapl_pkg_w`, `nvml_board_w`, `tdp_fallback`) with conservative safety-factor multipliers when only silicon/board telemetry is available.
- **Admission & Priority Shedding Solver (`grid/solver.py`):**
  - Unit-consistent, non-double-counted DAG circuit roll-up (`max(meter_w, children) / eta(load)`), using `UPSSpec.efficiency_curve` or `passthrough_efficiency` on the input side.
  - `evaluate_admission(topology, live_telemetry, running_jobs, candidate_job, *, now_epoch=..., history=...)` returns `ALLOW`, `DEFER`, or `DENY` with exact bottleneck ID, available/required headroom watts, retry interval, provenance, and recovery recommendation. Enforces higher-priority `reserve_pct_of_continuous` budgets and `2n`/`n_plus_1` single-fault failover reserves across measured, idle, and job loads.
  - Fail-closed freshness guards: per-sample timestamps required (no inheritance of snapshot clock), age expiration against live `time.time()` (or explicit `--now-epoch`), forward clock skew, NUT `DATASTALE` / `ERROR` / `UNKNOWN` / windowed `STALE_STORM`, implausible-voltage monotonic derating, and `TelemetryHistory`-backed frozen-gauge detection (`detect_frozen_gauge`).
  - Shared-package sub-linear superposition (`shared_package_group`, `superposition_factor`) and dual-circuit isolation (jobs on Circuit A are never blocked by Circuit B unless dual-corded or sharing an explicit panel cap).
  - `plan_shedding(topology, live_telemetry, running_jobs, *, now_epoch=..., history=...)` computes a deterministic minimum-disruption priority-ordered shed plan (highest `drain_order`, lowest priority tier, checkpointable first, largest freed watts first, newest start first, lexical `job_id` tie-break) with separate measured/reserved ledgers (no double-credit on dual-corded victims) while strictly protecting `P0` services and `protected_reservation` jobs.
- **Multi-UPS Rack Rebalancer (`grid/rebalancer.py`):**
  - `plan_rebalance(circuits, ups_units, loads, ...)` proposes an ordered list of cord moves that keeps every UPS and branch circuit within limits when all loads burst to peak at once. See [Rack Rebalancing](#rack-rebalancing).
- **RAPL PL1/PL2 Transient-Surge & Circuit-Headroom Co-Optimizer (`grid/rapl_envelope.py`):**
  - `evaluate_fleet_rapl_envelope(...)` and `optimize_fleet_rapl_caps(...)` model heterogeneous host PSU AC efficiency, concave V/f throughput curves, thermal-throttle (`T_junction`) knees, simultaneous PL2 bursts, per-UPS continuous/surge ceilings (flagging uninstrumented UPS banks `UNKNOWN` unless explicitly bounded), and NEC 80% / breaker-trip circuit limits strictly offline. See [RAPL Surge Envelope Co-Optimization](#rapl-surge-envelope-co-optimization).
- **Read-Only Telemetry Adapters (`grid/adapters.py`):**
  - Offline parsers for NUT `upsc` key-value output (including `DATASTALE` and `Error: Data stale`), Prometheus text exposition format, and Prometheus HTTP API vector JSON exports.
- **Discrete-Event Trace Simulator (`grid/simulator.py`):**
  - Replays multi-job arrivals, background power spikes, brownout sags, on-battery events, stale readings, asymmetric enter/exit dwell hysteresis, fast-trip protection, and shedding steps.

## CLI Usage

```bash
# Validate policy schema and DAG invariants
python3 -m grid.cli validate examples/policy_dual_circuit.json

# Pre-dispatch admission check (defaults to live time.time(); stale snapshots DEFER exit 75)
# Pass --now-epoch only for deterministic replay of historical fixtures.
# Exit codes: 0=ALLOW, 75=DEFER, 1=DENY, 2=invalid input/usage error.
python3 -m grid.cli admit \
  --policy examples/policy_dual_circuit.json \
  --telemetry examples/telemetry_normal.json \
  --job examples/job_rust_compile.json \
  --now-epoch 1766260800.0

# Compute deterministic priority-ordered shedding plan
python3 -m grid.cli shed \
  --policy examples/policy_dual_circuit.json \
  --telemetry examples/telemetry_on_battery.json \
  --now-epoch 1766260800.0

# Replay dual-GPU benchmark + heavy Rust compile spike trace
python3 -m grid.cli simulate \
  --policy examples/policy_dual_circuit.json \
  --scenario examples/scenario_dual_t4_compile_spike.json \
  --json-out report.json

# Plan UPS/circuit cord moves (add --json for the full before/after report)
# Exit codes: 0=feasible, 2=infeasible, invalid input, or usage error.
python3 -m grid.cli rebalance --topology examples/rack_rebalance_dual_circuit.json

# Audit and co-optimize simulated RAPL PL1/PL2 transient-surge caps offline
# Exit codes: 0=feasible, 2=infeasible, unknown telemetry, or invalid input.
python3 -m grid.cli rapl-envelope --fleet examples/rapl_fleet_heterogeneous.json
```

When installed into an environment (`pip install -e .`), the `grid` console entry point provides the same subcommands (`grid validate`, `grid admit`, `grid shed`, `grid simulate`, `grid rebalance`, `grid rapl-envelope`).

## Rack Rebalancing

A rack can look healthy on every UPS display and still overload a shared breaker. In the bundled example both 20 A UPS units are within rating, but together they peak at 2,090 W on a 1,920 W circuit:

```text
feasible: yes (optimal)
moves: 1
  1. host-dual-psu-a-cord-2: ups-b -> ups-c [live_redundant_psu]
peak load, before -> after:
  ups-a: 1040 -> 1040 W of 1080 W; surge runtime 474 -> 474 s
  ups-b: 1050 -> 790 W of 1080 W; surge runtime 469 -> 651 s
  ups-c: 320 -> 580 W of 1200 W; surge runtime 2397 -> 1210 s
  circuit-15a: 320 -> 580 W of 1440 W
  circuit-20a: 2090 -> 1830 W of 1920 W
```

A plan is feasible only if all of these hold with every load at peak:

| Constraint | Limit |
| --- | --- |
| UPS output | `rated_watts * max_utilization` |
| Battery runtime | `ref_runtime_sec * (ref_load_w / P) ** peukert_k >= min_runtime_sec + polling_lag_sec` |
| Branch circuit | `breaker_amps * nec_continuous_factor * min(nominal, measured voltage)` |

The `polling_lag_sec` term covers a burst that telemetry has not reported yet. Set it to `0` to check the bare runtime floor.

Feasible plans are ranked by fewest redundant pairs sharing a UPS, then fewest moves, then fewest moves that need downtime, then lowest peak UPS and circuit utilization. Each move is labelled:

- `live_redundant_psu`: the host stays up on its other cord.
- `cold_drain`: the host must be drained and powered off.
- `coordinated_ring_drain`: as above, after coordinating with the listed `ring_group` members.

Moves are ordered so no step overloads its destination. If no such order exists, the step has `transient_safe: false` and a warning. Redundant cords share a UPS only when nothing else fits, and that also produces a warning.

When no placement works, `feasible` is `false`, no moves are returned, and `bottlenecks` names the smallest set of limits (`circuit_ceiling`, `ups_rated_ceiling`, `battery_runtime_floor`) that would have to be relaxed. Very large racks can exhaust the search budget; `status` then reports `feasible_not_proven_optimal` or `undetermined` instead of claiming a proof.

If the topology file has `captured_at_epoch`, readings older than `max_telemetry_age_sec` (default 120) are rejected. Without it, the file is treated as an undated planning document.

**Not modeled:** UPS conversion losses and battery recharge draw (include them in `fixed_overhead_w`), power factor, inrush, and the lasting load shift if a UPS feeding one half of a redundant pair fails.

## RAPL Surge Envelope Co-Optimization

Heterogeneous hosts with uncapped BIOS `PL2` turbo limits can appear well within rated power at steady-state `PL1` while simultaneously tripping UPS surge limits, NEC 80% branch-circuit limits (`1,440 W` on 15 A / `1,920 W` on 20 A), or breaker trip ceilings (`1,800 W` / `2,400 W`) during synchronized bursts.

`grid/rapl_envelope.py` models each host (`HostRaplSpec`) with AC wall draw `wall_w = idle_wall_w + pkg_w / psu_efficiency`, a monotonic concave V/f throughput curve `perf_fraction(cap_w)`, and a `T_junction` thermal-throttle knee at `cooler_dissipation_w`. `optimize_fleet_rapl_caps` solves exact nested water-filling for safe per-host `PL1`/`PL2` caps that maximize aggregate effective throughput with zero UPS overload, zero branch-circuit continuous-ceiling breach (enforcing the NEC 80% continuous limit at the default `nec_continuous_factor=0.80` or any stricter `<= 0.80` setting), and zero thermal throttling. Uninstrumented UPS banks without an explicit `assumed_bounded_load_w` simulation bound are flagged `UNKNOWN` and fail closed.

`RaplEnvelopePlan`, `FleetEnvelopeAudit`, and their entity status dataclasses enforce simulation-only boundary values (`simulation_only=True`, `live_actuator_writes=0`, `live_clearance_granted=False`, `speculative_credit_w=0.0`) and cross-field self-consistency invariants (`feasible` vs `violations`, headroom vs load/limits, referential completeness, and bounded-telemetry consistency) in `__post_init__`, protecting plan and audit objects against inconsistent `dataclasses.replace()` mutations.

## Provenance Multipliers

| Provenance | Role | Default Safety Multiplier |
| --- | --- | ---: |
| `wall_ups_w` | Direct UPS active power meter | `1.00x` |
| `pdu_outlet_w` / `redfish_psu_w` | Direct PSU or outlet meter | `1.02x` |
| `ipmi_dcmi_w` | Rolling BMC input power meter | `1.05x` |
| `ups_load_pct` | Quantized integer load % x nominal W | `1.05x` |
| `rapl_psys_w` | Platform/SoC rail (excludes adapter/peripherals) | `1.15x` (after PSU efficiency + board overhead) |
| `nvml_board_w` | GPU board only (excludes host CPU/RAM/PSU) | `1.25x` (after PSU efficiency + host baseline) |
| `rapl_pkg_w` | CPU package only (excludes DRAM/VR/NVMe/PSU) | `1.30x` (after PSU efficiency + board overhead) |
| `tdp_fallback` | Missing/stale node telemetry fallback | `1.00x` of declared `tdp_fallback_w` |

## Development & Verification

```bash
ruff check grid tests
mypy --strict grid
pytest -v
```

All sample topologies and telemetry fixtures use sanitized anonymous identifiers (`circuit_a_15a`, `circuit_b_20a`, `ups_primary_1500va`, `ups_secondary_1500va`, `node_gpu_a`, `node_arl_1`, `node_build_1`, `node_svc_1`) and `.example` endpoints.

## License

Apache License 2.0. See [LICENSE](LICENSE).
