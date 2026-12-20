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
```

When installed into an environment (`pip install -e .`), the `grid` console entry point provides the same subcommands (`grid validate`, `grid admit`, `grid shed`, `grid simulate`).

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
