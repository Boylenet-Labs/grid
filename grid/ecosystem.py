"""Optional ``boylenet.ecosystem.v1`` capability declaration (pure stdlib, simulation-only).

This module exposes ``get_capability()`` for optional entry-point discovery without adding
any runtime dependency on sibling repositories or ``boylenet-ecosystem``.
"""

from __future__ import annotations

from typing import Any, Final

from grid import __version__

CAPABILITY_SCHEMA_VERSION: Final[str] = "boylenet.ecosystem.capability.v1"
PROJECT_ID: Final[str] = "boylenet-grid"
ROLE: Final[str] = "power_admission"
EXECUTION_MODE: Final[str] = "simulation_only"
CONSUMES_SCHEMAS: Final[tuple[str, ...]] = ("atlas.v1", "grid.policy.1.0.0")
PRODUCES_SCHEMAS: Final[tuple[str, ...]] = ("boylenet.ecosystem.receipt.v1",)
POWER_METER_SOURCES: Final[tuple[str, ...]] = (
    "wall_ups",
    "redfish_psu",
    "rapl_psys",
    "rapl_pkg",
    "nvml_board",
)
LEGACY_ADAPTED: Final[bool] = False
SOURCE_SCHEMA: Final[str] = "grid.policy.1.0.0"
NOTES: Final[str] = (
    "Strictly simulation_only dry-run power admission; rejects live broker/enforced hooks."
)


def get_capability() -> dict[str, Any]:
    """Return a fresh ``boylenet.ecosystem.capability.v1`` manifest dict.

    ``boylenet-grid`` is permanently ``simulation_only`` with all side-effect flags
    set strictly to ``False``. Returning newly allocated containers on every call
    prevents callers from mutating module-level state.
    """
    return {
        "schema_version": CAPABILITY_SCHEMA_VERSION,
        "project_id": PROJECT_ID,
        "version": __version__,
        "role": ROLE,
        "execution_mode": EXECUTION_MODE,
        "side_effects": {
            "network_egress": False,
            "live_hardware_mutation": False,
            "subprocess_execution": False,
        },
        "consumes_schemas": list(CONSUMES_SCHEMAS),
        "produces_schemas": list(PRODUCES_SCHEMAS),
        "power_meter_sources": list(POWER_METER_SOURCES),
        "legacy_adapted": LEGACY_ADAPTED,
        "source_schema": SOURCE_SCHEMA,
        "notes": NOTES,
    }


__all__ = [
    "CAPABILITY_SCHEMA_VERSION",
    "CONSUMES_SCHEMAS",
    "EXECUTION_MODE",
    "LEGACY_ADAPTED",
    "NOTES",
    "POWER_METER_SOURCES",
    "PRODUCES_SCHEMAS",
    "PROJECT_ID",
    "ROLE",
    "SOURCE_SCHEMA",
    "get_capability",
]
