"""Contract tests for optional ``boylenet.ecosystem.v1`` capability discovery."""

from __future__ import annotations

import ast
import copy
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from grid import __version__
from grid.ecosystem import get_capability
from grid.schema import dumps_strict_json, loads_strict_json

REPO_ROOT = Path(__file__).resolve().parent.parent
ECOSYSTEM_MODULE = REPO_ROOT / "grid" / "ecosystem.py"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"

# Standalone snapshot of boylenet.ecosystem.capability.v1 Draft 2020-12 schema
# (inlined so tests require zero sibling repos or external files).
CAPABILITY_V1_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://boylenet-labs.github.io/schemas/boylenet.ecosystem.capability.v1.schema.json",
    "title": "Boylenet Ecosystem Capability Manifest v1",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schema_version",
        "project_id",
        "version",
        "role",
        "execution_mode",
        "side_effects",
        "consumes_schemas",
        "produces_schemas",
        "power_meter_sources",
        "legacy_adapted",
        "source_schema",
        "notes",
    ],
    "properties": {
        "schema_version": {"const": "boylenet.ecosystem.capability.v1"},
        "project_id": {"type": "string", "pattern": "^[a-z0-9][a-z0-9._-]{1,63}$"},
        "version": {
            "type": "string",
            "pattern": r"^[0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?$",
        },
        "role": {
            "type": "string",
            "enum": [
                "topology",
                "power_admission",
                "workload_runtime",
                "benchmark_verifier",
                "public_observatory",
                "adapter",
            ],
        },
        "execution_mode": {
            "type": "string",
            "enum": ["simulation_only", "offline_analysis", "live_optional"],
        },
        "side_effects": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "network_egress",
                "live_hardware_mutation",
                "subprocess_execution",
            ],
            "properties": {
                "network_egress": {"type": "boolean"},
                "live_hardware_mutation": {"type": "boolean"},
                "subprocess_execution": {"type": "boolean"},
            },
        },
        "consumes_schemas": {
            "type": "array",
            "items": {"type": "string", "minLength": 1, "maxLength": 128},
            "uniqueItems": True,
        },
        "produces_schemas": {
            "type": "array",
            "items": {"type": "string", "minLength": 1, "maxLength": 128},
            "uniqueItems": True,
        },
        "power_meter_sources": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": [
                    "rapl_pkg",
                    "rapl_psys",
                    "nvml_board",
                    "wall_ups",
                    "pdu_outlet",
                    "redfish_psu",
                    "external_wall_meter",
                ],
            },
            "uniqueItems": True,
        },
        "legacy_adapted": {"type": "boolean"},
        "source_schema": {"type": ["string", "null"], "maxLength": 128},
        "notes": {"type": "string", "maxLength": 512},
    },
    "allOf": [
        {
            "if": {"properties": {"execution_mode": {"const": "simulation_only"}}},
            "then": {
                "properties": {
                    "side_effects": {
                        "properties": {
                            "network_egress": {"const": False},
                            "live_hardware_mutation": {"const": False},
                            "subprocess_execution": {"const": False},
                        }
                    }
                }
            },
        },
        {
            "if": {"properties": {"project_id": {"const": "boylenet-grid"}}},
            "then": {"properties": {"execution_mode": {"const": "simulation_only"}}},
        },
    ],
}

_FORBIDDEN_IMPORTS = frozenset(
    {
        "subprocess",
        "socket",
        "http",
        "urllib",
        "requests",
        "os",
        "ctypes",
        "signal",
        "shutil",
        "paramiko",
        "boylenet_ecosystem",
        "jsonschema",
    }
)

_IPV4_RE = re.compile(
    r"(?<![\d.])(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r"(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}(?!\d|\.\d)"
)
_PRIVATE_IPV4_RANGES = (
    (0x0A000000, 0x0AFFFFFF),
    (0x64400000, 0x647FFFFF),
    (0x7F000000, 0x7FFFFFFF),
    (0xA9FE0000, 0xA9FEFFFF),
    (0xAC100000, 0xAC1FFFFF),
    (0xC0A80000, 0xC0A8FFFF),
)
_OPSEC_PATTERNS = (
    ("user_home_path", re.compile(r"(?i)(?<![A-Za-z0-9_])/(?:ho" r"me|Us" r"ers)/[A-Za-z0-9._-]+")),
    ("root_home_path", re.compile(r"(?<![A-Za-z0-9_])/ro" r"ot/(?:[A-Za-z0-9._-]+)?")),
    ("ipv6_ula", re.compile(r"(?<![0-9A-Fa-f:])[fF][cCdD][0-9A-Fa-f]{2}:[0-9A-Fa-f:]*")),
    (
        "mac_address",
        re.compile(r"(?<![0-9A-Fa-f:])(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}(?![0-9A-Fa-f:])"),
    ),
    (
        "internal_dns_suffix",
        re.compile(r"(?i)\b[a-z0-9-]+\.(?:local|lan|home\.arpa|internal|corp)\b"),
    ),
    (
        "private_key_header",
        re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |DSA |ENCRYPTED )?PRIVATE KEY-----"),
    ),
)
_FORBIDDEN_KEYS = frozenset(
    {
        "api_key",
        "access_token",
        "private_key",
        "password",
        "secret",
        "ssh_key",
        "mac_address",
        "bmc_ip",
        "mgmt_ip",
        "host_ip",
        "internal_ip",
    }
)


def _ipv4_to_int(addr: str) -> int:
    a, b, c, d = (int(part) for part in addr.split("."))
    return (a << 24) | (b << 16) | (c << 8) | d


def _scan_opsec(text: str) -> list[str]:
    hits: list[str] = []
    for match in _IPV4_RE.finditer(text):
        ip_int = _ipv4_to_int(match.group(0))
        if any(lo <= ip_int <= hi for lo, hi in _PRIVATE_IPV4_RANGES):
            hits.append("private_ipv4")
            break
    for code, pat in _OPSEC_PATTERNS:
        if pat.search(text):
            hits.append(code)
    return hits


def test_capability_exact_schema_conformance_and_strict_json() -> None:
    validator = Draft202012Validator(CAPABILITY_V1_SCHEMA)
    Draft202012Validator.check_schema(CAPABILITY_V1_SCHEMA)

    cap = get_capability()
    errors = list(validator.iter_errors(cap))
    assert errors == [], [err.message for err in errors]

    assert cap["schema_version"] == "boylenet.ecosystem.capability.v1"
    assert cap["project_id"] == "boylenet-grid"
    assert cap["version"] == __version__
    assert cap["role"] == "power_admission"
    assert cap["execution_mode"] == "simulation_only"
    assert cap["side_effects"] == {
        "network_egress": False,
        "live_hardware_mutation": False,
        "subprocess_execution": False,
    }
    assert all(v is False for v in cap["side_effects"].values())
    assert cap["consumes_schemas"] == ["atlas.v1", "grid.policy.1.0.0"]
    assert cap["produces_schemas"] == ["boylenet.ecosystem.receipt.v1"]
    assert cap["power_meter_sources"] == [
        "wall_ups",
        "redfish_psu",
        "rapl_psys",
        "rapl_pkg",
        "nvml_board",
    ]
    assert cap["legacy_adapted"] is False
    assert cap["source_schema"] == "grid.policy.1.0.0"

    roundtripped = loads_strict_json(dumps_strict_json(cap))
    assert roundtripped == cap


@pytest.mark.parametrize(
    "mutator",
    [
        lambda c: c.__setitem__("execution_mode", "offline_analysis"),
        lambda c: c.__setitem__("execution_mode", "live_optional"),
        lambda c: c["side_effects"].__setitem__("network_egress", True),
        lambda c: c["side_effects"].__setitem__("live_hardware_mutation", True),
        lambda c: c["side_effects"].__setitem__("subprocess_execution", True),
        lambda c: c.__setitem__("extra_field", True),
        lambda c: c["power_meter_sources"].append("wall_ups"),
        lambda c: c.pop("notes"),
    ],
)
def test_schema_rejects_unsafe_or_invalid_mutations(mutator: Any) -> None:
    validator = Draft202012Validator(CAPABILITY_V1_SCHEMA)
    mutated = copy.deepcopy(get_capability())
    mutator(mutated)
    assert list(validator.iter_errors(mutated)), "expected schema validation to fail"


def test_capability_simulation_only_immutability() -> None:
    first = get_capability()
    first["execution_mode"] = "live_optional"
    first["side_effects"]["network_egress"] = True
    first["side_effects"]["live_hardware_mutation"] = True
    first["side_effects"]["subprocess_execution"] = True
    first["consumes_schemas"].append("mutated.v99")
    first["produces_schemas"].clear()
    first["power_meter_sources"].clear()
    first["extra"] = "tampered"

    second = get_capability()
    assert second is not first
    assert second["side_effects"] is not first["side_effects"]
    assert second["consumes_schemas"] is not first["consumes_schemas"]
    assert second["execution_mode"] == "simulation_only"
    assert second["side_effects"] == {
        "network_egress": False,
        "live_hardware_mutation": False,
        "subprocess_execution": False,
    }
    assert all(v is False for v in second["side_effects"].values())
    assert "mutated.v99" not in second["consumes_schemas"]
    assert "extra" not in second
    assert second["produces_schemas"] == ["boylenet.ecosystem.receipt.v1"]
    assert len(second["power_meter_sources"]) == 5


def test_entry_point_and_zero_sibling_dependency_in_pyproject() -> None:
    data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    entry_points = data["project"]["entry-points"]
    assert entry_points["boylenet.ecosystem.v1"]["boylenet-grid"] == (
        "grid.ecosystem:get_capability"
    )

    deps = list(data["project"].get("dependencies", ()))
    for opt_deps in data["project"].get("optional-dependencies", {}).values():
        deps.extend(opt_deps)
    for dep in deps:
        assert "boylenet-ecosystem" not in dep.lower()
        assert "boylenet_ecosystem" not in dep.lower()


def test_ecosystem_module_ast_pure_stdlib_no_forbidden_imports() -> None:
    tree = ast.parse(ECOSYSTEM_MODULE.read_text(encoding="utf-8"), filename=str(ECOSYSTEM_MODULE))
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".", 1)[0] in _FORBIDDEN_IMPORTS:
                    violations.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".", 1)[0] in _FORBIDDEN_IMPORTS:
                violations.append(f"from {node.module} import ...")
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id == "__import__":
                violations.append("dynamic __import__()")
            elif isinstance(fn, ast.Attribute) and fn.attr == "import_module":
                violations.append("dynamic import_module()")
    assert violations == [], f"forbidden imports in grid/ecosystem.py: {violations}"


def test_standalone_zero_sibling_execution() -> None:
    script = (
        "import importlib.abc, json, sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "class _BlockSibling(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        root = fullname.split('.', 1)[0]\n"
        "        if root == 'boylenet_ecosystem':\n"
        "            raise AssertionError('unexpected sibling import: ' + fullname)\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockSibling())\n"
        "from grid.ecosystem import get_capability\n"
        "assert not any(m == 'boylenet_ecosystem' or m.startswith('boylenet_ecosystem.') "
        "for m in sys.modules)\n"
        "print(json.dumps(get_capability(), allow_nan=False, sort_keys=True))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    loaded = json.loads(proc.stdout)
    assert loaded == get_capability()


def test_capability_opsec_cleanliness() -> None:
    # Positive controls proving the local OPSEC scanner catches synthetic leaks.
    assert "private_ipv4" in _scan_opsec("192." + "168.0.10")
    assert "user_home_path" in _scan_opsec("/" + "ho" + "me/alice/file")
    assert "internal_dns_suffix" in _scan_opsec("host." + "local")

    cap = get_capability()
    serialized = dumps_strict_json(cap)
    assert _scan_opsec(serialized) == []

    def _check_keys(obj: Any) -> None:
        if isinstance(obj, dict):
            for key, val in obj.items():
                assert str(key).lower() not in _FORBIDDEN_KEYS
                _check_keys(val)
        elif isinstance(obj, list):
            for item in obj:
                _check_keys(item)

    _check_keys(cap)
