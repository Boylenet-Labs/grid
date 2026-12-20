"""Repository hygiene and OPSEC self-checks (no symlinks, private IPs, or local paths)."""

from __future__ import annotations

import os
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
IGNORE_DIRS = frozenset({".git", ".mypy_cache", ".pytest_cache", ".ruff_cache", "__pycache__"})

_PRIVATE_IP_RE = re.compile(
    r"(?<![\d.])(?:"
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3}"
    r"|169\.254\.\d{1,3}\.\d{1,3}"
    r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}"
    r")(?![\d.])"
    r"|(?<![0-9A-Fa-f:])[fF][cCdD][0-9A-Fa-f]{2}:[0-9A-Fa-f:]*"
)
_LOCAL_PATH_RE = re.compile(r"(?<![A-Za-z0-9_./])/(?:ho" r"me|Us" r"ers|ro" r"ot)/[A-Za-z0-9._-]+")


def test_opsec_regex_positive_controls() -> None:
    """Rule 7: verify local OPSEC regexes actually fire on synthetic bad samples."""
    assert _PRIVATE_IP_RE.search("192." + "168.1.1") is not None
    assert _PRIVATE_IP_RE.search("169." + "254.1.2") is not None
    assert _PRIVATE_IP_RE.search("fd" + "00::1") is not None
    assert _LOCAL_PATH_RE.search("/" + "ho" + "me/alice/repo") is not None


def test_no_symlinks_and_no_private_literals() -> None:
    findings: list[str] = []
    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [d for d in sorted(dirs) if d not in IGNORE_DIRS]
        root_path = Path(root)
        for name in [*dirs, *sorted(files)]:
            path = root_path / name
            if path.is_symlink():
                findings.append(f"symlink:{path.relative_to(REPO_ROOT)}")
        for fname in sorted(files):
            fpath = root_path / fname
            if fpath.is_symlink():
                continue
            try:
                text = fpath.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            if _PRIVATE_IP_RE.search(text):
                findings.append(f"private_ip:{fpath.relative_to(REPO_ROOT)}")
            if _LOCAL_PATH_RE.search(text):
                findings.append(f"local_abs_path:{fpath.relative_to(REPO_ROOT)}")
    assert not findings, f"OPSEC/hygiene findings: {findings}"
