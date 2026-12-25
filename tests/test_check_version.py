"""Tests for the SemCred-FL version drift check."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_check_version_passes() -> None:
    completed = subprocess.run(
        (sys.executable, "scripts/check_version.py"),
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    version = (PROJECT_ROOT / "VERSION").read_text(encoding="utf-8").strip()
    assert f"version check passed: {version}" in completed.stdout
