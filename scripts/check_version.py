"""Fail when SemCred-FL current-version strings drift from VERSION."""

from __future__ import annotations

import json
import re
import sys
import tomllib
from pathlib import Path

import yaml  # type: ignore[import-untyped]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEMVER = re.compile(r"^\d+\.\d+\.\d+$")


def _read(root: Path, relative: str) -> str:
    path = root / relative
    if not path.is_file():
        raise FileNotFoundError(relative)
    return path.read_text(encoding="utf-8")


def check_version(root: Path = PROJECT_ROOT) -> list[str]:
    """Return drift errors against the root VERSION file."""

    errors: list[str] = []
    version_path = root / "VERSION"
    if not version_path.is_file():
        return ["VERSION file is missing"]

    raw = version_path.read_text(encoding="utf-8")
    version = raw.strip()
    if not SEMVER.fullmatch(version):
        return [f"VERSION must contain exactly MAJOR.MINOR.PATCH, got: {raw!r}"]
    normalized = raw.replace("\r\n", "\n")
    if normalized not in {version, f"{version}\n"}:
        errors.append("VERSION must contain only the version string")

    try:
        project = tomllib.loads(_read(root, "pyproject.toml"))["project"]
        citation = yaml.safe_load(_read(root, "CITATION.cff"))
        zenodo = json.loads(_read(root, ".zenodo.json"))
        init_py = _read(root, "src/semcred_fl/__init__.py")
        readme = _read(root, "README.md")
        changelog = _read(root, "CHANGELOG.md")
        versioning = _read(root, "docs/VERSIONING.md")
        agents = _read(root, "AGENTS.md")
        audit = _read(root, "scripts/audit_public_release.py")
        metadata_test = _read(root, "tests/test_release_metadata.py")
    except FileNotFoundError as error:
        return [f"missing required file: {error}"]

    if str(project.get("version")) != version:
        errors.append(f"pyproject.toml version is {project.get('version')}, expected {version}")

    init_match = re.search(r'^__version__ = "(\d+\.\d+\.\d+)"$', init_py, re.MULTILINE)
    if init_match is None:
        errors.append("src/semcred_fl/__init__.py is missing __version__")
    elif init_match.group(1) != version:
        errors.append(
            f"src/semcred_fl/__init__.py version is {init_match.group(1)}, expected {version}"
        )

    if str(citation.get("version")) != version:
        errors.append(f"CITATION.cff version is {citation.get('version')}, expected {version}")
    if str(zenodo.get("version")) != version:
        errors.append(f".zenodo.json version is {zenodo.get('version')}, expected {version}")

    readme_has_version = (
        f"Current version: `{version}`" in readme or f"**Current version:** {version}" in readme
    )
    if not readme_has_version:
        errors.append(f"README.md does not show current version {version}")
    versioned_zip = f"dist/semcred-fl-{version}.zip"
    generic_zip = "dist/semcred-fl.zip"
    if versioned_zip not in readme:
        errors.append(f"README.md does not mention {versioned_zip}")
    if generic_zip not in readme:
        errors.append(f"README.md does not mention {generic_zip}")
    stale_zips = [
        found
        for found in re.findall(r"dist/semcred-fl-(\d+\.\d+\.\d+)\.zip", readme)
        if found != version
    ]
    if stale_zips:
        errors.append("README.md mentions stale versioned artifact(s): " + ", ".join(stale_zips))
    if "docs/VERSIONING.md" not in readme:
        errors.append("README.md does not point to docs/VERSIONING.md")

    changelog_match = re.search(r"^## \[(\d+\.\d+\.\d+)\]", changelog, re.MULTILINE)
    if changelog_match is None:
        errors.append("CHANGELOG.md has no version heading like ## [X.Y.Z]")
    elif changelog_match.group(1) != version:
        errors.append(
            f"CHANGELOG.md latest heading is {changelog_match.group(1)}, expected {version}"
        )

    current_line = re.search(r"Current version:\s*\*?\*?(\d+\.\d+\.\d+)", versioning, re.IGNORECASE)
    if current_line is None:
        errors.append("docs/VERSIONING.md is missing a current version line")
    elif current_line.group(1) != version:
        errors.append(
            f"docs/VERSIONING.md current version is {current_line.group(1)}, expected {version}"
        )

    if "VERSION" not in agents or "docs/VERSIONING.md" not in agents:
        errors.append("AGENTS.md is missing the versioning source-of-truth notes")

    if "VERSION" not in audit:
        errors.append("scripts/audit_public_release.py does not read VERSION")
    if "VERSION" not in metadata_test:
        errors.append("tests/test_release_metadata.py does not read VERSION")

    return errors


def main() -> int:
    """Run the drift check and print a compact status line."""

    errors = check_version()
    if errors:
        print("version check failed:")
        for error in errors:
            print(f" - {error}")
        return 1
    version = (PROJECT_ROOT / "VERSION").read_text(encoding="utf-8").strip()
    print(f"version check passed: {version}")
    print(f"artifacts: dist/semcred-fl-{version}.zip, dist/semcred-fl.zip")
    return 0


if __name__ == "__main__":
    sys.exit(main())
