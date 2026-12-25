"""Build the generic and versioned SemCred-FL release zip archives."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_DIR_NAMES = frozenset(
    {
        ".git",
        ".venv",
        ".conda",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".staging",
        "artifacts",
        "Archive",
        "Datasets",
        "Baselines PDF",
        "paper",
        "dist",
        "build",
        "htmlcov",
        "tmp",
        "logs",
        "results",
        ".idea",
        ".vscode",
    }
)
EXCLUDED_FILE_SUFFIXES = frozenset(
    {
        ".pyc",
        ".pyo",
        ".parquet",
        ".sqlite3",
        ".pt",
        ".pth",
        ".npy",
        ".npz",
        ".joblib",
        ".zip",
        ".pdf",
        ".rar",
    }
)


def _read_version(root: Path) -> str:
    version = (root / "VERSION").read_text(encoding="utf-8").strip()
    if not version:
        raise RuntimeError("VERSION is empty")
    return version


def _iter_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if any(part in EXCLUDED_DIR_NAMES or part.endswith(".egg-info") for part in relative.parts):
            continue
        if path.suffix.casefold() in EXCLUDED_FILE_SUFFIXES:
            continue
        files.append(path)
    return sorted(files)


def build_release_zip(root: Path = PROJECT_ROOT) -> tuple[Path, Path]:
    """Write dist/semcred-fl.zip and dist/semcred-fl-X.Y.Z.zip."""

    version = _read_version(root)
    dist = root / "dist"
    dist.mkdir(exist_ok=True)
    versioned = dist / f"semcred-fl-{version}.zip"
    generic = dist / "semcred-fl.zip"
    files = _iter_files(root)
    if not files:
        raise RuntimeError("no files selected for the release archive")

    for target in (versioned, generic):
        if target.exists():
            target.unlink()
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, arcname=str(Path("semcred-fl") / path.relative_to(root)))
    return versioned, generic


def main() -> int:
    """Build both release archives and print their paths."""

    versioned, generic = build_release_zip()
    print(f"wrote {versioned.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"wrote {generic.relative_to(PROJECT_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
