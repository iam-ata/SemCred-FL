# SemCred-FL versioning rules

This document is the source of truth for SemCred-FL version numbers, git tags,
changelog entries, zip artifacts, and GitHub Releases.

Current version: **0.1.1**

The default branch is `main`. Published versions are annotated git tags named
`vMAJOR.MINOR.PATCH` and matching GitHub Releases.

## Version format

SemCred-FL uses semantic versioning: `MAJOR.MINOR.PATCH`.

- `MAJOR` increases when a release breaks existing experiment contracts, stored
  artifact identities, public command interfaces, or documented setup.
- `MINOR` increases when a release adds compatible software behavior.
- `PATCH` increases when a release contains only fixes, documentation, tests,
  packaging, metadata, or process changes.

Software version numbers do not indicate manuscript completion or acceptance.

## Source of truth

Root `VERSION` holds the current version as a single line, with no `v` prefix.

These files must always agree with `VERSION`:

- `VERSION`
- `pyproject.toml` project version
- `src/semcred_fl/__init__.py` value of `__version__`
- `CITATION.cff` version
- `.zenodo.json` version
- `README.md` current version and versioned zip name
- `CHANGELOG.md` latest heading
- `docs/VERSIONING.md` current version line
- `scripts/audit_public_release.py` expected version, which is read from `VERSION`
- `tests/test_release_metadata.py`, which reads `VERSION`

Historical changelog entries and the initial `0.1.0` release notes keep the
version they were published with.

## Hard rules

1. Never reuse a version number.
2. Never move, rewrite, retag, or delete a published tag.
3. Never push a version bump until `README.md` shows the same version as `VERSION`.
4. Never leave a pushed version without a GitHub Release for that tag.
5. Never publish two different artifacts under the same version.
6. Never skip the drift check, the test suite, or the zip build before tagging.
7. Annotated tags use the form `vMAJOR.MINOR.PATCH` and point at the release
   commit on `main`.

## Drift check

Run:

```powershell
python scripts\check_version.py
```

The check fails when any required current-version string disagrees with `VERSION`.

## Release artifacts

Each release produces two zip files with identical project contents:

- `dist/semcred-fl-X.Y.Z.zip` (versioned name)
- `dist/semcred-fl.zip` (generic name)

Build them with:

```powershell
python scripts\build_release_zip.py
```

The archives exclude `.git`, caches, `artifacts/`, `Datasets/`, `paper/`, and
other generated local folders. `dist/` is gitignored. Attach both zip files to
the GitHub Release. Do not commit the zip files.

## Release sequence

1. Choose the next unused version. Bump `VERSION` and every matching version string.
2. Update `README.md` so the current version, install notes, and zip names match
   `VERSION`.
3. Add a `CHANGELOG.md` entry at the top for the new version, with the release date.
4. Run `python scripts\check_version.py`, the repository tests, and
   `python scripts\build_release_zip.py`.
5. Confirm that both `dist/semcred-fl.zip` and `dist/semcred-fl-X.Y.Z.zip` exist.
6. Commit only the files that belong to the release.
7. Create an annotated tag `vX.Y.Z` on that commit.
8. Push `main` and the tag.
9. Create the GitHub Release for `vX.Y.Z` with changelog notes and attach both
   zip files.

If git or GitHub authentication fails, stop and fix authentication before
retrying the push or release.

## Choosing the next version

- Documentation, tests, packaging, metadata, or process only: bump `PATCH`.
- Compatible product behavior: bump `MINOR` and reset `PATCH` to `0`.
- Breaking change: bump `MAJOR` and reset `MINOR` and `PATCH` to `0`.

The published version `0.1.0` is closed. The next patch after that line is
`0.1.1`.
