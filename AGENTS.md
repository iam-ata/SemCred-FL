# SemCred-FL notes

## Versioning

Current version lives in `VERSION`. Full rules are in `docs/VERSIONING.md`.

- Use Semantic Versioning. Patch is for fixes, docs, tests, packaging, and process
  only. Do not add experiment behavior in a patch.
- Never reuse a version number. Never move a published tag.
- Keep `VERSION`, `pyproject.toml`, `src/semcred_fl/__init__.py`, `CITATION.cff`,
  `.zenodo.json`, `README.md`, and `CHANGELOG.md` in sync.
- Run `python scripts/check_version.py` before tagging.
- Do not push until `README.md` shows the new version.
- After pushing annotated tag `vX.Y.Z`, create the matching GitHub Release with
  changelog notes and both zip artifacts: `dist/semcred-fl-X.Y.Z.zip` and
  `dist/semcred-fl.zip`.
- Do not leave a pushed version without a GitHub Release.
- Do not commit `dist/` zip files.
