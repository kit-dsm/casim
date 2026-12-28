# Releasing

A release can be made from `main` at any time if

- the tests pass,
- `CHANGELOG.md` lists every change since the last release and names the results that change,
- the recorded results are unchanged, or `CHANGELOG.md` explains the change (rule 4 in `AGENTS.md`),
- no known error was introduced since the last release.

The changes decide the version, see [Semantic Versioning](https://semver.org). Before 1.0:

- only corrections: patch, for example 0.2.0 to 0.2.1
- new features or a changed interface: minor, for example 0.2.1 to 0.3.0

## Steps

1. Set the version in `pyproject.toml`, `uv.lock` and `CITATION.cff`, and the date in `CITATION.cff`.
2. Replace "Unreleased" in `CHANGELOG.md` by the version and the date.
3. Merge this into `main` and set the tag `vX.Y.Z`.
4. Create the release on GitHub with the text from `CHANGELOG.md`.

`pyproject.toml` points to released versions of `ware_ops_algos` and `ware_ops_pipes`.
