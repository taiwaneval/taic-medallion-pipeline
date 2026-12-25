# taic-medallion-pipeline

Public catalog telemetry pipeline and local analysis toolkit for the Taiwan AI Corpus (TAIC).

- **Scope:** Public catalog metadata only (`telemetry.json` and filtered Parquet tables). No corpus body text, restricted excerpts, or personal data are stored or published in this repository.
- **License:** MIT License (`LICENSE`).
- **Core modules:**
  - `taic_pipe.rights`: simplified two-field license classification (`license_category`, `allow_public`).
  - `taic_pipe.pii`: top-level and `resources[]` field allow-lists, deterministic free-text redaction, and fail-closed `scan_public_record_for_pii()`.
  - `taic_pipe.cli`: `taic-pipe` CLI entry point.

## Development

```bash
uv sync
uv run taic-pipe --help
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
uv run pytest -q
```

Research-only dependencies for future `analysis/` scripts (`TAI-703`–`TAI-707`) are reserved under the `[analysis]` optional dependency group.
