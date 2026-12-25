"""CLI entry point for taic-pipe."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from taic_pipe import __version__
from taic_pipe.bronze import catalog, local_ingest
from taic_pipe.gold import telemetry
from taic_pipe.pii import PiiLeakError

app = typer.Typer(
    name="taic-pipe",
    help="TAIC public catalog telemetry pipeline and local analysis toolkit.",
    no_args_is_help=True,
)
bronze_app = typer.Typer(
    name="bronze",
    help="Bronze layer catalog ingestion commands.",
    no_args_is_help=True,
)
app.add_typer(bronze_app, name="bronze")
gold_app = typer.Typer(
    name="gold",
    help="Gold layer public Parquet and telemetry commands.",
    no_args_is_help=True,
)
app.add_typer(gold_app, name="gold")


@app.callback()
def _root() -> None:
    """TAIC public catalog telemetry pipeline and local analysis toolkit."""


@app.command()
def version() -> None:
    """Print the installed taic-pipe version."""
    typer.echo(f"taic-pipe {__version__}")


@bronze_app.command("sync-catalog")
def sync_catalog_command(
    rate_limit: Annotated[
        float,
        typer.Option(
            "--rate-limit",
            help="Maximum requests per second (must be in (0, 1.0]).",
        ),
    ] = catalog.DEFAULT_RATE_LIMIT,
    max_requests: Annotated[
        int | None,
        typer.Option(
            "--max-requests",
            min=0,
            help="Maximum dataset.info requests to make in this batch (omit for all pending).",
        ),
    ] = None,
    local_manifest: Annotated[
        Path | None,
        typer.Option(
            "--local-manifest",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Optional TAI-691 snapshot manifest (ID + hash only) for lag calculation.",
        ),
    ] = None,
    state_dir: Annotated[
        Path,
        typer.Option(
            "--state-dir",
            help="Directory holding sanitized bronze catalog state files.",
        ),
    ] = catalog.DEFAULT_STATE_DIR,
    timeout: Annotated[
        float,
        typer.Option("--timeout", min=1.0, help="HTTP request timeout in seconds."),
    ] = catalog.DEFAULT_TIMEOUT_SECONDS,
    max_retries: Annotated[
        int,
        typer.Option("--max-retries", min=0, help="Retry attempts for transient HTTP errors."),
    ] = catalog.DEFAULT_MAX_RETRIES,
    checkpoint_every: Annotated[
        int,
        typer.Option(
            "--checkpoint-every",
            min=1,
            help="Flush atomic checkpoint every N dataset.info requests.",
        ),
    ] = catalog.DEFAULT_CHECKPOINT_EVERY,
    json_summary: Annotated[
        bool,
        typer.Option("--json-summary", help="Print the resulting state summary as JSON."),
    ] = False,
) -> None:
    """Sync TAIC public catalog metadata with incremental resume and PII filtering."""
    if rate_limit <= 0 or rate_limit > catalog.MAX_RATE_LIMIT:
        typer.echo(
            f"Error: --rate-limit must be in (0, {catalog.MAX_RATE_LIMIT}], got {rate_limit}",
            err=True,
        )
        raise typer.Exit(code=2)

    try:
        summary = catalog.sync_catalog(
            state_dir=state_dir,
            rate_limit=rate_limit,
            max_requests=max_requests,
            local_manifest=local_manifest,
            timeout=timeout,
            max_retries=max_retries,
            checkpoint_every=checkpoint_every,
        )
    except catalog.CircuitBreakerError as exc:
        typer.echo(f"Circuit breaker tripped: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    except catalog.CatalogError as exc:
        typer.echo(f"Catalog sync failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_summary:
        typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        lag_summary = (
            "null"
            if summary["local_lag"] is None
            else (
                f"missing={summary['local_lag']['missing_files_count']} "
                f"tokens_missing={summary['local_lag']['missing_official_token_count']}"
            )
        )
        typer.echo(
            f"export={summary['export_record_count']} "
            f"sha256={summary['export_sha256'][:12]} "
            f"info_req={summary['info_requests_made']} "
            f"ok={summary['detail_fetched_count']} "
            f"err={summary['detail_error_count']} "
            f"pending={summary['detail_pending_count']} "
            f"resources={summary['resource_count']} "
            f"local_lag=({lag_summary})"
        )


@bronze_app.command("ingest-local")
def ingest_local_command(
    archive_root: Annotated[
        Path,
        typer.Option(
            "--archive-root",
            help="Directory containing taic-YYYYMMDD.zip archives.",
        ),
    ] = local_ingest.DEFAULT_ARCHIVE_ROOT,
    catalog_dir: Annotated[
        Path,
        typer.Option(
            "--catalog-dir",
            help="Directory containing sanitized TAI-689 catalog JSON files.",
        ),
    ] = local_ingest.DEFAULT_CATALOG_DIR,
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir",
            help=(
                "Local SSD output directory for Parquet/DuckDB/manifest "
                f"(defaults to ${local_ingest.LOCAL_DB_ROOT_ENV} or local/taic_duckdb)."
            ),
        ),
    ] = None,
    streaming_threshold_bytes: Annotated[
        int,
        typer.Option(
            "--streaming-threshold-bytes",
            min=1,
            help="Use ijson streaming fallback at or above this member byte size.",
        ),
    ] = local_ingest.LARGE_FILE_THRESHOLD_BYTES,
    json_summary: Annotated[
        bool,
        typer.Option("--json-summary", help="Print the pure-stats ingest report as JSON."),
    ] = False,
) -> None:
    """Stream local TAIC snapshot zips into SSD DuckDB/Parquet and a zero-content manifest."""
    try:
        report = local_ingest.ingest_local_snapshots(
            archive_root=archive_root,
            catalog_dir=catalog_dir,
            output_dir=output_dir,
            streaming_threshold_bytes=streaming_threshold_bytes,
            progress=None if json_summary else local_ingest.emit_progress_stderr,
        )
    except local_ingest.LocalOnlyError as exc:
        typer.echo(f"Refused: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    except local_ingest.LocalIngestError as exc:
        typer.echo(f"Local ingest failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_summary:
        typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        totals = report["totals"]
        typer.echo(
            f"snapshots={len(report['snapshots'])} "
            f"resources={totals['resources_rows']} "
            f"chunks={totals['chunks_rows']} "
            f"chars={totals['total_chars']} "
            f"errors={totals['parse_statuses'].get('error', 0)}"
        )


@gold_app.command("build-telemetry")
def build_telemetry_command(
    bronze_dir: Annotated[
        Path,
        typer.Option(
            "--bronze-dir",
            exists=True,
            file_okay=False,
            readable=True,
            help="Directory holding sanitized bronze catalog state files.",
        ),
    ] = catalog.DEFAULT_STATE_DIR,
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            help="Directory to receive the 3 Parquet tables and telemetry.json.",
        ),
    ] = telemetry.DEFAULT_OUTPUT_DIR,
    jul_census: Annotated[
        Path | None,
        typer.Option(
            "--jul-census",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Optional 2026-07-26 census-aggregates.json input.",
        ),
    ] = None,
    jul_candidates: Annotated[
        Path | None,
        typer.Option(
            "--jul-candidates",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Optional 2026-07-26 candidate-sources.json input.",
        ),
    ] = None,
    oct_catalog: Annotated[
        Path | None,
        typer.Option(
            "--oct-catalog",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Optional 2026-10-11 taic-catalog-full.json input.",
        ),
    ] = None,
    previous_bronze_dir: Annotated[
        Path | None,
        typer.Option(
            "--previous-bronze-dir",
            exists=True,
            file_okay=False,
            readable=True,
            help="Optional previous bronze catalog directory for resource-level diffs.",
        ),
    ] = None,
    local_manifest: Annotated[
        Path | None,
        typer.Option(
            "--local-manifest",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Optional TAI-691 snapshot manifest (ID + hash only) for read-only lag calc.",
        ),
    ] = None,
    snapshot_date: Annotated[
        str | None,
        typer.Option(
            "--snapshot-date",
            help="Optional YYYY-MM-DD override for the latest bronze snapshot date.",
        ),
    ] = None,
    json_summary: Annotated[
        bool,
        typer.Option("--json-summary", help="Print the validation summary as JSON."),
    ] = False,
) -> None:
    """Build and validate datasets.parquet, resources.parquet, changes.parquet, telemetry.json."""
    try:
        report = telemetry.build_telemetry(
            bronze_dir=bronze_dir,
            output_dir=output_dir,
            jul_census_path=jul_census,
            jul_candidates_path=jul_candidates,
            oct_catalog_path=oct_catalog,
            previous_bronze_dir=previous_bronze_dir,
            local_manifest_path=local_manifest,
            snapshot_date=snapshot_date,
        )
    except (telemetry.TelemetryError, PiiLeakError) as exc:
        typer.echo(f"Telemetry build failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_summary:
        typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        arts = report["artifacts"]
        typer.echo(
            f"as_of={report['as_of']} "
            f"datasets={arts['datasets.parquet']['row_count']} "
            f"resources={arts['resources.parquet']['row_count']} "
            f"changes={arts['changes.parquet']['row_count']} "
            f"telemetry_bytes={report['telemetry_size_bytes']} "
            f"sha256={report['telemetry_sha256'][:12]} "
            f"pii={report['pii_scan']}"
        )


@gold_app.command("validate-telemetry")
def validate_telemetry_command(
    telemetry_dir: Annotated[
        Path,
        typer.Option(
            "--telemetry-dir",
            exists=True,
            file_okay=False,
            readable=True,
            help="Directory containing the 3 Parquet tables and telemetry.json.",
        ),
    ] = telemetry.DEFAULT_OUTPUT_DIR,
    expected_telemetry_sha256: Annotated[
        str | None,
        typer.Option(
            "--expected-telemetry-sha256",
            help="Optional pinned SHA-256 hex digest for telemetry.json.",
        ),
    ] = None,
    json_summary: Annotated[
        bool,
        typer.Option("--json-summary", help="Print the validation report as JSON."),
    ] = False,
) -> None:
    """Validate row counts, SHA-256 checksums, reconciliation, and PII scan."""
    try:
        report = telemetry.validate_telemetry_bundle(
            telemetry_dir,
            expected_telemetry_sha256=expected_telemetry_sha256,
        )
    except (telemetry.TelemetryError, PiiLeakError) as exc:
        typer.echo(f"Telemetry validation failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_summary:
        typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        typer.echo(
            f"valid={report['valid']} "
            f"as_of={report['as_of']} "
            f"telemetry_bytes={report['telemetry_size_bytes']} "
            f"sha256={report['telemetry_sha256'][:12]} "
            f"pii={report['pii_scan']}"
        )


def main() -> None:
    """Console script entry point."""
    app()
