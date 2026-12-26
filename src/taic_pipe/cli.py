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
from taic_pipe.publish import (
    DEFAULT_HF_REPO_ID,
    DEFAULT_LAG_TOKEN_RATIO_THRESHOLD,
    DEFAULT_TELEMETRY_BRANCH,
    REMOVALS_LOG_FILE,
    GitHubIssueClient,
    PublishError,
    build_daily_gold,
    build_removals_log,
    compress_local_manifest,
    evaluate_alerts,
    hydrate_bronze_from_gold,
    notify_github_issues,
    publish_to_git_branch,
    publish_to_hf,
)
from taic_pipe.publish.alerts import DEFAULT_GITHUB_REPO, GitHubAlertError
from taic_pipe.publish.removals import (
    ANOMALY_REMOVED_DATASETS_THRESHOLD,
    ANOMALY_REMOVED_TOKEN_RATIO_THRESHOLD,
    RemovalsValidationError,
)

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
publish_app = typer.Typer(
    name="publish",
    help="Publishing, removals_log projection, manifest compression, and GitHub alerting.",
    no_args_is_help=True,
)
app.add_typer(publish_app, name="publish")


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


@publish_app.command("removals")
def publish_removals_command(
    gold_dir: Annotated[
        Path,
        typer.Option(
            "--gold-dir",
            exists=True,
            file_okay=False,
            readable=True,
            help="Directory containing validated gold Parquet tables and telemetry.json.",
        ),
    ] = telemetry.DEFAULT_OUTPUT_DIR,
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            help="Output path for removals_log.json (kept outside gold_dir).",
        ),
    ] = Path("data/publish") / REMOVALS_LOG_FILE,
    json_summary: Annotated[
        bool,
        typer.Option("--json-summary", help="Print the validation summary as JSON."),
    ] = False,
) -> None:
    """Project and validate removals_log.json strictly from changes.parquet."""
    try:
        result = build_removals_log(gold_dir, output_path=output)
    except (telemetry.TelemetryError, RemovalsValidationError, PiiLeakError) as exc:
        typer.echo(f"removals_log build failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    val = result["validation"]
    if json_summary:
        typer.echo(json.dumps(val, ensure_ascii=False, indent=2))
    else:
        counts = val["summary_counts"]
        typer.echo(
            f"as_of={val['as_of']} "
            f"intervals={val['intervals_count']} "
            f"dataset_removed={counts['dataset_removed']} "
            f"resource_removed={counts['resource_removed']} "
            f"superseded={counts['resource_superseded']} "
            f"license_changed={counts['dataset_license_changed']} "
            f"detail_errors={val['detail_fetch_errors_count']} "
            f"pii={val['pii_scan']}"
        )


@publish_app.command("compress-manifest")
def publish_compress_manifest_command(
    input_path: Annotated[
        Path,
        typer.Option(
            "--input",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Input local_snapshot_manifest.json (zero content; ID + hash only).",
        ),
    ],
    output_path: Annotated[
        Path,
        typer.Option(
            "--output",
            help="Output deterministic .json.gz path.",
        ),
    ],
    json_summary: Annotated[
        bool,
        typer.Option("--json-summary", help="Print compression summary as JSON."),
    ] = False,
) -> None:
    """Validate zero-content allow-list + PII scan and write deterministic .json.gz."""
    try:
        report = compress_local_manifest(input_path, output_path)
    except (PublishError, PiiLeakError) as exc:
        typer.echo(f"Manifest compression failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_summary:
        typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        typer.echo(
            f"files={report['file_count']} "
            f"raw_bytes={report['raw_size_bytes']} "
            f"gz_bytes={report['gz_size_bytes']} "
            f"ratio={report['compression_ratio']} "
            f"pii={report['pii_scan']}"
        )


@publish_app.command("hydrate-bronze")
def publish_hydrate_bronze_command(
    gold_dir: Annotated[
        Path,
        typer.Option(
            "--gold-dir",
            exists=True,
            file_okay=False,
            readable=True,
            help="Validated gold telemetry directory downloaded from HF.",
        ),
    ],
    bronze_dir: Annotated[
        Path,
        typer.Option(
            "--bronze-dir",
            help="Destination directory for reconstructed bronze catalog state files.",
        ),
    ],
    json_summary: Annotated[
        bool,
        typer.Option("--json-summary", help="Print hydration summary as JSON."),
    ] = False,
) -> None:
    """Reconstruct bronze state files from a validated gold telemetry bundle."""
    try:
        report = hydrate_bronze_from_gold(gold_dir, bronze_dir)
    except (telemetry.TelemetryError, PublishError, PiiLeakError) as exc:
        typer.echo(f"Bronze hydration failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_summary:
        typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        typer.echo(
            f"as_of={report['as_of']} "
            f"datasets={report['datasets_count']} "
            f"resources={report['active_resources_count']} "
            f"superseded={report['superseded_history_count']}"
        )


@publish_app.command("build-daily")
def publish_build_daily_command(
    prev_gold_dir: Annotated[
        Path,
        typer.Option(
            "--prev-gold-dir",
            exists=True,
            file_okay=False,
            readable=True,
            help="Previous validated gold telemetry directory (for append-only history).",
        ),
    ],
    prev_bronze_dir: Annotated[
        Path,
        typer.Option(
            "--prev-bronze-dir",
            exists=True,
            file_okay=False,
            readable=True,
            help="Previous bronze state directory.",
        ),
    ],
    curr_bronze_dir: Annotated[
        Path,
        typer.Option(
            "--curr-bronze-dir",
            exists=True,
            file_okay=False,
            readable=True,
            help="Current bronze state directory produced by sync-catalog.",
        ),
    ],
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            help="Destination directory for validated daily gold bundle.",
        ),
    ],
    local_manifest: Annotated[
        Path | None,
        typer.Option(
            "--local-manifest",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Optional local snapshot manifest (.json or .json.gz) for lag calculation.",
        ),
    ] = None,
    snapshot_date: Annotated[
        str | None,
        typer.Option("--snapshot-date", help="Optional YYYY-MM-DD override for latest snapshot."),
    ] = None,
    json_summary: Annotated[
        bool,
        typer.Option("--json-summary", help="Print validation report as JSON."),
    ] = False,
) -> None:
    """Carry forward gold history and append a new daily bronze snapshot diff."""
    try:
        report = build_daily_gold(
            prev_gold_dir=prev_gold_dir,
            prev_bronze_dir=prev_bronze_dir,
            curr_bronze_dir=curr_bronze_dir,
            output_dir=output_dir,
            local_manifest_path=local_manifest,
            snapshot_date=snapshot_date,
        )
    except (telemetry.TelemetryError, PublishError, PiiLeakError) as exc:
        typer.echo(f"Daily gold build failed: {exc}", err=True)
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
            f"sha256={report['telemetry_sha256'][:12]} "
            f"pii={report['pii_scan']}"
        )


@publish_app.command("hf")
def publish_hf_command(
    gold_dir: Annotated[
        Path,
        typer.Option(
            "--gold-dir",
            exists=True,
            file_okay=False,
            readable=True,
            help="Validated gold telemetry directory.",
        ),
    ] = telemetry.DEFAULT_OUTPUT_DIR,
    removals_path: Annotated[
        Path,
        typer.Option(
            "--removals-path",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Validated removals_log.json path.",
        ),
    ] = Path("data/publish") / REMOVALS_LOG_FILE,
    repo_id: Annotated[
        str,
        typer.Option("--repo-id", help="Target Hugging Face dataset repo ID."),
    ] = DEFAULT_HF_REPO_ID,
    manifest_gz: Annotated[
        Path | None,
        typer.Option(
            "--manifest-gz",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Optional local_snapshot_manifest.json.gz to validate and document/upload.",
        ),
    ] = None,
    upload_manifest_gz: Annotated[
        bool,
        typer.Option(
            "--upload-manifest-gz/--no-upload-manifest-gz",
            help="Include --manifest-gz file in the HF commit (disable to keep README ref only).",
        ),
    ] = True,
    expected_telemetry_sha256: Annotated[
        str | None,
        typer.Option("--expected-telemetry-sha256", help="Optional pinned telemetry SHA-256."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate and plan commit without calling HF API."),
    ] = False,
    json_summary: Annotated[
        bool,
        typer.Option("--json-summary", help="Print publish report as JSON."),
    ] = False,
) -> None:
    """Validate fail-closed and atomically publish artifacts to Hugging Face."""
    try:
        report = publish_to_hf(
            gold_dir=gold_dir,
            removals_path=removals_path,
            repo_id=repo_id,
            manifest_gz_path=manifest_gz,
            upload_manifest_gz=upload_manifest_gz,
            dry_run=dry_run,
            expected_telemetry_sha256=expected_telemetry_sha256,
        )
    except (telemetry.TelemetryError, RemovalsValidationError, PublishError, PiiLeakError) as exc:
        typer.echo(f"HF publish failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_summary:
        typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        typer.echo(
            f"dry_run={report['dry_run']} "
            f"repo={report['repo_id']} "
            f"as_of={report['as_of']} "
            f"sha256={report['telemetry_sha256'][:12]}"
        )


@publish_app.command("git-branch")
def publish_git_branch_command(
    gold_dir: Annotated[
        Path,
        typer.Option(
            "--gold-dir",
            exists=True,
            file_okay=False,
            readable=True,
            help="Validated gold telemetry directory.",
        ),
    ] = telemetry.DEFAULT_OUTPUT_DIR,
    removals_path: Annotated[
        Path,
        typer.Option(
            "--removals-path",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Validated removals_log.json path.",
        ),
    ] = Path("data/publish") / REMOVALS_LOG_FILE,
    repo_dir: Annotated[
        Path,
        typer.Option("--repo-dir", help="Local git repository directory."),
    ] = Path("."),
    branch: Annotated[
        str,
        typer.Option("--branch", help="Target non-protected branch name."),
    ] = DEFAULT_TELEMETRY_BRANCH,
    remote: Annotated[
        str,
        typer.Option("--remote", help="Git remote name."),
    ] = "origin",
    push: Annotated[
        bool,
        typer.Option("--push/--no-push", help="Push committed updates to remote branch."),
    ] = True,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate and plan without invoking git."),
    ] = False,
    json_summary: Annotated[
        bool,
        typer.Option("--json-summary", help="Print publish report as JSON."),
    ] = False,
) -> None:
    """Publish telemetry.json and removals_log.json to the orphan telemetry branch."""
    try:
        report = publish_to_git_branch(
            gold_dir=gold_dir,
            removals_path=removals_path,
            repo_dir=repo_dir,
            branch=branch,
            remote=remote,
            push=push,
            dry_run=dry_run,
        )
    except (telemetry.TelemetryError, RemovalsValidationError, PublishError, PiiLeakError) as exc:
        typer.echo(f"Git branch publish failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_summary:
        typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        typer.echo(
            f"dry_run={report['dry_run']} "
            f"branch={report['branch']} "
            f"as_of={report['as_of']} "
            f"pushed={report['pushed']}"
        )


@publish_app.command("check-alerts")
def publish_check_alerts_command(
    telemetry_path: Annotated[
        Path | None,
        typer.Option(
            "--telemetry-path",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Path to telemetry.json (optional when only sending --failure-message).",
        ),
    ] = None,
    removals_path: Annotated[
        Path | None,
        typer.Option(
            "--removals-path",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Optional path to removals_log.json.",
        ),
    ] = None,
    repo: Annotated[
        str,
        typer.Option("--repo", help="GitHub repository (owner/name)."),
    ] = DEFAULT_GITHUB_REPO,
    lag_threshold: Annotated[
        float,
        typer.Option(
            "--lag-threshold",
            min=0.0,
            max=1.0,
            help="Lag trigger ratio for missing official_token_count.",
        ),
    ] = DEFAULT_LAG_TOKEN_RATIO_THRESHOLD,
    removal_count_threshold: Annotated[
        int,
        typer.Option(
            "--removal-count-threshold",
            min=1,
            help="Anomaly threshold for dataset_removed count in one interval.",
        ),
    ] = ANOMALY_REMOVED_DATASETS_THRESHOLD,
    removal_token_ratio_threshold: Annotated[
        float,
        typer.Option(
            "--removal-token-ratio-threshold",
            min=0.0,
            max=1.0,
            help="Anomaly threshold for removed official_token_count share.",
        ),
    ] = ANOMALY_REMOVED_TOKEN_RATIO_THRESHOLD,
    target_snapshot_to: Annotated[
        str | None,
        typer.Option(
            "--target-snapshot-to",
            help="Snapshot date to evaluate removal anomalies against (defaults to as_of).",
        ),
    ] = None,
    failure_message: Annotated[
        str | None,
        typer.Option("--failure-message", help="Optional sync failure/circuit-breaker summary."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Evaluate alerts without calling GitHub API."),
    ] = False,
    json_summary: Annotated[
        bool,
        typer.Option("--json-summary", help="Print evaluation and actions as JSON."),
    ] = False,
) -> None:
    """Evaluate lag/removal/failure alerts and open/update deduplicated GitHub issues."""
    import os

    if telemetry_path is not None:
        tel_payload = json.loads(telemetry_path.read_text(encoding="utf-8"))
    else:
        tel_payload = {"as_of": "unknown", "local_lag": None}

    rem_payload = (
        json.loads(removals_path.read_text(encoding="utf-8")) if removals_path is not None else None
    )

    try:
        evaluation = evaluate_alerts(
            tel_payload,
            rem_payload,
            lag_threshold=lag_threshold,
            removal_count_threshold=removal_count_threshold,
            removal_token_ratio_threshold=removal_token_ratio_threshold,
            failure_message=failure_message,
            target_snapshot_to=target_snapshot_to,
        )
        client: GitHubIssueClient | None = None
        if not dry_run and evaluation["should_notify"]:
            token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
            if not token:
                raise GitHubAlertError("GH_TOKEN or GITHUB_TOKEN is required for issue alerts")
            client = GitHubIssueClient(repo=repo, token=token)
        try:
            dispatch = notify_github_issues(
                evaluation,
                github_client=client,
                dry_run=dry_run,
            )
        finally:
            if client is not None:
                client.close()
    except (GitHubAlertError, PiiLeakError) as exc:
        typer.echo(f"Alert check failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    result = {"evaluation": evaluation, "dispatch": dispatch}
    if json_summary:
        # Omit raw body text from compact JSON only if large? Full body has zero PII.
        typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        typer.echo(
            f"as_of={evaluation['as_of']} "
            f"lag_triggered={evaluation['lag_triggered']} "
            f"removal_anomaly={evaluation['removal_anomaly_triggered']} "
            f"failure={evaluation['failure_triggered']} "
            f"actions={len(dispatch['actions'])}"
        )


def main() -> None:
    """Console script entry point."""
    app()
