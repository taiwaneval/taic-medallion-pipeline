"""CLI entry point for taic-pipe."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from taic_pipe import __version__
from taic_pipe.bronze import catalog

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


def main() -> None:
    """Console script entry point."""
    app()
