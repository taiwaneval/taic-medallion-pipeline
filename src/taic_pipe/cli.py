"""CLI entry point for taic-pipe."""

from __future__ import annotations

import typer

from taic_pipe import __version__

app = typer.Typer(
    name="taic-pipe",
    help="TAIC public catalog telemetry pipeline and local analysis toolkit.",
    no_args_is_help=True,
)


@app.callback()
def _root() -> None:
    """TAIC public catalog telemetry pipeline and local analysis toolkit."""


@app.command()
def version() -> None:
    """Print the installed taic-pipe version."""
    typer.echo(f"taic-pipe {__version__}")


def main() -> None:
    """Console script entry point."""
    app()
