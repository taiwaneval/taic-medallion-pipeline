"""Smoke tests for the taic-pipe CLI entry point."""

from __future__ import annotations

from typer.testing import CliRunner

from taic_pipe import __version__
from taic_pipe.cli import app

runner = CliRunner()


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "taic-pipe" in result.output.lower() or "taic" in result.output.lower()
    assert "version" in result.output


def test_cli_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.output
