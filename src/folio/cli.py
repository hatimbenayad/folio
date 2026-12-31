"""Folio CLI entry point (scaffold; full commands implemented in Issue #7)."""

from __future__ import annotations

import typer

from folio import __version__

app = typer.Typer(
    name="folio",
    help="Local-first, verifiable PDF memory and retrieval engine for AI agents.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """Folio: local-first, verifiable PDF memory for AI agents."""


@app.command("version")
def version_cmd() -> None:
    """Print the installed Folio version."""
    typer.echo(f"folio {__version__}")
