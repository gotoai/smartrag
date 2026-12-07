"""The `smartrag` CLI.

    smartrag                      help
    smartrag run ...              one command, non-interactive (see `smartrag.cli.run`)
    smartrag serve ...            the Web API
    smartrag mcp ...              the MCP server over stdio, for agents (read-only)
    smartrag version

Admin commands run through `smartrag run` on the host that owns the kbs, never through the
Web API or MCP.
"""

from __future__ import annotations

import ipaddress
from pathlib import Path

import typer

from smartrag.__about__ import __version__
from smartrag.cli.run import run_app

app = typer.Typer(help="Smart RAG: a knowledge source any agent can use.",
                  no_args_is_help=True, add_completion=False)
app.add_typer(run_app, name="run")


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@app.command()
def serve(
    host: str = typer.Option(None, help="Loopback bind address: 127.0.0.1, ::1 or localhost "
                                        "[default: $SMARTRAG_HOST or 127.0.0.1]"),
    port: int = typer.Option(None, help="Port [default: $SMARTRAG_PORT or 8710]"),
    log_level: str = typer.Option("info"),
) -> None:
    """Run the query-plane Web API on a loopback address, without authentication: a
    gateway in front of it handles outside access. Not available yet."""
    from smartrag.settings import Settings

    settings = Settings().model_copy(update={k: v for k, v in {"host": host, "port": port}.items()
                                             if v is not None})
    if not _is_loopback(settings.host):
        raise typer.BadParameter(f"serve binds a loopback address only, not {settings.host}",
                                 param_hint="--host")
    typer.echo("smartrag: serving kbs is not implemented yet", err=True)
    raise typer.Exit(2)


@app.command("mcp")
def mcp_command(
    home: Path = typer.Option(None, "--home", help="Folder holding all kbs "
                                                   "[default: $SMARTRAG_HOME or ~/.smartrag]"),
    allow_kb: list[str] = typer.Option(None, "--allow-kb",
                                       help="Offer only this kb. Repeatable [default: all]."),
) -> None:
    """Run the MCP server over stdio for agents: list_kbs, describe_sources, search, read.

    Always starts, even with no home or no usable kb: an MCP host shows a server that
    fails to start as broken, not as unconfigured. stdout carries only the protocol."""
    from smartrag.kb import Home, resolve_home
    from smartrag.mcp import run_stdio

    run_stdio(Home(resolve_home(home)), allow_kb or None)


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(__version__)


def main() -> None:
    app()
