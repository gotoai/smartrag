"""The `smartrag` CLI.

    smartrag                      help
    (`run`, `serve` and `mcp` take `--env FILE`: environment variables from a file)
    smartrag run ...              one command, non-interactive (see `smartrag.interfaces.cli.run`)
    smartrag serve ...            the web console (the query-plane Web API to come)
    smartrag mcp ...              the MCP server over stdio, for agents (read-only)
    smartrag version

Admin commands run through `smartrag run` or `serve`'s web console on the host that owns
the kbs, never through the Web API or MCP.
"""

from __future__ import annotations

import ipaddress
from pathlib import Path
from typing import NoReturn

import typer

from smartrag.__about__ import __version__
from smartrag.interfaces.cli.envoption import load_env_option
from smartrag.interfaces.cli.output import TrueFalse
from smartrag.interfaces.cli.run import run_app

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
    home: Path = typer.Option(None, "--home", help="Folder holding all projects and kbs "
                                                   "[default: $SMARTRAG_HOME or ~/.smartrag]"),
    host: str = typer.Option(None, help="Loopback bind address for both servers: 127.0.0.1, "
                                        "::1 or localhost [default: $SMARTRAG_HOST or 127.0.0.1]"),
    port: int = typer.Option(None, min=0, max=65535,
                             help="The query plane's port [default: $SMARTRAG_PORT or 8710]"),
    console: TrueFalse = typer.Option(None, "--console", case_sensitive=False,
                                      help="Start the web console "
                                           "[default: $SMARTRAG_CONSOLE or true]"),
    console_port: int = typer.Option(None, "--console-port", min=0, max=65535,
                                     help="The web console's port "
                                          "[default: $SMARTRAG_CONSOLE_PORT or 8610]"),
    log_level: str = typer.Option("info"),
    env_file: Path = typer.Option(None, "--env", metavar="FILE",
                                  help="Read environment variables from this file first; variables already set win."),
) -> None:
    """Run the web console, the admin plane for a person in a browser, on a loopback
    address. It needs a token: $SMARTRAG_CONSOLE_TOKEN, or one generated at each start
    and printed in the sign-in address. It works on the kbs of project 0. The query-plane
    Web API is not available yet."""
    import secrets

    from pydantic import ValidationError

    from smartrag.core.operations import Home, resolve_home
    from smartrag.interfaces.cli.serve import Listener, bind, configure_logging, run, url_host
    from smartrag.interfaces.cli.settings import CONSOLE_TOKEN_MIN_LENGTH, Settings
    from smartrag.interfaces.console import create_console_app

    load_env_option(env_file)
    try:
        settings = Settings()
    except ValidationError as exc:
        _usage_error(f"invalid SMARTRAG_* setting: {exc.errors()[0]['loc'][0]}: "
                     f"{exc.errors()[0]['msg']}")
    overrides = {"host": host, "port": port, "console_port": console_port,
                 "console": None if console is None else bool(console)}
    settings = settings.model_copy(update={k: v for k, v in overrides.items() if v is not None})
    if not _is_loopback(settings.host):
        raise typer.BadParameter(f"serve binds a loopback address only, not {settings.host}",
                                 param_hint="--host")
    if not settings.console:
        _usage_error("the query plane is not available yet, so --console=false leaves "
                     "nothing to serve")
    if settings.console_port == settings.port and settings.port != 0:
        _usage_error(f"--port and --console-port are both {settings.port}")
    given = settings.console_token.get_secret_value() if settings.console_token else ""
    if given and len(given) < CONSOLE_TOKEN_MIN_LENGTH:
        _usage_error(f"SMARTRAG_CONSOLE_TOKEN must be at least {CONSOLE_TOKEN_MIN_LENGTH} "
                     "characters")
    token = given or secrets.token_urlsafe(32)

    try:
        sock = bind(settings.host, settings.console_port)
    except OSError as exc:
        typer.echo(f"smartrag: cannot listen on {settings.host}:{settings.console_port} "
                   f"for the web console: {exc.strerror or exc}", err=True)
        raise typer.Exit(1) from None
    bound_port = sock.getsockname()[1]
    console_app = create_console_app(Home(resolve_home(home)), token=token, port=bound_port)
    listener = Listener(console_app, sock, settings.host)

    address = f"http://{url_host(settings.host)}:{bound_port}/"
    typer.echo(f"Web console: {address}" + ("" if given else f"?token={token}"), err=True)
    typer.echo(f"Query plane: not available yet (nothing listens on port {settings.port})",
               err=True)
    configure_logging(log_level)
    try:
        run([listener], log_level)
    finally:
        console_app.state.jobs.shutdown()


def _usage_error(message: str) -> NoReturn:
    typer.echo(f"smartrag: {message}", err=True)
    raise typer.Exit(2)


@app.command("mcp")
def mcp_command(
    home: Path = typer.Option(None, "--home", help="Folder holding all projects and kbs "
                                                   "[default: $SMARTRAG_HOME or ~/.smartrag]"),
    project: int = typer.Option(0, "--project", min=0, metavar="N",
                                help="Serve the kbs of this project: a non-negative integer."),
    allow_kb: list[str] = typer.Option(None, "--allow-kb",
                                       help="Offer only this kb. Repeatable [default: all]."),
    env_file: Path = typer.Option(None, "--env", metavar="FILE",
                                  help="Read environment variables from this file first; variables already set win."),
) -> None:
    """Run the MCP server over stdio for agents: list_kbs, describe_sources, search, read.

    Always starts, even with no home or no usable kb: an MCP host shows a server that
    fails to start as broken, not as unconfigured, so a bad --env file is reported on
    stderr and the server starts without it. stdout carries only the protocol."""
    from smartrag.core.operations import Home, resolve_home
    from smartrag.interfaces.cli.envfile import EnvFileError, load_env_file
    from smartrag.interfaces.mcp import run_stdio

    if env_file is not None:
        try:
            load_env_file(env_file)
        except EnvFileError as exc:
            typer.echo(f"smartrag mcp: {exc}; starting without it", err=True)
    run_stdio(Home(resolve_home(home), project), allow_kb or None)


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(__version__)


def main() -> None:
    app()
