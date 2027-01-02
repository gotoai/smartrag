"""The `smartrag` CLI.

    smartrag                      help
    (`run`, `serve` and `mcp` take `--env FILE`: environment variables from a file)
    smartrag run ...              one command, non-interactive (see `smartrag.interfaces.cli.run`)
    smartrag serve ...            the web console, and with --mcp=true the MCP server over HTTP
    smartrag mcp ...              the MCP server over stdio, for agents (read-only)
    smartrag version

Admin commands run through `smartrag run` or `serve`'s web console on the host that owns
the kbs, never through MCP.
"""

from __future__ import annotations

import ipaddress
import socket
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
    home: Path = typer.Option(None, "--home", help="Folder holding all projects and kbs.",
                                show_default="$SMARTRAG_HOME or ~/.smartrag"),
    project: int = typer.Option(None, "--project", min=0, metavar="N",
                                help="Serve this project only. The web console's pages then do "
                                     "not name it.", show_default="every project"),
    kb_pages_only: TrueFalse = typer.Option(
        TrueFalse.false, "--kb-pages-only", case_sensitive=False,
        help="true: the web console has only the pages of single kbs, at "
             "/projects/N/kbs/ID, and nothing above them, for an app that lists and creates "
             "the kbs itself."),
    host: str = typer.Option(None, help="Loopback bind address for both servers: 127.0.0.1, "
                                        "::1 or localhost.",
                             show_default="$SMARTRAG_HOST or 127.0.0.1"),
    mcp: TrueFalse = typer.Option(
        None, "--mcp", case_sensitive=False,
        help="true: serve the MCP tools over HTTP, read-only, at /v1/projects/N/mcp. There is no "
             "authentication: any program on this machine can read the kbs, and a proxy in "
             "front decides who else can.", show_default="$SMARTRAG_MCP or false"),
    port: int = typer.Option(None, min=0, max=65535,
                             help="The port of MCP over HTTP.",
                             show_default="$SMARTRAG_PORT or 8710"),
    console: TrueFalse = typer.Option(None, "--console", case_sensitive=False,
                                      help="Start the web console.",
                                      show_default="$SMARTRAG_CONSOLE or true"),
    console_port: int = typer.Option(None, "--console-port", min=0, max=65535,
                                     help="The web console's port.",
                                     show_default="$SMARTRAG_CONSOLE_PORT or 8610"),
    log_level: str = typer.Option("info"),
    exit_with_parent: TrueFalse = typer.Option(
        TrueFalse.false, "--exit-with-parent", case_sensitive=False,
        help="true: stop cleanly, with any running index task, when stdin closes, which is "
             "how a parent app (for example Kari) says it has gone."),
    env_file: Path = typer.Option(None, "--env", metavar="FILE",
                                  help="Read environment variables from this file first; variables already set win."),
) -> None:
    """Run the web console, the admin plane for a person in a browser, on a loopback
    address. It needs a token: $SMARTRAG_CONSOLE_TOKEN, or one generated at each start
    and printed in the sign-in address. With --mcp=true, also serve the kbs to agents over
    HTTP, on a port of its own. Both cover the kbs of every project, or of the one --project
    names."""
    import secrets

    from pydantic import ValidationError

    from smartrag.core.operations import resolve_home
    from smartrag.core.util.remote import API_VERSION
    from smartrag.interfaces.cli.parent import stop_when_stdin_closes
    from smartrag.interfaces.cli.serve import Listener, bind, configure_logging, run, url_host
    from smartrag.interfaces.cli.settings import CONSOLE_TOKEN_MIN_LENGTH, Settings
    from smartrag.interfaces.console import create_console_app
    from smartrag.interfaces.mcp import create_http_app

    load_env_option(env_file)
    try:
        settings = Settings()
    except ValidationError as exc:
        _usage_error(f"invalid SMARTRAG_* setting: {exc.errors()[0]['loc'][0]}: "
                     f"{exc.errors()[0]['msg']}")
    overrides = {"host": host, "port": port, "console_port": console_port,
                 "mcp": None if mcp is None else bool(mcp),
                 "console": None if console is None else bool(console)}
    settings = settings.model_copy(update={k: v for k, v in overrides.items() if v is not None})
    if not _is_loopback(settings.host):
        raise typer.BadParameter(f"serve binds a loopback address only, not {settings.host}",
                                 param_hint="--host")
    if not (settings.console or settings.mcp):
        _usage_error("nothing to serve: with --console=false, give --mcp=true")
    if settings.console_port == settings.port and settings.port != 0:
        _usage_error(f"--port and --console-port are both {settings.port}")
    given = settings.console_token.get_secret_value() if settings.console_token else ""
    if given and len(given) < CONSOLE_TOKEN_MIN_LENGTH:
        _usage_error(f"SMARTRAG_CONSOLE_TOKEN must be at least {CONSOLE_TOKEN_MIN_LENGTH} "
                     "characters")
    token = given or secrets.token_urlsafe(32)

    def listen(port: int, purpose: str) -> socket.socket:
        try:
            return bind(settings.host, port)
        except OSError as exc:
            typer.echo(f"smartrag: cannot listen on {settings.host}:{port} for {purpose}: "
                       f"{exc.strerror or exc}", err=True)
            raise typer.Exit(1) from None

    root = resolve_home(home)
    host_in_url = url_host(settings.host)
    which = "N" if project is None else project
    listeners = []
    console_app = None
    if settings.console:
        sock = listen(settings.console_port, "the web console")
        bound_port = sock.getsockname()[1]
        console_app = create_console_app(root, token=token, port=bound_port,
                                         key_hint=settings.console_key_hint,
                                         only_project=project, kb_pages_only=bool(kb_pages_only))
        listeners.append(Listener(console_app, sock, settings.host))
        typer.echo(f"Web console: http://{host_in_url}:{bound_port}/"
                   + ("" if given else f"?token={token}"), err=True)
        if kb_pages_only:
            typer.echo(f"Only the pages of single kbs are served: /projects/{which}/kbs/ID",
                       err=True)
    if settings.mcp:
        sock = listen(settings.port, "MCP")
        listeners.append(Listener(create_http_app(root, only_project=project), sock,
                                  settings.host, lifespan="on"))
        typer.echo(f"MCP: http://{host_in_url}:{sock.getsockname()[1]}/{API_VERSION}/projects/{which}/mcp "
                   "(read-only, no authentication)", err=True)
    configure_logging(log_level)
    if exit_with_parent:
        stop_when_stdin_closes()
    try:
        run(listeners, log_level)
    finally:
        if console_app is not None:
            console_app.state.jobs.shutdown()


def _usage_error(message: str) -> NoReturn:
    typer.echo(f"smartrag: {message}", err=True)
    raise typer.Exit(2)


@app.command("mcp")
def mcp_command(
    home: Path = typer.Option(None, "--home", help="Folder holding all projects and kbs.",
                                show_default="$SMARTRAG_HOME or ~/.smartrag"),
    project: int = typer.Option(0, "--project", min=0, metavar="N",
                                help="Serve the kbs of this project: a non-negative integer."),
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
    run_stdio(Home(resolve_home(home), project))


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(__version__)


def main() -> None:
    app()
