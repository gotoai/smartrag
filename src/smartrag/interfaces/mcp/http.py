"""`smartrag serve --mcp=true`: the MCP server over HTTP, one address per project.

    POST /v1/projects/<N>/mcp

The same tools and results as `smartrag mcp`, for agents on other machines and for the
Smart RAG of a user's own machine, which forwards to it. It does not authenticate callers:
it is bound to a loopback address, and a proxy or gateway in front decides who may use which
project, by the path. `v1` is the version of the tools' contract, not of the package.

Requests are independent of each other, and each gets one JSON answer. Remote kbs are not
offered here: a query takes one hop at most.
"""

from __future__ import annotations

from pathlib import Path

from mcp.server.transport_security import TransportSecuritySettings
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from smartrag.core.operations import Home
from smartrag.core.util.remote import API_VERSION, ENDPOINT_PATH
from smartrag.interfaces.agent import AgentService, QueryEmbedders
from smartrag.interfaces.mcp.server import HTTP_INSTRUCTIONS, ToolContext, new_server

MCP_PATH = f"/{API_VERSION}/projects/{{project}}/mcp"
_NAMES = ("127.0.0.1", "localhost", "[::1]")

LOOPBACK_ONLY = TransportSecuritySettings(
    allowed_hosts=[*_NAMES, *(f"{name}:*" for name in _NAMES)],
    allowed_origins=[f"http://{name}{port}" for name in _NAMES for port in ("", ":*")])
"""Without this check a web page could reach the server through the user's own browser."""


class _Projects:
    """The agent's view of each project of a home."""

    def __init__(self, root: Path, embedders: QueryEmbedders | None) -> None:
        self._root = root
        self._embedders = embedders
        self._services: dict[int, AgentService] = {}

    def of_request(self, ctx: ToolContext) -> AgentService:
        request = ctx.request_context.request
        if request is None:
            raise RuntimeError("a tool call over HTTP without its request")
        project = int(request.path_params["project"])
        service = self._services.get(project)
        if service is None:
            home = Home(self._root, project)
            service = AgentService(home, self._embedders, forward=False)
            if home.project_dir.is_dir():  # or callers could fill the memory with numbers
                self._services[project] = service
        return service


class _Gate:
    """Lets through a POST to the address of a project that is served."""

    def __init__(self, app: ASGIApp, only_project: int | None) -> None:
        self._app = app
        self._only = None if only_project is None else str(only_project)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            match = ENDPOINT_PATH.fullmatch(scope["path"])
            if match is None or self._only not in (None, match[1]):
                await PlainTextResponse("not found", status_code=404)(scope, receive, send)
                return
            if scope["method"] != "POST":
                await PlainTextResponse("method not allowed", status_code=405,
                                        headers={"Allow": "POST"})(scope, receive, send)
                return
        await self._app(scope, receive, send)


def create_http_app(root: Path, *, only_project: int | None = None,
                    embedders: QueryEmbedders | None = None) -> ASGIApp:
    """The app over the projects of `root`, or over `only_project` alone. It needs its
    lifespan run."""
    server = new_server(_Projects(root, embedders).of_request, HTTP_INSTRUCTIONS)
    app = server.streamable_http_app(streamable_http_path=MCP_PATH, stateless_http=True,
                                     json_response=True, transport_security=LOOPBACK_ONLY)
    return _Gate(app, only_project)
