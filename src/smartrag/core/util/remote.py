"""Calls to another Smart RAG server: one MCP tool call over HTTP at a time.

The address names the version of the tools' contract, `/v1/projects/<N>/mcp`. Within one
version only optional arguments and result fields are added. A server refuses an argument it
does not know, so an older one never returns unfiltered results for a filter it lacks. The
package versions of the two sides may differ.

Nothing is kept between calls. Messages of the errors raised here are for the person who runs
the command and may name the address; what an agent reads is written in
`smartrag.interfaces.agent.errors`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from smartrag.core.errors import (
    RemoteAuthRequired,
    RemoteError,
    RemoteIncompatible,
    RemoteRateLimited,
    RemoteUnreachable,
    SmartRAGError,
)
from smartrag.core.util.refs import referenced, resolve_optional_ref

API_VERSION = "v1"
"""The version of the tools' contract over HTTP: their names, arguments and results."""

ENDPOINT_PATH = re.compile(rf"/{API_VERSION}/projects/(0|[1-9][0-9]*)/mcp")
"""The path of one project's endpoint. A project number has one spelling (`7`, never `07`), so
that a gateway which decides by the path and the server read the same project in it."""

SERVER_NAME = "smartrag"
"""How a Smart RAG server names itself to its clients."""

CONNECT_TIMEOUT = 5.0
TIMEOUT = 60.0
"""Seconds for a whole call, the connection included."""


@dataclass(frozen=True)
class RemoteAnswer:
    data: dict[str, Any]
    server_version: str


def call_tool(endpoint: str, token_ref: str | None, tool: str, arguments: Mapping[str, Any],
              *, timeout: float = TIMEOUT) -> RemoteAnswer:
    """The result of one tool of the server at `endpoint`. `token_ref` names the variable with
    the token (`${VAR}`), or is None for a server that needs none. Blocks; must not be called
    from a thread that runs an event loop.

    Raises `RemoteError` with the server's own code when the tool itself failed, and another
    of this module's errors when there was no answer to use."""
    import anyio

    return anyio.run(_call, endpoint, _token(token_ref), tool, dict(arguments), timeout)


def _token(ref: str | None) -> str | None:
    """Never None for a kb that names a token: a call without it could reach another view of
    the server than the user set up."""
    if ref is None:
        return None
    token = resolve_optional_ref(ref)
    names = ", ".join(referenced(ref))
    if token is None:
        raise RemoteAuthRequired(f"environment variable not set: {names} (the token for the "
                                 "kb's server)", {"missing": referenced(ref)})
    if not (token.isascii() and token.isprintable()) or " " in token:
        raise RemoteAuthRequired(f"the value of {names} cannot be a token: it holds a space or "
                                 "a character other than printable ASCII")
    return token


async def _call(endpoint: str, token: str | None, tool: str, arguments: dict[str, Any],
                timeout: float) -> RemoteAnswer:
    import anyio
    import httpx2
    from mcp import Client
    from mcp.client.streamable_http import streamable_http_client
    from mcp_types import CallToolRequest, CallToolRequestParams, CallToolResult

    refused: list[int] = []

    async def note_status(response: httpx2.Response) -> None:
        if response.status_code >= 400:
            refused.append(response.status_code)

    headers = {} if token is None else {"Authorization": f"Bearer {token}"}
    try:
        with anyio.fail_after(timeout):
            async with (
                httpx2.AsyncClient(headers=headers,
                                   timeout=httpx2.Timeout(timeout, connect=CONNECT_TIMEOUT),
                                   event_hooks={"response": [note_status]}) as http,
                Client(streamable_http_client(endpoint, http_client=http)) as client,
            ):
                info = client.server_info
                if info is None or info.name != SERVER_NAME:
                    raise RemoteIncompatible(f"the server at {endpoint} is not a Smart RAG "
                                             "server", {"server_version": None})
                # Not `client.call_tool`: it lists the tools first, one request more per call,
                # to check the result against a schema the agent's models check anyway.
                result = await client.session.send_request(
                    CallToolRequest(params=CallToolRequestParams(name=tool,
                                                                 arguments=arguments)),
                    CallToolResult)
    except Exception as exc:
        known = _smartrag_error(exc)
        if known is not None:
            raise known from None
        raise _failure(endpoint, exc, refused, timeout) from exc
    return RemoteAnswer(_content(endpoint, result.is_error, result.structured_content,
                                 [getattr(block, "text", "") for block in result.content]),
                        info.version)


def _smartrag_error(exc: BaseException) -> SmartRAGError | None:
    """The error of ours in `exc`, which the client's task groups may have wrapped."""
    if isinstance(exc, SmartRAGError):
        return exc
    for inner in getattr(exc, "exceptions", ()):
        found = _smartrag_error(inner)
        if found is not None:
            return found
    return None


def _failure(endpoint: str, exc: Exception, refused: list[int], timeout: float) -> SmartRAGError:
    if 401 in refused or 403 in refused:
        status = 401 if 401 in refused else 403
        return RemoteAuthRequired(f"the server at {endpoint} refused the call (HTTP {status}): "
                                  "it needs a valid token", {"status": status})
    if 429 in refused:
        return RemoteRateLimited(f"the server at {endpoint} limits how often it may be called "
                                 "(HTTP 429)", {"status": 429})
    if refused:
        return RemoteUnreachable(f"no Smart RAG answers at {endpoint} (HTTP {refused[0]})",
                                 {"status": refused[0]})
    if isinstance(exc, TimeoutError):
        return RemoteUnreachable(f"the server at {endpoint} did not answer within "
                                 f"{timeout:g} seconds")
    return RemoteUnreachable(f"the server at {endpoint} cannot be reached: {_reason(exc)}")


def _reason(exc: BaseException) -> str:
    inner = getattr(exc, "exceptions", None)
    return _reason(inner[0]) if inner else (str(exc) or type(exc).__name__)


def _content(endpoint: str, is_error: bool, structured: Any, texts: list[str]) -> dict[str, Any]:
    data = structured
    if not isinstance(data, dict):
        try:
            data = json.loads(texts[0]) if texts else None
        except ValueError:
            data = None
    error = data.get("error") if isinstance(data, dict) else None
    if is_error and isinstance(error, dict) and isinstance(error.get("code"), str):
        details = error.get("details")
        raise RemoteError(error["code"], str(error.get("message", "")), str(error.get("hint", "")),
                          details if isinstance(details, dict) else {})
    if is_error or not isinstance(data, dict):
        raise RemoteUnreachable(f"the server at {endpoint} gave an answer that is not Smart RAG's")
    return data
