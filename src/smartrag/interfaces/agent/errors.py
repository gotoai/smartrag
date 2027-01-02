"""Errors as an agent sees them: a stable code, a message of our own, and a hint.

The library's messages are written for the person running the CLI and may name the home,
a kb's directory or the embedding endpoint's URL. None of that may reach an agent,
so each code gets a fixed message here and only `invalid_request`,
which describes the caller's own arguments, passes the library's text through. An error of a
remote kb's server was written for agents there, and is passed on.
"""

from __future__ import annotations

from smartrag.core.errors import (
    ChunkSuperseded,
    ConfigError,
    CursorExpired,
    EmbedderUnavailable,
    IndexNotReady,
    InvalidRequest,
    NotFound,
    RemoteAuthRequired,
    RemoteError,
    RemoteIncompatible,
    RemoteRateLimited,
    RemoteUnreachable,
    SmartRAGError,
    VersionMismatch,
)
from smartrag.interfaces.agent.models import AgentError


def agent_error(err: Exception, kb_id: str | None = None) -> AgentError:
    if isinstance(err, RemoteError):
        return AgentError(code=err.code, message=err.message, hint=err.hint,
                          details={k: str(v) for k, v in err.details.items()})
    if isinstance(err, RemoteUnreachable):
        return AgentError(code=err.code,
                          message=f"The server of knowledge base {kb_id!r} gave no answer, so "
                                  "nothing was searched.",
                          hint="Tell the user that it could not be searched now. Do not say "
                               "that nothing was found.")
    if isinstance(err, RemoteAuthRequired):
        return AgentError(code=err.code,
                          message=f"The server of knowledge base {kb_id!r} needs a valid key, "
                                  "so nothing was searched.",
                          hint="Tell the user that the key for this knowledge base is missing "
                               "or not accepted.")
    if isinstance(err, RemoteRateLimited):
        return AgentError(code=err.code,
                          message=f"The server of knowledge base {kb_id!r} is called too often "
                                  "and refused this call.",
                          hint="Wait a little and try again; if it goes on, tell the user.")
    if isinstance(err, RemoteIncompatible):
        return AgentError(code=err.code,
                          message=f"The server of knowledge base {kb_id!r} and the Smart RAG "
                                  "here do not work together, so nothing was searched.",
                          hint="Tell the user to check the address of the server and that both "
                               "are up to date.")
    if isinstance(err, NotFound) and "chunk_id" in err.details:
        return AgentError(code="not_found", message="No passage with this chunk_id exists.",
                          hint="Use a chunk_id from a search result; search again if needed.")
    if isinstance(err, (NotFound, IndexNotReady, ConfigError, VersionMismatch)):
        # A kb that stopped qualifying is refused like one that never existed.
        return AgentError(code="not_found",
                          message=f"No knowledge base {kb_id!r} is available.",
                          hint="Use a kb_id from list_kbs.")
    if isinstance(err, ChunkSuperseded):
        return AgentError(code="chunk_superseded",
                          message="The passage doesn't exist.",
                          hint="Search again.",
                          details={"doc_id": str(err.details.get("doc_id", ""))})
    if isinstance(err, CursorExpired):
        return AgentError(code="cursor_expired",
                          message="The knowledge base was updated since this cursor was issued.",
                          hint="Repeat the request without a cursor.")
    if isinstance(err, EmbedderUnavailable):
        return AgentError(code=err.code,
                          message="Searching by meaning is not possible now: the embedding "
                                  "service is unavailable.",
                          hint="Search for exact terms in double quotes, which works without "
                               "it, and tell the user.")
    if isinstance(err, InvalidRequest):
        return AgentError(code="invalid_request", message=err.message,
                          hint="Correct the arguments and try again.")
    code = err.code if isinstance(err, SmartRAGError) else "internal_error"
    return AgentError(code=code, message="The request failed inside Smart RAG.",
                      hint="Try again later; if it keeps failing, tell the user.")
