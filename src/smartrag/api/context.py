"""The request context every query route receives.

`serve` binds a loopback address only, and Smart RAG does not authenticate callers: a
gateway in front of it does. The gateway may name the end user it acts for with
`X-SmartRAG-On-Behalf-Of: <user id>`; v1 logs it and passes it to the engine, and
document permissions will use it later.
"""

from __future__ import annotations

from fastapi import Header

from smartrag.engine.base import RequestContext

ON_BEHALF_OF_HEADER = "X-SmartRAG-On-Behalf-Of"


async def request_context(
    on_behalf_of: str | None = Header(default=None, alias=ON_BEHALF_OF_HEADER),
) -> RequestContext:
    return RequestContext(on_behalf_of=on_behalf_of or None)
