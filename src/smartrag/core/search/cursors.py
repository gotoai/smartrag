"""Page cursors: opaque to the caller, bound to one request and one state of the index."""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Any

from smartrag.core.errors import CursorExpired, InvalidRequest


def binding(*parts: Any) -> str:
    """Short, stable hash of the parts that define a result list."""
    raw = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


def encode_cursor(offset: int, binding: str, generation: int) -> str:
    raw = json.dumps({"o": offset, "b": binding, "g": generation}, separators=(",", ":"))
    return base64.urlsafe_b64encode(raw.encode()).decode().rstrip("=")


def decode_cursor(cursor: str, binding: str, generation: int) -> int:
    """The offset a cursor points at. A cursor from another request is invalid; one from
    before the index changed has expired."""
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        data = json.loads(base64.urlsafe_b64decode(padded.encode()))
        offset, bound, issued = data["o"], data["b"], data["g"]
    except (ValueError, KeyError, TypeError) as exc:
        raise InvalidRequest("the cursor is not valid") from exc
    if not isinstance(offset, int) or offset < 0:
        raise InvalidRequest("the cursor is not valid")
    if bound != binding:
        raise InvalidRequest("the cursor belongs to a different request; start without one")
    if issued != generation:
        raise CursorExpired("the index has changed since this cursor was issued; start again "
                            "from the first page")
    return offset
