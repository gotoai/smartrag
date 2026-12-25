"""The console's guard: every request passes it before any route.

- The name in `Host` must be a loopback name (any port, so an SSH tunnel to another
  local port works); otherwise 421. This stops DNS rebinding.
- A request that changes something needs `Origin` equal to `http://` + its own `Host`;
  otherwise 403. With the `SameSite=Strict` cookie this stops cross-site requests.
- `GET ...?token=` exchanges the token for a session cookie and redirects to the same
  address without the token.
- Every response gets headers that forbid framing, sniffing, referrers and caching.
- The access log never contains the token.
"""

from __future__ import annotations

import hmac
import logging
import secrets
from collections.abc import Iterable
from urllib.parse import urlencode

from starlette.datastructures import MutableHeaders
from starlette.requests import Request
from starlette.responses import PlainTextResponse, RedirectResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

log = logging.getLogger("smartrag.console")
access_log = logging.getLogger("smartrag.console.access")

LOOPBACK_NAMES = frozenset({"localhost", "127.0.0.1", "[::1]"})
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
TOKEN_PARAM = "token"
SIGN_IN_FAILED = "sign_in_failed"

SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; "
                               "form-action 'self'",
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    # Not `no-referrer`: under it browsers send `Origin: null` on same-origin posts.
    "Referrer-Policy": "same-origin",
    "Cache-Control": "no-store",
}


def cookie_name(port: int) -> str:
    return f"smartrag_console_{port}"


class Sessions:
    """Signed-in browsers, in memory: they end when `serve` stops."""

    def __init__(self) -> None:
        self._ids: set[str] = set()

    def create(self) -> str:
        session_id = secrets.token_urlsafe(32)
        self._ids.add(session_id)
        return session_id

    def valid(self, session_id: str | None) -> bool:
        return session_id is not None and session_id in self._ids

    def drop(self, session_id: str | None) -> None:
        if session_id is not None:
            self._ids.discard(session_id)


def token_matches(given: str, token: str) -> bool:
    return hmac.compare_digest(given.encode("utf-8"), token.encode("utf-8"))


def host_name(host: str) -> str:
    """The name in a `Host` header, without its port: `localhost:9000` -> `localhost`."""
    host = host.strip().lower()
    if host.startswith("["):
        end = host.find("]")
        return host[: end + 1] if end > 0 else host
    return host.split(":", 1)[0]


def sign_in(response: Response, sessions: Sessions, cookie: str) -> Response:
    response.set_cookie(cookie, sessions.create(), httponly=True, samesite="strict", path="/")
    return response


def _without_token(items: Iterable[tuple[str, str]]) -> str:
    return urlencode([(k, v) for k, v in items if k != TOKEN_PARAM])


class ConsoleGuard:
    def __init__(self, app: ASGIApp, *, token: str, sessions: Sessions, cookie: str) -> None:
        self.app = app
        self.token = token
        self.sessions = sessions
        self.cookie = cookie

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        query = _without_token(request.query_params.multi_items())
        target = request.url.path + (f"?{query}" if query else "")
        status = 500

        async def send_with_headers(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = MutableHeaders(scope=message)
                for name, value in SECURITY_HEADERS.items():
                    headers[name] = value
            await send(message)

        try:
            response = self._check(request, target)
            if response is not None:
                await response(scope, receive, send_with_headers)
            else:
                await self.app(scope, receive, send_with_headers)
        finally:
            client = request.client.host if request.client else "-"
            access_log.info('%s "%s %s" %d', client, request.method, target, status)

    def _check(self, request: Request, target: str) -> Response | None:
        host = request.headers.get("host", "")
        if host_name(host) not in LOOPBACK_NAMES:
            return PlainTextResponse("misdirected request: open the console through a "
                                     "loopback address", status_code=421)
        if request.method not in SAFE_METHODS and \
                request.headers.get("origin") != f"http://{host}":
            return PlainTextResponse("forbidden: cross-origin request", status_code=403)
        given = request.query_params.get(TOKEN_PARAM)
        if request.method == "GET" and given is not None:
            if token_matches(given, self.token):
                return sign_in(RedirectResponse(target, status_code=303), self.sessions,
                               self.cookie)
            client = request.client.host if request.client else "-"
            log.warning("console sign-in failed from %s", client)
            request.scope.setdefault("state", {})[SIGN_IN_FAILED] = True
        return None
