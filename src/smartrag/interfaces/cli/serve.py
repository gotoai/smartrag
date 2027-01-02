"""`smartrag serve`: independent servers (MCP over HTTP, the web console) in one process.

Every socket is bound before any server starts, so a busy port fails the start with
nothing running. The servers share one event loop and one signal handler: Ctrl-C or
SIGTERM stops them all, a second Ctrl-C forces it.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import socket
from collections.abc import Iterator
from dataclasses import dataclass
from types import FrameType
from typing import Literal

import uvicorn
from starlette.types import ASGIApp
from uvicorn.logging import DefaultFormatter
from uvicorn.server import HANDLED_SIGNALS


@dataclass
class Listener:
    app: ASGIApp
    sock: socket.socket
    host: str
    lifespan: Literal["on", "off"] = "off"

    @property
    def port(self) -> int:
        return self.sock.getsockname()[1]


def bind(host: str, port: int) -> socket.socket:
    """A socket listening on `host:port`; connections wait until its server starts, so its
    address can be printed before. Raises OSError if the port is busy."""
    family, kind, proto, _name, address = socket.getaddrinfo(
        host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)[0]
    sock = socket.socket(family, kind, proto)
    try:
        if os.name != "nt":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(address)
        sock.listen()
    except OSError:
        sock.close()
        raise
    return sock


def url_host(host: str) -> str:
    return f"[{host}]" if ":" in host else host


class _Server(uvicorn.Server):
    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        # `run` installs one handler for all servers; uvicorn's own would re-raise the
        # signal after one server stops and interrupt the others.
        yield


def configure_logging(level: str) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(DefaultFormatter("%(levelprefix)s %(message)s"))
    logger = logging.getLogger("smartrag")
    logger.handlers[:] = [handler]
    logger.setLevel(level.upper())
    logger.propagate = False


def run(listeners: list[Listener], log_level: str) -> None:
    servers = [
        _Server(uvicorn.Config(item.app, host=item.host, port=item.port, log_level=log_level,
                               access_log=False, server_header=False,
                               lifespan=item.lifespan))
        for item in listeners
    ]

    def stop(sig: int, _frame: FrameType | None) -> None:
        for server in servers:
            if server.should_exit and sig == signal.SIGINT:
                server.force_exit = True
            else:
                server.should_exit = True

    async def serve_all() -> None:
        await asyncio.gather(*(server.serve(sockets=[item.sock])
                               for server, item in zip(servers, listeners, strict=True)))

    previous = {sig: signal.signal(sig, stop) for sig in HANDLED_SIGNALS}
    try:
        asyncio.run(serve_all())
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        for item in listeners:
            item.sock.close()
