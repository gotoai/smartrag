"""The MCP server: `smartrag mcp` over stdio, `smartrag serve --mcp=true` over HTTP."""

from smartrag.interfaces.mcp.http import create_http_app
from smartrag.interfaces.mcp.server import build_server, instructions, run_stdio

__all__ = ["build_server", "create_http_app", "instructions", "run_stdio"]
