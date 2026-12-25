"""Build the query-plane FastAPI app around a `RetrievalEngine`."""

from __future__ import annotations

from fastapi import FastAPI

from smartrag.__about__ import __version__
from smartrag.api import ops, query
from smartrag.api.errors import install_error_handlers
from smartrag.engine.base import RetrievalEngine
from smartrag.interfaces.cli.settings import Settings


def create_app(engine: RetrievalEngine, settings: Settings | None = None) -> FastAPI:
    """The Smart RAG Web API (query plane only). It does not authenticate callers."""
    app = FastAPI(title="Smart RAG", version=__version__,
                  description="Search returns evidence with citations; the agent writes "
                              "the answer.")
    app.state.engine = engine
    app.state.settings = settings or Settings()
    install_error_handlers(app)
    app.include_router(query.router)
    app.include_router(ops.router)
    return app
