"""Server settings, from `SMARTRAG_*` environment variables (or explicit values).

Only query-plane settings live here. The query server deliberately has no source
credentials and no admin settings: those belong to the CLI and the ingestion worker,
which run on the operator host.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SMARTRAG_")

    host: str = "127.0.0.1"
    port: int = 8710
    public_base_url: str | None = None
    """Base for links in citations (e.g. https://rag.example.jp); default: the request's."""
