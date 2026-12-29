"""`serve`'s settings, from `SMARTRAG_*` environment variables (or explicit values).

`serve` runs two independent servers: the query plane (`host`, `port`,
`public_base_url`) and the web console (`console*`). Neither holds source credentials;
those come from the environment of the process (the kb's referenced variables).
"""

from __future__ import annotations

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

CONSOLE_TOKEN_MIN_LENGTH = 32


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SMARTRAG_")

    host: str = "127.0.0.1"
    port: int = Field(default=8710, ge=0, le=65535)
    public_base_url: str | None = None
    """Base for links in citations (e.g. https://rag.example.jp); default: the request's."""

    console: bool = True
    console_port: int = Field(default=8610, ge=0, le=65535)
    console_token: SecretStr | None = None
    """The console's token. Unset or empty: `serve` generates one at each start."""
    console_key_hint: str | None = Field(default=None, max_length=300)
    """Where a user sets a provider's key, in place of the console's own advice to set the
    variable and restart `serve`: for an app that starts `serve` and keeps the keys."""
