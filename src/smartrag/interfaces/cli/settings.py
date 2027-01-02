"""`serve`'s settings, from `SMARTRAG_*` environment variables (or explicit values).

`serve` runs two independent servers: MCP over HTTP (`mcp`, `port`) and the web console
(`console*`), both on `host`. Neither holds source credentials;
those come from the environment of the process (the kb's referenced variables).
"""

from __future__ import annotations

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

CONSOLE_TOKEN_MIN_LENGTH = 32


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SMARTRAG_")

    host: str = "127.0.0.1"
    mcp: bool = False
    """Off unless asked for: it has no authentication, so any program on the machine could
    read the kbs."""
    port: int = Field(default=8710, ge=0, le=65535)

    console: bool = True
    console_port: int = Field(default=8610, ge=0, le=65535)
    console_token: SecretStr | None = None
    """The console's token. Unset or empty: `serve` generates one at each start."""
    console_key_hint: str | None = Field(default=None, max_length=300)
    """Where a user sets a provider's key, in place of the console's own advice to set the
    variable and restart `serve`: for an app that starts `serve` and keeps the keys."""
