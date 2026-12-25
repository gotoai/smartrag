"""`${VAR}` references: how a config names a secret or a setting held in the environment."""

from __future__ import annotations

import os
import re

from smartrag.core.errors import ConfigError

ENV_REF = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")
_ENV_REF_ANYWHERE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def secret_ref(value: str | None) -> str | None:
    if value is not None and not ENV_REF.match(value):
        raise ValueError(
            "must be an environment variable reference such as ${OPENAI_API_KEY}, never "
            "the secret itself")
    return value


def referenced(value: str) -> list[str]:
    """The names of the variables `value` refers to."""
    return _ENV_REF_ANYWHERE.findall(value)


def resolve_refs(value: str, environ: dict[str, str] | None = None) -> str:
    """`value` with every `${VAR}` replaced from the environment."""
    env = os.environ if environ is None else environ
    missing = [name for name in _ENV_REF_ANYWHERE.findall(value) if not env.get(name)]
    if missing:
        raise ConfigError(f"environment variable(s) not set: {', '.join(missing)}",
                          {"missing": missing})
    return _ENV_REF_ANYWHERE.sub(lambda m: env[m.group(1)], value)


def resolve_optional_ref(value: str | None, environ: dict[str, str] | None = None) -> str | None:
    """An optional secret such as `embedding.api_key`: None when the config names none, or
    when a variable it refers to is unset, empty or only whitespace. The caller then sends
    no credential at all, rather than an empty one, which some servers reject."""
    if not value:
        return None
    env = os.environ if environ is None else environ
    if any(not env.get(name, "").strip() for name in _ENV_REF_ANYWHERE.findall(value)):
        return None
    return resolve_refs(value, environ).strip() or None
