"""How a run reads from storage: the largest document it takes, and how often it tries
again. Each value comes from an environment variable."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

from smartrag.core.errors import InvalidRequest

MAX_SIZE_ENV = "SMARTRAG_MAX_DOCUMENT_SIZE_MB"
RETRIES_ENV = "SMARTRAG_STORAGE_RETRIES"
RETRY_WAIT_ENV = "SMARTRAG_STORAGE_RETRY_WAIT_SECONDS"

DEFAULT_MAX_SIZE_MB = 128
DEFAULT_RETRIES = 3
DEFAULT_RETRY_WAIT_SECONDS = 15.0

MB = 1024 * 1024


@dataclass(frozen=True)
class ReadLimits:
    max_size_mb: int = DEFAULT_MAX_SIZE_MB
    """The largest original file a sync takes, in MB of 1024 x 1024 bytes."""
    retries: int = DEFAULT_RETRIES
    """How often a read is tried again when the storage does not answer."""
    retry_wait_seconds: float = DEFAULT_RETRY_WAIT_SECONDS

    @property
    def max_bytes(self) -> int:
        return self.max_size_mb * MB


def read_limits() -> ReadLimits:
    """The limits in effect. An empty variable counts as not set."""
    return ReadLimits(_whole(MAX_SIZE_ENV, DEFAULT_MAX_SIZE_MB, at_least=1),
                      _whole(RETRIES_ENV, DEFAULT_RETRIES, at_least=0),
                      _seconds(RETRY_WAIT_ENV, DEFAULT_RETRY_WAIT_SECONDS))


def _whole(name: str, default: int, *, at_least: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    if not (raw.isascii() and raw.isdigit()) or int(raw) < at_least:
        raise InvalidRequest(f"{name} must be a whole number, at least {at_least}, not {raw!r}",
                             {"variable": name})
    return int(raw)


def _seconds(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = -1.0
    if not math.isfinite(value) or value < 0:
        raise InvalidRequest(f"{name} must be a number of seconds, at least 0, not {raw!r}",
                             {"variable": name})
    return value
