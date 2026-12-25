"""From a source's settings to its storage: opening it, and naming where it is."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from smartrag.core.errors import ConfigError
from smartrag.core.kb.config import SourceConfig
from smartrag.core.util.refs import resolve_refs
from smartrag.core.util.storage import (
    LOCAL_FOLDER,
    Connection,
    SettingsError,
    StorageError,
    open_source,
)

#: What opening a source can raise when the source cannot be used now.
OPEN_ERRORS = (StorageError, SettingsError, ConfigError)


def connect(source: SourceConfig) -> Connection:
    """Open the source's storage, with every `${VAR}` in its settings replaced. Raises
    one of `OPEN_ERRORS`."""
    location = {key: resolve_refs(value) for key, value in source.location.items()}
    credentials = {key: resolve_refs(value) for key, value in source.credentials.items()}
    return open_source(source.dialect, location, credentials)


def problem_text(exc: BaseException) -> str:
    return exc.message if isinstance(exc, ConfigError) else str(exc)


def availability(source: SourceConfig) -> str | None:
    """Why the source cannot be opened now, or None when it can."""
    try:
        connect(source).close()
    except OPEN_ERRORS as exc:
        return problem_text(exc)
    return None


def location_text(location: Mapping[str, str]) -> str:
    """A location on one line, for people."""
    if len(location) == 1:
        return next(iter(location.values()))
    return ", ".join(f"{key}={value}" for key, value in location.items())


def file_path(source: SourceConfig, root_kind: str, path: str) -> str | None:
    """The full local path of a document, built from its source's location and its own
    path. `root_kind` says whether the location names a folder or one file. None for a
    source whose documents are not local files."""
    root = local_root(source)
    if root is None:
        return None
    return str(root if root_kind == "file" else root.joinpath(*path.split("/")))


def local_root(source: SourceConfig) -> Path | None:
    """The folder or file of a `local_folder` source. None for another dialect, or when
    the path refers to an environment variable that is not set."""
    if source.dialect != LOCAL_FOLDER.name:
        return None
    try:
        return Path(resolve_refs(source.location["path"]))
    except ConfigError:
        return None
