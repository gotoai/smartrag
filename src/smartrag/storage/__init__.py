"""Storage dialects: how documents are read from the storage a source names.

`smartrag.storage.api` is the interface, `smartrag.storage.local` the one dialect of this
package. Another package adds a dialect of its own with `register`.
"""

from smartrag.storage.api import (
    DEFAULT_PAGE_SIZE,
    START_TOKEN,
    AccessDenied,
    Connection,
    Delta,
    DeltaEntry,
    DeltaOutcome,
    Dialect,
    Listing,
    ListOutcome,
    ListProblem,
    ObjectContent,
    ObjectEntry,
    ObjectNotFound,
    Setting,
    SettingsError,
    SourceUnavailable,
    StorageError,
    StoredRecords,
    dialect_names,
    get_dialect,
    open_source,
    register,
)
from smartrag.storage.compare import compare
from smartrag.storage.local import LOCAL_FOLDER
from smartrag.storage.patterns import Matcher, PatternError, check_patterns

register(LOCAL_FOLDER)

__all__ = [
    "DEFAULT_PAGE_SIZE",
    "LOCAL_FOLDER",
    "START_TOKEN",
    "AccessDenied",
    "Connection",
    "Delta",
    "DeltaEntry",
    "DeltaOutcome",
    "Dialect",
    "ListOutcome",
    "ListProblem",
    "Listing",
    "Matcher",
    "ObjectContent",
    "ObjectEntry",
    "ObjectNotFound",
    "PatternError",
    "Setting",
    "SettingsError",
    "SourceUnavailable",
    "StorageError",
    "StoredRecords",
    "check_patterns",
    "compare",
    "dialect_names",
    "get_dialect",
    "open_source",
    "register",
]
