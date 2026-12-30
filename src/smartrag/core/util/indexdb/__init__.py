"""The index: SQLite in v1."""

from smartrag.core.util.indexdb.keyword import (
    LEXIFY_VERSION,
    Findable,
    fts_phrase,
    lexify,
    pieces_of,
)
from smartrag.core.util.indexdb.store import DocumentRow, IndexStats, SqliteIndex, version_mismatch

__all__ = [
    "LEXIFY_VERSION",
    "DocumentRow",
    "Findable",
    "IndexStats",
    "SqliteIndex",
    "fts_phrase",
    "lexify",
    "pieces_of",
    "version_mismatch",
]
