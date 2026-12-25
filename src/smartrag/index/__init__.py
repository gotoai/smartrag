"""The index: SQLite in v1."""

from smartrag.index.keyword import LEXIFY_VERSION, fts_query, lexify
from smartrag.index.store import DocumentRow, IndexStats, SqliteIndex, version_mismatch

__all__ = ["LEXIFY_VERSION", "DocumentRow", "IndexStats", "SqliteIndex", "fts_query", "lexify",
           "version_mismatch"]
