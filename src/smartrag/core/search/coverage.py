"""How much of a source an index covers: the files that cannot be found by a search, and the
documents an attribute says nothing about.

A filter on an attribute leaves out the documents without a value for it, and nothing in a
result list shows that. These numbers do.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass

from smartrag.core.kb.attributes import normalize_path
from smartrag.core.search.filters import FilterableKey, value_sql
from smartrag.core.search.models import Scalar
from smartrag.core.util.indexdb import SqliteIndex

NO_TEXT = "no text in it, such as a scanned PDF"
TOO_LARGE = "larger than the size limit"
UNSUPPORTED = "file type not supported"
UNREADABLE = "could not be read"
_KINDS = {"no extractable text": NO_TEXT, "larger than the limit": TOO_LARGE,
          "unsupported file type": UNSUPPORTED, "no extractor for": UNSUPPORTED}
"""How the reasons that a sync records start. They may name a file; these do not."""


def not_searchable(store: SqliteIndex) -> dict[str, dict[str, int]]:
    """Per source, the files a sync could not index, counted by why."""
    found: dict[str, dict[str, int]] = {}
    for source_id, reason in store.db.execute(
            "SELECT source_id, reason FROM documents WHERE status != 'ok' ORDER BY source_id"):
        kind = next((kind for start, kind in _KINDS.items()
                     if (reason or "").startswith(start)), UNREADABLE)
        counts = found.setdefault(source_id, {})
        counts[kind] = counts.get(kind, 0) + 1
    return found


@dataclass
class KeyCoverage:
    documents: int = 0
    """Searchable documents with a value."""
    first: Scalar | None = None
    last: Scalar | None = None
    """The smallest and the largest value of a number or date key."""


def key_coverage(store: SqliteIndex, keys: Iterable[FilterableKey]) -> dict[str, KeyCoverage]:
    """What the searchable documents of the keys' sources have for each key."""
    keys = [key for key in keys if not key.conflict]
    found = {key.name: KeyCoverage() for key in keys}
    for source_id in sorted({source for key in keys for source in key.sources}):
        mine = [key for key in keys if source_id in key.sources]
        paths = json.dumps([normalize_path(row[0]) for row in store.db.execute(
            "SELECT path FROM documents WHERE source_id = ? AND status = 'ok'", (source_id,))],
            ensure_ascii=False)
        # A few keys at a time: SQLite limits the columns of a result.
        for i in range(0, len(mine), 100):
            some = mine[i:i + 100]
            columns = ", ".join(f"COUNT({value_sql(key)}), MIN({value_sql(key)}), "
                                f"MAX({value_sql(key)})" for key in some)
            row = store.db.execute(
                f"SELECT {columns} FROM attribute_rows WHERE source_id = ? AND path IN "
                "(SELECT value FROM json_each(?))", (source_id, paths)).fetchone()
            for k, key in enumerate(some):
                count, first, last = row[3 * k:3 * k + 3]
                entry = found[key.name]
                entry.documents += count
                if key.ranges and count:
                    entry.first = min(filter(_given, (entry.first, first)), key=_order)
                    entry.last = max(filter(_given, (entry.last, last)), key=_order)
    return found


def _given(value: Scalar | None) -> bool:
    return value is not None


def _order(value: Scalar) -> tuple[bool, Scalar]:
    """As SQLite orders values: numbers before text."""
    return isinstance(value, str), value
