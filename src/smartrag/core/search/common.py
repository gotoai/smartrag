"""What searching and reading share: opening a kb's index, cursors, filters."""

from __future__ import annotations

import base64
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from smartrag.core.errors import ConfigError, CursorExpired, IndexNotReady, InvalidRequest
from smartrag.core.kb.attributes import normalize_path
from smartrag.core.kb.config import KbConfig, SourceConfig
from smartrag.core.kb.connect import file_path
from smartrag.core.kb.home import INDEX_FILE, Home
from smartrag.core.search.models import SearchFilter
from smartrag.core.util.embedding.resolve import resolve
from smartrag.core.util.indexdb import SqliteIndex


@dataclass
class OpenKb:
    config: KbConfig
    kb_dir: Path
    store: SqliteIndex
    _sources: dict[str, tuple[SourceConfig, str]] | None = field(default=None, repr=False)

    def close(self) -> None:
        self.store.close()

    def file_path(self, source_id: str, path: str) -> str | None:
        """The full local path of a document. None when its source's documents are not
        local files, or the source is no longer in the kb's config."""
        if self._sources is None:
            kinds = {state.source_id: state.root_kind
                     for state in self.store.source_states().values()}
            self._sources = {source.id: (source, kinds.get(source.id, "folder"))
                             for source in self.config.sources}
        found = self._sources.get(source_id)
        return None if found is None else file_path(found[0], found[1], path)

    def attributes(self, docs: Iterable[tuple[str, str]]) -> dict[tuple[str, str], DocAttributes]:
        """Attributes for `(source_id, path)` pairs."""
        keys = {doc: (doc[0], normalize_path(doc[1])) for doc in set(docs)}
        rows = self.store.attributes(keys.values())
        found: dict[tuple[str, str], DocAttributes] = {}
        for doc, key in keys.items():
            if key in rows:
                attributes = dict(rows[key])
                title, link = attributes.pop("title", None), attributes.pop("link", None)
                found[doc] = DocAttributes(title=title, link=link, attributes=attributes)
        return found


@dataclass
class DocAttributes:
    title: str | None
    link: str | None
    attributes: dict[str, Any]


def open_kb(home: Home, kb_id: str, *, check_space: bool) -> OpenKb:
    """A local kb's index, opened read-only. Raises if the kb is remote, has no index,
    or (when searching) its index holds another vector space than the config's model
    gives."""
    config = home.load(kb_id)
    if config.kind == "remote":
        raise InvalidRequest(f"kb {kb_id!r} is remote; v1 searches and reads local kbs only",
                             {"kb": kb_id})
    kb_dir = home.kb_dir(kb_id)
    path = kb_dir / INDEX_FILE
    if not path.is_file():
        raise IndexNotReady(f"kb {kb_id!r} has no index yet: run "
                            f"`smartrag run kb sync --kb {kb_id}`", {"kb": kb_id})
    store = SqliteIndex.open(path, readonly=True)
    if check_space:
        assert config.embedding is not None
        held = store.meta("vector_space")
        space = resolve(config.embedding).space.key
        if held is not None and held != space:
            store.close()
            raise ConfigError(
                f"the index holds vectors in the space {held!r} but the config's model gives "
                f"{space!r}; go back to a model in the index's space, or rebuild the index",
                {"index_space": held, "config_space": space})
    return OpenKb(config, kb_dir, store)


# --- cursors -----------------------------------------------------------------------


def encode_cursor(offset: int, binding: str, generation: int) -> str:
    raw = json.dumps({"o": offset, "b": binding, "g": generation}, separators=(",", ":"))
    return base64.urlsafe_b64encode(raw.encode()).decode().rstrip("=")


def decode_cursor(cursor: str, binding: str, generation: int) -> int:
    """The offset a cursor points at. A cursor from another request is invalid; one from
    before the index changed has expired."""
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        data = json.loads(base64.urlsafe_b64decode(padded.encode()))
        offset, bound, issued = data["o"], data["b"], data["g"]
    except (ValueError, KeyError, TypeError) as exc:
        raise InvalidRequest("the cursor is not valid") from exc
    if not isinstance(offset, int) or offset < 0:
        raise InvalidRequest("the cursor is not valid")
    if bound != binding:
        raise InvalidRequest("the cursor belongs to a different request; start without one")
    if issued != generation:
        raise CursorExpired("the index has changed since this cursor was issued; start again "
                            "from the first page")
    return offset


# --- filters -----------------------------------------------------------------------


_INT64 = 2**63 - 1


def _ns(moment: datetime) -> int:
    """Nanoseconds, clamped to SQLite's integer range: past the year 2262 they would not
    fit, and a far-off date such as 9999-12-31 still means "no limit on this side"."""
    return max(-_INT64, min(_INT64, int(moment.astimezone().timestamp() * 1_000_000_000)))


def filter_sql(filters: SearchFilter) -> tuple[str, list[object]]:
    """A WHERE clause over `documents d` (and the chunks joined to it)."""
    clauses = ["d.status = 'ok'"]
    args: list[object] = []
    if filters.source:
        clauses.append(f"d.source_id IN ({','.join('?' * len(filters.source))})")
        args += filters.source
    if filters.file_type:
        types = [t.lower().lstrip(".") for t in filters.file_type]
        clauses.append(f"d.file_type IN ({','.join('?' * len(types))})")
        args += types
    if filters.path_prefix:
        prefix = filters.path_prefix.lstrip("/")
        escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        clauses.append("d.path LIKE ? ESCAPE '\\'")
        args.append(escaped + "%")
    if filters.modified_after:
        clauses.append("d.modified_ns >= ?")
        args.append(_ns(filters.modified_after))
    if filters.modified_before:
        clauses.append("d.modified_ns < ?")
        args.append(_ns(filters.modified_before))
    return " AND ".join(clauses), args
