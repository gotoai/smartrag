"""Which kbs an agent sees, and what `describe_sources` tells it.

An agent sees only usable kbs: indexed with at least one document, in the
vector space its config's model gives, and described. Managing kbs is not the agent's
job, so an unfinished or broken kb is simply absent. A kb being synced is still usable;
so is one whose embedding endpoint is down (quoted terms can still be searched). A remote kb needs only a description: whether its
server answers is known when it is called.

They are looked up in the home at every call, never remembered: a kb created, described or
first indexed while the server runs is there from then on, and one that stops qualifying is
refused with the same `not_found` as a kb that never existed.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from smartrag.core.errors import NotFound
from smartrag.core.kb.config import MAX_DESCRIPTION
from smartrag.core.kb.home import INDEX_FILE
from smartrag.core.operations import Home
from smartrag.core.search.coverage import key_coverage, not_searchable
from smartrag.core.search.filters import filterable_keys, key_values
from smartrag.core.util.embedding.resolve import resolve
from smartrag.core.util.indexdb import SqliteIndex
from smartrag.interfaces.agent.models import (
    AgentKb,
    AttributeInfo,
    FilterInfo,
    KbDescription,
    SourceSummary,
)


def agent_description(text: str) -> str:
    """The description as one paragraph, cut at `MAX_DESCRIPTION` characters."""
    flat = " ".join(text.split())
    return flat if len(flat) <= MAX_DESCRIPTION else flat[:MAX_DESCRIPTION - 1] + "…"


class AgentCatalog:
    def __init__(self, home: Home, *, remote: bool = True) -> None:
        """`remote=False` leaves out the kbs of other servers."""
        self.home = home
        self._remote = remote

    def kbs(self) -> list[AgentKb]:
        """The kbs usable now, in id order."""
        return [kb for kb in map(self._usable, self.home.kb_ids()) if kb is not None]

    def require(self, kb_id: str) -> AgentKb:
        kb = self._usable(kb_id)
        if kb is None:
            raise NotFound(f"no knowledge base {kb_id!r}", {"kb": kb_id})
        return kb

    def describe(self, kb_id: str) -> KbDescription:
        kb = self.require(kb_id)
        if not (self.home.kb_dir(kb_id) / INDEX_FILE).is_file():
            return KbDescription(kb_id=kb_id, description=kb.description, documents=0,
                                 sources=[], filters=[])
        hidden = self.home.load(kb_id).agent.hidden_attributes
        store = SqliteIndex.open(self.home.kb_dir(kb_id) / INDEX_FILE, readonly=True)
        try:
            store.pin()
            rows = store.db.execute(
                "SELECT source_id, file_type, COUNT(*) AS n, MIN(modified_ns) AS first, "
                "MAX(modified_ns) AS last FROM documents WHERE status = 'ok' "
                "GROUP BY source_id, file_type ORDER BY source_id, file_type").fetchall()
            as_of = store.meta("last_sync_at") or store.db.execute(
                "SELECT MAX(indexed_at) FROM documents").fetchone()[0]
            applied = store.attribute_sets()
            left_out = not_searchable(store)
            attribute_filters = _attribute_filters(store, hidden, sum(r["n"] for r in rows))
        finally:
            store.close()
        sources: dict[str, SourceSummary] = {}
        for row in rows:
            summary = sources.setdefault(row["source_id"], SourceSummary(
                source_id=row["source_id"], documents=0, file_types={}))
            summary.documents += row["n"]
            summary.file_types[row["file_type"]] = row["n"]
            first, last = _day(row["first"]), _day(row["last"])
            summary.modified_from = min(filter(None, (summary.modified_from, first)), default=None)
            summary.modified_to = max(filter(None, (summary.modified_to, last)), default=None)
        for source_id, counts in left_out.items():
            sources.setdefault(source_id, SourceSummary(
                source_id=source_id, documents=0)).not_searchable = counts
        for source_id, summary in sources.items():
            attributes = applied.get(source_id)
            if attributes is not None:
                summary.attributes = _attribute_info(
                    [key for key in attributes.keys if key not in hidden], attributes.schema)
        types = sorted({t for s in sources.values() for t in s.file_types})
        by_type = [FilterInfo(name="file_type", values=types)]
        if "file_type" in hidden:
            by_type = []
            for summary in sources.values():
                summary.file_types = {}
        dates = "YYYY-MM-DD, or an ISO datetime"
        return KbDescription(
            kb_id=kb_id, description=kb.description, as_of=as_of,
            documents=sum(s.documents for s in sources.values()), sources=list(sources.values()),
            filters=[FilterInfo(name="source", values=list(sources)),
                     FilterInfo(name="document"),
                     *by_type,
                     FilterInfo(name="modified_after", format=dates),
                     FilterInfo(name="modified_before", format=dates), *attribute_filters])

    def _usable(self, kb_id: str) -> AgentKb | None:
        try:
            config = self.home.load(kb_id)
            description = agent_description(config.description)
            if config.embedding is None:
                return (AgentKb(kb_id=kb_id, description=description)
                        if self._remote and description else None)
            path = self.home.kb_dir(kb_id) / INDEX_FILE
            if not description or not path.is_file():
                return None
            store = SqliteIndex.open(path, readonly=True)
            try:
                held = store.meta("vector_space")
                has_documents = store.db.execute(
                    "SELECT EXISTS (SELECT 1 FROM documents WHERE status = 'ok')"
                ).fetchone()[0]
            finally:
                store.close()
        except Exception:  # noqa: BLE001 - a kb that cannot be read is not usable: hide it
            return None
        if not has_documents or (
                held is not None and held != resolve(config.embedding).space.key):
            return None
        return AgentKb(kb_id=kb_id, description=description)


def _attribute_info(keys: list[str], schema: dict[str, Any]) -> list[AttributeInfo]:
    """A source's attributes, `title` and `link` first, each with its schema's meaning."""
    properties = schema.get("properties", {})
    ordered = [k for k in ("title", "link") if k in keys] + \
        [k for k in keys if k not in ("title", "link")]
    return [AttributeInfo(name=key, **{f: v for f, v in properties.get(key, {}).items()
                                       if f in ("type", "format", "description")})
            for key in ordered]


def _attribute_filters(store: SqliteIndex, hidden: list[str],
                       documents: int) -> list[FilterInfo]:
    """The attributes search can filter on, with their values when there are few, their range,
    and how many of the kb's `documents` have none."""
    keys = filterable_keys(store, hidden)
    coverage = key_coverage(store, keys.values())
    return [FilterInfo(name=f"attributes.{name}", type=key.type, format=key.format,
                       shapes=key.shapes, description=key.description,
                       values=key_values(store, key), first=coverage[name].first,
                       last=coverage[name].last,
                       documents_without=documents - coverage[name].documents)
            for name, key in sorted(keys.items()) if not key.conflict]


def _day(modified_ns: int | None) -> str | None:
    return (None if modified_ns is None
            else datetime.fromtimestamp(modified_ns / 1e9).date().isoformat())
