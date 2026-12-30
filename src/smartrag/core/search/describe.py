"""`kb describe`: what a kb holds, as its owner sees it.

The kb's basics (as `kb status` gives them), then per source: where it is, its documents
by file type and date, and its attributes as the last sync applied them: the folder they
came from, each key with its type, format, meaning and, for a string or boolean key with
few values, those values. Unlike an agent's `describe_sources`, paths are shown. Reads the
index only; makes no network calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from smartrag.core.kb.attributes import (
    ADDED_AT,
    ALWAYS_SHOWN,
    BASIC,
    FOLDER_NAME,
    ROLES,
    Unreadable,
    attributes_dir,
    find_files,
    load_folder,
    read_folder,
)
from smartrag.core.kb.config import KbConfig, SourceConfig
from smartrag.core.kb.connect import (
    OPEN_ERRORS,
    connect,
    file_path,
    local_root,
    problem_text,
)
from smartrag.core.kb.home import INDEX_FILE, Home
from smartrag.core.kb.models import KbStatus
from smartrag.core.search.coverage import KeyCoverage, key_coverage, not_searchable
from smartrag.core.search.filters import FilterableKey, filterable_keys, key_values
from smartrag.core.search.models import Scalar
from smartrag.core.util.indexdb import SqliteIndex, version_mismatch


class AttributeKey(BaseModel):
    name: str = Field(description="As stored: a name Smart RAG uses itself is escaped to "
                                  "`_attr_<name>`.")
    type: str | None = None
    format: str | None = None
    description: str | None = None
    enum: list[Scalar] | None = None
    values: list[Scalar] | None = Field(default=None, description="A string or boolean key's "
                                        "distinct values, when there are at most 50.")
    documents: int = Field(default=0, description="Searchable documents that have a value.")
    first: Scalar | None = Field(default=None, description="A number or date key's smallest "
                                                           "value.")
    last: Scalar | None = Field(default=None, description="Its largest value.")


class SourceAttributes(BaseModel):
    folder: str
    rows: int
    applied_at: str
    keys: list[AttributeKey]


class SourceDescription(BaseModel):
    source: str
    dialect: str
    location: dict[str, str]
    documents: int
    file_types: dict[str, int] = Field(default_factory=dict)
    modified_from: str | None = None
    modified_to: str | None = None
    not_searchable: dict[str, int] = Field(default_factory=dict, description="Files the last "
                                           "sync could not index, counted by why.")
    attributes: SourceAttributes | None = Field(default=None, description="None when the "
                                                "last sync found no attributes folder.")


class KbDescribed(BaseModel):
    status: KbStatus = Field(description="The kb's basics, as `kb status` gives them.")
    hidden_attributes: list[str] = Field(default_factory=list,
                                         description="Attributes agents do not see.")
    sources: list[SourceDescription] = Field(default_factory=list)


def describe_kb(home: Home, kb_id: str) -> KbDescribed:
    status = home.status(kb_id)
    described = KbDescribed(status=status)
    if status.kind != "local":
        return described
    config = home.load(kb_id)
    described.hidden_attributes = config.agent.hidden_attributes
    index = home.kb_dir(kb_id) / INDEX_FILE
    store = SqliteIndex.open(index, readonly=True) if index.is_file() else None
    try:
        counts = _documents(store) if store is not None else {}
        applied = store.attribute_sets() if store is not None else {}
        left_out = not_searchable(store) if store is not None else {}
        for source in config.sources:
            source_id = source.id
            types = counts.get(source_id, {})
            entry = SourceDescription(
                source=source_id, dialect=source.dialect, location=dict(source.location),
                documents=sum(n for n, _first, _last in types.values()),
                file_types={t: n for t, (n, _first, _last) in types.items()},
                modified_from=_day(min((f for _n, f, _l in types.values() if f), default=None)),
                modified_to=_day(max((last for _n, _f, last in types.values() if last),
                                     default=None)),
                not_searchable=left_out.get(source_id, {}))
            attribute_set = applied.get(source_id)
            if attribute_set is not None and store is not None:
                root = local_root(source)
                properties = attribute_set.schema.get("properties", {})
                entry.attributes = SourceAttributes(
                    folder=str(attributes_dir(root)) if root is not None else FOLDER_NAME,
                    rows=attribute_set.rows, applied_at=attribute_set.applied_at,
                    keys=[_key(store, source_id, name, properties.get(name, {}))
                          for name in _ordered(attribute_set.keys)])
            described.sources.append(entry)
    finally:
        if store is not None:
            store.close()
    return described


class AgentAttribute(BaseModel):
    """An attribute of the kb's documents that agents can be shown or not."""

    name: str
    basic: bool = Field(description="Known to Smart RAG itself, not from an attributes folder.")
    hidden: bool
    indexed: bool = Field(description="In the index, so agents get it unless it is hidden.")
    pending: bool = Field(default=False, description="Only in a source's attributes folder: "
                          "the next sync brings it. A hidden name that is neither `indexed` "
                          "nor `pending` is one no source has now.")
    filterable: bool = Field(default=False, description="For a pending one, once synced.")
    description: str | None = None
    example: str | None = None
    added_at: str | None = Field(default=None, description="When a sync added it to a source "
                                 "that already had attributes.")


class AgentAttributes(BaseModel):
    attributes: list[AgentAttribute]
    unreadable: dict[str, str] = Field(default_factory=dict, description="By source, why its "
                                       "attributes folder could not be read now.")


def agent_attributes(home: Home, kb_id: str) -> AgentAttributes:
    """Every attribute that can be hidden from agents: the basic ones, those the last sync
    applied (`link` first), those that only the sources' folders have yet, then hidden names
    found nowhere."""
    config = home.load(kb_id)
    hidden = config.agent.hidden_attributes
    listed = {name: AgentAttribute(name=name, basic=True, hidden=name in hidden, indexed=True,
                                   filterable=name == "file_type") for name in BASIC}
    index = home.kb_dir(kb_id) / INDEX_FILE
    if config.kind == "local" and index.is_file() and version_mismatch(index) is None:
        store = SqliteIndex.open(index, readonly=True)
        try:
            _basic_examples(store, config, listed)
            filterable = {n for n, key in filterable_keys(store).items() if not key.conflict}
            for source_id, applied in store.attribute_sets().items():
                properties = applied.schema.get("properties", {})
                for name in _ordered(applied.keys):
                    if name in ALWAYS_SHOWN:
                        continue
                    spec = properties.get(name, {})
                    entry = listed.setdefault(name, AgentAttribute(
                        name=name, basic=False, hidden=name in hidden, indexed=True,
                        filterable=name in filterable))
                    entry.description = entry.description or spec.get("description")
                    entry.added_at = max(filter(None, (entry.added_at, spec.get(ADDED_AT))),
                                         default=None)
                    if entry.example is None:
                        entry.example = _example(store, source_id, name)
        finally:
            store.close()
    unreadable: dict[str, str] = {}
    for source in config.sources if config.kind == "local" else []:
        try:
            published = _published(source)
        except (Unreadable, OSError, *OPEN_ERRORS) as exc:
            unreadable[source.id] = problem_text(exc)
            continue
        for name in _ordered(sorted(published)):
            if name in ALWAYS_SHOWN:
                continue
            entry = listed.setdefault(name, AgentAttribute(
                name=name, basic=False, hidden=name in hidden, indexed=False, pending=True,
                filterable=name not in ROLES))
            if entry.pending:
                entry.description = entry.description or published[name].description
                entry.example = entry.example or published[name].example
    for name in hidden:
        listed.setdefault(name, AgentAttribute(name=name, basic=False, hidden=True,
                                               indexed=False))
    return AgentAttributes(attributes=list(listed.values()), unreadable=unreadable)


@dataclass
class _Published:
    description: str | None = None
    example: str | None = None


_read: dict[str, tuple[object, dict[str, _Published]]] = {}
"""What `_published` read last, by source location, with the state of the files it read."""


def _published(source: SourceConfig) -> dict[str, _Published]:
    """The attributes a source's folder gives its files now, by the names a sync would store.
    Reading a large folder takes a second, so it is read again only when it has changed."""
    connection = connect(source)
    try:
        files = find_files(connection)
        if files is None:
            return {}
        place = f"{source.dialect} {sorted(source.location.items())}"
        state = [(e.key, e.size, e.modified_ns, e.content_tag) for e in files.values()]
        held = _read.get(place)
        if held is not None and held[0] == state:
            return held[1]
        folder = load_folder(connection, files)
    finally:
        connection.close()
    if folder is None:
        return {}
    read = read_folder(folder, None)
    found = _of_present_files(read.rows, set(read.keys), source)
    for name, entry in found.items():
        entry.description = read.schema["properties"].get(name, {}).get("description")
    if len(found) == len(read.keys):  # else a file added later can bring the others
        _read[place] = (state, found)
    return found


def _of_present_files(rows: dict[str, dict[str, Any]], keys: set[str],
                      source: SourceConfig) -> dict[str, _Published]:
    """The keys, each with an example, that rows of existing files have: a sync skips a row
    without a file. Files that are not local are taken to exist."""
    root = local_root(source)
    found: dict[str, _Published] = {}
    wanted = set(keys)  # those without an example yet
    for path, attributes in rows.items():
        if not wanted:
            break
        new = wanted & attributes.keys()
        if not new or (root is not None and not (root / path).is_file()):
            continue
        for name in new:
            value = attributes[name]
            found.setdefault(name, _Published())
            if value is not None:
                found[name].example = str(value)
                wanted.discard(name)
    return found


def _basic_examples(store: SqliteIndex, config: KbConfig,
                    listed: dict[str, AgentAttribute]) -> None:
    row = store.db.execute("SELECT source_id, path, file_type, indexed_at FROM documents "
                           "WHERE status = 'ok' LIMIT 1").fetchone()
    if row is None:
        return
    source = next((s for s in config.sources if s.id == row["source_id"]), None)
    state = store.source_states().get(row["source_id"])
    if source is not None:
        listed["file_path"].example = file_path(
            source, state.root_kind if state is not None else "folder", row["path"])
    listed["file_type"].example = row["file_type"]
    listed["indexed_at"].example = row["indexed_at"]


def _example(store: SqliteIndex, source_id: str, name: str) -> str | None:
    """The first value a document has, as text."""
    if '"' in name:  # cannot be quoted in a JSON path
        return None
    row = store.db.execute(
        "SELECT v FROM (SELECT json_extract(attributes, ?) AS v FROM attribute_rows "
        "WHERE source_id = ?) WHERE v IS NOT NULL LIMIT 1", (f'$."{name}"', source_id)).fetchone()
    return None if row is None else str(row[0])


def _documents(store: SqliteIndex) -> dict[str, dict[str, tuple[int, int | None, int | None]]]:
    """Per source and file type: indexed documents, oldest and newest file time."""
    found: dict[str, dict[str, tuple[int, int | None, int | None]]] = {}
    for row in store.db.execute(
            "SELECT source_id, file_type, COUNT(*), MIN(modified_ns), MAX(modified_ns) "
            "FROM documents WHERE status = 'ok' GROUP BY source_id, file_type "
            "ORDER BY source_id, file_type"):
        found.setdefault(row[0], {})[row[1]] = (row[2], row[3], row[4])
    return found


def _ordered(keys: list[str]) -> list[str]:
    return [k for k in ("title", "link") if k in keys] + \
        [k for k in keys if k not in ("title", "link")]


def _key(store: SqliteIndex, source_id: str, name: str, spec: dict[str, object]) -> AttributeKey:
    kind = spec.get("type")
    fmt = spec.get("format")
    values = None
    coverage = KeyCoverage()
    if isinstance(kind, str) and '"' not in name:  # cannot be quoted in a JSON path
        key = FilterableKey(name, kind, fmt if isinstance(fmt, str) else None, None,
                            sources=[source_id])
        coverage = key_coverage(store, [key])[name]
        if name not in ("title", "link"):
            values = key_values(store, key)
    enum = spec.get("enum")
    description = spec.get("description")
    return AttributeKey(name=name, type=kind if isinstance(kind, str) else None,
                        format=fmt if isinstance(fmt, str) else None,
                        description=description if isinstance(description, str) else None,
                        enum=enum if isinstance(enum, list) else None, values=values,
                        documents=coverage.documents, first=coverage.first, last=coverage.last)


def _day(modified_ns: int | None) -> str | None:
    return (None if modified_ns is None
            else datetime.fromtimestamp(modified_ns / 1e9).date().isoformat())
