"""A kb's index, opened for searching and reading."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from smartrag.core.errors import ConfigError, IndexNotReady, InvalidRequest
from smartrag.core.kb.attributes import normalize_path
from smartrag.core.kb.config import KbConfig, SourceConfig
from smartrag.core.kb.connect import file_path
from smartrag.core.kb.home import INDEX_FILE, Home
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
