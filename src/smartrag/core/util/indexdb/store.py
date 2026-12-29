"""The SQLite index of one kb: `<kb>/index.db`.

One file, WAL mode, one writer (the sync, under the kb lock), any number of readers.

| Table | Holds |
|---|---|
| `meta` | the version of the package that built the index; the vector space every vector belongs to, with the provider and model that filled it; the pipeline version hash the documents were built with |
| `documents` | one row per object seen: ok, skipped or failed, with the reason; skipped and failed objects are not retried until they change |
| `source_state` | per source: its dialect and the kind of its root, as last opened; the delta token and a digest of the source's settings, as the last finished sync left them |
| `folders` | per source, the folder tree, for a dialect that reports folders |
| `contents` | each distinct extracted text once, keyed by the SHA-256 of the object's bytes and the file type, which decides the extractor (identical files share it) |
| `chunks` | spans of a document's text, their heading path and location, and their vector |
| `chunk_fts` | FTS5, contentless, over bigram-split text: BM25 for the keyword side |
| `attribute_sets` | per source, the schema of its attributes (as applied: undeclared keys added as strings, clashing names escaped), their keys, row count and a digest |
| `attribute_rows` | per source, each document's attributes, keyed by the NFC-normalised path; joined to documents when results are built |

A document is identified by its source and its **key**, the name the source's dialect
gives the object. `path` is where the object is, for people and for the keyword index;
for a local folder both are the path relative to the root. `content_tag` is the dialect's
change mark, compared at each sync; `size` and `modified_ns` describe the object and are
not compared.

Vectors are float32 BLOBs. Chunks are keyed on the vector space, not on the model
profile: moving to another profile in the same space keeps every vector. A reindex can take
the vector of a chunk whose embedded text is unchanged from the index it replaces
(`vectors_for`).

**One index, one version.** An index works with every package of the `x.y` version that built
it, and with no other: opening it with another raises `VersionMismatch`. So the layout below
and how documents are extracted, chunked and tokenised change only with `x.y`, never in a
patch release. Nothing is converted; `kb reindex` builds a new index beside the old one.
Only the `meta` table and its keys `package_version` and `generation` are read across
versions, so they stay as they are.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
from array import array
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from smartrag.__about__ import __version__
from smartrag.core.errors import VersionMismatch
from smartrag.core.util.indexdb.keyword import lexify

VERSION_KEY = "package_version"
"""The `meta` key of the package version that built the index."""

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    doc_id       TEXT PRIMARY KEY,
    source_id    TEXT NOT NULL,
    object_key   TEXT NOT NULL,
    parent_key   TEXT NOT NULL DEFAULT '',
    name         TEXT NOT NULL,
    path         TEXT NOT NULL,
    file_type    TEXT NOT NULL,
    content_tag  TEXT,
    size         INTEGER NOT NULL,
    modified_ns  INTEGER NOT NULL,
    content_hash TEXT,
    status       TEXT NOT NULL CHECK (status IN ('ok', 'skipped', 'failed')),
    reason       TEXT,
    title        TEXT,
    pages        INTEGER,
    chunk_count  INTEGER NOT NULL DEFAULT 0,
    indexed_at   TEXT NOT NULL,
    UNIQUE (source_id, object_key)
);
CREATE TABLE IF NOT EXISTS source_state (
    source_id       TEXT PRIMARY KEY,
    dialect         TEXT NOT NULL,
    root_kind       TEXT NOT NULL,
    delta_token     TEXT NOT NULL,
    settings_digest TEXT NOT NULL,
    synced_at       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS folders (
    source_id  TEXT NOT NULL,
    folder_key TEXT NOT NULL,
    parent_key TEXT NOT NULL,
    name       TEXT NOT NULL,
    PRIMARY KEY (source_id, folder_key)
);
CREATE TABLE IF NOT EXISTS contents (
    content_hash TEXT NOT NULL,
    file_type    TEXT NOT NULL,
    text         TEXT NOT NULL,
    PRIMARY KEY (content_hash, file_type)
);
CREATE TABLE IF NOT EXISTS chunks (
    id           INTEGER PRIMARY KEY,
    chunk_id     TEXT NOT NULL UNIQUE,
    doc_id       TEXT NOT NULL REFERENCES documents (doc_id) ON DELETE CASCADE,
    ordinal      INTEGER NOT NULL,
    start        INTEGER NOT NULL,
    end          INTEGER NOT NULL,
    prefix       TEXT NOT NULL DEFAULT '',
    heading_path TEXT NOT NULL DEFAULT '[]',
    page         INTEGER,
    page_end     INTEGER,
    location     TEXT,
    tokens       INTEGER NOT NULL,
    text_hash    TEXT NOT NULL,
    vector_space TEXT NOT NULL,
    embedding    BLOB
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks (doc_id, ordinal);
CREATE INDEX IF NOT EXISTS chunks_text_hash ON chunks (text_hash, vector_space);
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
    heading, body, path,
    content = '', contentless_delete = 1,
    tokenize = 'unicode61 remove_diacritics 2'
);
CREATE TABLE IF NOT EXISTS attribute_sets (
    source_id  TEXT PRIMARY KEY,
    schema     TEXT NOT NULL,
    keys       TEXT NOT NULL,
    rows       INTEGER NOT NULL,
    digest     TEXT NOT NULL,
    applied_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attribute_rows (
    source_id  TEXT NOT NULL,
    path       TEXT NOT NULL,
    attributes TEXT NOT NULL,
    PRIMARY KEY (source_id, path)
);
"""


@dataclass
class DocumentRow:
    doc_id: str
    source_id: str
    object_key: str
    parent_key: str
    name: str
    path: str
    file_type: str
    content_tag: str | None
    size: int
    modified_ns: int
    content_hash: str | None
    status: str
    reason: str | None
    title: str | None
    pages: int | None
    chunk_count: int
    indexed_at: str


@dataclass
class SourceState:
    """A source as the index knows it."""

    source_id: str
    dialect: str
    root_kind: str
    """`folder` or `file`: what the source's location named."""
    delta_token: str
    settings_digest: str
    synced_at: str
    """When a sync of the source last finished; empty before the first."""


@dataclass
class StoredObject:
    """What the index has of one object, apart from its content."""

    doc_id: str
    parent_key: str
    name: str
    path: str
    content_tag: str | None


@dataclass
class ChunkRow:
    chunk_id: str
    ordinal: int
    start: int
    end: int
    prefix: str
    heading_path: list[str]
    page: int | None
    page_end: int | None
    location: str | None
    tokens: int
    text_hash: str
    vector_space: str
    embedding: Sequence[float] | None
    fts_heading: str
    fts_body: str
    fts_path: str


@dataclass
class AttributeSet:
    source_id: str
    schema: dict[str, Any]
    keys: list[str]
    rows: int
    digest: str
    applied_at: str


class IndexStats(BaseModel):
    documents: int
    ok: int
    skipped: int
    failed: int
    chunks: int
    vector_space: str | None
    dimensions: int | None
    last_indexed_at: str | None


def _series(version: str) -> str:
    """`0.1` for `0.1.0`: the packages an index works with."""
    return ".".join(version.split(".")[:2])


def _check_version(connection: sqlite3.Connection, path: Path) -> None:
    """Refuse an index of another `x.y` version, with what to do about it."""
    if connection.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND "
                          "name = 'meta'").fetchone() is None:
        return  # a new database
    meta = dict(connection.execute("SELECT key, value FROM meta").fetchall())
    if not meta:
        return  # one that was stopped while it was created
    held = meta.get(VERSION_KEY)
    if held is not None and _series(held) == _series(__version__):
        return
    kb = path.parent.name
    built = f"smartrag {held}" if held is not None else "a smartrag older than 0.1.0"
    raise VersionMismatch(
        f"the index of kb {kb!r} was built by {built}, and this is smartrag {__version__}; an "
        "index works only with the version (x.y) that built it. Build a new one with "
        f"`smartrag run kb reindex --kb {kb}`",
        {"kb": kb, "index_version": held, "smartrag_version": __version__})


def version_mismatch(path: Path) -> VersionMismatch | None:
    """Why this package cannot use the index at `path`, if that is its version."""
    try:
        SqliteIndex.open(path, readonly=True).close()
    except VersionMismatch as exc:
        return exc
    except sqlite3.Error:
        pass
    return None


def fts_texts(heading_path: Sequence[str], prefix: str, text: str) -> tuple[str, str]:
    """The heading and body of a chunk as the keyword index holds them."""
    return (lexify(" ".join(heading_path)),
            lexify(f"{prefix}\n{text}" if prefix else text))


def pack_vector(vector: Sequence[float]) -> bytes:
    return array("f", vector).tobytes()


def unpack_vector(blob: bytes) -> list[float]:
    values = array("f")
    values.frombytes(blob)
    return values.tolist()


class SqliteIndex:
    def __init__(self, connection: sqlite3.Connection, path: Path) -> None:
        self.db = connection
        self.path = path

    @classmethod
    def open(cls, path: Path, *, readonly: bool = False,
             any_version: bool = False) -> SqliteIndex:
        """Raises `VersionMismatch` for an index of another `x.y` version, unless
        `any_version` (read-only), which is only for reading its `meta` table."""
        if readonly:
            # Not `mode=ro`: a read-only connection to a WAL database cannot start when the
            # `-shm` file is absent, which is the normal state after the last writer closed.
            # `mode=rw` opens without ever creating a missing database, and `query_only`
            # refuses every write, so this connection still cannot change the index.
            connection = sqlite3.connect(f"{path.as_uri()}?mode=rw", uri=True, timeout=30)
            connection.execute("PRAGMA query_only = ON")
        else:
            connection = sqlite3.connect(path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        if not any_version:
            try:
                _check_version(connection, path)
            except BaseException:
                connection.close()
                raise
        if not readonly:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(_SCHEMA)
            path.chmod(0o600)  # the index holds the full extracted text of the documents
            index = cls(connection, path)
            if index.meta(VERSION_KEY) is None:
                index.set_meta(VERSION_KEY, __version__)
                connection.commit()
            if index.meta("index_id") is None:
                # This index file's identity: a rebuilt index has another, so nothing
                # derived from the old file (the vector cache) is taken for its own.
                index.set_meta("index_id", secrets.token_hex(8))
                connection.commit()
            return index
        return cls(connection, path)

    def close(self) -> None:
        self.db.close()

    def pin(self) -> None:
        """From here to `close`, every query sees the same state of the index, also while a
        sync commits (WAL): what one query finds, the next can still read."""
        self.db.execute("BEGIN")

    @contextmanager
    def snapshot(self) -> Iterator[None]:
        """As `pin`, for the block only; nothing to do when already pinned."""
        if self.db.in_transaction:
            yield
            return
        self.db.execute("BEGIN")
        try:
            yield
        finally:
            self.db.execute("ROLLBACK")

    def checkpoint(self) -> None:
        """Fold the write-ahead log into the database file, leaving the log empty."""
        self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    # --- meta ----------------------------------------------------------------------

    def meta(self, key: str) -> str | None:
        row = self.db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row["value"])

    def set_meta(self, key: str, value: str) -> None:
        self.db.execute("INSERT INTO meta (key, value) VALUES (?, ?) "
                        "ON CONFLICT (key) DO UPDATE SET value = excluded.value", (key, value))

    def generation(self) -> int:
        """A counter every write to the index increments: search and read cursors are
        bound to it, so a page is never taken from a different index than page 1."""
        value = self.meta("generation")
        return int(value) if value else 0

    def bump_generation(self) -> None:
        with self.db:
            self.set_meta("generation", str(self.generation() + 1))

    # --- documents -----------------------------------------------------------------

    def documents(self, source_id: str | None = None) -> dict[tuple[str, str], DocumentRow]:
        """Every document, by `(source_id, object_key)`."""
        sql = "SELECT * FROM documents"
        args: tuple[str, ...] = ()
        if source_id is not None:
            sql += " WHERE source_id = ?"
            args = (source_id,)
        return {(row["source_id"], row["object_key"]): DocumentRow(**dict(row))
                for row in self.db.execute(sql, args)}

    def document(self, source_id: str, object_key: str) -> DocumentRow | None:
        row = self.db.execute("SELECT * FROM documents WHERE source_id = ? AND object_key = ?",
                              (source_id, object_key)).fetchone()
        return None if row is None else DocumentRow(**dict(row))

    def stored_tags(self, source_id: str) -> Iterator[tuple[str, str]]:
        """The key and content tag of each document of a source: what a comparison with
        the source's listing needs."""
        for row in self.db.execute("SELECT object_key, content_tag FROM documents "
                                   "WHERE source_id = ?", (source_id,)):
            yield row[0], row[1] or ""

    def stored_objects(self, source_id: str) -> dict[str, StoredObject]:
        """The documents of a source, by key."""
        return {row[0]: StoredObject(*row[1:]) for row in self.db.execute(
            "SELECT object_key, doc_id, parent_key, name, path, content_tag "
            "FROM documents WHERE source_id = ?", (source_id,))}

    def skipped_documents(self, source_id: str, reason: str,
                          max_bytes: int) -> dict[str, DocumentRow]:
        """The skipped documents of a source, by key, whose reason starts with `reason`
        and whose size is at most `max_bytes`."""
        return {row["object_key"]: DocumentRow(**dict(row)) for row in self.db.execute(
            "SELECT * FROM documents WHERE source_id = ? AND status = 'skipped' "
            "AND substr(reason, 1, ?) = ? AND size <= ?",
            (source_id, len(reason), reason, max_bytes))}

    def document_counts(self) -> dict[str, int]:
        """Documents per source id, for the sources that have any."""
        return {row[0]: row[1] for row in self.db.execute(
            "SELECT source_id, COUNT(*) FROM documents GROUP BY source_id")}

    def source_ids(self) -> set[str]:
        """Every source the index holds something of."""
        return {row[0] for row in self.db.execute(
            "SELECT source_id FROM documents UNION SELECT source_id FROM source_state")}

    def vectors_for(self, text_hashes: Iterable[str], space: str) -> dict[str, bytes]:
        found: dict[str, bytes] = {}
        hashes = list(set(text_hashes))
        for i in range(0, len(hashes), 500):
            batch = hashes[i:i + 500]
            marks = ",".join("?" * len(batch))
            for row in self.db.execute(
                    f"SELECT text_hash, embedding FROM chunks WHERE vector_space = ? AND "
                    f"embedding IS NOT NULL AND text_hash IN ({marks})", (space, *batch)):
                found.setdefault(row["text_hash"], row["embedding"])
        return found

    def _delete_chunks(self, doc_id: str) -> None:
        ids = [row[0] for row in self.db.execute("SELECT id FROM chunks WHERE doc_id = ?",
                                                 (doc_id,))]
        for i in range(0, len(ids), 500):
            batch = ids[i:i + 500]
            marks = ",".join("?" * len(batch))
            self.db.execute(f"DELETE FROM chunk_fts WHERE rowid IN ({marks})", batch)
        self.db.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))

    def write_document(self, doc: DocumentRow, text: str | None,
                       chunks: Sequence[ChunkRow]) -> None:
        """Replace a document, its text and its chunks in one transaction: a document is
        never half-written, so an interrupted sync resumes by simply running again."""
        with self.db:
            self._delete_chunks(doc.doc_id)
            if text is not None and doc.content_hash is not None:
                self.db.execute("INSERT OR IGNORE INTO contents (content_hash, file_type, "
                                "text) VALUES (?, ?, ?)",
                                (doc.content_hash, doc.file_type, text))
            self.db.execute(
                "INSERT INTO documents (doc_id, source_id, object_key, parent_key, name, "
                "path, file_type, content_tag, size, modified_ns, content_hash, status, "
                "reason, title, pages, chunk_count, indexed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (doc_id) DO UPDATE SET parent_key = excluded.parent_key, "
                "name = excluded.name, path = excluded.path, "
                "file_type = excluded.file_type, content_tag = excluded.content_tag, "
                "size = excluded.size, modified_ns = excluded.modified_ns, "
                "content_hash = excluded.content_hash, status = excluded.status, "
                "reason = excluded.reason, title = excluded.title, pages = excluded.pages, "
                "chunk_count = excluded.chunk_count, indexed_at = excluded.indexed_at",
                (doc.doc_id, doc.source_id, doc.object_key, doc.parent_key, doc.name,
                 doc.path, doc.file_type, doc.content_tag, doc.size, doc.modified_ns,
                 doc.content_hash, doc.status, doc.reason, doc.title, doc.pages, len(chunks),
                 doc.indexed_at))
            for chunk in chunks:
                cursor = self.db.execute(
                    "INSERT INTO chunks (chunk_id, doc_id, ordinal, start, end, prefix, "
                    "heading_path, page, page_end, location, tokens, text_hash, vector_space, "
                    "embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (chunk.chunk_id, doc.doc_id, chunk.ordinal, chunk.start, chunk.end,
                     chunk.prefix, json.dumps(chunk.heading_path, ensure_ascii=False),
                     chunk.page, chunk.page_end, chunk.location, chunk.tokens,
                     chunk.text_hash, chunk.vector_space,
                     pack_vector(chunk.embedding) if chunk.embedding is not None else None))
                self.db.execute("INSERT INTO chunk_fts (rowid, heading, body, path) "
                                "VALUES (?, ?, ?, ?)",
                                (cursor.lastrowid, chunk.fts_heading, chunk.fts_body,
                                 chunk.fts_path))

    def set_content_tag(self, doc_id: str, content_tag: str | None, size: int,
                        modified_ns: int) -> None:
        """An object whose tag changed and whose bytes did not."""
        with self.db:
            self.db.execute("UPDATE documents SET content_tag = ?, size = ?, modified_ns = ? "
                            "WHERE doc_id = ?", (content_tag, size, modified_ns, doc_id))

    def move_document(self, doc_id: str, parent_key: str, name: str, path: str,
                      fts_path: str) -> None:
        """An object that was renamed or moved. Its chunks and vectors stay; only the path
        in the keyword index is replaced, which takes writing those rows again whole."""
        with self.db:
            self.db.execute("UPDATE documents SET parent_key = ?, name = ?, path = ? "
                            "WHERE doc_id = ?", (parent_key, name, path, doc_id))
            rows = self.db.execute(
                "SELECT c.id, c.prefix, c.heading_path, "
                "substr(ct.text, c.start + 1, c.end - c.start) AS text "
                "FROM chunks c JOIN documents d ON d.doc_id = c.doc_id "
                "JOIN contents ct ON ct.content_hash = d.content_hash "
                "AND ct.file_type = d.file_type WHERE c.doc_id = ?", (doc_id,)).fetchall()
            for row in rows:
                heading, body = fts_texts(json.loads(row["heading_path"]), row["prefix"],
                                          row["text"])
                self.db.execute("DELETE FROM chunk_fts WHERE rowid = ?", (row["id"],))
                self.db.execute("INSERT INTO chunk_fts (rowid, heading, body, path) "
                                "VALUES (?, ?, ?, ?)", (row["id"], heading, body, fts_path))

    def delete_documents(self, doc_ids: Iterable[str]) -> int:
        count = 0
        with self.db:
            for doc_id in doc_ids:
                self._delete_chunks(doc_id)
                count += self.db.execute("DELETE FROM documents WHERE doc_id = ?",
                                         (doc_id,)).rowcount
        return count

    def delete_source(self, source_id: str) -> int:
        """Remove everything the index holds of a source; the number of its documents."""
        self.delete_attributes(source_id)
        doc_ids = [row[0] for row in self.db.execute(
            "SELECT doc_id FROM documents WHERE source_id = ?", (source_id,))]
        count = self.delete_documents(doc_ids)
        with self.db:
            self.db.execute("DELETE FROM source_state WHERE source_id = ?", (source_id,))
            self.db.execute("DELETE FROM folders WHERE source_id = ?", (source_id,))
        return count

    # --- the state of a source -----------------------------------------------------

    def source_state(self, source_id: str) -> SourceState | None:
        row = self.db.execute("SELECT * FROM source_state WHERE source_id = ?",
                              (source_id,)).fetchone()
        return None if row is None else SourceState(**dict(row))

    def source_states(self) -> dict[str, SourceState]:
        return {row["source_id"]: SourceState(**dict(row))
                for row in self.db.execute("SELECT * FROM source_state")}

    def note_source(self, source_id: str, dialect: str, root_kind: str) -> None:
        """Record what a source is, when a sync opens it. Its token is kept; a source
        seen for the first time starts at `0`."""
        with self.db:
            self.db.execute(
                "INSERT INTO source_state (source_id, dialect, root_kind, delta_token, "
                "settings_digest, synced_at) VALUES (?, ?, ?, '0', '', '') "
                "ON CONFLICT (source_id) DO UPDATE SET dialect = excluded.dialect, "
                "root_kind = excluded.root_kind", (source_id, dialect, root_kind))

    def folders(self, source_id: str) -> dict[str, tuple[str, str]]:
        """The folder tree of a source: folder key to (parent's key, name)."""
        return {row[0]: (row[1], row[2]) for row in self.db.execute(
            "SELECT folder_key, parent_key, name FROM folders WHERE source_id = ?",
            (source_id,))}

    def finish_source(self, state: SourceState, deleted: Iterable[str],
                      folders: dict[str, tuple[str, str]] | None = None) -> int:
        """End a source's sync: remove the documents with the keys `deleted`, replace the
        folder tree by `folders` unless it is None, and store the source's state, in one
        transaction, so the stored token never covers a change the index does not hold.
        Returns the number of documents removed."""
        count = 0
        with self.db:
            for key in deleted:
                row = self.db.execute("SELECT doc_id FROM documents WHERE source_id = ? "
                                      "AND object_key = ?", (state.source_id, key)).fetchone()
                if row is None:
                    continue
                self._delete_chunks(row[0])
                self.db.execute("DELETE FROM documents WHERE doc_id = ?", (row[0],))
                count += 1
            if folders is not None:
                self.db.execute("DELETE FROM folders WHERE source_id = ?", (state.source_id,))
                self.db.executemany(
                    "INSERT INTO folders (source_id, folder_key, parent_key, name) "
                    "VALUES (?, ?, ?, ?)",
                    ((state.source_id, key, *row) for key, row in folders.items()))
            self.db.execute(
                "INSERT INTO source_state (source_id, dialect, root_kind, delta_token, "
                "settings_digest, synced_at) VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (source_id) DO UPDATE SET dialect = excluded.dialect, "
                "root_kind = excluded.root_kind, delta_token = excluded.delta_token, "
                "settings_digest = excluded.settings_digest, synced_at = excluded.synced_at",
                (state.source_id, state.dialect, state.root_kind, state.delta_token,
                 state.settings_digest, state.synced_at))
        return count

    # --- attributes --------------------------------------------

    def replace_attributes(self, source_id: str, rows: Sequence[tuple[str, str]],
                           schema: str, keys: Sequence[str], digest: str,
                           applied_at: str) -> None:
        """Replace a source's attributes and advance the generation, in one transaction:
        readers see the old set or the new one, never a mix."""
        with self.db:
            self.db.execute("DELETE FROM attribute_rows WHERE source_id = ?", (source_id,))
            self.db.execute("DELETE FROM attribute_sets WHERE source_id = ?", (source_id,))
            self.db.executemany(
                "INSERT INTO attribute_rows (source_id, path, attributes) VALUES (?, ?, ?)",
                ((source_id, path, attributes) for path, attributes in rows))
            self.db.execute(
                "INSERT INTO attribute_sets (source_id, schema, keys, rows, digest, applied_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (source_id, schema, json.dumps(list(keys), ensure_ascii=False), len(rows),
                 digest, applied_at))
            self.set_meta("generation", str(self.generation() + 1))

    def delete_attributes(self, source_id: str) -> bool:
        """Remove a source's attributes; whether it had any. Advances the generation when
        something was removed."""
        with self.db:
            self.db.execute("DELETE FROM attribute_rows WHERE source_id = ?", (source_id,))
            removed = self.db.execute("DELETE FROM attribute_sets WHERE source_id = ?",
                                      (source_id,)).rowcount
            if removed:
                self.set_meta("generation", str(self.generation() + 1))
        return bool(removed)

    def attribute_sets(self) -> dict[str, AttributeSet]:
        return {row["source_id"]: AttributeSet(
                    source_id=row["source_id"], schema=json.loads(row["schema"]),
                    keys=json.loads(row["keys"]), rows=row["rows"], digest=row["digest"],
                    applied_at=row["applied_at"])
                for row in self.db.execute("SELECT * FROM attribute_sets ORDER BY source_id")}

    def attributes(self, keys: Iterable[tuple[str, str]]) -> dict[tuple[str, str], dict[str, Any]]:
        """Attributes by `(source_id, NFC path)`; documents without a row are absent."""
        wanted = list(set(keys))
        if not wanted:
            return {}
        found: dict[tuple[str, str], dict[str, Any]] = {}
        for i in range(0, len(wanted), 400):
            batch = wanted[i:i + 400]
            where = " OR ".join("(source_id = ? AND path = ?)" for _ in batch)
            args = [part for key in batch for part in key]
            for row in self.db.execute(
                    f"SELECT source_id, path, attributes FROM attribute_rows WHERE {where}",
                    args):
                found[(row["source_id"], row["path"])] = json.loads(row["attributes"])
        return found

    def collect_garbage(self) -> None:
        with self.db:
            self.db.execute("DELETE FROM contents WHERE NOT EXISTS (SELECT 1 FROM documents d "
                            "WHERE d.content_hash = contents.content_hash "
                            "AND d.file_type = contents.file_type)")

    def optimize(self) -> None:
        """Merge FTS5's index segments after a large sync: faster queries, same results."""
        with self.db:
            self.db.execute("INSERT INTO chunk_fts (chunk_fts) VALUES ('optimize')")

    # --- reading -------------------------------------------------------------------

    def stats(self) -> IndexStats:
        counts = {row["status"]: row["n"] for row in self.db.execute(
            "SELECT status, COUNT(*) AS n FROM documents GROUP BY status")}
        # Not COUNT(embedding): that reads every vector blob, gigabytes for a large index.
        chunks = self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()
        last = self.db.execute("SELECT MAX(indexed_at) FROM documents").fetchone()[0]
        dimensions = self.meta("dimensions")
        return IndexStats(
            documents=sum(counts.values()), ok=counts.get("ok", 0),
            skipped=counts.get("skipped", 0), failed=counts.get("failed", 0),
            chunks=chunks[0], vector_space=self.meta("vector_space"),
            dimensions=int(dimensions) if dimensions else None, last_indexed_at=last)

    def document_text(self, content_hash: str, file_type: str) -> str | None:
        row = self.db.execute("SELECT text FROM contents WHERE content_hash = ? "
                              "AND file_type = ?", (content_hash, file_type)).fetchone()
        return None if row is None else str(row["text"])
