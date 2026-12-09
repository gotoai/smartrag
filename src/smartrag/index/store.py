"""The SQLite index of one kb: `<kb>/index.db`.

One file, WAL mode, one writer (the sync, under the kb lock), any number of readers.

| Table | Holds |
|---|---|
| `meta` | schema version; the vector space every vector belongs to, with the provider and model that filled it |
| `documents` | one row per file seen: ok, skipped or failed, with the reason; skipped and failed files are not retried until they change |
| `contents` | each distinct extracted text once, keyed by the file's hash and the pipeline version that read it (identical files share it; a new extractor gets its own) |
| `chunks` | spans of a document's text, their heading path and location, and their vector |
| `chunk_fts` | FTS5, contentless, over bigram-split text: BM25 for the keyword side |
| `attribute_sets` | per source, the schema of its attributes (as applied: undeclared keys added as strings, clashing names escaped), their keys, row count and a digest |
| `attribute_rows` | per source, each document's attributes, keyed by the NFC-normalised path; joined to documents when results are built |

Vectors are float32 BLOBs. A chunk whose embedded text is unchanged keeps its vector
across re-syncs (`vectors_for`), so editing one paragraph re-embeds one or two chunks.
Chunks are keyed on the vector space, not on the model profile: moving
to another profile in the same space keeps every vector.

Schema 2 replaced the profile with the vector space. An index of schema 1 is
not migrated: `kb reindex --rebuild` builds a new one beside it. The attribute tables
replaced two earlier ones in place, without a schema change: the first write drops those,
and the next sync fills the new ones from the sources' attributes folders.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
from array import array
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from smartrag.errors import ConfigError

INDEX_SCHEMA_VERSION = 2

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    doc_id           TEXT PRIMARY KEY,
    source_id        TEXT NOT NULL,
    rel_path         TEXT NOT NULL,
    uri              TEXT NOT NULL,
    file_type        TEXT NOT NULL,
    size             INTEGER NOT NULL,
    mtime_ns         INTEGER NOT NULL,
    content_hash     TEXT,
    pipeline_version TEXT NOT NULL,
    status           TEXT NOT NULL CHECK (status IN ('ok', 'skipped', 'failed')),
    reason           TEXT,
    title            TEXT,
    pages            INTEGER,
    chunk_count      INTEGER NOT NULL DEFAULT 0,
    indexed_at       TEXT NOT NULL,
    origin_path      TEXT,
    UNIQUE (source_id, rel_path)
);
CREATE TABLE IF NOT EXISTS contents (
    content_hash TEXT PRIMARY KEY,
    text         TEXT NOT NULL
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
    rel_path: str
    uri: str
    file_type: str
    size: int
    mtime_ns: int
    content_hash: str | None
    pipeline_version: str
    status: str
    reason: str | None
    title: str | None
    pages: int | None
    chunk_count: int
    indexed_at: str
    origin_path: str | None = None
    """For a file ingested into the sink: where it was copied from."""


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


#: Columns added after an index may already exist: added in place on the next write.
_ADDED_COLUMNS = {"documents": [("origin_path", "TEXT")]}


#: Tables an earlier smartrag created and this one no longer reads: dropped on a write.
_DROPPED_TABLES = ("manifest_rows", "manifests")


def _add_missing_columns(connection: sqlite3.Connection) -> None:
    for table, columns in _ADDED_COLUMNS.items():
        present = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
        for name, kind in columns:
            if name not in present:
                connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")
    for table in _DROPPED_TABLES:
        connection.execute(f"DROP TABLE IF EXISTS {table}")
    connection.commit()


def _check_schema(connection: sqlite3.Connection, path: Path) -> None:
    """Refuse an index of another schema, with what to do about it."""
    if connection.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND "
                          "name = 'meta'").fetchone() is None:
        return  # a new database
    row = connection.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
    if row is None or int(row[0]) == INDEX_SCHEMA_VERSION:
        return
    connection.close()
    if int(row[0]) < INDEX_SCHEMA_VERSION:
        raise ConfigError(f"{path} was built by an older smartrag (index schema {row[0]}); "
                          "rebuild it with `smartrag run kb reindex --kb <id> --rebuild`",
                          {"schema": int(row[0])})
    raise ConfigError(f"{path} has index schema {row[0]}; this smartrag reads "
                      f"{INDEX_SCHEMA_VERSION}", {"schema": int(row[0])})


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
             any_schema: bool = False) -> SqliteIndex:
        """`any_schema` (read-only) opens an index of an older schema, as a rebuild does to
        lend its vectors; anything else refuses it."""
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
        if not any_schema:
            _check_schema(connection, path)
        if not readonly:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(_SCHEMA)
            _add_missing_columns(connection)
            path.chmod(0o600)  # the index holds the full extracted text of the documents
            index = cls(connection, path)
            if index.meta("schema_version") is None:
                index.set_meta("schema_version", str(INDEX_SCHEMA_VERSION))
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

    def has_table(self, table: str) -> bool:
        """False for a table added after this index was last opened for writing: a
        read-only connection cannot create it, and the next write does."""
        return self.db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND "
                               "name = ?", (table,)).fetchone() is not None

    def has_column(self, table: str, column: str) -> bool:
        return any(row[1] == column for row in self.db.execute(f"PRAGMA table_info({table})"))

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
        sql = "SELECT * FROM documents"
        args: tuple[str, ...] = ()
        if source_id is not None:
            sql += " WHERE source_id = ?"
            args = (source_id,)
        return {(row["source_id"], row["rel_path"]): DocumentRow(**dict(row))
                for row in self.db.execute(sql, args)}

    def document_counts(self) -> dict[str, int]:
        """Documents per source id, for the sources that have any."""
        return {row[0]: row[1] for row in self.db.execute(
            "SELECT source_id, COUNT(*) FROM documents GROUP BY source_id")}

    def source_ids(self) -> set[str]:
        return {row[0] for row in self.db.execute("SELECT DISTINCT source_id FROM documents")}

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
                self.db.execute("INSERT OR IGNORE INTO contents (content_hash, text) "
                                "VALUES (?, ?)", (doc.content_hash, text))
            self.db.execute(
                "INSERT INTO documents (doc_id, source_id, rel_path, uri, file_type, size, "
                "mtime_ns, content_hash, pipeline_version, status, reason, title, pages, "
                "chunk_count, indexed_at, origin_path) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (doc_id) DO UPDATE SET uri = excluded.uri, "
                "file_type = excluded.file_type, size = excluded.size, "
                "mtime_ns = excluded.mtime_ns, content_hash = excluded.content_hash, "
                "pipeline_version = excluded.pipeline_version, status = excluded.status, "
                "reason = excluded.reason, title = excluded.title, pages = excluded.pages, "
                "chunk_count = excluded.chunk_count, indexed_at = excluded.indexed_at, "
                "origin_path = excluded.origin_path",
                (doc.doc_id, doc.source_id, doc.rel_path, doc.uri, doc.file_type, doc.size,
                 doc.mtime_ns, doc.content_hash, doc.pipeline_version, doc.status, doc.reason,
                 doc.title, doc.pages, len(chunks), doc.indexed_at, doc.origin_path))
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

    def touch_document(self, doc_id: str, size: int, mtime_ns: int) -> None:
        """A file whose bytes did not change (only its timestamp did)."""
        with self.db:
            self.db.execute("UPDATE documents SET size = ?, mtime_ns = ? WHERE doc_id = ?",
                            (size, mtime_ns, doc_id))

    def delete_documents(self, doc_ids: Iterable[str]) -> int:
        count = 0
        with self.db:
            for doc_id in doc_ids:
                self._delete_chunks(doc_id)
                count += self.db.execute("DELETE FROM documents WHERE doc_id = ?",
                                         (doc_id,)).rowcount
        return count

    def delete_source(self, source_id: str) -> int:
        """Remove a source's documents and its attributes."""
        self.delete_attributes(source_id)
        return self.delete_documents(row.doc_id for row in self.documents(source_id).values())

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
        if not self.has_table("attribute_sets"):
            return False
        with self.db:
            self.db.execute("DELETE FROM attribute_rows WHERE source_id = ?", (source_id,))
            removed = self.db.execute("DELETE FROM attribute_sets WHERE source_id = ?",
                                      (source_id,)).rowcount
            if removed:
                self.set_meta("generation", str(self.generation() + 1))
        return bool(removed)

    def attribute_sets(self) -> dict[str, AttributeSet]:
        if not self.has_table("attribute_sets"):
            return {}
        return {row["source_id"]: AttributeSet(
                    source_id=row["source_id"], schema=json.loads(row["schema"]),
                    keys=json.loads(row["keys"]), rows=row["rows"], digest=row["digest"],
                    applied_at=row["applied_at"])
                for row in self.db.execute("SELECT * FROM attribute_sets ORDER BY source_id")}

    def attributes(self, keys: Iterable[tuple[str, str]]) -> dict[tuple[str, str], dict[str, Any]]:
        """Attributes by `(source_id, NFC path)`; documents without a row are absent."""
        wanted = list(set(keys))
        if not wanted or not self.has_table("attribute_rows"):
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
            self.db.execute("DELETE FROM contents WHERE content_hash NOT IN "
                            "(SELECT content_hash FROM documents WHERE content_hash IS NOT NULL)")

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

    def document_text(self, content_hash: str) -> str | None:
        row = self.db.execute("SELECT text FROM contents WHERE content_hash = ?",
                              (content_hash,)).fetchone()
        return None if row is None else str(row["text"])
