"""`kb sync`: bring a kb's index in line with its sources.

For each source:

1. **Open** its storage. A source that cannot be opened, such as a folder that is not
   mounted, is reported and left as it is: none of its documents is removed. The other
   sources are synced, and the run ends with an error.
2. **Ask for the delta** (`list_delta`): the objects that are new, modified or deleted
   since the last sync. The call is given the token that sync stored, and the keys and
   content tags the index holds, from which a storage without a change log of its own
   computes the delta. Every source's delta is taken in before any document is
   processed, so the run can say how much work it has.
   Then read each source's **attributes** folder (`.attributes/`, in the
   source folder) and replace its attributes if they changed, before any document is
   written, so no document appears without them (`smartrag.core.kb.attributes`).
3. **Decide for each object** from the index's own record of its key; the kind the delta
   gives is only a hint:

   | The index has          | What happens                                              |
   |------------------------|-----------------------------------------------------------|
   | no such key            | read, extract, chunk, embed                               |
   | the key, same tag      | nothing, or the new name and path when it was renamed     |
   | the key, another tag   | read and hash; the same hash stores the new tag, another  |
   |                        | hash extracts and embeds the document again, in full      |

   A new file extension counts as a content change, since it chooses the extractor.
   A document, its text and its chunks are written **in one transaction**.
4. **Finish** the source: the documents the delta calls deleted are removed and the new
   token is stored, in one transaction, after everything else of the source is written.
   An interrupted run therefore keeps the old token and is given the same delta again.

A delta holds no deleted object after an incomplete listing: a folder that could not be
read removes nothing. A listing that is complete and empty removes every document of the
source.

**A storage that names objects by key** gives no paths, and reports a renamed, moved or
deleted folder on the folder alone. The index keeps the folder tree of such a source
(`smartrag.core.kb.tree`). Paths are derived from it, for the objects of the delta and for the
documents already stored, and the source's patterns are checked against them here. The
whole source is asked for again, with the token `0`, when the stored token cannot give
the answer: after the source's location or patterns changed, and after a folder's path
changed in a way that may bring in files that were left out before. An incomplete delta
never moves the token on.

Files that cannot be indexed are recorded too (`skipped`: unsupported type, no text layer;
`failed`: unreadable), with the reason, and are not retried until they change. A file over
the size limit (`smartrag.core.kb.limits`) is skipped too, and taken once the limit allows it. A file
whose extension names no extractor is indexed as plain text when its first 8 KiB are text.

**A storage that stops answering** in the middle of a source is asked again a few times.
When that does not help, the source stops there: its documents already done are kept, no
file is recorded as failed, and the old token stays, so the next sync takes up the rest.
The other sources go on, and the run ends with an error.

The index records the **pipeline version hash** it was built with: everything that shapes
a document's chunks. A sync adds only to an index of its own hash and refuses another.

`dry_run` lists, extracts and chunks — so it can report documents, chunks, estimated
tokens and problems — but calls no embedding endpoint and writes nothing.

With `embedding.parallelism` above 1, step 3's embedding requests go to worker
processes, up to that many at once, while this process goes on extracting the next files;
a document is written when all its requests are back, so documents finish out of listing
order. Everything else stays in this process, which alone touches the index.

`adapt_to_rate_limit` (on by default) waits out rate limits instead of stopping: requests
back off and are split when too big for a per-minute limit (`embedding.transport`), fewer
are kept in flight while the provider pushes back, and every wait is reported as a
`wait` progress event and counted in the report.

An interrupted sync loses at most the documents in progress; running it again resumes.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import tempfile
import time
from collections.abc import Callable, Iterable
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, TypeVar

from smartrag.core.errors import (
    ConfigError,
    EmbedderUnavailable,
    InvalidRequest,
    SmartRAGError,
)
from smartrag.core.kb.attributes import (
    FOLDER_NAME,
    attributes_dir,
    load_folder,
    normalize_path,
    sync_attributes,
)
from smartrag.core.kb.config import MAX_EMBEDDING_PARALLELISM, KbConfig, resolve_refs
from smartrag.core.kb.connect import OPEN_ERRORS, connect, location_text, problem_text
from smartrag.core.kb.home import INDEX_FILE, Home
from smartrag.core.kb.limits import MAX_SIZE_ENV, MB, read_limits
from smartrag.core.kb.lock import kb_lock
from smartrag.core.kb.models import SourceSync, SyncIssue, SyncReport
from smartrag.core.kb.runs import free_report_path, record_run
from smartrag.core.kb.sources import (
    SUPPORTED_EXTENSIONS,
    SyncTarget,
    listing_patterns,
    sync_targets,
    unsupported_reason,
    unsupported_type,
)
from smartrag.core.kb.tree import FolderTree, left_out
from smartrag.core.search.vectors import refresh_after_write
from smartrag.core.util.chunking import CHUNKER_VERSION, TOKEN_ESTIMATOR, Chunk, chunk_units
from smartrag.core.util.embedding.api import (
    Embedder,
    EmbeddingSpec,
    Tokens,
    embed_counted,
    open_embedder,
    resolve,
)
from smartrag.core.util.embedding.pool import EmbedPool
from smartrag.core.util.extract.sniff import NEVER_TEXT, SNIFF_BYTES, looks_binary
from smartrag.core.util.extract.tabular import ExtractError
from smartrag.core.util.extract.units import EXTRACTOR_VERSION, Extracted, extract
from smartrag.core.util.indexdb import LEXIFY_VERSION, SqliteIndex, lexify, version_mismatch
from smartrag.core.util.indexdb.store import (
    ChunkRow,
    DocumentRow,
    SourceState,
    StoredObject,
    fts_texts,
    unpack_vector,
)
from smartrag.core.util.storage import (
    START_TOKEN,
    Connection,
    DeltaEntry,
    Matcher,
    ObjectContent,
    ObjectEntry,
    SourceUnavailable,
    StorageError,
)

_T = TypeVar("_T")
Progress = Callable[[dict[str, Any]], None]
Gate = Callable[[], None]
"""Called between documents; returning lets the run go on. A caller pauses a run by not
returning yet; the time spent in it is recorded as `paused_ms`, not as work."""

_MAX_ISSUES_LISTED = 200
_PATH_SEPARATORS = re.compile(r"[/\\._\-]+")
_HASH_BLOCK = 1 << 20


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def _content_hash(content: ObjectContent) -> str:
    """The SHA-256 of an object's bytes."""
    digest = hashlib.sha256()
    while block := content.read(_HASH_BLOCK):
        digest.update(block)
    return digest.hexdigest()


def _copy(content: ObjectContent, path: Path, max_bytes: int) -> tuple[str | None, str]:
    """Copy an object's bytes to a local file, which the extractors need. Why a sync
    would not extract it, or None; and the SHA-256 of its bytes. Of an object that would
    not be extracted at most the start is read. Raises `_TooLarge` past `max_bytes`, for
    a storage that does not tell the size."""
    ext = path.suffix
    head = b""
    if ext not in SUPPORTED_EXTENSIONS:
        while ext not in NEVER_TEXT and len(head) < SNIFF_BYTES:
            block = content.read(SNIFF_BYTES - len(head))
            if not block:
                break
            head += block
        if ext in NEVER_TEXT or looks_binary(head):
            return unsupported_type(ext), ""
    digest = hashlib.sha256(head)
    copied = len(head)
    with open(path, "wb") as file:
        file.write(head)
        while block := content.read(_HASH_BLOCK):
            copied += len(block)
            if copied > max_bytes:
                raise _TooLarge
            digest.update(block)
            file.write(block)
    return None, digest.hexdigest()


def pipeline_version_hash(config: KbConfig) -> str:
    """A hash of everything that shapes a document's chunks. An index is built with one
    value of it. A check code, not a version: it has no order."""
    assert config.chunk is not None
    payload = {"extract": EXTRACTOR_VERSION, "tokens": TOKEN_ESTIMATOR,
               "lexify": LEXIFY_VERSION, "chunker": CHUNKER_VERSION,
               "chunk": config.chunk.model_dump()}
    return _sha256(json.dumps(payload, sort_keys=True))[:12]


def doc_id_for(source: str, object_key: str) -> str:
    return "d_" + _sha256(f"{source}\0{object_key}")[:20]


def _object_path(entry: ObjectEntry) -> str:
    """Where the object is, for people and for the keyword index. The plan has filled it
    in for a storage that gives no paths."""
    return entry.path if entry.path is not None else entry.name


def _suffix(name: str) -> str:
    return PurePosixPath(name).suffix.lower()


def _fts_path(path: str) -> str:
    return lexify(_PATH_SEPARATORS.sub(" ", path))


_TOO_LARGE = "larger than the limit of "
"""How the reason of a file skipped for its size starts; it finds them again."""


class _TooLarge(Exception):
    """An object turned out to be over the size limit while it was read."""


class _Relist(Exception):
    """The stored token cannot give the answer: ask again with the token `0`."""


class _Stored:
    """The keys and content tags the index holds of one source."""

    def __init__(self, store: SqliteIndex | None, source: str) -> None:
        self.store = store
        self.source = source

    def tags(self) -> Iterable[tuple[str, str]]:
        return self.store.stored_tags(self.source) if self.store is not None else ()


@dataclass
class _Plan:
    """One source's part of a run: its open storage and its delta, taken in whole."""

    target: SyncTarget
    info: SourceSync
    connection: Connection | None = None
    """None when the source could not be opened or listed: nothing of it changes."""
    work: list[ObjectEntry] = field(default_factory=list)
    """The objects to read, in the order of the delta: not in the index, or there with
    another tag."""
    moved: list[StoredObject] = field(default_factory=list)
    """The documents whose name or folder changed, as they are now."""
    deleted: list[str] = field(default_factory=list)
    """The keys of the documents to remove."""
    token: str = START_TOKEN
    settings_digest: str = ""
    folders: dict[str, tuple[str, str]] | None = None
    """The source's folder tree after this run. None when it did not change."""
    files: set[str] | None = None
    """The NFC paths of the source's files after this run, for its attributes. None when
    the delta was incomplete."""


@dataclass
class _Pending:
    """A document whose embedding requests are in flight."""

    document: DocumentRow
    text: str
    rows: list[ChunkRow]
    status: str
    embedded: int
    requests: int = 0
    tokens: Tokens = field(default_factory=Tokens)


def _may_bring_in(before: FolderTree, after: FolderTree, matcher: Matcher,
                  own_patterns: bool) -> bool:
    """Whether a folder has another path now and files in it may have been left out under
    the old one. The storage does not report those files. The built-in patterns name
    single folders and files, so with them alone only a folder that was itself left out
    matters; a source's own pattern can name any path."""
    if after.rows == before.rows:
        return False
    for key in before.rows:
        old, new = before.folder_path(key), after.folder_path(key)
        if (old is not None and new is not None and old != new
                and (own_patterns or matcher.excludes_path(old, folder=True))):
            return True
    return False


class _Run:
    def __init__(self, home: Home, config: KbConfig, store: SqliteIndex | None,
                 embedder: Embedder | None, report: SyncReport,
                 progress: Progress | None, *, donor: SqliteIndex | None = None,
                 gate: Gate | None = None) -> None:
        self.home = home
        self.gate = gate
        """Called after each document; it may block, a pause, whose time is not work."""
        self.config = config
        self.store = store
        self.embedder = embedder
        self.report = report
        self.progress = progress
        self.donor = donor
        """Another index whose vectors may be reused (a reindex's old index)."""
        self.space = report.vector_space
        self.limits = read_limits()
        self.timings = {"list": 0, "extract": 0, "embed": 0, "write": 0}
        self.pool: EmbedPool | None = None
        adapting = embedder is not None and report.adapt_to_rate_limit
        if embedder is not None and report.embedding_parallelism > 1:
            self.pool = EmbedPool(embedder, report.embedding_parallelism,
                                  on_wait=self._on_wait if adapting else None)
        elif adapting and hasattr(embedder, "on_wait"):
            embedder.on_wait = self._on_wait  # type: ignore[union-attr]
        self.dimensions: int | None = None
        """The length of the vectors returned so far."""
        self._done = 0
        self._total = 0
        self._written = Tokens()
        """The tokens of the document just written, for its `document` event."""

    # --- reporting -----------------------------------------------------------------

    def _emit(self, **event: Any) -> None:
        if self.progress is not None:
            self.progress(event)

    def _on_wait(self, seconds: float, kind: str) -> None:
        self.report.rate_limit_waits += 1
        self.report.rate_limit_wait_ms += int(seconds * 1000)
        self._emit(event="wait", seconds=seconds, kind=kind)

    def _issue(self, source: str, path: str, status: str, reason: str) -> None:
        self.report.issues_total += 1
        if len(self.report.issues) < _MAX_ISSUES_LISTED:
            self.report.issues.append(SyncIssue(source=source, path=path, status=status,  # type: ignore[arg-type]
                                                reason=reason))

    # --- one source: its delta ------------------------------------------------------

    def plan_target(self, target: SyncTarget) -> _Plan:
        """Open the source and take in its delta. A source that cannot be opened or
        listed gets a plan without a connection."""
        started = time.monotonic()
        plan = _Plan(target, SourceSync(
            source=target.source, root=location_text(target.config.location)
            if target.root is None else str(target.root)))
        self.report.sources.append(plan.info)
        try:
            plan.connection = connect(target.config)
            self._take_delta(plan, plan.connection)
        except OPEN_ERRORS as exc:
            if plan.connection is not None:
                plan.connection.close()
                plan.connection = None
            plan.work, plan.moved, plan.deleted, plan.files = [], [], [], None
            plan.info.complete = False
            plan.info.note = problem_text(exc)
            if self.report.operation == "sync":
                plan.info.note += "; nothing of this source was changed"
        self.timings["list"] += int((time.monotonic() - started) * 1000)
        self._emit(event="source", source=target.source, files=plan.info.files,
                   complete=plan.info.complete)
        return plan

    def _take_delta(self, plan: _Plan, connection: Connection) -> None:
        source, config = plan.target.source, plan.target.config
        include, exclude = listing_patterns(self.home, config, connection)
        location = {key: resolve_refs(value) for key, value in config.location.items()}
        digest = _sha256(json.dumps([config.dialect, location, include, exclude],
                                    sort_keys=True))[:16]
        state = self.store.source_state(source) if self.store is not None else None
        if self.store is not None and not self.report.dry_run:
            self.store.note_source(source, config.dialect, connection.root_kind)
        # A token says what changed under the settings it was given for, and no others.
        token = (state.delta_token if state is not None and state.settings_digest == digest
                 else START_TOKEN)
        try:
            complete = self._read_delta(plan, connection, token, include, exclude)
        except _Relist:
            complete = self._read_delta(plan, connection, START_TOKEN, include, exclude)
        if complete:
            plan.settings_digest = digest
        elif state is not None:  # the next sync asks from the same point again
            plan.token, plan.settings_digest = state.delta_token, state.settings_digest
        else:
            plan.token = START_TOKEN

    def _read_delta(self, plan: _Plan, connection: Connection, token: str,
                    include: list[str], exclude: list[str]) -> bool:
        """Take in the delta since `token` and sort its objects into the plan's work.
        Whether it was complete. Raises `_Relist` when `token` cannot give the answer."""
        source, config = plan.target.source, plan.target.config
        stored = self.store.stored_objects(source) if self.store is not None else {}
        before = FolderTree(connection.root_key,
                            self.store.folders(source) if self.store is not None else None)
        delta = connection.list_delta(token, _Stored(self.store, source),
                                      include=include, exclude=exclude)
        # The same object may appear more than once; its last entry counts.
        changes = {item.key: item for item in delta.entries()}
        outcome = delta.outcome
        relisted = outcome.listing is not None and outcome.complete
        tree = FolderTree(connection.root_key, None if relisted else before.rows)
        gone_folders = self._change_folders(tree, changes.values())
        matcher = Matcher(include, exclude)
        if (token != START_TOKEN and not relisted
                and _may_bring_in(before, tree, matcher, bool(config.include or config.exclude))):
            raise _Relist

        # Files skipped for their size that the limit allows by now.
        allowed = (self.store.skipped_documents(source, _TOO_LARGE, self.limits.max_bytes)
                   if self.store is not None and outcome.complete else {})
        work: list[ObjectEntry] = []
        moved: list[StoredObject] = []
        deleted = [key for key, item in changes.items()
                   if item.kind == "deleted" and key in stored]
        files: set[str] = set()
        for key, item in changes.items():
            entry = item.entry
            if item.kind == "deleted" or entry is None or entry.kind != "file":
                continue
            old = stored.get(key)
            if entry.path is None:
                path, missing = tree.locate(entry.parent_key, entry.name)
                if path is None and missing not in gone_folders:
                    if token != START_TOKEN:
                        raise _Relist
                    raise StorageError(f"the storage reported {entry.name!r} without the "
                                       "folder it is in")
                if path is None or left_out(matcher, path):
                    if old is not None:
                        deleted.append(key)
                    continue
                entry = dataclasses.replace(entry, path=path)
            path = _object_path(entry)
            files.add(normalize_path(path))
            if (old is None or key in allowed
                    or entry.content_tag is None or entry.content_tag != old.content_tag
                    or _suffix(entry.name) != _suffix(old.name)):
                work.append(entry)
                continue
            now = dataclasses.replace(old, parent_key=entry.parent_key or "",
                                      name=entry.name, path=path)
            if now != old:
                moved.append(now)
        # The documents the delta does not mention: their folders may have changed.
        for key, old in stored.items():
            if key in changes:
                continue
            path, elsewhere = old.path, False
            if tree.rows != before.rows:
                derived, missing = tree.locate(old.parent_key, old.name)
                if missing in gone_folders or (
                        derived is not None and derived != path and left_out(matcher, derived)):
                    deleted.append(key)
                    continue
                if derived is not None and derived != path:
                    path, elsewhere = derived, True
            files.add(normalize_path(path))
            if key in allowed:
                row = allowed[key]
                work.append(ObjectEntry(
                    key=key, parent_key=old.parent_key, name=old.name, kind="file", path=path,
                    size=row.size, modified_ns=row.modified_ns, content_tag=old.content_tag))
            elif elsewhere:
                moved.append(dataclasses.replace(old, path=path))

        tree.drop(gone_folders)
        plan.work, plan.moved, plan.deleted = work, moved, deleted
        plan.token = outcome.token
        plan.folders = tree.rows if tree.rows != before.rows else None
        plan.files = files if outcome.complete else None
        read_again = sum(entry.key in stored for entry in work)
        self.report.counts.unchanged += (len(stored) - len(deleted) - len(moved) - read_again
                                         - outcome.unseen)
        plan.info.files = len(stored) - len(deleted) - outcome.unseen + len(work) - read_again
        plan.info.complete = outcome.complete
        if outcome.unseen:
            plan.info.note = (f"the listing was incomplete; {outcome.unseen} documents not "
                              "seen were kept")
        elif not outcome.complete:
            listing = outcome.listing
            first = listing.errors[0] if listing is not None and listing.errors else None
            plan.info.note = "the listing was incomplete" + (
                f": {first.key} cannot be read ({first.reason})" if first else "")
        return outcome.complete

    @staticmethod
    def _change_folders(tree: FolderTree, changes: Iterable[DeltaEntry]) -> set[str]:
        """Bring the tree up to date; the keys of the deleted folders, which it no longer
        has."""
        gone: set[str] = set()
        for item in changes:
            if item.kind == "deleted":
                if tree.rows.pop(item.key, None) is not None:
                    gone.add(item.key)
            elif item.entry is not None and item.entry.kind == "folder":
                tree.put(item.key, item.entry.parent_key, item.entry.name)
        return gone

    def apply_attributes(self, plan: _Plan) -> None:
        connection, root = plan.connection, plan.target.root
        self.report.attributes.append(sync_attributes(
            self.store, plan.target.source,
            str(attributes_dir(root)) if root is not None else FOLDER_NAME,
            lambda: (self._retrying(lambda: load_folder(connection))
                     if connection is not None else None),
            plan.files if connection is not None else None, dry_run=self.report.dry_run))

    # --- one source: its documents -------------------------------------------------

    def sync_target(self, plan: _Plan) -> None:
        if plan.connection is None:
            return
        source = plan.target.source
        for document in plan.moved:
            self._move(document)
        stopped: SourceUnavailable | None = None
        self._done, self._total = 0, len(plan.work)
        for entry in plan.work:
            old = self.store.document(source, entry.key) if self.store is not None else None
            self._written = Tokens()
            try:
                result = self._object(plan.connection, source, entry, old)
            except SourceUnavailable as exc:
                stopped = exc
                break
            if result is not None:  # else its embedding requests are in flight
                self._document_done(source, _object_path(entry), *result, self._written)
        while self.pool is not None and self.pool.in_flight:
            self._collect(block=True)
        if stopped is not None:
            plan.info.note = (f"the storage stopped answering ({stopped}); "
                              f"{self._total - self._done} files are left for the next sync")
            self.report.error = self.report.error or f"source {source!r}: {plan.info.note}"
            return

        removed = len(plan.deleted)
        if self.store is not None and not self.report.dry_run:
            removed = self.store.finish_source(
                SourceState(source_id=source, dialect=plan.target.config.dialect,
                            root_kind=plan.connection.root_kind, delta_token=plan.token,
                            settings_digest=plan.settings_digest, synced_at=_now()),
                plan.deleted, plan.folders)
        plan.info.removed = removed
        self.report.counts.removed += removed

    def _move(self, document: StoredObject) -> None:
        """A document that is only somewhere else now. No vector changes: the embedded
        text does not hold the file's name or path."""
        if self.store is not None and not self.report.dry_run:
            self.store.move_document(document.doc_id, document.parent_key, document.name,
                                     document.path, _fts_path(document.path))
        self.report.counts.moved += 1

    def _document_done(self, source: str, path: str, status: str, chunks: int,
                       tokens: Tokens) -> None:
        """`tokens`: what embedding the document's new chunks used; `tokens_estimated` is
        the part of it Smart RAG estimated, for providers that give no count."""
        self._done += 1
        self._emit(event="document", source=source, path=path, status=status, chunks=chunks,
                   n=self._done, total=self._total, tokens=tokens.total,
                   tokens_estimated=tokens.estimated,
                   run_chunks_embedded=self.report.chunks_embedded,
                   run_tokens_estimated=self.report.tokens_estimated)
        if self.gate is not None:
            started = time.monotonic()
            self.gate()
            self.report.paused_ms += int((time.monotonic() - started) * 1000)

    def _object(self, connection: Connection, source: str, entry: ObjectEntry,
                old: DocumentRow | None) -> tuple[str, int] | None:
        """The object's status and chunk count, or None while its embedding requests are
        in flight."""
        return self._retrying(lambda: self._try_object(connection, source, entry, old))

    def _retrying(self, read: Callable[[], _T]) -> _T:
        """`read()`, tried again while the storage does not answer. Raises
        `SourceUnavailable` when that did not help."""
        left = self.limits.retries
        while True:
            try:
                return read()
            except SourceUnavailable:
                if not left:
                    raise
            left -= 1
            self.report.storage_retries += 1
            self._emit(event="wait", seconds=self.limits.retry_wait_seconds, kind="storage")
            time.sleep(self.limits.retry_wait_seconds)

    def _too_large(self, source: str, entry: ObjectEntry) -> tuple[str, int]:
        size = f"{(entry.size or 0) / MB:,.1f} MB"
        reason = f"{_TOO_LARGE}{self.limits.max_size_mb} MB ({MAX_SIZE_ENV}): {size}"
        return self._record(source, entry, None, "skipped", reason), 0

    def _try_object(self, connection: Connection, source: str, entry: ObjectEntry,
                    old: DocumentRow | None) -> tuple[str, int] | None:
        ext, max_bytes = _suffix(entry.name), self.limits.max_bytes
        if ext not in NEVER_TEXT and (entry.size or 0) > max_bytes:
            return self._too_large(source, entry)
        try:
            content = connection.read_object(entry.key)
        except SourceUnavailable:
            raise
        except StorageError as exc:
            return self._record(source, entry, None, "failed", f"cannot read: {exc}"), 0
        # The extractors take a file: the object's own, or a copy of its bytes.
        scratch = (tempfile.TemporaryDirectory(prefix="smartrag-")
                   if content.local_path is None else nullcontext(""))
        with content, scratch as folder:
            entry = self._as_read(connection, entry, content)
            if ext not in NEVER_TEXT and (entry.size or 0) > max_bytes:
                return self._too_large(source, entry)  # it grew since the listing
            try:
                # A file whose extension names no extractor is sniffed before it is read,
                # so a large binary costs one small read, not a whole one.
                if content.local_path is not None:
                    path = content.local_path
                    unsupported = unsupported_reason(path)
                    content_hash = "" if unsupported else _content_hash(content)
                else:
                    path = Path(folder) / f"object{ext}"
                    unsupported, content_hash = _copy(content, path, max_bytes)
            except _TooLarge:
                # The size is not known, only that it is over the limit.
                return self._too_large(source, dataclasses.replace(entry, size=max_bytes + 1))
            except SourceUnavailable:
                raise
            except (OSError, StorageError) as exc:
                self._check_storage(connection, entry)
                reason = f"cannot read: {getattr(exc, 'strerror', None) or exc}"
                return self._record(source, entry, None, "failed", reason), 0
            content.close()  # extracting and embedding can take long
            if unsupported:
                return self._record(source, entry, None, "skipped", unsupported), 0
            return self._read(connection, source, entry, old, content_hash, path)

    @staticmethod
    def _check_storage(connection: Connection, entry: ObjectEntry) -> None:
        """After a read broke off: raise `SourceUnavailable` if it was the storage that
        went away and not a problem of this object."""
        try:
            connection.get_object_attributes(entry.key)
        except SourceUnavailable:
            raise
        except StorageError:
            pass

    def _read(self, connection: Connection, source: str, entry: ObjectEntry,
              old: DocumentRow | None, content_hash: str, path: Path) -> tuple[str, int] | None:
        """Extract and index the object's bytes, a local file at `path`, unless they are
        the ones the index has."""
        ext = _suffix(entry.name)
        if (old is not None and old.content_hash == content_hash
                and old.file_type == ext.lstrip(".")):
            if self.store is not None and not self.report.dry_run:
                self.store.set_content_tag(old.doc_id, entry.content_tag, entry.size or 0,
                                           entry.modified_ns or 0)
            now = StoredObject(old.doc_id, entry.parent_key or "", entry.name,
                               _object_path(entry), None)
            if (now.parent_key, now.name, now.path) != (old.parent_key, old.name, old.path):
                self._move(now)
                return "moved", old.chunk_count
            self.report.counts.unchanged += 1
            return "unchanged", old.chunk_count

        started = time.monotonic()
        try:
            extracted = extract(path)
        except ImportError as exc:
            # A missing library is a broken installation, not a bad file: stop, rather than
            # record every file as failed (and never retry them).
            raise ConfigError(f"a library needed to read {ext} files is missing "
                              f"({exc.name or exc}); reinstall smartrag with its "
                              "dependencies", {"module": exc.name}) from exc
        except ExtractError as exc:
            self._check_storage(connection, entry)  # the file may be read in place
            reason = exc.message.replace(path.name, entry.name)  # a copy has its own name
            return self._record(source, entry, content_hash, "failed", reason), 0
        except SmartRAGError as exc:
            reason = exc.message.replace(path.name, entry.name)  # a copy has its own name
            return self._record(source, entry, content_hash, "skipped", reason), 0
        except Exception as exc:  # noqa: BLE001 - an extractor bug must not end the whole sync
            self._check_storage(connection, entry)
            reason = f"extraction error: {type(exc).__name__}: {exc}"
            return self._record(source, entry, content_hash, "failed", reason), 0
        finally:
            self.timings["extract"] += int((time.monotonic() - started) * 1000)
        if not extracted.has_text:
            reason = ("no extractable text (a scanned PDF needs OCR, which v1 does not do)"
                      if ext == ".pdf" else "no extractable text")
            return self._record(source, entry, content_hash, "skipped", reason), 0
        return self._index(source, entry, old, content_hash, extracted)

    @staticmethod
    def _as_read(connection: Connection, entry: ObjectEntry,
                 content: ObjectContent) -> ObjectEntry:
        """The object as it was when its content was opened. An object can change
        between the listing and the read; the tag stored is the one of the bytes read."""
        tag = content.content_tag
        if tag is None or tag == entry.content_tag:
            return entry
        try:
            fresh = connection.get_object_attributes(entry.key)
        except StorageError:
            fresh = entry
        return dataclasses.replace(entry, size=fresh.size, modified_ns=fresh.modified_ns,
                                   content_tag=tag)

    def _record(self, source: str, entry: ObjectEntry, content_hash: str | None,
                status: str, reason: str) -> str:
        """An object that cannot be indexed: remember it with its reason."""
        if status == "skipped":
            self.report.counts.skipped += 1
        else:
            self.report.counts.failed += 1
        self._issue(source, _object_path(entry), status, reason)
        if self.store is not None and not self.report.dry_run:
            self.store.write_document(
                self._row(source, entry, content_hash, status, reason, None, None), None, [])
        return status

    def _row(self, source: str, entry: ObjectEntry, content_hash: str | None,
             status: str, reason: str | None, title: str | None,
             pages: int | None) -> DocumentRow:
        return DocumentRow(
            doc_id=doc_id_for(source, entry.key), source_id=source, object_key=entry.key,
            parent_key=entry.parent_key or "", name=entry.name, path=_object_path(entry),
            file_type=_suffix(entry.name).lstrip("."),
            content_tag=entry.content_tag, size=entry.size or 0,
            modified_ns=entry.modified_ns or 0, content_hash=content_hash, status=status,
            reason=reason, title=title, pages=pages, chunk_count=0, indexed_at=_now())

    def _index(self, source: str, entry: ObjectEntry, old: DocumentRow | None,
               content_hash: str, extracted: Extracted) -> tuple[str, int] | None:
        assert self.config.chunk is not None
        text, chunks = chunk_units(extracted.units, self.config.chunk)
        doc_id = doc_id_for(source, entry.key)
        rows = self._chunk_rows(doc_id, _object_path(entry), chunks)
        started = time.monotonic()
        known: dict[str, bytes] = {}
        if self.donor is not None:
            known = self.donor.vectors_for((r.text_hash for r in rows), self.space)
        dry_run = self.report.dry_run or self.store is None
        self.report.tokens_estimated += sum(
            chunk.tokens for chunk, row in zip(chunks, rows)
            if not dry_run or row.text_hash not in known)
        status = "updated" if old is not None else "added"
        document = self._row(source, entry, content_hash, "ok", None, extracted.title,
                             extracted.pages)
        if dry_run:
            self._count(status, len(rows))
            self.report.chunks_reused += sum(row.text_hash in known for row in rows)
            return status, len(rows)

        needed = [r for r in rows if r.text_hash not in known]
        for row in rows:
            if row.text_hash in known:
                row.embedding = unpack_vector(known[row.text_hash])
        if needed:
            texts = {r.text_hash: e for r, e in zip(rows, (c.embed_text() for c in chunks))}
            needed_texts = [texts[r.text_hash] for r in needed]
            if self.pool is not None:
                self.timings["embed"] += int((time.monotonic() - started) * 1000)
                self._submit(_Pending(document, text, rows, status, len(needed)),
                             needed, needed_texts)
                return None
            assert self.embedder is not None
            try:
                vectors, tokens = embed_counted(self.embedder, needed_texts, "document")
            finally:  # a failed request's time counts too
                self.timings["embed"] += int((time.monotonic() - started) * 1000)
            self._take(needed, vectors)
        else:
            self.timings["embed"] += int((time.monotonic() - started) * 1000)
            tokens = Tokens()
        self._write(_Pending(document, text, rows, status, len(needed), tokens=tokens))
        return status, len(rows)

    def _write(self, pending: _Pending) -> None:
        assert self.store is not None
        started = time.monotonic()
        self.store.write_document(pending.document, pending.text, pending.rows)
        self.timings["write"] += int((time.monotonic() - started) * 1000)
        self._count(pending.status, len(pending.rows))
        self.report.chunks_embedded += pending.embedded
        self.report.chunks_reused += len(pending.rows) - pending.embedded
        self.report.tokens_embedded += pending.tokens.total
        self.report.tokens_embedded_estimated += pending.tokens.estimated
        self._written = pending.tokens

    def _count(self, status: str, chunks: int) -> None:
        if status == "updated":
            self.report.counts.updated += 1
        else:
            self.report.counts.added += 1
        self.report.chunks_written += chunks

    # --- embedding in worker processes --------------------------------------

    def _submit(self, pending: _Pending, needed: list[ChunkRow], texts: list[str]) -> None:
        """Send the document's chunks as requests of `batch_size` texts, waiting whenever
        `parallelism` requests are already in flight."""
        assert self.pool is not None and self.config.embedding is not None
        size = self.config.embedding.batch_size
        starts = range(0, len(needed), size)
        pending.requests = len(starts)  # all of them, before any can come back
        for start in starts:
            while self.pool.in_flight >= self.pool.limit:
                self._collect(block=True)
            self.pool.submit(texts[start:start + size], (pending, needed[start:start + size]))
        self._collect(block=False)

    def _collect(self, *, block: bool) -> None:
        """Take in the requests that have come back, and write each document whose
        requests are all back."""
        assert self.pool is not None
        try:
            finished = self.pool.wait(block=block)
        except EmbedderUnavailable as exc:  # a failed request's time counts too
            self.timings["embed"] += int(exc.details.get("took_ms", 0))
            raise
        for (pending, rows), vectors, tokens, took_ms in finished:
            self.timings["embed"] += took_ms
            self._take(rows, vectors)
            pending.tokens += tokens
            pending.requests -= 1
            if not pending.requests:
                self._write(pending)
                self._document_done(pending.document.source_id, pending.document.path,
                                    pending.status, len(pending.rows), pending.tokens)

    def _take(self, rows: list[ChunkRow], vectors: list[list[float]]) -> None:
        """Give each row its vector, after checking they all have one length."""
        if len(vectors) != len(rows):
            raise EmbedderUnavailable(f"embedding endpoint returned {len(vectors)} "
                                      f"vectors for {len(rows)} inputs")
        for row, vector in zip(rows, vectors):
            if self.dimensions is None:
                self.dimensions = len(vector)
            elif len(vector) != self.dimensions:
                raise EmbedderUnavailable(f"embedding endpoint returned {len(vector)} "
                                          f"dimensions, expected {self.dimensions}")
            row.embedding = vector

    def _chunk_rows(self, doc_id: str, searchable_path: str,
                    chunks: list[Chunk]) -> list[ChunkRow]:
        """`searchable_path` is the document's path: folder names carry the user's own
        taxonomy."""
        rows: list[ChunkRow] = []
        occurrences: dict[str, int] = {}
        path_text = _fts_path(searchable_path)
        for chunk in chunks:
            embed_text = chunk.embed_text()
            text_hash = _sha256(f"{self.space}\0{embed_text}")[:32]
            seen = occurrences.get(text_hash, 0)
            occurrences[text_hash] = seen + 1
            chunk_id = f"{doc_id}:{text_hash[:16]}" + (f"-{seen}" if seen else "")
            heading, body = fts_texts(chunk.heading_path, chunk.prefix, chunk.text)
            rows.append(ChunkRow(
                chunk_id=chunk_id, ordinal=chunk.ordinal, start=chunk.start, end=chunk.end,
                prefix=chunk.prefix, heading_path=chunk.heading_path, page=chunk.page,
                page_end=chunk.page_end, location=chunk.location, tokens=chunk.tokens,
                text_hash=text_hash, vector_space=self.space, embedding=None,
                fts_heading=heading, fts_body=body,
                fts_path=path_text))
        return rows

    # --- documents of sources no longer configured ---------------------------------

    def sweep_removed_sources(self, configured: set[str]) -> None:
        if self.store is None:
            return
        documents = self.store.document_counts()
        for source in sorted((self.store.source_ids() | set(self.store.attribute_sets()))
                             - configured):
            removed = documents.get(source, 0)
            if not self.report.dry_run:
                self.store.delete_source(source)
            self.report.sources.append(SourceSync(
                source=source, root="", files=0, removed=removed,
                note="no longer a source of this kb; its documents were removed"))
            self.report.counts.removed += removed


def sync_kb(home: Home, kb_id: str, *, source: str | None = None, dry_run: bool = False,
            embedder: Embedder | None = None, progress: Progress | None = None,
            embedding_parallelism: int | None = None,
            adapt_to_rate_limit: bool = True, gate: Gate | None = None) -> SyncReport:
    """Sync a kb. `embedding_parallelism` overrides the config's `embedding.parallelism`
    for this run. `adapt_to_rate_limit` waits out rate limits instead of stopping the
    run. `gate` is called between documents and may block to pause the run (`Gate`)."""
    config, targets, report = _prepare(home, kb_id, source, dry_run, "sync",
                                       embedding_parallelism, adapt_to_rate_limit)
    kb_dir = home.kb_dir(kb_id)
    index_path = kb_dir / INDEX_FILE
    started = time.monotonic()
    if dry_run:
        store = SqliteIndex.open(index_path, readonly=True) if index_path.is_file() else None
        try:
            if store is not None:
                _check_pipeline(store, report)
            _execute(_Run(home, config, store, None, report, progress), targets, source)
        finally:
            if store is not None:
                store.close()
        return _finish(report, started, None)
    with kb_lock(kb_dir, "kb sync"):
        report.created_index = not index_path.is_file()
        sync_into(home, config, index_path, report, targets, source, embedder=embedder,
                  progress=progress, gate=gate)
        refresh_after_write(index_path, kb_dir / "cache", report.vector_space)
        return _finish(report, started, kb_dir / "runs")


PARALLELISM_ENV = "SMARTRAG_EMBEDDING_PARALLELISM"


def embedding_parallelism_setting(given: int | None, config: KbConfig) -> int:
    """The embedding requests a run keeps in flight: the run's own value
    (`--embedding-parallelism`), else `SMARTRAG_EMBEDDING_PARALLELISM`, else the kb's
    `embedding.parallelism`."""
    if given is not None:
        return given
    raw = os.environ.get(PARALLELISM_ENV, "").strip()
    if raw:
        if not raw.isdigit() or not 1 <= int(raw) <= MAX_EMBEDDING_PARALLELISM:
            raise InvalidRequest(f"{PARALLELISM_ENV} must be a whole number from 1 to "
                                 f"{MAX_EMBEDDING_PARALLELISM}, not {raw!r}",
                                 {"variable": PARALLELISM_ENV,
                                  "limit": MAX_EMBEDDING_PARALLELISM})
        return int(raw)
    assert config.embedding is not None
    return config.embedding.parallelism


def _prepare(home: Home, kb_id: str, source: str | None, dry_run: bool, operation: str,
             embedding_parallelism: int | None = None, adapt_to_rate_limit: bool = True,
             ) -> tuple[KbConfig, list[SyncTarget], SyncReport]:
    if embedding_parallelism is not None and not \
            1 <= embedding_parallelism <= MAX_EMBEDDING_PARALLELISM:
        raise InvalidRequest(f"the embedding parallelism must be from 1 to "
                             f"{MAX_EMBEDDING_PARALLELISM}, not {embedding_parallelism}",
                             {"embedding_parallelism": embedding_parallelism,
                              "limit": MAX_EMBEDDING_PARALLELISM})
    read_limits()  # a wrong value stops the run before it starts
    config = home.load(kb_id)
    if config.kind == "remote":
        raise InvalidRequest(f"kb {kb_id!r} is remote: its sources are managed by its server",
                             {"kb": kb_id})
    assert config.embedding is not None
    spec = resolve(config.embedding)
    report = SyncReport(kb=kb_id, operation=operation, dry_run=dry_run,  # type: ignore[arg-type]
                        started_at=_now(), provider_id=spec.provider_id,
                        model_profile_id=spec.model_profile_id, vector_space=spec.space.key,
                        pipeline_version_hash=pipeline_version_hash(config),
                        embedding_parallelism=embedding_parallelism_setting(
                            embedding_parallelism, config),
                        adapt_to_rate_limit=adapt_to_rate_limit)
    return config, sync_targets(config, source), report

def sync_into(home: Home, config: KbConfig, index_path: Path, report: SyncReport,
              targets: list[SyncTarget], source: str | None, *,
              embedder: Embedder | None = None, progress: Progress | None = None,
              donor: SqliteIndex | None = None, gate: Gate | None = None,
              first_generation: int | None = None, every_source: bool = False) -> None:
    """The sync itself, into `index_path`, by a caller already holding the kb lock.
    `donor` lends vectors (a reindex's old index); `first_generation` starts a new
    index's generation counter after the one it replaces; `every_source`: see `_execute`."""
    assert config.embedding is not None
    spec = resolve(config.embedding)
    mismatch = version_mismatch(index_path) if index_path.is_file() else None
    if mismatch is not None:  # before a missing key can hide it
        raise mismatch
    if embedder is None:
        embedder = open_embedder(config.embedding, adaptive=report.adapt_to_rate_limit)
    store = SqliteIndex.open(index_path)
    try:
        if first_generation is not None and store.generation() < first_generation:
            with store.db:
                store.set_meta("generation", str(first_generation))
        _check_space(store, spec)
        _check_pipeline(store, report)
        with store.db:
            store.set_meta(PIPELINE_HASH_KEY, report.pipeline_version_hash)
        run = _Run(home, config, store, embedder, report, progress, donor=donor, gate=gate)
        _execute(run, targets, source, every_source=every_source)
        store.set_meta("last_sync_at", _now())
        store.db.commit()
        store.collect_garbage()
        counts = report.counts
        if counts.added + counts.updated + counts.removed:
            store.optimize()
        if (counts.added + counts.updated + counts.moved + counts.removed + counts.skipped
                + counts.failed):
            store.bump_generation()
    finally:
        store.close()


def _check_space(store: SqliteIndex, spec: EmbeddingSpec) -> None:
    """Refuse to mix vector spaces; then record the space, and the
    provider and model now filling it, which may change within the space."""
    held = store.meta("vector_space")
    if held is not None and held != spec.space.key:
        raise ConfigError(
            f"the index holds vectors in the space {held!r}, but {spec.model_profile_id!r} "
            f"gives {spec.space.key!r}; vectors from different spaces cannot be mixed. "
            "Go back to a model in the index's space, or rebuild the index with "
            "`smartrag run kb reindex --kb <id>`.",
            {"index_space": held, "config_space": spec.space.key})
    with store.db:
        for key, value in (("vector_space", spec.space.key),
                           ("model_embedding_compatibility_id", spec.space.compatibility_id),
                           ("dimensions", str(spec.space.dimensions)),
                           ("marking_id", spec.space.marking_id),
                           ("provider_id", spec.provider_id),
                           ("model_profile_id", spec.model_profile_id),
                           ("model_canonical_name", spec.model_canonical_name)):
            store.set_meta(key, value)


PIPELINE_HASH_KEY = "pipeline_version_hash"
"""The `meta` key of the pipeline version hash an index was built with."""


def _check_pipeline(store: SqliteIndex, report: SyncReport) -> None:
    """Refuse an index built with another pipeline version hash: documents chunked in
    two ways must not share an index."""
    held = store.meta(PIPELINE_HASH_KEY)
    if held is not None and held != report.pipeline_version_hash:
        raise ConfigError(
            f"the index of kb {report.kb!r} was built with other chunk settings (pipeline "
            f"version hash {held!r}, now {report.pipeline_version_hash!r}), so a sync cannot "
            "add to it. Search still uses it. Go back to those settings, or build a new "
            f"index with `smartrag run kb reindex --kb {report.kb}`.",
            {"kb": report.kb, "index_hash": held, "config_hash": report.pipeline_version_hash})


def _execute(run: _Run, targets: list[SyncTarget], source: str | None, *,
             every_source: bool = False) -> None:
    """`every_source` stops the run before any document when a source could not be listed
    completely: an index built without it would lack its documents."""
    report = run.report
    plans: list[_Plan] = []
    try:
        # Every source's delta is taken in before any is processed, so `plan` can give
        # the total.
        for target in targets:
            plans.append(run.plan_target(target))
        unlisted = [plan.info for plan in plans if not plan.info.complete]
        if every_source and unlisted:
            report.error = ("a reindex needs a complete listing of every source: "
                            + "; ".join(f"{info.source!r}: {info.note}" for info in unlisted)
                            + ". Make them readable, exclude what cannot be read, or remove "
                              "the source")
            return
        for plan in plans:
            if plan.connection is None:
                report.error = report.error or f"source {plan.info.source!r}: {plan.info.note}"
        for plan in plans:
            run.apply_attributes(plan)
        run._emit(event="plan", files=sum(len(plan.work) for plan in plans))
        for plan in plans:
            run.sync_target(plan)
        if source is None:
            run.sweep_removed_sources({s.id for s in run.config.sources})
    except EmbedderUnavailable as exc:
        report.error = exc.message
    except KeyboardInterrupt:
        report.interrupted = True
    finally:
        if run.pool is not None:
            run.pool.close()  # requests still in flight are abandoned
        for plan in plans:
            if plan.connection is not None:
                plan.connection.close()
        report.timings_ms = run.timings


def _finish(report: SyncReport, started: float, runs_dir: Path | None) -> SyncReport:
    report.finished_at = _now()
    report.took_ms = max(0, int((time.monotonic() - started) * 1000) - report.paused_ms)
    if runs_dir is not None:
        runs_dir.mkdir(mode=0o700, exist_ok=True)
        path = free_report_path(runs_dir, datetime.now(timezone.utc), report.operation)
        report.report_path = str(path)
        path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        record_run(runs_dir.parent, report)
    return report
