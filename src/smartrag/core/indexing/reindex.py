"""`kb reindex`: build the kb's index again from every document of its sources.

* A new index is built **beside** the live one and swapped in only when it is whole.
  Search keeps working on the old index meanwhile, and a reindex that fails or is
  interrupted leaves it as it was. What the stopped run had built is discarded.
* Every source is asked for its delta against the new, empty index, so each file comes back
  as new: it is read, extracted, chunked and put into the keyword index again. Attributes
  come from the sources' attributes folders, as in a sync.
* **Every source must be listed completely.** The new index replaces the old one whole, so
  a source that is unavailable, or a folder that cannot be read, would silently lose its
  documents. The run stops before it reads any document.
* Every chunk is embedded again, unless `reuse_unchanged`: then a chunk whose embedded text
  is the same as a chunk's in the old index takes that chunk's vector. An old index in
  another vector space, or of another version, has no vectors to give; asking for them is
  refused rather than answered with a full, paid embedding.

This is how a kb moves to a model in another vector space, to other chunk settings, or on
from an index of another version of smartrag.

The new index continues the old one's generation counter rather than starting at zero, so no
cursor or cached vector matrix from the old index can be mistaken for the new one's.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from smartrag.core.errors import InvalidRequest, VersionMismatch
from smartrag.core.indexing.sync import _execute, _finish, _prepare, _Run, sync_into
from smartrag.core.kb.home import INDEX_FILE, REINDEX_FILE, Home
from smartrag.core.kb.lock import kb_lock
from smartrag.core.kb.models import SyncReport
from smartrag.core.util.embedding.api import Embedder
from smartrag.core.util.indexdb import SqliteIndex
from smartrag.core.util.indexdb.vectors import refresh_after_write

_SIDE_FILES = ("-wal", "-shm")


def _remove_database(path: Path) -> None:
    for suffix in ("", *_SIDE_FILES):
        Path(f"{path}{suffix}").unlink(missing_ok=True)


def reindex(home: Home, kb_id: str, *, reuse_unchanged: bool = False, dry_run: bool = False,
            embedder: Embedder | None = None,
            progress: Callable[[dict[str, Any]], None] | None = None,
            embedding_parallelism: int | None = None, adapt_to_rate_limit: bool = True,
            gate: Callable[[], None] | None = None) -> SyncReport:
    """Build a new index beside the live one and swap it in. `reuse_unchanged` takes the
    vectors of unchanged chunk texts from the live index."""
    config, targets, report = _prepare(home, kb_id, None, dry_run, "reindex",
                                       embedding_parallelism, adapt_to_rate_limit)
    report.reuse_unchanged = reuse_unchanged
    kb_dir = home.kb_dir(kb_id)
    live = kb_dir / INDEX_FILE
    started = time.monotonic()
    if dry_run:
        with _donor(live, report) as donor:
            # As if the index were empty: every file counts as added.
            _execute(_Run(home, config, None, None, report, progress, donor=donor), targets,
                     None, every_source=True)
        return _finish(report, started, None)

    with kb_lock(kb_dir, "kb reindex"):
        fresh = kb_dir / REINDEX_FILE
        _remove_database(fresh)  # what a killed run left
        report.created_index = not live.is_file()
        try:
            with _donor(live, report) as donor:
                sync_into(home, config, fresh, report, targets, None, embedder=embedder,
                          progress=progress, donor=donor, gate=gate,
                          first_generation=_generation(live) + 1, every_source=True)
            if report.error or report.interrupted:
                if live.is_file():
                    report.error = ((report.error or "interrupted")
                                    + "; the old index is still in use")
                return _finish(report, started, kb_dir / "runs")
            _swap(live, fresh)
        finally:
            _remove_database(fresh)
        refresh_after_write(live, kb_dir / "cache", report.vector_space)
        return _finish(report, started, kb_dir / "runs")


@contextmanager
def _donor(live: Path, report: SyncReport) -> Iterator[SqliteIndex | None]:
    """The live index when the run takes vectors from it. Raises `InvalidRequest` when it
    has none this run can use."""
    if not report.reuse_unchanged or not live.is_file():
        yield None
        return
    advice = "run it without --reuse-unchanged=true to embed every chunk again"
    try:
        store = SqliteIndex.open(live, readonly=True)
    except VersionMismatch as exc:
        raise InvalidRequest(f"the old index of kb {report.kb!r} was built by another version "
                             f"of smartrag ({exc.details['index_version'] or 'before 0.1.0'}), "
                             f"so no vector can be reused; {advice}",
                             {"kb": report.kb, **exc.details}) from exc
    try:
        held = store.meta("vector_space")
        if held != report.vector_space:
            raise InvalidRequest(
                f"the old index of kb {report.kb!r} holds vectors in the space {held!r}, and "
                f"the kb's model gives {report.vector_space!r}, so no vector can be reused; "
                f"{advice}",
                {"kb": report.kb, "index_space": held, "config_space": report.vector_space})
        yield store
    finally:
        store.close()


def _generation(live: Path) -> int:
    if not live.is_file():
        return 0
    store = SqliteIndex.open(live, readonly=True, any_version=True)
    try:
        return store.generation()
    finally:
        store.close()


def _swap(live: Path, fresh: Path) -> None:
    """Replace the live index with the fresh one. The old index's write-ahead log is
    folded in and removed first, so it can never be replayed against the new file."""
    if live.is_file():
        old = sqlite3.connect(live, timeout=30)  # any version: an older one is replaced too
        try:
            old.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            old.close()
    for suffix in _SIDE_FILES:
        Path(f"{live}{suffix}").unlink(missing_ok=True)
    fresh.replace(live)
