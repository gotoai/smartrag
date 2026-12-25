"""A kb's run history: one row per `sync` or `reindex`, in `<kb>/history.db`.

Every run that writes a report (`<kb>/runs/<stamp>-<operation>.json`, the full record)
also adds a row here, whoever started it, so the history can be listed and paged without
reading every report. Dry runs write neither. A run that fails before it starts (a
configuration error, such as a missing API key) writes no report of its own;
`record_failure` writes both for it.

When a kb's history is first opened, the reports already in `runs/` are read into it once,
so earlier runs stay listed. A row names its report's file, so no report is added twice.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from smartrag.core.errors import SmartRAGError
from smartrag.core.kb.home import Home
from smartrag.core.kb.models import SyncReport

log = logging.getLogger("smartrag.runs")

RUNS_DIR = "runs"
HISTORY_FILE = "history.db"
_BUSY_TIMEOUT = 10.0
"""Seconds to wait for a writer (a run recording itself while the console reads)."""

RunState = Literal["succeeded", "failed", "interrupted"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    operation        TEXT NOT NULL,
    created_index    INTEGER NOT NULL DEFAULT 0,
    started_at       TEXT NOT NULL,
    finished_at      TEXT NOT NULL,
    took_ms          INTEGER NOT NULL DEFAULT 0,
    state            TEXT NOT NULL,
    error            TEXT,
    documents_failed INTEGER NOT NULL DEFAULT 0,
    provider_id      TEXT NOT NULL DEFAULT '',
    model_profile_id TEXT NOT NULL DEFAULT '',
    report_file      TEXT UNIQUE,
    chunks_embedded  INTEGER NOT NULL DEFAULT 0,
    tokens_estimated INTEGER NOT NULL DEFAULT 0,
    paused_ms        INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS runs_newest ON runs (finished_at DESC, id DESC);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""
_ADDED_COLUMNS = ("chunks_embedded", "tokens_estimated", "paused_ms")
"""Columns added after the first history files were written: an older file gets them,
filled from its rows' reports."""


class RunRow(BaseModel):
    id: int
    operation: str
    created_index: bool
    started_at: str
    finished_at: str
    took_ms: int
    state: RunState
    error: str | None = None
    documents_failed: int = 0
    provider_id: str = ""
    model_profile_id: str = ""
    report_file: str | None = None
    chunks_embedded: int = 0
    tokens_estimated: int = 0
    paused_ms: int = 0


class RunPage(BaseModel):
    kb: str
    total: int
    offset: int
    runs: list[RunRow]


def list_runs(home: Home, kb_id: str, *, offset: int = 0, limit: int | None = None) -> RunPage:
    """The kb's runs, newest first: those ending later first, and within one second the
    one recorded later. A kb's runs never overlap (they hold its lock)."""
    home.document(kb_id)  # NotFound for a folder that is not a kb
    offset = max(0, offset)
    with _history(home.kb_dir(kb_id)) as db:
        total = db.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        rows = db.execute("SELECT * FROM runs ORDER BY finished_at DESC, id DESC "
                          "LIMIT ? OFFSET ?", (-1 if limit is None else limit, offset))
        runs = [_row(row) for row in rows]
    return RunPage(kb=kb_id, total=total, offset=offset, runs=runs)


def record_run(kb_dir: Path, report: SyncReport) -> None:
    """Add a finished run's row. Never fails the run: a history that cannot be written is
    logged, and the report in `runs/` remains."""
    try:
        with _history(kb_dir) as db:
            _insert(db, report)
    except (sqlite3.Error, OSError) as exc:
        log.warning("the run history of %s could not be written: %s", kb_dir.name, exc)


def record_failure(home: Home, kb_id: str, operation: str, started_at: str, message: str, *,
                   interrupted: bool = False) -> SyncReport:
    """Write the report and the history row of a run that stopped before it could write
    its own."""
    provider = model = space = pipeline = ""
    try:
        from smartrag.core.indexing.sync import pipeline_version_hash
        from smartrag.core.util.embedding.resolve import resolve

        config = home.load(kb_id)
        if config.embedding is not None:
            provider, model = config.embedding.provider_id, config.embedding.model_profile_id
            pipeline = pipeline_version_hash(config)
            space = resolve(config.embedding).space.key
    except (SmartRAGError, ValueError):
        pass
    now = datetime.now(timezone.utc)
    report = SyncReport(
        kb=kb_id, operation=operation, dry_run=False,  # type: ignore[arg-type]
        started_at=started_at, finished_at=now.isoformat(timespec="seconds"),
        took_ms=max(0, int((now - datetime.fromisoformat(started_at)).total_seconds() * 1000)),
        provider_id=provider, model_profile_id=model, vector_space=space,
        pipeline_version_hash=pipeline, interrupted=interrupted, error=message)
    kb_dir = home.kb_dir(kb_id)
    folder = kb_dir / RUNS_DIR
    folder.mkdir(mode=0o700, exist_ok=True)
    path = free_report_path(folder, now, operation)
    report.report_path = str(path)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    record_run(kb_dir, report)
    return report


def free_report_path(folder: Path, now: datetime, operation: str) -> Path:
    """`<stamp>-<operation>.json`, numbered when a run in the same second has the name."""
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    path = folder / f"{stamp}-{operation}.json"
    number = 2
    while path.exists():
        path = folder / f"{stamp}-{operation}-{number}.json"
        number += 1
    return path


def run_state(report: SyncReport) -> RunState:
    if report.interrupted:
        return "interrupted"
    return "failed" if report.error else "succeeded"


# --- the database --------------------------------------------------------------------


@contextmanager
def _history(kb_dir: Path) -> Iterator[sqlite3.Connection]:
    path = kb_dir / HISTORY_FILE
    new = not path.exists()
    db = sqlite3.connect(path, timeout=_BUSY_TIMEOUT)
    try:
        if new:
            os.chmod(path, 0o600)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(_SCHEMA)
        _add_columns(db, kb_dir / RUNS_DIR)
        if db.execute("SELECT 1 FROM meta WHERE key = 'imported'").fetchone() is None:
            _import_reports(db, kb_dir / RUNS_DIR)
        yield db
        db.commit()
    finally:
        db.close()


def _add_columns(db: sqlite3.Connection, folder: Path) -> None:
    have = {row[1] for row in db.execute("PRAGMA table_info(runs)")}
    missing = [name for name in _ADDED_COLUMNS if name not in have]
    if not missing:
        return
    for name in missing:
        db.execute(f"ALTER TABLE runs ADD COLUMN {name} INTEGER NOT NULL DEFAULT 0")
    for row_id, report_file in db.execute(
            "SELECT id, report_file FROM runs WHERE report_file IS NOT NULL").fetchall():
        try:
            data = json.loads((folder / report_file).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        db.execute(f"UPDATE runs SET {', '.join(f'{n} = ?' for n in missing)} WHERE id = ?",
                   (*(int(data.get(n) or 0) for n in missing), row_id))


def _import_reports(db: sqlite3.Connection, folder: Path) -> None:
    """Read the reports written before the history existed, oldest first."""
    found: list[tuple[datetime, int, SyncReport]] = []
    for path in folder.glob("*.json") if folder.is_dir() else []:
        try:
            report = SyncReport.model_validate(json.loads(path.read_text(encoding="utf-8")))
            ended = datetime.fromisoformat(report.finished_at or report.started_at)
            written = path.stat().st_mtime_ns
        except (OSError, ValueError, ValidationError):
            continue
        report.report_path = str(path)
        found.append((ended, written, report))
    for _ended, _written, report in sorted(found, key=lambda item: (item[0], item[1])):
        _insert(db, report)
    db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('imported', ?)",
               (datetime.now(timezone.utc).isoformat(timespec="seconds"),))


def _insert(db: sqlite3.Connection, report: SyncReport) -> None:
    db.execute(
        "INSERT OR IGNORE INTO runs (operation, created_index, started_at, finished_at, "
        "took_ms, state, error, documents_failed, provider_id, model_profile_id, report_file, "
        "chunks_embedded, tokens_estimated, paused_ms) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (report.operation, int(report.created_index), report.started_at,
         report.finished_at or report.started_at, report.took_ms, run_state(report),
         report.error, report.counts.failed, report.provider_id, report.model_profile_id,
         Path(report.report_path).name if report.report_path else None,
         report.chunks_embedded, report.tokens_estimated, report.paused_ms))


def _row(row: sqlite3.Row) -> RunRow:
    return RunRow(**{**dict(row), "created_index": bool(row["created_index"])})
