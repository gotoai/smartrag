"""Index tasks started from the console: `kb sync` (新規, 更新) and `kb reindex`
(再作成), each in a spawned child process so the console keeps answering.

* One task per kb: `serve` keeps a list of the running ones, of every project, and the
  kb's lock covers a `smartrag run` started elsewhere.
* Progress: the child passes the run's progress events through a queue; `serve` keeps the
  latest state for the page, which asks for it every 10 seconds.
* 中止: the child turns a stop request into the interrupt Ctrl-C gives the CLI, so the run
  ends the same way (the document in progress finishes or rolls back) and its report
  says it was interrupted.
* 一時停止 / 再開: the run waits between documents while paused (the document in
  progress finishes first) and says when it has stopped and gone on; the paused time is
  not working time, in the page or in the report.
* A child exits when `serve` does, however `serve` ended.
* Every task leaves a report in the kb's `runs/`: the run's own, or, when it stops before
  it could write one (a missing API key), one written for it.
"""

from __future__ import annotations

import _thread
import asyncio
import multiprocessing
import queue
import signal
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import FrameType
from typing import Any, Literal

from smartrag.core.errors import KbLocked
from smartrag.core.kb.lock import read_lock
from smartrag.core.operations import Home

Kind = Literal["new", "rebuild", "update"]
_POLL = 0.5
"""Seconds between looks at a running task's queue."""
_RATE_WINDOW = 30.0
_RATE_MIN_FILES = 10
"""The remaining time uses the rate of the last 30 s, once 10 files are done, as the CLI's
progress line does: a resumed run races through unchanged files first."""


@dataclass
class Job:
    project: int
    kb: str
    kind: Kind
    started: datetime
    process: Any
    events: Any
    stop: Any
    pause: Any
    total: int | None = None
    done: int = 0
    waiting: float | None = None
    waiting_for: str = ""
    """The kind of the wait; `storage` when the storage does not answer."""
    stopping: bool = False
    pausing: bool = False
    """一時停止 was asked; `paused` once the run has stopped between documents."""
    paused: bool = False
    paused_for: float = 0.0
    paused_since: float | None = None
    chunks_embedded: int = 0
    tokens_estimated: int = 0
    began: float = field(default_factory=time.monotonic)
    samples: deque[tuple[float, int]] = field(default_factory=lambda: deque(maxlen=4096))

    def working(self) -> float:
        """Seconds of work since the task began: the paused time left out."""
        paused = self.paused_for
        if self.paused_since is not None:
            paused += time.monotonic() - self.paused_since
        return time.monotonic() - self.began - paused

    def take(self, event: dict[str, Any]) -> None:
        kind = event.get("event")
        if kind == "plan":
            self.total = int(event.get("files", 0))
        elif kind == "document":
            self.done += 1
            self.waiting = None
            self.chunks_embedded = int(event.get("run_chunks_embedded", self.chunks_embedded))
            self.tokens_estimated = int(event.get("run_tokens_estimated",
                                                  self.tokens_estimated))
            self.samples.append((self.working(), self.done))
        elif kind == "wait":
            self.waiting = float(event.get("seconds", 0))
            self.waiting_for = str(event.get("kind", ""))
        elif kind == "paused":
            self.paused = True
            self.paused_since = time.monotonic()
        elif kind == "resumed":
            if self.paused_since is not None:
                self.paused_for += time.monotonic() - self.paused_since
            self.paused, self.paused_since = False, None

    def remaining(self) -> float | None:
        """Seconds of work left at the recent rate, or None until it can be told."""
        if self.total is None or not self.samples or self.paused:
            return None
        now = self.working()
        recent = [s for s in self.samples if now - s[0] <= _RATE_WINDOW]
        if len(recent) < _RATE_MIN_FILES:
            recent = list(self.samples)[-_RATE_MIN_FILES:]
        if len(recent) < _RATE_MIN_FILES or now - recent[0][0] <= 0:
            return None
        rate = (recent[-1][1] - recent[0][1]) / (now - recent[0][0])
        return (self.total - self.done) / rate if rate > 0 else None

    def snapshot(self) -> dict[str, Any]:
        total = self.total
        percent = (min(100.0, 100.0 * self.done / total) if total else None)
        return {"running": True, "kind": self.kind, "started": self.started,
                "elapsed": self.working(),
                "done": min(self.done, total) if total else self.done, "total": total,
                "percent": percent, "remaining": self.remaining(), "waiting": self.waiting,
                "waiting_for": self.waiting_for,
                "stopping": self.stopping, "pausing": self.pausing, "paused": self.paused,
                "chunks_embedded": self.chunks_embedded,
                "tokens_estimated": self.tokens_estimated}


class Jobs:
    def __init__(self) -> None:
        self.running: dict[tuple[int, str], Job] = {}
        """By project and kb: two projects may each have a kb of the same id."""

    def current(self, home: Home, kb_id: str) -> Job | None:
        return self.running.get((home.project, kb_id))

    def start(self, home: Home, kb_id: str, kind: Kind) -> Job:
        if (home.project, kb_id) in self.running:
            raise KbLocked(f"kb {kb_id!r} already has a task running", {"kb": kb_id})
        holder = read_lock(home.kb_dir(kb_id))
        if holder is not None and not holder.stale:
            who = f"pid {holder.pid}" if holder.pid else "another process"
            what = f" ({holder.command})" if holder.command else ""
            raise KbLocked(f"kb {kb_id!r} is busy: {who}{what} holds its lock",
                           holder.model_dump(mode="json", exclude_none=True))
        context = multiprocessing.get_context("spawn")
        events = context.Queue()
        stop = context.Event()
        pause = context.Event()
        # Not a daemon: a run with embedding parallelism starts worker processes of its
        # own, which a daemon may not. It still ends with `serve` (see `_interrupt_when`).
        process = context.Process(target=run_task, name=f"smartrag-{kind}-{home.project}-{kb_id}",
                                  args=(str(home.root), home.project, kb_id, kind, events,
                                        stop, pause),
                                  daemon=False)
        process.start()
        job = Job(project=home.project, kb=kb_id, kind=kind,
                  started=datetime.now(timezone.utc), process=process, events=events,
                  stop=stop, pause=pause)
        self.running[home.project, kb_id] = job
        asyncio.get_running_loop().create_task(self._follow(job))
        return job

    def cancel(self, home: Home, kb_id: str) -> bool:
        job = self.running.get((home.project, kb_id))
        if job is None:
            return False
        job.stopping = True
        job.stop.set()
        job.pause.clear()
        return True

    def set_paused(self, home: Home, kb_id: str, paused: bool) -> bool:
        """Ask the task to pause between documents, or to go on."""
        job = self.running.get((home.project, kb_id))
        if job is None or job.stopping:
            return False
        job.pausing = paused
        if paused:
            job.pause.set()
        else:
            job.pause.clear()
        return True

    async def _follow(self, job: Job) -> None:
        """Pass on the task's events until its process ends, then forget it. Not when this
        coroutine is cancelled (`serve` shutting down): `shutdown` must still find the task
        to stop it."""
        while True:
            self._drain(job)
            if not job.process.is_alive():
                self._drain(job)
                break
            await asyncio.sleep(_POLL)
        job.process.join(timeout=5)
        self.running.pop((job.project, job.kb), None)

    @staticmethod
    def _drain(job: Job) -> None:
        while True:
            try:
                event = job.events.get_nowait()
            except (queue.Empty, EOFError, OSError, ValueError):  # empty, or closed
                return
            job.take(event)

    def shutdown(self, timeout: float = 30.0) -> None:
        """Stop every task as 中止 does, and wait for each to write its report."""
        for job in list(self.running.values()):
            job.stop.set()
        deadline = time.monotonic() + timeout
        for job in list(self.running.values()):
            job.process.join(timeout=max(0.0, deadline - time.monotonic()))
            if job.process.is_alive():
                job.process.terminate()


# --- in the child process ---------------------------------------------------------------


def run_task(home_root: str, project: int, kb_id: str, kind: Kind, events: Any, stop: Any,
             pause: Any) -> None:
    from smartrag.core.errors import SmartRAGError
    from smartrag.core.kb.runs import record_failure
    from smartrag.core.operations import reindex, sync_kb

    signal.signal(signal.SIGINT, _interrupt_once())
    home = Home(Path(home_root), project)
    operation = "reindex" if kind == "rebuild" else "sync"
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def progress(event: dict[str, Any]) -> None:
        if event.get("event") in ("plan", "document", "wait"):
            events.put({k: v for k, v in event.items()
                        if k in ("event", "files", "seconds", "kind", "status", "run_chunks_embedded",
                                 "run_tokens_estimated")})

    def gate() -> None:
        """Between documents: wait while paused. 中止 clears the pause, and its interrupt
        reaches this wait like any other."""
        if not pause.is_set():
            return
        events.put({"event": "paused"})
        while pause.is_set() and not stop.is_set():
            time.sleep(0.2)
        events.put({"event": "resumed"})

    try:
        # Inside the try: 中止 may already have been asked while this process started.
        threading.Thread(target=_interrupt_when,
                         args=(stop, multiprocessing.parent_process()), name="stop-request",
                         daemon=True).start()
        if kind == "rebuild":
            reindex(home, kb_id, progress=progress, gate=gate)
        else:
            sync_kb(home, kb_id, progress=progress, gate=gate)
    except KeyboardInterrupt:
        record_failure(home, kb_id, operation, started_at,
                       "interrupted before the run could write its report", interrupted=True)
    except SmartRAGError as exc:
        record_failure(home, kb_id, operation, started_at, exc.message)
    except Exception as exc:  # noqa: BLE001 - the history must show every failed task
        record_failure(home, kb_id, operation, started_at, f"{type(exc).__name__}: {exc}")
    finally:
        events.close()
        events.join_thread()


def _interrupt_once() -> Callable[[int, FrameType | None], None]:
    """A SIGINT handler that interrupts the run once. Stopping `serve` with Ctrl-C reaches
    the task twice, from the terminal and from `serve`'s stop request; a second interrupt
    would land in the run's own clean-up and keep it from writing its report."""
    fired = False

    def handler(_signum: int, _frame: FrameType | None) -> None:
        nonlocal fired
        if not fired:
            fired = True
            raise KeyboardInterrupt

    return handler


def _interrupt_when(stop: Any, parent: Any) -> None:
    """Raise Ctrl-C's interrupt in the task when 中止 is asked or `serve` has gone.

    It polls `is_set()` rather than blocking in `stop.wait()`: a process that exits while
    waiting on a `multiprocessing.Event` leaves `set()` in `serve` waiting for it forever,
    and the task may exit first (Ctrl-C reaches it directly)."""
    while not stop.is_set():
        if parent is not None and not parent.is_alive():
            break
        time.sleep(0.5)
    _thread.interrupt_main()
