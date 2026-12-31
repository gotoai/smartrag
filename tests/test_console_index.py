"""インデックス: index tasks run by the console in child processes, against a local endpoint."""

from __future__ import annotations

import os
import subprocess
import threading
import time
import urllib.request
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from smartrag.core.kb.lock import kb_lock
from smartrag.core.kb.runs import list_runs, record_failure
from smartrag.core.operations import Home, add_source
from smartrag.interfaces.console import create_console_app
from smartrag.interfaces.console.app import _duration, _job_view, _jst, _run_row
from smartrag.interfaces.console.jobs import Job
from tests.own_endpoint import KEY_ENV, URL_ENV, own_endpoint
from tests.test_parallel_embedding import _Endpoint
from tests.test_serve import _opener, _start

TOKEN = "t" * 40
BASE = "http://127.0.0.1:8610"
ORIGIN = {"Origin": BASE}


@pytest.fixture
def endpoint(monkeypatch):
    state = _Endpoint(delay=0.0)
    server = ThreadingHTTPServer(("127.0.0.1", 0), state.handler())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv(URL_ENV, f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.delenv(KEY_ENV, raising=False)
    try:
        yield state
    finally:
        server.shutdown()


@pytest.fixture
def home(tmp_path):
    home = Home(tmp_path / "home")
    docs = tmp_path / "docs"
    docs.mkdir()
    for n in range(6):
        (docs / f"規程{n}.md").write_text(f"# 第{n}章\n\n本文{n}。休暇は{n}日。\n",
                                          encoding="utf-8")
    home.new("legal", title="法務", **own_endpoint())
    add_source(home, "legal", "kitei", str(docs))
    return home


@pytest.fixture
def console(home):
    app = create_console_app(home.root, token=TOKEN, port=8610)
    with TestClient(app, base_url=BASE, follow_redirects=False) as client:
        client.get(f"/?token={TOKEN}")
        yield client
    app.state.jobs.shutdown()


def _index(page: str) -> str:
    return page[page.index('id="topic-index"'):page.index('id="topic-schedule"')]


def _wait(console, kb="legal", timeout=60.0, project=0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not console.get(f"/projects/{project}/kbs/{kb}/index/status").json()["running"]:
            return
        time.sleep(0.2)
    raise AssertionError("the task did not finish")


def test_the_index_view_before_any_task(console):
    section = _index(console.get("/projects/0/kbs/legal").text)
    assert '<button type="submit">新規・再作成</button>' in section
    assert '<button type="submit" class="secondary">更新</button>' in section
    assert "data-confirm" not in section.split("<h3>")[0]  # no index yet: nothing to replace
    assert ("<th>種類</th><th>開始（JST）</th><th>処理時間</th><th>終了（JST）</th>"
            '<th class="num">処理チャンク数</th><th class="num">概算トークン数</th><th>状態</th>'
            ) in section
    assert "所要時間" not in section
    assert "まだタスクはありません" in section


def test_new_then_update_then_rebuild(console, home, endpoint):
    response = console.post("/projects/0/kbs/legal/index/build", headers=ORIGIN)
    assert response.status_code == 303 and response.headers["location"] == "/projects/0/kbs/legal#topic-index"
    _wait(console)
    assert (home.kb_dir("legal") / "index.db").is_file()
    section = _index(console.get("/projects/0/kbs/legal").text)
    assert "<td class=\"nowrap\">新規</td>" in section and "state-ok\">成功" in section
    assert "data-confirm=\"索引を一から作り直します" in section

    assert console.post("/projects/0/kbs/legal/index/update", headers=ORIGIN).status_code == 303
    _wait(console)
    assert console.post("/projects/0/kbs/legal/index/build", headers=ORIGIN).status_code == 303
    _wait(console)
    kinds = [run.operation for run in list_runs(home, "legal").runs]
    assert kinds == ["reindex", "sync", "sync"]
    section = _index(console.get("/projects/0/kbs/legal").text)
    rows = section.split("<tbody>")[1]
    assert rows.index("再作成") < rows.index("更新") < rows.index("新規")
    assert rows.count("成功") == 3


def test_a_task_cancelled_while_it_starts_is_in_the_history(console, home, endpoint):
    console.post("/projects/0/kbs/legal/index/build", headers=ORIGIN)
    console.post("/projects/0/kbs/legal/index/cancel", headers=ORIGIN)
    _wait(console)
    assert [run.state for run in list_runs(home, "legal").runs] == ["interrupted"]


def test_tasks_of_two_projects_with_the_same_kb_id(console, home, endpoint, tmp_path):
    other = Home(home.root, 7)
    other.new("legal", title="別の法務", **own_endpoint())
    add_source(other, "legal", "kitei", str(tmp_path / "docs"))
    endpoint.delay = 0.5
    one, two = "/projects/0/kbs/legal/index", "/projects/7/kbs/legal/index"
    assert console.post(f"{two}/build", headers=ORIGIN).status_code == 303
    assert console.get(f"{two}/status").json()["running"]
    assert not console.get(f"{one}/status").json()["running"]
    assert console.post(f"{one}/build", headers=ORIGIN).status_code == 303
    assert console.post(f"{two}/build", headers=ORIGIN).status_code == 409
    console.post(f"{two}/cancel", headers=ORIGIN)
    _wait(console)
    _wait(console, project=7)
    assert [run.state for run in list_runs(home, "legal").runs] == ["succeeded"]
    assert [run.state for run in list_runs(other, "legal").runs] == ["interrupted"]


def test_the_running_task_and_its_status(console, endpoint):
    endpoint.delay = 0.5
    console.post("/projects/0/kbs/legal/index/build", headers=ORIGIN)
    section = _index(console.get("/projects/0/kbs/legal").text)
    assert 'data-job-status="/projects/0/kbs/legal/index/status"' in section
    assert '<span class="spinner" aria-hidden="true"></span>新規' in section
    assert "<progress" in section and "中止</button>" in section
    assert '<button type="submit" disabled>新規・再作成</button>' in section
    state = console.get("/projects/0/kbs/legal/index/status").json()
    assert state["running"] and state["kind"] == "新規"
    assert set(state) >= {"started", "duration", "percent", "status", "chunks", "tokens"}
    assert "（予想残り時間：" in state["duration"]
    assert "一時停止</button>" in section
    second = console.post("/projects/0/kbs/legal/index/update", headers=ORIGIN)
    assert second.status_code == 409 and "already has a task running" in second.text
    _wait(console)


@pytest.mark.parametrize("done, total, status", [
    (0, None, "ファイルを数えています…"), (0, 0, "0 / 0 ファイル"),
    (0, 200, "0 / 200 ファイル（0%）"), (3916, 35478, "3916 / 35478 ファイル（11%）"),
    (199, 200, "199 / 200 ファイル（99%）"), (200, 200, "200 / 200 ファイル（100%）")])
def test_the_status_shows_the_percentage_of_files_done(done, total, status):
    job = Job(0, "legal", "new", datetime.now(timezone.utc), None, None, None, None,
              total=total, done=done)
    assert _job_view(job.snapshot())["status"] == status


def test_cancelling_a_task(console, home, endpoint):
    endpoint.delay = 1.0
    console.post("/projects/0/kbs/legal/index/build", headers=ORIGIN)
    time.sleep(1.5)
    assert console.post("/projects/0/kbs/legal/index/cancel", headers=ORIGIN).status_code == 303
    _wait(console)
    run = list_runs(home, "legal").runs[0]
    assert run.state == "interrupted"
    assert "state-cancelled\">キャンセル" in _index(console.get("/projects/0/kbs/legal").text)


def test_a_task_that_cannot_start_is_in_the_history(console, home, monkeypatch):
    home.set_embedding("legal", provider_id="openai", model_profile_id="text-embedding-3-small")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    console.post("/projects/0/kbs/legal/index/build", headers=ORIGIN)
    _wait(console)
    section = _index(console.get("/projects/0/kbs/legal").text)
    assert "state-failed\">失敗" in section and "OPENAI_API_KEY" in section


def test_a_kb_locked_elsewhere(console, home):
    with kb_lock(home.kb_dir("legal"), "kb sync"):
        section = _index(console.get("/projects/0/kbs/legal").text)
        assert "別のプロセスが実行中です: kb sync" in section
        assert '<button type="submit" disabled>新規・再作成</button>' in section
        response = console.post("/projects/0/kbs/legal/index/update", headers=ORIGIN)
    assert response.status_code == 409 and "<code>kb_locked</code>" in response.text


def test_tasks_need_the_origin_and_a_session(console, home):
    assert console.post("/projects/0/kbs/legal/index/build").status_code == 403
    console.post("/sign-out", headers=ORIGIN)
    assert console.post("/projects/0/kbs/legal/index/build", headers=ORIGIN).status_code == 401
    assert console.get("/projects/0/kbs/legal/index/status").status_code == 401
    assert list_runs(home, "legal").total == 0


def test_the_history_rows():
    from smartrag.core.kb.runs import RunRow

    base = {"id": 1, "operation": "sync", "created_index": False, "state": "succeeded",
            "started_at": "2026-12-07T01:02:03+00:00",
            "finished_at": "2026-12-07T02:05:09+00:00", "took_ms": 3786000}
    row = _run_row(RunRow(**{**base, "created_index": True, "chunks_embedded": 12345,
                             "tokens_estimated": 987654, "paused_ms": 61000}))
    assert row == {"kind": "新規", "started": "2026-12-07 10:02:03", "duration": "1時間3分6秒",
                   "paused": "1分1秒", "finished": "2026-12-07 11:05:09", "chunks": "12,345",
                   "tokens": "987,654", "state": "成功", "detail": ""}
    assert _run_row(RunRow(**base))["paused"] == ""
    assert _run_row(RunRow(**base))["kind"] == "更新"
    assert _run_row(RunRow(**{**base, "operation": "reindex"}))["kind"] == "再作成"
    assert _run_row(RunRow(**{**base, "state": "interrupted"}))["state"] == "キャンセル"
    failed = _run_row(RunRow(**{**base, "state": "failed", "error": "boom"}))
    assert (failed["state"], failed["detail"]) == ("失敗", "boom")
    partial = _run_row(RunRow(**{**base, "documents_failed": 3}))
    assert (partial["state"], partial["detail"]) == ("成功", "失敗 3 件")
    assert _duration(59.9) == "59秒" and _duration(61) == "1分1秒"
    assert _jst(datetime(2026, 12, 31, 15, 0, tzinfo=timezone.utc)) == "2027-01-01 00:00:00"


def test_record_failure_and_list_runs(home):
    record_failure(home, "legal", "sync", "2026-12-07T01:00:00+00:00", "no key")
    record_failure(home, "legal", "sync", "2026-12-07T01:00:00+00:00", "again")
    page = list_runs(home, "legal")
    assert page.total == 2 and [r.error for r in page.runs] == ["again", "no key"]
    assert page.runs[0].provider_id == "custom" and page.runs[0].state == "failed"
    assert len(list(home.kb_dir("legal").joinpath("runs").glob("*.json"))) == 2
    assert [r.error for r in list_runs(home, "legal", offset=1, limit=1).runs] == ["no key"]
    assert oct((home.kb_dir("legal") / "history.db").stat().st_mode & 0o777) == "0o600"


def test_reports_written_before_the_history_are_imported_once(home, endpoint):
    import json as _json
    import os

    from smartrag.core.indexing.sync import sync_kb

    sync_kb(home, "legal")
    sync_kb(home, "legal")
    for name in os.listdir(home.kb_dir("legal")):
        if name.startswith("history.db"):
            os.remove(home.kb_dir("legal") / name)
    (home.kb_dir("legal") / "runs" / "broken.json").write_text("{", encoding="utf-8")
    page = list_runs(home, "legal")
    assert page.total == 2 and [r.created_index for r in page.runs] == [False, True]
    assert list_runs(home, "legal").total == 2  # not imported again
    report = _json.loads(next((home.kb_dir("legal") / "runs").glob("*-sync.json")).read_text())
    assert report["kb"] == "legal"


def _fill(home, count):
    for n in range(count):
        record_failure(home, "legal", "sync", "2026-12-07T01:00:00+00:00", f"run {n}")


def test_the_history_is_paged(console, home):
    _fill(home, 60)
    section = _index(console.get("/projects/0/kbs/legal").text)
    assert section.count("state-failed") == 25
    assert "全 60 件中 1〜25 件" in section and "1 / 3 ページ" in section
    assert '<a href="?page=2&amp;size=25#topic-index">次へ »</a>' in section
    assert '<span class="muted">« 前へ</span>' in section
    assert "<b>25</b>" in section and '<a href="?page=1&amp;size=50#topic-index">50</a>' in section
    assert ">run 59<" in section and ">run 35<" in section and ">run 34<" not in section
    last = _index(console.get("/projects/0/kbs/legal?page=3&size=25").text)
    assert last.count("state-failed") == 10 and "全 60 件中 51〜60 件" in last
    assert ">run 0<" in last and '<span class="muted">次へ »</span>' in last
    fifty = _index(console.get("/projects/0/kbs/legal?page=2&size=50").text)
    assert fifty.count("state-failed") == 10 and "2 / 2 ページ" in fifty
    hundred = _index(console.get("/projects/0/kbs/legal?size=100").text)
    assert hundred.count("state-failed") == 60 and "1 / 1 ページ" in hundred


@pytest.mark.parametrize(("query", "shown"), [("?page=99", "3 / 3 ページ"), ("?page=0", "1 / 3"),
                                               ("?size=7", "1 / 3 ページ")])
def test_out_of_range_paging(console, home, query, shown):
    _fill(home, 60)
    assert shown in _index(console.get(f"/projects/0/kbs/legal{query}").text)


def test_the_running_task_is_on_the_first_page(console, home, endpoint):
    _fill(home, 30)
    endpoint.delay = 0.5
    console.post("/projects/0/kbs/legal/index/update", headers=ORIGIN)
    assert "data-job-status" in _index(console.get("/projects/0/kbs/legal").text)
    assert "data-job-status" not in _index(console.get("/projects/0/kbs/legal?page=2").text)
    _wait(console)
    assert list_runs(home, "legal").total == 31


def test_pausing_and_resuming_a_task(console, home, endpoint):
    endpoint.delay = 0.4
    console.post("/projects/0/kbs/legal/index/build", headers=ORIGIN)
    time.sleep(1.0)
    assert console.post("/projects/0/kbs/legal/index/pause", headers=ORIGIN).status_code == 303
    section = _index(console.get("/projects/0/kbs/legal").text)
    assert "再開</button>" in section and "一時停止</button>" not in section
    deadline = time.monotonic() + 30
    while console.get("/projects/0/kbs/legal/index/status").json()["status"] != "一時停止中":
        assert time.monotonic() < deadline
        time.sleep(0.2)
    state = console.get("/projects/0/kbs/legal/index/status").json()
    assert state["duration"].endswith("（予想残り時間：一時停止中）")
    held = console.get("/projects/0/kbs/legal/index/status").json()["status"]
    time.sleep(2.0)
    paused = console.get("/projects/0/kbs/legal/index/status").json()
    assert paused["status"] == held and paused["chunks"] == state["chunks"]
    assert console.post("/projects/0/kbs/legal/index/resume", headers=ORIGIN).status_code == 303
    _wait(console)
    run = list_runs(home, "legal").runs[0]
    assert run.state == "succeeded" and run.paused_ms >= 2000
    started = datetime.fromisoformat(run.started_at)
    finished = datetime.fromisoformat(run.finished_at)
    assert run.took_ms <= (finished - started).total_seconds() * 1000 - 1500
    assert run.chunks_embedded == 6 and run.tokens_estimated > 0
    page = _index(console.get("/projects/0/kbs/legal").text)
    assert "一時停止 " in page and '<td class="num">6</td>' in page


def test_cancelling_a_paused_task(console, home, endpoint):
    endpoint.delay = 0.4
    console.post("/projects/0/kbs/legal/index/build", headers=ORIGIN)
    time.sleep(1.0)
    console.post("/projects/0/kbs/legal/index/pause", headers=ORIGIN)
    console.post("/projects/0/kbs/legal/index/cancel", headers=ORIGIN)
    _wait(console)
    assert list_runs(home, "legal").runs[0].state == "interrupted"


def test_live_counts_while_running(console, endpoint):
    endpoint.delay = 0.3
    console.post("/projects/0/kbs/legal/index/build", headers=ORIGIN)
    deadline = time.monotonic() + 30
    while console.get("/projects/0/kbs/legal/index/status").json().get("chunks", "0") == "0":
        assert time.monotonic() < deadline
        time.sleep(0.2)
    state = console.get("/projects/0/kbs/legal/index/status").json()
    assert int(state["chunks"].replace(",", "")) > 0
    assert int(state["tokens"].replace(",", "")) > 0
    _wait(console)


def test_an_older_history_gets_the_new_columns(home, endpoint):
    import sqlite3

    from smartrag.core.indexing.sync import sync_kb

    sync_kb(home, "legal")
    db_path = home.kb_dir("legal") / "history.db"
    with sqlite3.connect(db_path) as db:
        for column in ("chunks_embedded", "tokens_estimated", "paused_ms"):
            db.execute(f"ALTER TABLE runs DROP COLUMN {column}")
    run = list_runs(home, "legal").runs[0]
    assert run.chunks_embedded == 6 and run.tokens_estimated > 0


def test_a_task_with_parallel_embedding(console, home, endpoint, monkeypatch):
    monkeypatch.setenv("SMARTRAG_EMBEDDING_PARALLELISM", "4")
    endpoint.delay = 0.3
    console.post("/projects/0/kbs/legal/index/build", headers=ORIGIN)
    _wait(console)
    run = list_runs(home, "legal").runs[0]
    assert run.state == "succeeded", run.error
    assert run.chunks_embedded == 6 and endpoint.peak > 1


def test_cancelling_a_task_with_parallel_embedding(console, home, endpoint, monkeypatch):
    monkeypatch.setenv("SMARTRAG_EMBEDDING_PARALLELISM", "4")
    endpoint.delay = 1.0
    console.post("/projects/0/kbs/legal/index/build", headers=ORIGIN)
    time.sleep(1.5)
    started = time.monotonic()
    console.post("/projects/0/kbs/legal/index/cancel", headers=ORIGIN)
    _wait(console)
    assert time.monotonic() - started < 5
    run = list_runs(home, "legal").runs[0]
    assert run.state == "interrupted" and run.chunks_embedded < 6


def test_stopping_serve_stops_its_tasks(home, endpoint, monkeypatch):
    monkeypatch.setenv("SMARTRAG_EMBEDDING_PARALLELISM", "4")
    endpoint.delay = 1.0
    app = create_console_app(home.root, token=TOKEN, port=8610)
    with TestClient(app, base_url=BASE, follow_redirects=False) as client:
        client.get(f"/?token={TOKEN}")
        client.post("/projects/0/kbs/legal/index/build", headers=ORIGIN)
        time.sleep(1.5)
        process = app.state.jobs.current(home, "legal").process
    # The event loop has ended, as when serve stops; its tasks must still be found.
    started = time.monotonic()
    app.state.jobs.shutdown()
    assert time.monotonic() - started < 10 and not process.is_alive()
    assert list_runs(home, "legal").runs[0].state == "interrupted"


@pytest.mark.parametrize("parallelism", ["1", "4"])
def test_a_task_runs_while_serve_waits_for_its_parent(home, endpoint, parallelism):
    """The parent app holds stdin open for as long as it runs. On Windows, a child process
    given that same stdin blocks at startup, so this proves the most there."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("SMARTRAG_") or k in (URL_ENV, KEY_ENV)}
    env["SMARTRAG_EMBEDDING_PARALLELISM"] = parallelism
    proc, url, _lines = _start(["--home", str(home.root), "--console-port", "0",
                                "--exit-with-parent=true"], env, stdin=subprocess.PIPE)
    try:
        opener = _opener()
        opener.open(url, timeout=10).read()
        base = url.partition("/?")[0]
        opener.open(urllib.request.Request(f"{base}/projects/0/kbs/legal/index/build",
                                           data=b"", headers={"Origin": base}), timeout=10).read()
        deadline = time.monotonic() + 60
        while not list_runs(home, "legal").runs and time.monotonic() < deadline:
            time.sleep(0.2)
        assert [run.state for run in list_runs(home, "legal").runs] == ["succeeded"]
        assert proc.poll() is None
        proc.stdin.close()
        assert proc.wait(timeout=20) == 0
    finally:
        proc.kill()
        proc.wait()
        proc.stdout.close()
        proc.stderr.close()


def test_a_task_is_interrupted_once():
    from smartrag.interfaces.console.jobs import _interrupt_once

    handler = _interrupt_once()
    with pytest.raises(KeyboardInterrupt):
        handler(2, None)
    assert handler(2, None) is None  # the second one, during the run's clean-up, is ignored


def test_the_stop_watcher_never_blocks_in_event_wait(monkeypatch):
    """A process that exits inside `multiprocessing.Event.wait()` leaves `set()` in serve
    waiting forever, so the watcher only polls."""
    from smartrag.interfaces.console import jobs

    class Stop:
        def __init__(self) -> None:
            self.checks = 0

        def is_set(self) -> bool:
            self.checks += 1
            return self.checks > 2

        def wait(self, timeout=None):
            raise AssertionError("the watcher must not block in Event.wait()")

    interrupted = []
    monkeypatch.setattr(jobs._thread, "interrupt_main", lambda: interrupted.append(1))
    monkeypatch.setattr(jobs.time, "sleep", lambda _s: None)
    jobs._interrupt_when(Stop(), None)
    assert interrupted == [1]


def test_rebuild_from_the_console_embeds_everything_again(console, home, endpoint):
    console.post("/projects/0/kbs/legal/index/build", headers=ORIGIN)
    _wait(console)
    first = endpoint.requests
    section = _index(console.get("/projects/0/kbs/legal").text)
    assert "data-confirm=\"索引を一から作り直します" in section
    console.post("/projects/0/kbs/legal/index/build", headers=ORIGIN)
    _wait(console)
    rebuild = list_runs(home, "legal").runs[0]
    assert rebuild.operation == "reindex" and rebuild.state == "succeeded"
    assert rebuild.chunks_embedded == 6 and endpoint.requests > first
