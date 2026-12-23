"""`kb sync`: change detection, the deletion sweep, vector reuse, and the CLI."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time

import pytest
from typer.testing import CliRunner

from smartrag.errors import ConfigError, EmbedderUnavailable
from smartrag.index import SqliteIndex
from smartrag.kb import Home, add_source, remove_source
from smartrag.kb.sync import sync_kb


class FakeEmbedder:
    def __init__(self, dims: int = 8) -> None:
        self.dims = dims
        self.calls: list[int] = []

    def embed(self, texts, input_type):
        assert input_type == "document"
        self.calls.append(len(texts))
        return [[b / 255 for b in hashlib.sha256(t.encode()).digest()[:self.dims]]
                for t in texts]


@pytest.fixture
def home(tmp_path):
    home = Home(tmp_path / "home")
    home.new("legal")
    return home


@pytest.fixture
def docs(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "規程.txt").write_text("第3章 休暇\n\n" + "社員は年休を取得できる。" * 20 + "\n",
                                   encoding="utf-8")
    (root / "notes.md").write_text("# Notes\n\nShort note about holidays.\n", encoding="utf-8")
    (root / "image.png").write_bytes(b"\x89PNG")
    return root


def _store(home):
    return SqliteIndex.open(home.project_dir / "legal" / "index.db", readonly=True)


def test_first_sync_indexes_and_records_skips(home, docs):
    add_source(home, "legal", "docs", str(docs))
    embedder = FakeEmbedder()
    report = sync_kb(home, "legal", embedder=embedder)
    assert report.counts.added == 2 and report.counts.skipped == 1
    assert report.issues[0].path == "image.png" and "unsupported" in report.issues[0].reason
    assert report.chunks_embedded == report.chunks_written > 0
    stats = _store(home).stats()
    assert (stats.ok, stats.skipped, stats.vector_space, stats.dimensions) == \
        (2, 1, "cl-nagoya/ruri-v3-310m|768|field:input_type", 768)
    assert report.vector_space == stats.vector_space
    assert report.report_path
    with open(report.report_path, encoding="utf-8") as handle:
        assert json.load(handle)["kb"] == "legal"


def test_tokens_embedded_count_only_new_chunks(home, docs):
    from smartrag.cli.run import _render_sync

    add_source(home, "legal", "docs", str(docs))
    events: list[dict] = []
    report = sync_kb(home, "legal", embedder=FakeEmbedder(), progress=events.append)
    # an embedder that cannot count: everything sent is Smart RAG's estimate
    assert report.tokens_embedded == report.tokens_embedded_estimated > 0
    documents = [e for e in events if e["event"] == "document"]
    assert sum(e["tokens"] for e in documents) == report.tokens_embedded
    assert "(estimated by Smart RAG)" in _render_sync(report)
    (docs / "notes.md").write_text("# Notes\n\nA changed note.\n", encoding="utf-8")
    again = sync_kb(home, "legal", embedder=FakeEmbedder())
    assert 0 < again.tokens_embedded < report.tokens_embedded  # the unchanged file costs none


def test_text_files_without_an_extractor_are_indexed_and_binaries_skipped(home, docs):
    (docs / "tool.py").write_text("def 休暇():\n    return '年休'\n", encoding="utf-8")
    (docs / "blob.dat").write_bytes(b"\x00" * 64)
    add_source(home, "legal", "docs", str(docs))
    report = sync_kb(home, "legal", embedder=FakeEmbedder())
    assert report.counts.added == 3
    assert {issue.path for issue in report.issues} == {"image.png", "blob.dat"}


def test_files_skipped_by_an_older_extractor_are_checked_again(home, docs, monkeypatch):
    import smartrag.kb.sync as sync_module

    (docs / "config.yaml").write_text("休暇: 年10日\n", encoding="utf-8")
    add_source(home, "legal", "docs", str(docs))
    monkeypatch.setattr(sync_module, "unsupported_reason",
                        lambda path: "unsupported file type .yaml"
                        if path.suffix == ".yaml" else None)
    monkeypatch.setattr(sync_module, "EXTRACTOR_VERSION", "old")
    assert sync_kb(home, "legal", embedder=FakeEmbedder()).counts.skipped == 2  # and image.png
    monkeypatch.undo()
    embedder = FakeEmbedder()
    report = sync_kb(home, "legal", embedder=embedder)
    assert (report.counts.updated, report.counts.skipped) == (3, 1)  # config.yaml now ok
    assert report.chunks_embedded == 1, "only the new file's chunk is embedded"


def test_unchanged_files_are_not_reprocessed_or_retried(home, docs):
    add_source(home, "legal", "docs", str(docs))
    sync_kb(home, "legal", embedder=FakeEmbedder())
    embedder = FakeEmbedder()
    again = sync_kb(home, "legal", embedder=embedder)
    assert again.counts.unchanged == 3 and again.counts.skipped == 0
    assert embedder.calls == []


def test_a_touched_file_with_the_same_bytes_is_only_restamped(home, docs):
    add_source(home, "legal", "docs", str(docs))
    sync_kb(home, "legal", embedder=FakeEmbedder())
    stat = (docs / "notes.md").stat()
    os.utime(docs / "notes.md", ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    embedder = FakeEmbedder()
    report = sync_kb(home, "legal", embedder=embedder)
    assert report.counts.unchanged == 3 and embedder.calls == []


def test_an_edit_reembeds_only_changed_chunks(home, docs):
    add_source(home, "legal", "docs", str(docs))
    first = sync_kb(home, "legal", embedder=FakeEmbedder())
    with open(docs / "notes.md", "a", encoding="utf-8") as handle:
        handle.write("\n## Added\n\nA new paragraph.\n")
    embedder = FakeEmbedder()
    report = sync_kb(home, "legal", embedder=embedder)
    assert report.counts.updated == 1 and report.counts.unchanged == 2
    assert 0 < report.chunks_embedded < first.chunks_written + 1
    assert sum(embedder.calls) == report.chunks_embedded


def test_deleted_files_are_swept(home, docs):
    add_source(home, "legal", "docs", str(docs))
    sync_kb(home, "legal", embedder=FakeEmbedder())
    (docs / "notes.md").unlink()
    report = sync_kb(home, "legal", embedder=FakeEmbedder())
    assert report.counts.removed == 1 and _store(home).stats().ok == 1


def test_an_unavailable_source_removes_nothing(home, docs, tmp_path):
    add_source(home, "legal", "docs", str(docs))
    sync_kb(home, "legal", embedder=FakeEmbedder())
    docs.rename(tmp_path / "unmounted")
    report = sync_kb(home, "legal", embedder=FakeEmbedder())
    assert report.counts.removed == 0
    source = next(s for s in report.sources if s.source == "docs")
    assert not source.complete and "kept" in (source.note or "")
    assert _store(home).stats().ok == 2


def test_dry_run_writes_nothing(home, docs):
    add_source(home, "legal", "docs", str(docs))
    report = sync_kb(home, "legal", dry_run=True)
    assert report.dry_run and report.counts.added == 2 and report.tokens_estimated > 0
    assert not (home.project_dir / "legal" / "index.db").exists()
    assert list((home.project_dir / "legal" / "runs").iterdir()) == []


def _switch_model(home, kb, old, new):
    path = home.project_dir / kb / "config.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")


def test_a_model_in_another_vector_space_stops_the_sync(home, docs):
    add_source(home, "legal", "docs", str(docs))
    sync_kb(home, "legal", embedder=FakeEmbedder())
    _switch_model(home, "legal", "ruri-v3-310m@8k", "harrier-oss-v1-0.6b@8k")
    with pytest.raises(ConfigError, match="cannot be mixed"):
        sync_kb(home, "legal", embedder=FakeEmbedder())


def test_a_profile_in_the_same_vector_space_keeps_every_vector(home, docs):
    home.new("multi", model_profile_id="harrier-oss-v1-0.6b@32k")
    add_source(home, "multi", "docs", str(docs))
    first = sync_kb(home, "multi", embedder=FakeEmbedder())
    _switch_model(home, "multi", "harrier-oss-v1-0.6b@32k", "harrier-oss-v1-0.6b@8k")
    embedder = FakeEmbedder()
    second = sync_kb(home, "multi", embedder=embedder, force=True)  # every file processed
    assert second.vector_space == first.vector_space
    assert second.counts.updated == 2 and embedder.calls == []
    assert second.chunks_reused == first.chunks_written
    store = SqliteIndex.open(home.project_dir / "multi" / "index.db", readonly=True)
    assert store.meta("model_profile_id") == "harrier-oss-v1-0.6b@8k"
    store.close()


def test_a_failed_request_counts_in_the_embed_time(home, docs):
    class Slow(FakeEmbedder):
        def embed(self, texts, input_type):
            time.sleep(0.2)
            raise EmbedderUnavailable("HTTP 429: slow down")

    add_source(home, "legal", "docs", str(docs))
    report = sync_kb(home, "legal", embedder=Slow())
    assert report.error == "HTTP 429: slow down"
    assert report.timings_ms["embed"] >= 200


class Throttled(FakeEmbedder):
    """Reports one rate-limit wait per request, as the HTTP embedder does when adapting."""

    on_wait = None

    def embed(self, texts, input_type):
        if self.on_wait is not None:
            self.on_wait(1.5, "rate_limited")
        return super().embed(texts, input_type)


def test_rate_limit_waits_are_shown_and_counted(home, docs):
    add_source(home, "legal", "docs", str(docs))
    events: list[dict] = []
    embedder = Throttled()
    report = sync_kb(home, "legal", embedder=embedder, progress=events.append)
    waits = [e for e in events if e["event"] == "wait"]
    assert report.adapt_to_rate_limit and report.rate_limit_waits == len(embedder.calls) > 0
    assert waits[0] == {"event": "wait", "seconds": 1.5, "kind": "rate_limited"}
    assert report.rate_limit_wait_ms == 1500 * report.rate_limit_waits


def test_not_adapting_leaves_the_embedder_alone(home, docs):
    add_source(home, "legal", "docs", str(docs))
    embedder = Throttled()
    report = sync_kb(home, "legal", embedder=embedder, adapt_to_rate_limit=False)
    assert embedder.on_wait is None and report.rate_limit_waits == 0
    assert not report.adapt_to_rate_limit


def test_removing_a_source_removes_its_documents(home, docs):
    add_source(home, "legal", "docs", str(docs))
    sync_kb(home, "legal", embedder=FakeEmbedder())
    removed = remove_source(home, "legal", "docs")
    assert removed.documents_removed == 3
    db = sqlite3.connect(home.project_dir / "legal" / "index.db")
    assert db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
    assert db.execute("SELECT COUNT(*) FROM contents").fetchone()[0] == 0


def test_identical_files_share_vectors(home, tmp_path):
    root = tmp_path / "dup"
    root.mkdir()
    for name in ("a.txt", "b.txt"):
        (root / name).write_text("同じ内容の文書です。" * 30, encoding="utf-8")
    add_source(home, "legal", "dup", str(root))
    embedder = FakeEmbedder()
    report = sync_kb(home, "legal", embedder=embedder)
    assert report.counts.added == 2 and report.chunks_reused == report.chunks_written // 2


def test_keyword_search_over_the_index(home, docs):
    from smartrag.index import fts_query

    add_source(home, "legal", "docs", str(docs))
    sync_kb(home, "legal", embedder=FakeEmbedder())
    db = sqlite3.connect(home.project_dir / "legal" / "index.db")
    hits = db.execute("SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH ?",
                      (fts_query("年休"),)).fetchall()
    assert hits


def test_cli_dry_run_json_lines_and_exit_codes(home, docs, monkeypatch):
    from smartrag.cli.main import app

    add_source(home, "legal", "docs", str(docs))
    result = CliRunner().invoke(app, ["run", "--home", str(home.root), "--format", "json",
                                      "kb", "sync", "--kb", "legal", "--dry-run"])
    lines = [json.loads(line) for line in result.stdout.splitlines()]
    assert lines[0]["event"] == "source"
    # every source is listed before the plan gives the total
    sources = [e for e in lines if e.get("event") == "source"]
    assert lines[len(sources)] == {"event": "plan", "files": sum(e["files"] for e in sources)}
    assert any(e.get("event") == "document" for e in lines)
    assert lines[-1]["counts"]["added"] == 2
    assert result.exit_code == 3  # image.png was skipped


def test_a_new_pipeline_version_never_reads_stale_text(home, tmp_path, monkeypatch):
    """Regression: extracted text was keyed by the file's bytes alone, so re-extracting
    an unchanged file with a newer extractor kept the old text under the new chunks."""
    import smartrag.kb.sync as sync_module
    from smartrag.extract.units import Extracted, Unit
    from smartrag.search import read_chunk

    root = tmp_path / "one"
    root.mkdir()
    (root / "a.txt").write_text("placeholder", encoding="utf-8")
    add_source(home, "legal", "one", str(root))
    monkeypatch.setattr(sync_module, "extract",
                        lambda path: Extracted(units=[Unit("old wording of the text")]))
    sync_kb(home, "legal", embedder=FakeEmbedder())

    monkeypatch.setattr(sync_module, "extract",
                        lambda path: Extracted(units=[Unit("brand new wording, longer than before")]))
    monkeypatch.setattr(sync_module, "pipeline_version", lambda config: "v-next")
    report = sync_kb(home, "legal", embedder=FakeEmbedder())
    assert report.counts.updated == 1

    db = sqlite3.connect(home.project_dir / "legal" / "index.db")
    chunk_id = db.execute("SELECT chunk_id FROM chunks").fetchone()[0]
    read = read_chunk(home, "legal", chunk_id)
    assert read.chunks[0].text == "brand new wording, longer than before"


def test_the_gate_pauses_between_documents_and_is_not_work(tmp_path):
    import time as _time

    from smartrag.kb import Home, add_source
    from smartrag.kb.sync import sync_kb
    from tests.test_search_read import CharEmbedder

    home = Home(tmp_path / "home")
    docs = tmp_path / "docs"
    docs.mkdir()
    for n in range(3):
        (docs / f"d{n}.md").write_text(f"# D{n}\n\n本文{n}\n", encoding="utf-8")
    home.new("k")
    add_source(home, "k", "docs", str(docs))
    calls, events = [], []
    report = sync_kb(home, "k", embedder=CharEmbedder(), progress=events.append,
                     gate=lambda: (calls.append(1), _time.sleep(0.3)))
    assert len(calls) == 3 and report.paused_ms >= 850
    documents = [e for e in events if e["event"] == "document"]
    assert documents[-1]["run_chunks_embedded"] == report.chunks_embedded
    assert documents[-1]["run_tokens_estimated"] == report.tokens_estimated


def test_embedding_parallelism_comes_from_option_variable_then_config(tmp_path, monkeypatch):
    from smartrag.errors import InvalidRequest
    from smartrag.kb import Home, add_source
    from smartrag.kb.sync import embedding_parallelism_setting, sync_kb

    home = Home(tmp_path / "home")
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\ntext\n", encoding="utf-8")
    home.new("k")
    add_source(home, "k", "docs", str(docs))
    path = home.kb_dir("k") / "config.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace("parallelism: 1", "parallelism: 3"),
                    encoding="utf-8")
    config = home.load("k")
    monkeypatch.delenv("SMARTRAG_EMBEDDING_PARALLELISM", raising=False)
    assert embedding_parallelism_setting(None, config) == 3
    monkeypatch.setenv("SMARTRAG_EMBEDDING_PARALLELISM", " 4 ")
    assert embedding_parallelism_setting(None, config) == 4
    assert embedding_parallelism_setting(2, config) == 2
    assert sync_kb(home, "k", dry_run=True).embedding_parallelism == 4
    monkeypatch.setenv("SMARTRAG_EMBEDDING_PARALLELISM", "")
    assert embedding_parallelism_setting(None, config) == 3
    for bad in ("0", "-1", "two", "1.5", "5", "400"):
        monkeypatch.setenv("SMARTRAG_EMBEDDING_PARALLELISM", bad)
        with pytest.raises(InvalidRequest, match="SMARTRAG_EMBEDDING_PARALLELISM"):
            sync_kb(home, "k", dry_run=True)


def test_embedding_parallelism_from_an_env_file(tmp_path, monkeypatch):
    import json

    from typer.testing import CliRunner

    from smartrag.cli.main import app

    for name in ("SMARTRAG_EMBEDDING_PARALLELISM", "SMARTRAG_HOME"):
        monkeypatch.delenv(name, raising=False)  # restored after the test; --env sets them
    home = tmp_path / "home"
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\ntext\n", encoding="utf-8")
    env = tmp_path / "test.env"
    env.write_text(f"SMARTRAG_HOME={home}\nSMARTRAG_EMBEDDING_PARALLELISM=4\n", encoding="utf-8")
    runner = CliRunner()
    run = ["run", "--env", str(env), "--format", "json"]
    assert runner.invoke(app, [*run, "kb", "new", "--kb", "k"]).exit_code == 0
    assert runner.invoke(app, [*run, "source", "add", "--kb", "k", "--source", "d",
                               str(docs)]).exit_code == 0
    result = runner.invoke(app, [*run, "kb", "sync", "--kb", "k", "--dry-run"])
    assert json.loads(result.stdout.splitlines()[-1])["embedding_parallelism"] == 4
    result = runner.invoke(app, [*run, "kb", "sync", "--kb", "k", "--dry-run",
                                 "--embedding-parallelism", "2"])
    assert json.loads(result.stdout.splitlines()[-1])["embedding_parallelism"] == 2


def test_embedding_parallelism_is_at_most_four_everywhere(tmp_path):
    from typer.testing import CliRunner

    from smartrag.cli.main import app
    from smartrag.errors import InvalidRequest
    from smartrag.kb import Home
    from smartrag.kb.config import MAX_EMBEDDING_PARALLELISM
    from smartrag.kb.sync import sync_kb

    assert MAX_EMBEDDING_PARALLELISM == 4
    home = Home(tmp_path / "home")
    home.new("k")
    with pytest.raises(InvalidRequest, match="from 1 to 4"):
        sync_kb(home, "k", dry_run=True, embedding_parallelism=5)
    assert sync_kb(home, "k", dry_run=True, embedding_parallelism=4).embedding_parallelism == 4
    result = CliRunner().invoke(app, ["run", "--home", str(home.root), "kb", "sync", "--kb", "k",
                                      "--dry-run", "--embedding-parallelism", "5"])
    assert result.exit_code == 2
    path = home.kb_dir("k") / "config.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace("parallelism: 1", "parallelism: 5"),
                    encoding="utf-8")
    listed = home.list().kbs[0]
    assert listed.status == "config_error" and "parallelism" in listed.error
