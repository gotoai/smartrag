"""`kb sync`: the delta of each source, what is done with it, and the CLI."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time

import pytest
from typer.testing import CliRunner

from smartrag.core.errors import ConfigError, EmbedderUnavailable
from smartrag.core.indexing.sync import sync_kb
from smartrag.core.kb import Home, add_source, remove_source, update_source
from smartrag.core.search import search_kb
from smartrag.core.util.indexdb import SqliteIndex
from smartrag.core.util.storage.local import LocalFolder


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


def _rows(home, columns="path, status", where="1 = 1"):
    db = sqlite3.connect(home.project_dir / "legal" / "index.db")
    try:
        return db.execute(f"SELECT {columns} FROM documents WHERE {where} "
                          "ORDER BY path").fetchall()
    finally:
        db.close()


@pytest.fixture
def reads(monkeypatch):
    """The keys of the objects a sync opens."""
    opened: list[str] = []
    real = LocalFolder.read_object

    def read_object(self, key, **options):
        opened.append(key)
        return real(self, key, **options)

    monkeypatch.setattr(LocalFolder, "read_object", read_object)
    return opened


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


def test_a_document_is_stored_under_its_key_with_its_tag_and_hash(home, docs):
    (docs / "sub").mkdir()
    (docs / "sub" / "memo.md").write_text("# Memo\n\n本文です。\n", encoding="utf-8")
    add_source(home, "legal", "docs", str(docs))
    sync_kb(home, "legal", embedder=FakeEmbedder())
    info = (docs / "sub" / "memo.md").stat()
    row = _rows(home, "object_key, parent_key, name, path, content_tag, size, modified_ns, "
                      "content_hash, file_type", "name = 'memo.md'")[0]
    assert row == ("sub/memo.md", "sub", "memo.md", "sub/memo.md",
                   f"{info.st_size}:{info.st_mtime_ns}", info.st_size, info.st_mtime_ns,
                   hashlib.sha256((docs / "sub" / "memo.md").read_bytes()).hexdigest(), "md")
    store = _store(home)
    state = store.source_state("docs")
    assert (state.dialect, state.root_kind, state.delta_token) == ("local_folder", "folder", "0")
    assert state.synced_at and state.settings_digest
    assert store.meta("pipeline_version_hash")
    store.close()


def test_tokens_embedded_count_only_new_chunks(home, docs):
    from smartrag.interfaces.cli.run import _render_sync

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


def test_unchanged_files_are_not_opened_or_retried(home, docs, reads):
    add_source(home, "legal", "docs", str(docs))
    sync_kb(home, "legal", embedder=FakeEmbedder())
    assert sorted(reads) == ["image.png", "notes.md", "規程.txt"]
    reads.clear()
    embedder = FakeEmbedder()
    events: list[dict] = []
    again = sync_kb(home, "legal", embedder=embedder, progress=events.append)
    assert again.counts.unchanged == 3 and again.counts.skipped == 0
    assert embedder.calls == [] and reads == []  # the skipped image.png is not tried again
    assert again.sources[0].files == 3
    assert {"event": "plan", "files": 0} in events
    assert not [e for e in events if e["event"] == "document"]


def test_a_touched_file_with_the_same_bytes_is_only_restamped(home, docs, reads):
    add_source(home, "legal", "docs", str(docs))
    sync_kb(home, "legal", embedder=FakeEmbedder())
    indexed_at = _rows(home, "indexed_at", "name = 'notes.md'")
    stat = (docs / "notes.md").stat()
    os.utime(docs / "notes.md", ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    reads.clear()
    embedder = FakeEmbedder()
    report = sync_kb(home, "legal", embedder=embedder)
    assert report.counts.unchanged == 3 and embedder.calls == []
    assert reads == ["notes.md"]  # read once, to see that its bytes are the same
    assert _rows(home, "content_tag, modified_ns", "name = 'notes.md'") == [
        (f"{stat.st_size}:{stat.st_mtime_ns + 10**9}", stat.st_mtime_ns + 10**9)]
    assert _rows(home, "indexed_at", "name = 'notes.md'") == indexed_at
    reads.clear()
    assert sync_kb(home, "legal", embedder=embedder).counts.unchanged == 3 and reads == []


def test_an_edited_document_is_embedded_again_in_full(home, docs):
    add_source(home, "legal", "docs", str(docs))
    sync_kb(home, "legal", embedder=FakeEmbedder())
    with open(docs / "規程.txt", "a", encoding="utf-8") as handle:
        handle.write("\n第4章 手当\n\n" + "通勤手当を支給する。" * 20 + "\n")
    embedder = FakeEmbedder()
    report = sync_kb(home, "legal", embedder=embedder)
    assert report.counts.updated == 1 and report.counts.unchanged == 2
    chunks = _rows(home, "chunk_count", "name = '規程.txt'")[0][0]
    assert chunks > 1 and report.chunks_written == report.chunks_embedded == chunks
    assert report.chunks_reused == 0 and sum(embedder.calls) == chunks
    assert search_kb(home, "legal", "通勤手当", search_mode="keyword").results


def test_a_file_that_failed_is_not_tried_again_until_it_changes(home, docs, reads, monkeypatch):
    import smartrag.core.indexing.sync as sync_module
    from smartrag.core.util.extract.tabular import ExtractError

    real = sync_module.extract

    def extract(path):
        if path.name == "notes.md" and "Short" in path.read_text(encoding="utf-8"):
            raise ExtractError("the file is damaged")
        return real(path)

    monkeypatch.setattr(sync_module, "extract", extract)
    add_source(home, "legal", "docs", str(docs))
    report = sync_kb(home, "legal", embedder=FakeEmbedder())
    assert report.counts.failed == 1 and report.counts.added == 1
    assert _rows(home, "status, reason", "name = 'notes.md'") == [
        ("failed", "the file is damaged")]
    reads.clear()
    again = sync_kb(home, "legal", embedder=FakeEmbedder())
    assert again.counts.failed == 0 and again.counts.unchanged == 3 and reads == []
    (docs / "notes.md").write_text("# Notes\n\nA repaired note about holidays.\n",
                                   encoding="utf-8")
    repaired = sync_kb(home, "legal", embedder=FakeEmbedder())
    assert repaired.counts.updated == 1 and reads == ["notes.md"]
    assert _rows(home, "status, reason", "name = 'notes.md'") == [("ok", None)]


def test_a_renamed_file_is_one_removed_and_one_added(home, docs):
    add_source(home, "legal", "docs", str(docs))
    sync_kb(home, "legal", embedder=FakeEmbedder())
    (docs / "notes.md").rename(docs / "memo.md")
    report = sync_kb(home, "legal", embedder=FakeEmbedder())
    assert (report.counts.added, report.counts.removed, report.counts.unchanged) == (1, 1, 2)
    assert [row[0] for row in _rows(home)] == ["image.png", "memo.md", "規程.txt"]


def test_a_file_changed_between_the_listing_and_the_read_keeps_the_tag_of_its_bytes(
        home, docs, monkeypatch):
    add_source(home, "legal", "docs", str(docs))
    real = LocalFolder.read_object

    def read_object(self, key, **options):
        if key == "notes.md":
            (docs / "notes.md").write_text("# Notes\n\nWritten after the listing.\n",
                                           encoding="utf-8")
        return real(self, key, **options)

    monkeypatch.setattr(LocalFolder, "read_object", read_object)
    sync_kb(home, "legal", embedder=FakeEmbedder())
    monkeypatch.undo()
    info = (docs / "notes.md").stat()
    assert _rows(home, "content_tag, size, modified_ns, content_hash", "name = 'notes.md'") == [
        (f"{info.st_size}:{info.st_mtime_ns}", info.st_size, info.st_mtime_ns,
         hashlib.sha256((docs / "notes.md").read_bytes()).hexdigest())]
    assert sync_kb(home, "legal", embedder=FakeEmbedder()).counts.unchanged == 3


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
    assert not source.complete
    assert "not mounted?" in source.note and "nothing of this source was changed" in source.note
    assert report.attributes[0].status == "kept"
    assert _store(home).stats().ok == 2


@pytest.mark.parametrize("dry_run", [False, True])
def test_an_unavailable_source_fails_the_run_and_the_others_are_synced(home, docs, tmp_path,
                                                                       monkeypatch, dry_run):
    from smartrag.interfaces.cli.main import app

    (tmp_path / "gone").mkdir()
    add_source(home, "legal", "gone", str(tmp_path / "gone"))
    add_source(home, "legal", "docs", str(docs))
    (tmp_path / "gone").rmdir()
    monkeypatch.setattr("smartrag.core.indexing.sync.open_embedder", lambda *_a, **_k: FakeEmbedder())
    result = CliRunner().invoke(app, ["run", "--home", str(home.root), "kb", "sync", "--kb",
                                      "legal", *(["--dry-run"] if dry_run else [])])
    assert result.exit_code == 1 and "error: source 'gone': " in result.stdout
    assert "2 added" in result.stdout
    if not dry_run:
        assert result.stdout.startswith("Sync incomplete: kb 'legal'")
        assert _store(home).stats().ok == 2


def test_a_file_with_only_headings_is_found(home, docs):
    (docs / "title.md").write_text("# Parking permits\n\n## Visitors\n", encoding="utf-8")
    add_source(home, "legal", "docs", str(docs))
    assert sync_kb(home, "legal", embedder=FakeEmbedder()).counts.added == 3
    for query in ("parking", "visitors"):
        hits = search_kb(home, "legal", query, search_mode="keyword", include=["text"]).results
        assert [hit.text for hit in hits] == ["Parking permits\nVisitors"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every folder")
def test_a_folder_that_cannot_be_read_removes_nothing(home, docs):
    (docs / "sub").mkdir()
    (docs / "sub" / "memo.md").write_text("# Memo\n\n本文です。\n", encoding="utf-8")
    add_source(home, "legal", "docs", str(docs))
    sync_kb(home, "legal", embedder=FakeEmbedder())
    (docs / "notes.md").unlink()
    (docs / "new.md").write_text("# New\n\n追加の文書。\n", encoding="utf-8")
    (docs / "sub").chmod(0)
    try:
        report = sync_kb(home, "legal", embedder=FakeEmbedder())
    finally:
        (docs / "sub").chmod(0o755)
    source = report.sources[0]
    assert not source.complete and "2 documents not seen were kept" in source.note
    assert report.counts.removed == 0 and report.counts.added == 1  # new files still come in
    assert [row[0] for row in _rows(home)] == [
        "image.png", "new.md", "notes.md", "sub/memo.md", "規程.txt"]
    report = sync_kb(home, "legal", embedder=FakeEmbedder())
    assert report.sources[0].complete and report.counts.removed == 1


def test_a_source_that_lists_as_empty_loses_its_documents(home, docs, tmp_path):
    add_source(home, "legal", "docs", str(docs))
    sync_kb(home, "legal", embedder=FakeEmbedder())
    docs.rename(tmp_path / "unmounted")
    docs.mkdir()  # the empty folder an unmounted share leaves behind
    report = sync_kb(home, "legal", embedder=FakeEmbedder())
    assert report.sources[0].complete and report.counts.removed == 3
    assert _rows(home) == []


def test_changed_patterns_take_effect_at_the_next_sync(home, docs):
    add_source(home, "legal", "docs", str(docs))
    sync_kb(home, "legal", embedder=FakeEmbedder())
    update_source(home, "legal", "docs", exclude=["*.md"])
    report = sync_kb(home, "legal", embedder=FakeEmbedder())
    assert (report.counts.removed, report.counts.added) == (1, 0)
    assert [row[0] for row in _rows(home)] == ["image.png", "規程.txt"]
    update_source(home, "legal", "docs", exclude=[])
    report = sync_kb(home, "legal", embedder=FakeEmbedder())
    assert (report.counts.removed, report.counts.added) == (0, 1)
    update_source(home, "legal", "docs", include=["*.md"])
    report = sync_kb(home, "legal", embedder=FakeEmbedder())
    assert report.counts.removed == 2 and [row[0] for row in _rows(home)] == ["notes.md"]


def test_a_one_file_source(home, docs):
    add_source(home, "legal", "one", str(docs / "notes.md"))
    report = sync_kb(home, "legal", embedder=FakeEmbedder())
    assert report.counts.added == 1 and report.sources[0].files == 1
    assert _rows(home, "object_key, path") == [("notes.md", "notes.md")]
    store = _store(home)
    assert store.source_state("one").root_kind == "file"
    store.close()
    hit = search_kb(home, "legal", "holidays", search_mode="keyword").results[0]
    assert hit.citation.file_path == str(docs / "notes.md")
    assert sync_kb(home, "legal", embedder=FakeEmbedder()).counts.unchanged == 1


def test_a_citation_gives_the_full_path_built_from_the_source(home, docs):
    (docs / "sub").mkdir()
    (docs / "sub" / "memo.md").write_text("# Memo\n\n出張の精算について。\n", encoding="utf-8")
    add_source(home, "legal", "docs", str(docs))
    sync_kb(home, "legal", embedder=FakeEmbedder())
    hit = search_kb(home, "legal", "出張", search_mode="keyword").results[0]
    assert hit.citation.path == "sub/memo.md"
    assert hit.citation.file_path == str(docs / "sub" / "memo.md")


class FailsAfter(FakeEmbedder):
    def __init__(self, requests: int) -> None:
        super().__init__()
        self.left = requests

    def embed(self, texts, input_type):
        if self.left <= 0:
            raise EmbedderUnavailable("endpoint down")
        self.left -= 1
        return super().embed(texts, input_type)


def test_a_stopped_sync_is_continued_by_the_next(home, docs, reads):
    (docs / "more.md").write_text("# More\n\n追加の文書。\n", encoding="utf-8")
    add_source(home, "legal", "docs", str(docs))
    stopped = sync_kb(home, "legal", embedder=FailsAfter(1))
    assert stopped.error == "endpoint down" and stopped.counts.added == 1
    store = _store(home)
    assert store.source_state("docs").synced_at == ""  # opened, never finished
    store.close()
    done = {row[0] for row in _rows(home)}
    reads.clear()
    report = sync_kb(home, "legal", embedder=FakeEmbedder())
    assert report.error is None and report.counts.added == 2
    assert not done & set(reads)  # what the stopped run wrote is not read again
    assert _store(home).source_state("docs").synced_at


def test_dry_run_writes_nothing(home, docs):
    add_source(home, "legal", "docs", str(docs))
    report = sync_kb(home, "legal", dry_run=True)
    assert report.dry_run and report.counts.added == 2 and report.tokens_estimated > 0
    assert not (home.project_dir / "legal" / "index.db").exists()
    assert list((home.project_dir / "legal" / "runs").iterdir()) == []


def test_dry_run_reports_the_delta_of_an_indexed_kb(home, docs):
    add_source(home, "legal", "docs", str(docs))
    sync_kb(home, "legal", embedder=FakeEmbedder())
    before = _rows(home, "path, content_tag, indexed_at")
    (docs / "notes.md").unlink()
    (docs / "new.md").write_text("# New\n\n追加の文書。\n", encoding="utf-8")
    with open(docs / "規程.txt", "a", encoding="utf-8") as handle:
        handle.write("追記。\n")
    report = sync_kb(home, "legal", dry_run=True)
    counts = report.counts
    assert (counts.added, counts.updated, counts.removed, counts.unchanged) == (1, 1, 1, 1)
    assert _rows(home, "path, content_tag, indexed_at") == before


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
    second = sync_kb(home, "multi", embedder=embedder)
    assert second.vector_space == first.vector_space
    assert second.counts.unchanged == 3 and embedder.calls == []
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
    assert db.execute("SELECT COUNT(*) FROM source_state").fetchone()[0] == 0


def test_a_source_taken_out_of_the_config_by_hand_is_swept(home, docs, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "a.md").write_text("# A\n\n別の文書。\n", encoding="utf-8")
    add_source(home, "legal", "docs", str(docs))
    add_source(home, "legal", "other", str(other))
    sync_kb(home, "legal", embedder=FakeEmbedder())
    config = home.project_dir / "legal" / "config.yaml"
    text = config.read_text(encoding="utf-8")
    config.write_text(text[:text.index("  - id: other")] + text[text.index("agent:"):],
                      encoding="utf-8")
    report = sync_kb(home, "legal", embedder=FakeEmbedder())
    swept = next(s for s in report.sources if s.source == "other")
    assert swept.removed == 1 and report.counts.removed == 1
    store = _store(home)
    assert store.source_ids() == {"docs"}
    store.close()


def test_identical_files_share_their_text_and_each_is_embedded(home, tmp_path):
    root = tmp_path / "dup"
    root.mkdir()
    for name in ("a.txt", "b.txt"):
        (root / name).write_text("同じ内容の文書です。" * 30, encoding="utf-8")
    add_source(home, "legal", "dup", str(root))
    embedder = FakeEmbedder()
    report = sync_kb(home, "legal", embedder=embedder)
    assert report.counts.added == 2
    assert report.chunks_embedded == report.chunks_written and report.chunks_reused == 0
    db = sqlite3.connect(home.project_dir / "legal" / "index.db")
    assert db.execute("SELECT COUNT(*) FROM contents").fetchone()[0] == 1


def test_keyword_search_over_the_index(home, docs):
    from smartrag.core.util.indexdb import fts_query

    add_source(home, "legal", "docs", str(docs))
    sync_kb(home, "legal", embedder=FakeEmbedder())
    db = sqlite3.connect(home.project_dir / "legal" / "index.db")
    hits = db.execute("SELECT rowid FROM chunk_fts WHERE chunk_fts MATCH ?",
                      (fts_query("年休"),)).fetchall()
    assert hits


def test_cli_dry_run_json_lines_and_exit_codes(home, docs, monkeypatch):
    from smartrag.interfaces.cli.main import app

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


def test_an_index_of_another_pipeline_version_hash_is_not_added_to(home, docs, monkeypatch):
    import smartrag.core.indexing.sync as sync_module

    add_source(home, "legal", "docs", str(docs))
    sync_kb(home, "legal", embedder=FakeEmbedder())
    (docs / "new.md").write_text("# New\n\n追加の文書。\n", encoding="utf-8")
    monkeypatch.setattr(sync_module, "EXTRACTOR_VERSION", "another")
    with pytest.raises(ConfigError, match="pipeline version hash"):
        sync_kb(home, "legal", embedder=FakeEmbedder())
    assert len(_rows(home)) == 3
    assert search_kb(home, "legal", "holidays", search_mode="keyword").results
    monkeypatch.undo()
    assert sync_kb(home, "legal", embedder=FakeEmbedder()).counts.added == 1


def test_the_gate_pauses_between_documents_and_is_not_work(tmp_path):
    import time as _time

    from smartrag.core.indexing.sync import sync_kb
    from smartrag.core.kb import Home, add_source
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
    from smartrag.core.errors import InvalidRequest
    from smartrag.core.indexing.sync import embedding_parallelism_setting, sync_kb
    from smartrag.core.kb import Home, add_source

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

    from smartrag.interfaces.cli.main import app

    for name in ("SMARTRAG_EMBEDDING_PARALLELISM", "SMARTRAG_HOME"):
        monkeypatch.setenv(name, "")  # so that it is restored after the test; --env sets it
        monkeypatch.delenv(name)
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

    from smartrag.core.errors import InvalidRequest
    from smartrag.core.indexing.sync import sync_kb
    from smartrag.core.kb import Home
    from smartrag.core.kb.config import MAX_EMBEDDING_PARALLELISM
    from smartrag.interfaces.cli.main import app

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


def test_the_same_bytes_under_another_extension_have_their_own_text(home, tmp_path):
    root = tmp_path / "pages"
    root.mkdir()
    page = "<html><body><h1>Rules</h1><p>Holiday rules apply to all staff.</p></body></html>"
    (root / "a.txt").write_text(page, encoding="utf-8")
    add_source(home, "legal", "pages", str(root))
    sync_kb(home, "legal", embedder=FakeEmbedder())
    (root / "a.txt").rename(root / "a.html")
    sync_kb(home, "legal", embedder=FakeEmbedder())
    hits = search_kb(home, "legal", "holiday", search_mode="keyword", include=["text"]).results
    assert [hit.text.splitlines()[-1] for hit in hits] == ["Holiday rules apply to all staff."]
    db = sqlite3.connect(home.project_dir / "legal" / "index.db")
    assert db.execute("SELECT file_type FROM contents").fetchall() == [("html",)]


def test_a_folder_that_goes_away_during_a_sync_fails_no_file(home, docs, tmp_path, monkeypatch):
    add_source(home, "legal", "docs", str(docs))
    monkeypatch.setenv("SMARTRAG_STORAGE_RETRY_WAIT_SECONDS", "0")
    real = LocalFolder.read_object

    def read_object(self, key, **options):
        if key == "規程.txt" and docs.exists():
            docs.rename(tmp_path / "unmounted")
        return real(self, key, **options)

    monkeypatch.setattr(LocalFolder, "read_object", read_object)
    report = sync_kb(home, "legal", embedder=FakeEmbedder())
    assert "not mounted?" in report.error and report.storage_retries == 3
    assert report.counts.failed == 0 and "規程.txt" not in [row[0] for row in _rows(home)]
    monkeypatch.undo()
    (tmp_path / "unmounted").rename(docs)
    report = sync_kb(home, "legal", embedder=FakeEmbedder())
    assert report.error is None and report.counts.added >= 1 and len(_rows(home)) == 3


def test_a_large_local_file_is_skipped_until_the_limit_allows_it(home, docs, reads, monkeypatch):
    (docs / "big.md").write_text("# Big\n\n" + "Parking rules. " * 80_000, encoding="utf-8")
    add_source(home, "legal", "docs", str(docs))
    monkeypatch.setenv("SMARTRAG_MAX_DOCUMENT_SIZE_MB", "1")
    report = sync_kb(home, "legal", embedder=FakeEmbedder())
    assert report.counts.skipped == 2 and "big.md" not in reads
    monkeypatch.delenv("SMARTRAG_MAX_DOCUMENT_SIZE_MB")
    report = sync_kb(home, "legal", embedder=FakeEmbedder())
    assert report.counts.updated == 1 and report.counts.unchanged == 3
