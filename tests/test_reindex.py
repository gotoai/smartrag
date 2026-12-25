"""`kb reindex`."""

from __future__ import annotations

import sqlite3

import pytest
from typer.testing import CliRunner

from smartrag.core.errors import ConfigError, CursorExpired, EmbedderUnavailable, InvalidRequest
from smartrag.core.indexing.reindex import reindex
from smartrag.core.indexing.sync import sync_kb
from smartrag.core.kb import Home, add_source
from smartrag.core.search import search_kb
from smartrag.core.util.indexdb import SqliteIndex


class Embedder:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.embedded = 0

    def embed(self, texts, input_type):
        if self.fail:
            raise EmbedderUnavailable("endpoint down")
        self.embedded += len(texts)
        return [[float(len(t) % 7 + 1), float(t.count("。") + 1), 1.0, 0.5] for t in texts]


@pytest.fixture
def home(tmp_path):
    home = Home(tmp_path / "home")
    home.new("legal")
    return home


def _documents(home):
    db = sqlite3.connect(home.project_dir / "legal" / "index.db")
    return db.execute("SELECT source_id, path, status FROM documents "
                      "ORDER BY path").fetchall()


@pytest.fixture
def synced(home, tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    for n in range(3):
        (root / f"doc{n}.txt").write_text(f"文書{n}の内容です。" * 20, encoding="utf-8")
    add_source(home, "legal", "docs", str(root))
    sync_kb(home, "legal", embedder=Embedder())
    return root


# --- reindex -------------------------------------------------------------


def test_reindex_is_how_a_kb_changes_its_model(home, synced):
    path = home.project_dir / "legal" / "config.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace(
        "ruri-v3-310m@8k", "harrier-oss-v1-0.6b@8k"), encoding="utf-8")
    with pytest.raises(ConfigError, match="reindex --kb <id>"):
        sync_kb(home, "legal", embedder=Embedder())
    embedder = Embedder()
    report = reindex(home, "legal", embedder=embedder)
    assert embedder.embedded == report.chunks_written > 0
    store = SqliteIndex.open(home.project_dir / "legal" / "index.db", readonly=True)
    assert store.meta("vector_space") == "microsoft/harrier-oss-v1-0.6b|1024|field:input_type"
    store.close()


def _set_chunk_target(home, tokens):
    path = home.project_dir / "legal" / "config.yaml"
    text = path.read_text(encoding="utf-8")
    assert "target_tokens: 500" in text or "target_tokens: 300" in text
    path.write_text(text.replace("target_tokens: 500", f"target_tokens: {tokens}")
                    .replace("target_tokens: 300", f"target_tokens: {tokens}"), encoding="utf-8")


def test_reindex_is_how_a_kb_changes_its_chunk_settings(home, synced):
    index = home.project_dir / "legal" / "index.db"
    store = SqliteIndex.open(index, readonly=True)
    built_with = store.meta("pipeline_version_hash")
    store.close()
    assert built_with

    _set_chunk_target(home, 300)
    (synced / "new.txt").write_text("新しい文書。" * 10, encoding="utf-8")
    for dry_run in (True, False):
        with pytest.raises(ConfigError, match="reindex --kb legal") as refused:
            sync_kb(home, "legal", embedder=Embedder(), dry_run=dry_run)
        assert refused.value.details["index_hash"] == built_with
    assert len(_documents(home)) == 3  # the index is as it was, and still searched
    assert search_kb(home, "legal", "文書", embedder=Embedder()).results

    report = reindex(home, "legal", embedder=Embedder())
    assert report.error is None and report.counts.added == 4
    store = SqliteIndex.open(index, readonly=True)
    assert store.meta("pipeline_version_hash") == report.pipeline_version_hash != built_with
    store.close()
    assert sync_kb(home, "legal", embedder=Embedder()).counts.unchanged == 4


class FailsAfter(Embedder):
    """Embeds `calls` requests, then fails like an endpoint that went away."""

    def __init__(self, calls: int) -> None:
        super().__init__()
        self.calls = calls

    def embed(self, texts, input_type):
        if self.calls <= 0:
            raise EmbedderUnavailable("endpoint down")
        self.calls -= 1
        return super().embed(texts, input_type)


def _switch_to_harrier(home):
    """Another vector space."""
    path = home.project_dir / "legal" / "config.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace(
        "ruri-v3-310m@8k", "harrier-oss-v1-0.6b@8k"), encoding="utf-8")


def _meta(home, key):
    store = SqliteIndex.open(home.project_dir / "legal" / "index.db", readonly=True)
    try:
        return store.meta(key)
    finally:
        store.close()


def _leftovers(home):
    return list((home.project_dir / "legal").glob("index.db.reindex*"))


def test_reindex_embeds_every_chunk_again(home, synced):
    before = search_kb(home, "legal", "文書 内容", search_mode="keyword", limit=1)
    old_generation = int(_meta(home, "generation"))
    embedder = Embedder()
    report = reindex(home, "legal", embedder=embedder)
    assert report.operation == "reindex" and report.error is None
    assert report.counts.added == 3 and report.chunks_reused == 0
    assert embedder.embedded == report.chunks_embedded == report.chunks_written > 0
    assert not report.reuse_unchanged and not report.created_index and not _leftovers(home)

    assert int(_meta(home, "generation")) > old_generation
    with pytest.raises(CursorExpired):
        search_kb(home, "legal", "文書 内容", search_mode="keyword", limit=1,
                  cursor=before.next_cursor)
    assert search_kb(home, "legal", "文書", embedder=Embedder()).results


def test_reuse_unchanged_embeds_only_the_changed_texts(home, synced):
    (synced / "new.txt").write_text("新しい文書。" * 10, encoding="utf-8")
    dry = reindex(home, "legal", reuse_unchanged=True, dry_run=True)
    full = reindex(home, "legal", dry_run=True)
    assert dry.chunks_reused == 3 and 0 < dry.tokens_estimated < full.tokens_estimated
    embedder = Embedder()
    report = reindex(home, "legal", reuse_unchanged=True, embedder=embedder)
    assert report.error is None and report.reuse_unchanged and report.counts.added == 4
    assert report.chunks_reused == dry.chunks_reused == report.chunks_written - 1
    assert embedder.embedded == report.chunks_embedded == 1


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize("cause", ["vector space", "version"])
def test_reuse_is_refused_when_no_vector_can_be_reused(home, synced, cause, dry_run):
    if cause == "vector space":
        _switch_to_harrier(home)
    else:
        with sqlite3.connect(home.project_dir / "legal" / "index.db") as db:
            db.execute("UPDATE meta SET value = '0.0.3' WHERE key = 'package_version'")
    embedder = Embedder()
    with pytest.raises(InvalidRequest, match="without --reuse-unchanged=true"):
        reindex(home, "legal", reuse_unchanged=True, dry_run=dry_run, embedder=embedder)
    assert embedder.embedded == 0 and not _leftovers(home) and len(_documents(home)) == 3
    if not dry_run:
        assert reindex(home, "legal", embedder=embedder).error is None


def test_the_first_index_can_come_from_a_reindex(home, tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.txt").write_text("文書。", encoding="utf-8")
    add_source(home, "legal", "docs", str(tmp_path / "docs"))
    failed = reindex(home, "legal", embedder=Embedder(fail=True))
    assert failed.error and "old index" not in failed.error
    report = reindex(home, "legal", reuse_unchanged=True, embedder=Embedder())
    assert report.error is None and report.created_index and len(_documents(home)) == 1


def test_a_stopped_reindex_keeps_the_old_index_and_is_discarded(home, synced):
    (synced / "more.txt").write_text("追加の文書。" * 10, encoding="utf-8")
    stopped = reindex(home, "legal", embedder=FailsAfter(2))
    assert "old index is still in use" in stopped.error
    assert len(_documents(home)) == 3 and not _leftovers(home)
    embedder = Embedder()
    report = reindex(home, "legal", embedder=embedder)
    assert report.error is None and embedder.embedded == report.chunks_written
    assert report.counts.added == 4


def test_an_interrupted_reindex_is_discarded(home, synced):
    def interrupt(event):
        if event["event"] == "document":
            raise KeyboardInterrupt

    report = reindex(home, "legal", embedder=Embedder(), progress=interrupt)
    assert report.interrupted and len(_documents(home)) == 3 and not _leftovers(home)


def test_a_killed_reindex_is_named_and_cleaned_up(home, synced):
    left = home.project_dir / "legal" / "index.db.reindex"
    left.write_bytes(b"half an index")
    status = home.status("legal")
    assert "was killed" in " ".join(status.warnings) and status.index.documents == 3
    assert reindex(home, "legal", embedder=Embedder()).error is None and not _leftovers(home)


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize("cause", ["gone", "unreadable folder"])
def test_a_source_that_is_not_fully_listed_stops_the_reindex(home, synced, tmp_path, cause,
                                                             dry_run):
    other = tmp_path / "other"
    (other / "closed").mkdir(parents=True)
    (other / "closed" / "x.txt").write_text("別の文書。", encoding="utf-8")
    add_source(home, "legal", "other", str(other))
    sync_kb(home, "legal", embedder=Embedder())
    embedder = Embedder()
    if cause == "gone":
        other.rename(tmp_path / "unmounted")
    else:
        (other / "closed").chmod(0)
    try:
        report = reindex(home, "legal", embedder=embedder, dry_run=dry_run)
    finally:
        if cause != "gone":
            (other / "closed").chmod(0o700)
    assert "complete listing of every source: 'other': " in report.error
    assert ("not mounted?" if cause == "gone" else "closed cannot be read") in report.error
    assert "nothing of this source" not in report.error
    assert embedder.embedded == 0 and len(_documents(home)) == 4 and not _leftovers(home)


def test_a_dry_run_changes_nothing(home, synced):
    stamp = (home.project_dir / "legal" / "index.db").stat().st_mtime_ns
    report = reindex(home, "legal", dry_run=True)
    assert report.dry_run and report.counts.added == 3
    assert (home.project_dir / "legal" / "index.db").stat().st_mtime_ns == stamp


# --- CLI ---------------------------------------------------------------------------


def test_cli(home, synced, monkeypatch):
    from smartrag.interfaces.cli.main import app

    monkeypatch.setattr("smartrag.core.indexing.sync.open_embedder", lambda *_a, **_k: Embedder())
    runner = CliRunner()

    def run(*options):
        return runner.invoke(app, ["run", "--home", str(home.root), "kb", *options])

    for removed in ("--rebuild", "--from-scratch", "--refresh-stale-only"):
        assert run("reindex", "--kb", "legal", removed).exit_code == 2
    assert run("sync", "--kb", "legal", "--force").exit_code == 2
    unconfirmed = run("reindex", "--kb", "legal")
    assert unconfirmed.exit_code == 1 and "--yes" in unconfirmed.stderr

    dry = run("reindex", "--kb", "legal", "--reuse-unchanged=true", "--dry-run")
    assert dry.exit_code == 0 and "3 (3 reused, about 0 tokens to embed)" in dry.stdout
    full = run("reindex", "--kb", "legal", "--yes")
    assert full.exit_code == 0 and "Reindexed kb 'legal'" in full.stdout
    assert "3 embedded, 0 reused" in full.stdout
    synced.rename(synced.with_name("unmounted"))
    stopped = run("reindex", "--kb", "legal", "--yes")
    assert stopped.exit_code == 1 and "Reindex stopped: kb 'legal'" in stopped.stdout
    synced.with_name("unmounted").rename(synced)
    reused = run("reindex", "--kb", "legal", "--reuse-unchanged=true", "--yes")
    assert reused.exit_code == 0 and "0 embedded, 3 reused" in reused.stdout


class _Signed(Embedder):
    """Vectors whose first value has the given sign: the same text, other vectors."""

    def __init__(self, sign: float) -> None:
        super().__init__()
        self.sign = sign

    def embed(self, texts, input_type):
        return [[self.sign * v[0], *v[1:]] for v in super().embed(texts, input_type)]


def test_a_rebuilt_index_is_not_served_the_old_vector_cache(home, synced):
    import numpy as np

    from smartrag.core.search.vectors import load_vectors

    kb = home.project_dir / "legal"
    space = home.status("legal").embedding.vector_space
    store = SqliteIndex.open(kb / "index.db", readonly=True)
    load_vectors(store, kb / "cache", space)  # the cache of the old index
    old_id = store.meta("index_id")
    store.close()
    old_files = {p.name for p in (kb / "cache" / "vectors").glob("part-*")}

    reindex(home, "legal", embedder=_Signed(-1.0))
    store = SqliteIndex.open(kb / "index.db", readonly=True)
    assert store.meta("index_id") and store.meta("index_id") != old_id
    cache = load_vectors(store, kb / "cache", space)
    rows = store.db.execute("SELECT id, embedding FROM chunks").fetchall()
    store.close()
    assert not old_files & {p.name for p in (kb / "cache" / "vectors").glob("part-*")}
    part = cache.partitions[0]
    for chunk_id, blob in rows:
        cached = part.matrix[int(np.where(part.rowids == chunk_id)[0][0])]
        assert np.sign(cached[0]) == np.sign(np.frombuffer(blob, dtype=np.float32)[0]) == -1


def test_a_sync_keeps_the_vector_cache_of_unchanged_partitions(home, synced):
    from smartrag.core.search.vectors import load_vectors

    kb = home.project_dir / "legal"
    space = home.status("legal").embedding.vector_space
    store = SqliteIndex.open(kb / "index.db", readonly=True)
    load_vectors(store, kb / "cache", space)
    store.close()
    before = {p.name: p.stat().st_mtime_ns for p in (kb / "cache" / "vectors").glob("part-*")}
    sync_kb(home, "legal", embedder=Embedder())  # nothing changed
    after = {p.name: p.stat().st_mtime_ns for p in (kb / "cache" / "vectors").glob("part-*")}
    assert before == after
