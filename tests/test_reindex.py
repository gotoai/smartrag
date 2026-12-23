"""`kb reindex`."""

from __future__ import annotations

import sqlite3

import pytest
from typer.testing import CliRunner

from smartrag.errors import ConfigError, CursorExpired, EmbedderUnavailable
from smartrag.index import SqliteIndex
from smartrag.kb import Home, add_source
from smartrag.kb.reindex import reindex_rebuild, reindex_stale
from smartrag.kb.sync import sync_kb
from smartrag.search import search_kb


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
    return db.execute("SELECT source_id, rel_path, status FROM documents "
                      "ORDER BY rel_path").fetchall()


# --- reindex --refresh-stale-only ---------------------------------------------------------------


@pytest.fixture
def synced(home, tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    for n in range(3):
        (root / f"doc{n}.txt").write_text(f"文書{n}の内容です。" * 20, encoding="utf-8")
    add_source(home, "legal", "docs", str(root))
    sync_kb(home, "legal", embedder=Embedder())
    return root


def test_stale_reprocesses_only_old_documents(home, synced, monkeypatch):
    import smartrag.kb.sync as sync_module

    nothing = reindex_stale(home, "legal", embedder=Embedder())
    assert nothing.counts.unchanged == 3 and nothing.counts.updated == 0

    (synced / "new.txt").write_text("新しい文書。", encoding="utf-8")
    (synced / "doc0.txt").unlink()
    monkeypatch.setattr(sync_module, "pipeline_version", lambda config: "next")
    report = reindex_stale(home, "legal", embedder=Embedder())
    assert report.operation == "reindex-stale"
    assert report.counts.updated == 2 and report.counts.deferred == 1
    assert report.counts.removed == 0 and report.counts.added == 0
    assert len(_documents(home)) == 3  # doc0 is kept until the next sync


# --- reindex --rebuild -------------------------------------------------------------


def test_rebuild_reuses_vectors_and_continues_the_generation(home, synced):
    before = search_kb(home, "legal", "文書 内容", search_mode="keyword", limit=1)
    store = SqliteIndex.open(home.project_dir / "legal" / "index.db", readonly=True)
    old_generation = store.generation()
    store.close()

    embedder = Embedder()
    report = reindex_rebuild(home, "legal", embedder=embedder)
    assert report.operation == "reindex-rebuild" and report.error is None
    assert report.counts.added == 3 and embedder.embedded == 0
    assert report.chunks_reused == report.chunks_written

    store = SqliteIndex.open(home.project_dir / "legal" / "index.db", readonly=True)
    assert store.generation() > old_generation
    store.close()
    assert not list((home.project_dir / "legal").glob("index.db.rebuild*"))
    with pytest.raises(CursorExpired):
        search_kb(home, "legal", "文書 内容", search_mode="keyword", limit=1, cursor=before.next_cursor)
    assert search_kb(home, "legal", "文書", embedder=Embedder()).results


def test_rebuild_is_how_a_kb_changes_its_model(home, synced):
    path = home.project_dir / "legal" / "config.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace(
        "ruri-v3-310m@8k", "harrier-oss-v1-0.6b@8k"), encoding="utf-8")
    with pytest.raises(ConfigError, match="reindex --kb <id> --rebuild"):
        sync_kb(home, "legal", embedder=Embedder())
    embedder = Embedder()
    report = reindex_rebuild(home, "legal", embedder=embedder)
    assert embedder.embedded == report.chunks_written > 0
    store = SqliteIndex.open(home.project_dir / "legal" / "index.db", readonly=True)
    assert store.meta("vector_space") == "microsoft/harrier-oss-v1-0.6b|1024|field:input_type"
    store.close()


def test_an_index_of_the_old_schema_is_refused_until_rebuilt(home, synced):
    import sqlite3

    index = home.project_dir / "legal" / "index.db"
    with sqlite3.connect(index) as db:
        db.execute("UPDATE meta SET value = '1' WHERE key = 'schema_version'")
        db.execute("DELETE FROM meta WHERE key = 'vector_space'")
    with pytest.raises(ConfigError, match="older smartrag"):
        search_kb(home, "legal", "文書", embedder=Embedder())
    with pytest.raises(ConfigError, match="older smartrag"):
        sync_kb(home, "legal", embedder=Embedder())
    report = reindex_rebuild(home, "legal", embedder=Embedder())
    assert report.error is None and report.chunks_written > 0
    assert search_kb(home, "legal", "文書", embedder=Embedder()).results


def test_a_failed_rebuild_keeps_the_old_index(home, synced, tmp_path):
    (synced / "more.txt").write_text("追加の文書。" * 10, encoding="utf-8")
    report = reindex_rebuild(home, "legal", embedder=Embedder(fail=True))
    assert report.error and "old index is still in use" in report.error
    assert len(_documents(home)) == 3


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
    """Another vector space: the old index lends no vectors, so a rebuild embeds them all."""
    path = home.project_dir / "legal" / "config.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace(
        "ruri-v3-310m@8k", "harrier-oss-v1-0.6b@8k"), encoding="utf-8")


def test_a_stopped_rebuild_is_continued_without_embedding_twice(home, synced):
    _switch_to_harrier(home)
    stopped = reindex_rebuild(home, "legal", embedder=FailsAfter(2))
    assert stopped.error and "continue where this one stopped" in stopped.error
    assert (home.project_dir / "legal" / "index.db.rebuild").is_file()
    assert "stopped `kb reindex --rebuild`" in " ".join(home.status("legal").warnings)

    embedder = Embedder()
    report = reindex_rebuild(home, "legal", embedder=embedder)
    assert report.error is None and report.resumed_documents == 2
    assert report.counts.unchanged == 2 and report.counts.added == 1
    assert embedder.embedded == 1  # only the document the stopped run did not reach
    assert not list((home.project_dir / "legal").glob("index.db.rebuild*"))
    store = SqliteIndex.open(home.project_dir / "legal" / "index.db", readonly=True)
    assert store.meta("model_profile_id") == "harrier-oss-v1-0.6b@8k"
    assert store.stats().ok == 3
    store.close()


def test_a_stopped_rebuild_in_another_vector_space_is_started_afresh(home, synced):
    _switch_to_harrier(home)
    reindex_rebuild(home, "legal", embedder=FailsAfter(2))
    path = home.project_dir / "legal" / "config.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace(
        "harrier-oss-v1-0.6b@8k", "ruri-v3-310m@8k"), encoding="utf-8")
    report = reindex_rebuild(home, "legal", embedder=Embedder())
    assert report.error is None and report.resumed_documents == 0
    assert report.counts.added == 3


def test_rebuild_dry_run_changes_nothing(home, synced):
    stamp = (home.project_dir / "legal" / "index.db").stat().st_mtime_ns
    report = reindex_rebuild(home, "legal", dry_run=True)
    assert report.dry_run and report.counts.added == 3
    assert (home.project_dir / "legal" / "index.db").stat().st_mtime_ns == stamp


# --- CLI ---------------------------------------------------------------------------


def test_cli_rules(home, synced):
    from smartrag.cli.main import app

    runner = CliRunner()
    base = ["run", "--home", str(home.root)]
    neither = runner.invoke(app, [*base, "kb", "reindex", "--kb", "legal"])
    both = runner.invoke(app, [*base, "kb", "reindex", "--kb", "legal", "--refresh-stale-only", "--rebuild"])
    assert neither.exit_code == 2 and both.exit_code == 2
    unconfirmed = runner.invoke(app, [*base, "kb", "reindex", "--kb", "legal", "--rebuild"])
    assert unconfirmed.exit_code == 1 and "--yes" in unconfirmed.stderr


def test_a_rebuild_from_scratch_embeds_everything(home, synced):
    embedder = Embedder()
    report = reindex_rebuild(home, "legal", embedder=embedder, from_scratch=True)
    assert report.error is None and report.from_scratch
    assert report.counts.added == 3 and report.chunks_reused == 0
    assert embedder.embedded == report.chunks_embedded == report.chunks_written > 0
    assert not list((home.project_dir / "legal").glob("index.db.rebuild*"))


def test_a_rebuild_from_scratch_does_not_continue_a_stopped_one(home, synced):
    reindex_rebuild(home, "legal", embedder=FailsAfter(2), from_scratch=True)
    assert (home.project_dir / "legal" / "index.db.rebuild").is_file()
    embedder = Embedder()
    report = reindex_rebuild(home, "legal", embedder=embedder, from_scratch=True)
    assert report.error is None and report.resumed_documents == 0
    assert report.counts.added == 3 and embedder.embedded == report.chunks_written


class _Signed(Embedder):
    """Vectors whose first value has the given sign: the same text, other vectors."""

    def __init__(self, sign: float) -> None:
        super().__init__()
        self.sign = sign

    def embed(self, texts, input_type):
        return [[self.sign * v[0], *v[1:]] for v in super().embed(texts, input_type)]


def test_a_rebuilt_index_is_not_served_the_old_vector_cache(home, synced):
    import numpy as np

    from smartrag.search.vectors import load_vectors

    kb = home.project_dir / "legal"
    space = home.status("legal").embedding.vector_space
    store = SqliteIndex.open(kb / "index.db", readonly=True)
    load_vectors(store, kb / "cache", space)  # the cache of the old index
    old_id = store.meta("index_id")
    store.close()
    old_files = {p.name for p in (kb / "cache" / "vectors").glob("part-*")}

    reindex_rebuild(home, "legal", embedder=_Signed(-1.0), from_scratch=True)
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
    from smartrag.search.vectors import load_vectors

    kb = home.project_dir / "legal"
    space = home.status("legal").embedding.vector_space
    store = SqliteIndex.open(kb / "index.db", readonly=True)
    load_vectors(store, kb / "cache", space)
    store.close()
    before = {p.name: p.stat().st_mtime_ns for p in (kb / "cache" / "vectors").glob("part-*")}
    sync_kb(home, "legal", embedder=Embedder())  # nothing changed
    after = {p.name: p.stat().st_mtime_ns for p in (kb / "cache" / "vectors").glob("part-*")}
    assert before == after
