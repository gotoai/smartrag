"""`kb search` and `kb read` over a small synced kb."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing

import pytest
from typer.testing import CliRunner

from smartrag.core.errors import (
    ChunkSuperseded,
    ConfigError,
    CursorExpired,
    EmbedderUnavailable,
    IndexNotReady,
    InvalidRequest,
    NotFound,
)
from smartrag.core.indexing.sync import sync_kb
from smartrag.core.operations import Home, SearchFilter, add_source, read_chunk, search_kb
from smartrag.core.search import query as query_module

ALPHABET = "相続税評価更正処分電子申告義務消費年休規程賃金"


class CharEmbedder:
    """Vectors from character counts: texts sharing words with the query score higher."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[str] = []

    def embed(self, texts, input_type):
        self.calls.append(input_type)
        if self.fail:
            raise EmbedderUnavailable("endpoint down")
        return [[float(t.count(ch)) for ch in ALPHABET] + [1.0] for t in texts]


@pytest.fixture
def home(tmp_path):
    home = Home(tmp_path / "home")
    home.new("legal")
    root = tmp_path / "docs"
    (root / "tax").mkdir(parents=True)
    (root / "hr").mkdir()
    (root / "tax" / "相続.md").write_text(
        "# 相続税\n\n相続税の評価について。土地の評価は路線価による。\n\n"
        "## 更正\n\n更正処分の取消しを求める訴え。\n", encoding="utf-8")
    (root / "tax" / "電子.md").write_text(
        "# 電子申告\n\n電子申告の義務化は特定法人に適用される。\n\n消費税の申告も電子で行う。\n",
        encoding="utf-8")
    (root / "hr" / "規程.txt").write_text(
        "第3章 休暇\n\n年休は10日。\n\n第4章 賃金\n\n賃金は毎月25日に支払う。\n", encoding="utf-8")
    add_source(home, "legal", "docs", str(root))
    sync_kb(home, "legal", embedder=CharEmbedder())
    return home


def _titles(response):
    return [h.citation.path for h in response.results]


# --- search ------------------------------------------------------------------------


def test_a_meaning_ranks_and_cites(home):
    embedder = CharEmbedder()
    r = search_kb(home, "legal", "相続税の評価", embedder=embedder)
    assert r.ranked_by == "meaning" and r.fallback_reason is None and embedder.calls == ["query"]
    assert r.condition is None and r.matched is None
    top = r.results[0]
    assert top.citation.path == "tax/相続.md" and top.rank == 1
    assert [h.score for h in r.results] == sorted((h.score for h in r.results), reverse=True)
    assert top.citation.heading_path == ["相続税"]
    assert top.indexed_at and top.metadata == {"file_type": "md"}
    assert "answer" not in r.model_dump()


def test_a_quoted_term_makes_no_embedding_call(home):
    embedder = CharEmbedder()
    r = search_kb(home, "legal", '"更正処分"', embedder=embedder)
    assert embedder.calls == [] and r.ranked_by == "keyword" and r.condition == '"更正処分"'
    assert (r.matched.chunks, r.matched.documents) == (1, 1)
    assert "更正処分" in r.results[0].snippet


def test_a_term_the_kb_does_not_have_finds_nothing(home):
    r = search_kb(home, "legal", '"学習済みモデル"', embedder=CharEmbedder())
    assert r.results == [] and r.next_cursor is None and r.matched.chunks == 0
    r = search_kb(home, "legal", '"学習済みモデル" 相続税の評価', embedder=CharEmbedder())
    assert r.results == [] and r.ranked_by == "meaning"


def test_a_condition_with_a_meaning(home):
    embedder = CharEmbedder()
    r = search_kb(home, "legal", '"申告" 消費税', include=["text"], embedder=embedder)
    assert r.ranked_by == "meaning" and embedder.calls == ["query"]
    assert r.results and all("申告" in h.text for h in r.results)
    either = search_kb(home, "legal", '("路線価" OR "年休") AND "10日"', include=["text"])
    assert ["10日" in h.text for h in either.results] == [True]
    assert either.condition == '("路線価" OR "年休") AND "10日"'


def test_the_endpoint_is_down(home):
    down = CharEmbedder(fail=True)
    r = search_kb(home, "legal", '"賃金" 支払いの期限', embedder=down)
    assert r.ranked_by == "keyword" and "endpoint down" in (r.fallback_reason or "")
    assert r.results[0].citation.path == "hr/規程.txt"
    assert search_kb(home, "legal", '"賃金"', embedder=down).fallback_reason is None
    with pytest.raises(EmbedderUnavailable):
        search_kb(home, "legal", "賃金", embedder=down)


def test_query_vectors_are_cached(home):
    first = CharEmbedder()
    search_kb(home, "legal", "電子申告", embedder=first)
    second = CharEmbedder()
    search_kb(home, "legal", "電子申告", embedder=second)
    assert first.calls == ["query"] and second.calls == []


def test_filters(home):
    by_type = search_kb(home, "legal", "申告", filters=SearchFilter(file_type=["txt"]),
                        embedder=CharEmbedder())
    assert set(_titles(by_type)) <= {"hr/規程.txt"}
    by_path = search_kb(home, "legal", '"相続税"', filters=SearchFilter(path_prefix="hr/"))
    assert by_path.results == []
    by_source = search_kb(home, "legal", "相続税", filters=SearchFilter(source=["other"]),
                          embedder=CharEmbedder())
    assert by_source.results == []


def test_grouping_and_per_document_cap(home):
    chunks = search_kb(home, "legal", "相続税 評価 更正処分 電子申告", max_per_doc=1, limit=10,
                       embedder=CharEmbedder())
    paths = _titles(chunks)
    assert len(paths) == len(set(paths))
    docs = search_kb(home, "legal", "相続税 評価 更正処分 電子申告", group_by="document",
                     embedder=CharEmbedder())
    assert len(_titles(docs)) == len(set(_titles(docs)))


def test_paging_with_pages_and_cursors(home):
    full = search_kb(home, "legal", "申告 相続税 賃金 年休", limit=50, embedder=CharEmbedder())
    first = search_kb(home, "legal", "申告 相続税 賃金 年休", limit=2, embedder=CharEmbedder())
    assert first.next_cursor and first.page == 1
    by_cursor = search_kb(home, "legal", "申告 相続税 賃金 年休", limit=2,
                          cursor=first.next_cursor, embedder=CharEmbedder())
    by_page = search_kb(home, "legal", "申告 相続税 賃金 年休", limit=2, page=2,
                        embedder=CharEmbedder())
    ids = [h.chunk_id for h in full.results]
    assert [h.chunk_id for h in by_cursor.results] == ids[2:4]
    assert [h.chunk_id for h in by_page.results] == ids[2:4] and by_page.results[0].rank == 3
    with pytest.raises(InvalidRequest, match="different request"):
        search_kb(home, "legal", "別の質問", cursor=first.next_cursor, embedder=CharEmbedder())
    with pytest.raises(InvalidRequest, match="depth"):
        search_kb(home, "legal", "申告", page=21, limit=10, embedder=CharEmbedder())


def test_a_sync_expires_open_cursors(home, tmp_path):
    first = search_kb(home, "legal", "申告 相続税 賃金", limit=1, embedder=CharEmbedder())
    (tmp_path / "docs" / "hr" / "追加.txt").write_text("新しい文書。", encoding="utf-8")
    sync_kb(home, "legal", embedder=CharEmbedder())
    with pytest.raises(CursorExpired):
        search_kb(home, "legal", "申告 相続税 賃金", limit=1, cursor=first.next_cursor,
                  embedder=CharEmbedder())


def _delete_everything(home):
    """As a sync does when it replaces documents: committed on a connection of its own."""
    with closing(sqlite3.connect(home.kb_dir("legal") / "index.db")) as db, db:
        db.execute("DELETE FROM chunks")
        db.execute("DELETE FROM documents")
        db.execute("DELETE FROM contents")


def test_a_search_sees_one_state_of_the_index(home, monkeypatch):
    select = query_module._select

    def then_a_commit(*args, **options):
        kept = select(*args, **options)
        _delete_everything(home)
        return kept

    monkeypatch.setattr(query_module, "_select", then_a_commit)
    assert search_kb(home, "legal", "相続税", embedder=CharEmbedder()).results
    monkeypatch.undo()
    assert search_kb(home, "legal", "相続税", embedder=CharEmbedder()).results == []


def test_the_index_is_not_held_while_the_query_is_embedded(home):
    class CommitsMeanwhile(CharEmbedder):
        def embed(self, texts, side):
            _delete_everything(home)
            return super().embed(texts, side)

    assert search_kb(home, "legal", "相続税", embedder=CommitsMeanwhile()).results == []


def test_highlights_and_text(home):
    r = search_kb(home, "legal", '"更正処分"', include=["highlights", "text"])
    hit = r.results[0]
    assert [hit.snippet[a:b] for a, b in hit.highlights] == ["更正処分"]
    assert hit.text and "更正処分" in hit.text


def test_search_errors(home, tmp_path):
    home.new("empty")
    with pytest.raises(IndexNotReady):
        search_kb(home, "empty", "x")
    home.new("factory", remote="https://rag.example.jp/v1/projects/3/mcp", token_env="T")
    with pytest.raises(InvalidRequest, match="remote"):
        search_kb(home, "factory", "x")
    with pytest.raises(InvalidRequest):
        search_kb(home, "legal", "   ")
    path = home.project_dir / "legal" / "config.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace("ruri-v3-310m@8k", "other@1"),
                    encoding="utf-8")
    with pytest.raises(ConfigError, match="other@1"):
        search_kb(home, "legal", "相続税", embedder=CharEmbedder())


# --- read --------------------------------------------------------------------------


def _chunk_id(home, path_like: str, ordinal: int = 0) -> str:
    db = sqlite3.connect(home.project_dir / "legal" / "index.db")
    return db.execute("SELECT c.chunk_id FROM chunks c JOIN documents d USING (doc_id) "
                      "WHERE d.path = ? AND c.ordinal = ?", (path_like, ordinal)).fetchone()[0]


def test_read_scopes(home):
    anchor = _chunk_id(home, "hr/規程.txt", 0)
    one = read_chunk(home, "legal", anchor)
    assert one.scope == "chunk" and [c.chunk_id for c in one.chunks] == [anchor]
    assert one.citation.path == "hr/規程.txt"
    document = read_chunk(home, "legal", anchor, scope="document")
    assert document.total_chunks >= len(one.chunks)
    section = read_chunk(home, "legal", anchor, scope="section")
    assert all(c.heading_path == one.chunks[0].heading_path for c in section.chunks)
    neighbours = read_chunk(home, "legal", anchor, scope="neighbors", window=1)
    assert neighbours.chunks[0].chunk_id == anchor


def test_read_pages_by_characters(home, tmp_path):
    root = tmp_path / "docs" / "long"
    root.mkdir()
    (root / "long.md").write_text("\n\n".join(f"## 節{i}\n\n" + "本文です。" * 60
                                              for i in range(6)), encoding="utf-8")
    sync_kb(home, "legal", embedder=CharEmbedder())
    anchor = _chunk_id(home, "long/long.md", 0)
    first = read_chunk(home, "legal", anchor, scope="document", max_chars=400)
    assert first.next_cursor and first.page == 1
    second = read_chunk(home, "legal", anchor, scope="document", max_chars=400,
                        cursor=first.next_cursor)
    assert second.page == 2
    assert {c.ordinal for c in first.chunks}.isdisjoint({c.ordinal for c in second.chunks})


def test_read_errors(home, tmp_path):
    with pytest.raises(NotFound):
        read_chunk(home, "legal", "nope:123")
    anchor = _chunk_id(home, "hr/規程.txt", 0)
    (tmp_path / "docs" / "hr" / "規程.txt").write_text("全く別の内容に変わった。", encoding="utf-8")
    sync_kb(home, "legal", embedder=CharEmbedder())
    with pytest.raises(ChunkSuperseded) as raised:
        read_chunk(home, "legal", anchor)
    assert raised.value.details["doc_id"] == anchor.split(":")[0]
    # An id that never existed is answered alike: nothing says why it is not there.
    with pytest.raises(ChunkSuperseded, match="^the chunk doesn't exist$"):
        read_chunk(home, "legal", anchor.split(":")[0] + ":0123456789abcdef")


# --- CLI ---------------------------------------------------------------------------


def test_cli_search_and_read(home):
    from smartrag.interfaces.cli.main import app

    runner = CliRunner()
    base = ["run", "--home", str(home.root)]
    keyword = runner.invoke(app, [*base, "--format", "json", "kb", "search", "--kb", "legal",
                                  '"賃金"', "--type", "txt"])
    assert keyword.exit_code == 0, keyword.output
    data = json.loads(keyword.stdout)
    assert data["ranked_by"] == "keyword" and data["matched"]["documents"] == 1
    assert data["results"][0]["citation"]["path"] == "hr/規程.txt"
    text = runner.invoke(app, [*base, "kb", "search", "--kb", "legal", '"賃金"'])
    assert '"賃金": 1 chunks in 1 documents' in text.stdout
    assert "1. " in text.stdout and "by keyword" in text.stdout
    refused = runner.invoke(app, [*base, "kb", "search", "--kb", "legal", '"賃金" OR 年休'])
    assert refused.exit_code == 1 and "OR combines terms in double quotes" in refused.output
    read = runner.invoke(app, [*base, "kb", "read", "--kb", "legal", "--chunk",
                               data["results"][0]["chunk_id"], "--scope", "document"])
    assert read.exit_code == 0 and "規程.txt" in read.stdout
    both = runner.invoke(app, [*base, "kb", "search", "--kb", "legal", "x", "--page", "2",
                               "--cursor", "abc"])
    assert both.exit_code == 2
    missing = runner.invoke(app, [*base, "--format", "json", "kb", "search", "--kb", "nope", "x"])
    assert missing.exit_code == 1 and json.loads(missing.stdout)["error"]["code"] == "not_found"


def test_search_after_the_wal_files_are_gone(home):
    """Regression: a read-only open failed ("unable to open database file") once SQLite
    had removed index.db-wal and index.db-shm, as it does when the last writer closes."""
    kb_dir = home.project_dir / "legal"
    for name in ("index.db-wal", "index.db-shm"):
        (kb_dir / name).unlink(missing_ok=True)
    result = search_kb(home, "legal", '"賃金"')
    assert result.results
    assert read_chunk(home, "legal", result.results[0].chunk_id).chunks
    assert home.status("legal").index.documents == 3


def test_reading_never_creates_or_changes_an_index(home, tmp_path):
    from smartrag.core.util.indexdb import SqliteIndex

    missing = tmp_path / "nothing.db"
    with pytest.raises(sqlite3.OperationalError):
        SqliteIndex.open(missing, readonly=True)
    assert not missing.exists()
    store = SqliteIndex.open(home.project_dir / "legal" / "index.db", readonly=True)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        store.db.execute("DELETE FROM documents")
    store.close()
