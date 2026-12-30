"""The query language, and what an exact term finds."""

from __future__ import annotations

import math
import sqlite3
from contextlib import closing

import pytest

from smartrag.core.errors import InvalidRequest, VersionMismatch
from smartrag.core.indexing.reindex import reindex
from smartrag.core.indexing.sync import sync_kb
from smartrag.core.operations import Home, SearchFilter, add_source, search_kb
from smartrag.core.search.grammar import MAX_GROUPS, MAX_TERMS, parse_query
from smartrag.core.util.indexdb import Findable, lexify, pieces_of
from tests.test_search_read import CharEmbedder

# --- reading a query ---------------------------------------------------------------


@pytest.mark.parametrize(("query", "condition", "meaning"), [
    ('"a"', '"a"', ""),
    ('"a" "b"', '"a" AND "b"', ""),
    ('"a" AND "b"', '"a" AND "b"', ""),
    ('"a" OR "b"', '"a" OR "b"', ""),
    ('("a" OR "b") AND "c"', '("a" OR "b") AND "c"', ""),
    ('("a" OR "b") "c"', '("a" OR "b") AND "c"', ""),
    ('("a" OR "b")("c" OR "d")', '("a" OR "b") AND ("c" OR "d")', ""),
    ('( "a" OR "b" ) AND "c"', '("a" OR "b") AND "c"', ""),
    ('("a" AND "b") OR "c"', '("a" OR "c") AND ("b" OR "c")', ""),
    ('("a" AND "b") OR ("a" AND "c")', '"a" AND ("b" OR "c")', ""),
    ('(("a" OR "b") AND "c") OR "d"', '("a" OR "b" OR "d") AND ("c" OR "d")', ""),
    ('"a" AND ("a" OR "b")', '"a"', ""),
    ('"AI" "ＡＩ" "ai"', '"AI"', ""),
    ('"R AND D"', '"R AND D"', ""),
    ("（“a” OR ＂b＂）　AND　“c”", '("a" OR "b") AND "c"', ""),
    ('"a"、"b"', '"a" AND "b"', ""),
    ("権利の帰属", None, "権利の帰属"),
    ("terms and conditions or not", None, "terms and conditions or not"),
    ("平成28(ワ)35763 会計処理", None, "平成28(ワ)35763 会計処理"),
    ("(注) 「引用」 -5度", None, "(注) 「引用」 -5度"),
    ('"a" 平成28(ワ)35763 の判例', '"a"', "平成28(ワ)35763 の判例"),
    ('権利の帰属 "a" OR "b" を争う 事件', '"a" OR "b"', "権利の帰属 を争う 事件"),
    ('権利の帰属 AND "a"', '"a"', "権利の帰属"),
    ('"a" AND 権利の帰属 AND "b"', '"a" AND "b"', "権利の帰属"),
    ('判例("a" OR "b")の要旨', '"a" OR "b"', "判例 の要旨"),
])
def test_queries(query, condition, meaning):
    parsed = parse_query(query)
    assert (parsed.condition, parsed.meaning) == (condition, meaning)
    if condition and not meaning:
        assert parse_query(condition) == parsed  # what is reported reads the same


@pytest.mark.parametrize(("query", "message"), [
    ('"a" OR "b" AND "c"', "mixed"),
    ('"a" OR "b" "c"', "mixed"),
    ('"a" OR 権利の帰属', "'権利の帰属' is not quoted"),
    ('権利の帰属 OR "a"', "is not quoted"),
    ('("a" 権利)', "inside parentheses"),
    ("機械学習 AND 著作権", "combine terms in double quotes"),
    ("機械学習 ＯＲ 著作権", "combine terms in double quotes"),
    ('NOT "a"', "not supported"),
    ('"a" AND NOT "b"', "not supported"),
    ('"a" -"b"', "not supported"),
    ('"a" -("b" OR "c")', "not supported"),
    ('"a', "not closed"),
    ('"a" "', "not closed"),
    ('"" 権利', "holds no text"),
    ('("a" OR "b"', "not balanced"),
    ('"a")', "not balanced"),
    ('"a" ()', "holds no quoted term"),
    ('"a" OR', "on both sides"),
    ('AND "a"', "on both sides"),
    (" ".join(f'"t{i}"' for i in range(MAX_TERMS + 1)), f"limit is {MAX_TERMS}"),
    (" OR ".join(f'("a{i}" AND "b{i}")' for i in range(8)), f"more than {MAX_GROUPS} groups"),
])
def test_refused_queries(query, message):
    with pytest.raises(InvalidRequest, match=message):
        parse_query(query)


# --- what a term finds -------------------------------------------------------------

TEXT = {
    "a": "特許法第29条の2に定める発明者は、相続税の対象となる。",
    "b": "民法129条は、第3章に置く。生成ＡＩ と ChatGPT-4 を maintain する。",
    "c": "損害、賠償。発\n明者ではない。",
}


@pytest.mark.parametrize(("term", "where"), [
    ("第29条", "a"), ("29条", "a"), ("税", "a"), ("発明者", "ac"), ("129条", "b"), ("第3章", "b"),
    ("３章", "b"), ("生成AI", "b"), ("ai", "b"), ("chatgpt-4", "b"), ("ChatGPT", "b"),
    ("ChatGPT 4", ""), ("main", ""), ("損害賠償", ""), ("損害、賠償", "c"), ("条", "ab"),
    ("発明 者", "ac"), ("明者で", "c"),
])
def test_what_a_term_finds(tmp_path, term, where):
    assert "".join(k for k, text in TEXT.items() if Findable(text).term(term)) == where
    home = _home(tmp_path, {f"{k}.md": text for k, text in TEXT.items()})
    found = search_kb(home, "kb", f'"{term}"').results
    assert "".join(sorted(h.citation.path[0] for h in found)) == where


def test_places_are_those_of_the_original_text():
    text = "㈱ガガ　ｶﾞス発\n明者"
    assert [text[a:b] for a, b in Findable(text).term("ガ")] == ["ガ", "ガ", "ｶﾞ"]
    assert [text[a:b] for a, b in Findable(text).term("発明者")] == ["発\n明者"]
    assert lexify("A・B") != lexify("AB") and lexify("ー々〇") == "ー 々 〇"


def _home(tmp_path, files):
    root = tmp_path / "docs"
    root.mkdir()
    for name, text in files.items():
        (root / name).write_text(text, encoding="utf-8")
    home = Home(tmp_path / "home")
    home.new("kb")
    add_source(home, "kb", "docs", str(root))
    assert sync_kb(home, "kb", embedder=CharEmbedder()).error is None
    return home


def test_a_heading_counts_and_a_file_name_does_not(tmp_path):
    home = _home(tmp_path, {"賃金.md": "# 休暇\n\n年休は10日。\n"})
    assert search_kb(home, "kb", '"休暇"').results
    assert search_kb(home, "kb", '"賃金"').results == []


# --- scores and pages --------------------------------------------------------------


def test_the_keyword_score_is_bm25(tmp_path):
    texts = ["税", "税税金", "金", "税金の税金の税", "規程", "年休"]
    home = _home(tmp_path, {f"{i}.txt": text for i, text in enumerate(texts)})
    lengths = [len(text) for text in texts]
    average = sum(lengths) / len(lengths)

    def bm25(i):
        score = 0.0
        for term in ("税", "金"):
            n = sum(term in text for text in texts)
            f = texts[i].count(term)
            idf = math.log(1 + (len(texts) - n + 0.5) / (n + 0.5))
            score += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * lengths[i] / average))
        return score

    # 金 comes twice in the condition's normal form, and counts once.
    r = search_kb(home, "kb", '("税" AND "金") OR "金"')
    assert r.condition == '"金"'
    r = search_kb(home, "kb", '"税" OR "金"')
    got = {int(h.citation.path[0]): h.score for h in r.results}
    assert got == pytest.approx({i: bm25(i) for i in range(4)}, abs=1e-6)
    assert [h.score for h in r.results] == sorted(got.values(), reverse=True)


@pytest.mark.parametrize("query", ['"税"', "相続税の評価", '"税" 相続の評価'])
def test_pages_follow_on_from_each_other(tmp_path, query):
    files = {f"{i:03}.md": f"# 第{i}\n\n" + "相続税の評価。" * (i % 7 + 1) + "年休" * (i % 5)
             for i in range(130)}
    home = _home(tmp_path, files)
    options = {"max_per_doc": 50, "embedder": CharEmbedder()}
    whole = [h.chunk_id for limit in (50,) for page in (1, 2, 3)
             for h in search_kb(home, "kb", query, limit=limit, page=page, **options).results]
    assert len(whole) == len(set(whole)) == 130
    paged, cursor = [], None
    while True:
        r = search_kb(home, "kb", query, limit=9, cursor=cursor, **options)
        paged += [h.chunk_id for h in r.results]
        cursor = r.next_cursor
        if cursor is None:
            break
    assert paged == whole


def test_many_matching_chunks_are_counted_and_filtered(tmp_path, monkeypatch):
    from smartrag.core.search import query as query_module

    home = _home(tmp_path, {f"{i}.md": "相続税" if i % 2 else "年休" for i in range(20)})
    few = search_kb(home, "kb", '"税"', limit=50)
    monkeypatch.setattr(query_module, "_FEW", 3)
    many = search_kb(home, "kb", '"税"', limit=50)
    assert few.matched == many.matched and few.matched.documents == 10
    assert [h.chunk_id for h in few.results] == [h.chunk_id for h in many.results]


def test_long_documents_do_not_hide_the_others(tmp_path):
    long = "\n\n".join(f"## 節{i}\n\n" + "相続税の評価。" * 60 for i in range(260))
    home = _home(tmp_path, {"long.md": long, "short.md": "年休と相続の規程。"})
    r = search_kb(home, "kb", "相続税の評価", limit=10, embedder=CharEmbedder())
    assert [h.citation.path for h in r.results] == ["long.md"] * 3 + ["short.md"] + ["long.md"] * 6
    scores = [h.score for h in r.results]
    assert scores[4:] == sorted(scores[4:], reverse=True) and scores[4] <= scores[2]
    assert r.next_cursor


def test_every_chunk_that_matches_can_be_reached(tmp_path):
    """Regression: a search within one document gave three passages and no next page."""
    text = "\n\n".join(f"## 節{i}\n\n" + "相続税の評価。" * 60 for i in range(20))
    home = _home(tmp_path, {"long.md": text, "other.md": "相続税。"})
    for limit in (4, 50):
        seen, cursor = [], None
        while cursor is not None or not seen:
            r = search_kb(home, "kb", '"相続税"', limit=limit, cursor=cursor)
            seen += [h.chunk_id for h in r.results]
            cursor = r.next_cursor
        assert len(seen) == len(set(seen)) == r.matched.chunks > 10
    documents = search_kb(home, "kb", '"相続税"', group_by="document", limit=50)
    assert len(documents.results) == 2 and documents.next_cursor is None


def test_the_snippet_of_a_meaning_shows_the_most_of_it(tmp_path):
    text = ("表示について述べる。" + "無関係な文が続く。" * 40
            + "ここで検索エンジンの検索結果の表示が問題となる。" + "無関係な文が続く。" * 40)
    home = _home(tmp_path, {"a.txt": text})
    r = search_kb(home, "kb", "検索エンジンによる検索結果の表示", embedder=CharEmbedder(),
                  include=["highlights"])
    snippet = r.results[0].snippet
    assert "検索エンジンの検索結果の表示が問題" in snippet and len(snippet) <= 302
    assert snippet[1:].startswith(("無関係な文が続く。", "ここで"))  # with a sentence
    assert r.results[0].highlights


def test_the_snippet_picks_the_place_of_a_term_by_the_meaning(tmp_path):
    filler = "その他の事情を述べる。" * 40
    home = _home(tmp_path, {"a.txt": "原告は会社である。" + filler + "原告は発明の対価を求めた。"})
    r = search_kb(home, "kb", '"原告" 発明の対価', embedder=CharEmbedder())
    assert "原告は発明の対価" in r.results[0].snippet


def test_pieces_leave_out_particles():
    assert pieces_of("ＡＩによる発明の、12条 x") == ["ai", "12", "る発", "発明", "明の"]


def test_the_snippet_shows_the_rarest_term(tmp_path):
    text = "相続税" + "の説明が長く続く。" * 40 + "路線価による。"
    home = _home(tmp_path, {"a.txt": text, "b.txt": "相続税だけ。", "c.txt": "相続税のみ。"})
    r = search_kb(home, "kb", '"相続税" "路線価"', include=["highlights"])
    hit = r.results[0]
    assert "路線価" in hit.snippet
    assert [hit.snippet[a:b] for a, b in hit.highlights] == ["路線価"]


# --- an index of an earlier build --------------------------------------------------


def test_an_index_that_splits_text_differently_is_refused(tmp_path):
    home = _home(tmp_path, {"a.txt": "相続税"})
    with closing(sqlite3.connect(home.kb_dir("kb") / "index.db")) as db, db:
        db.execute("DELETE FROM meta WHERE key = 'lexify_version'")
    for use in (lambda: search_kb(home, "kb", '"相続税"'),
                lambda: sync_kb(home, "kb", embedder=CharEmbedder())):
        with pytest.raises(VersionMismatch, match="splits text differently"):
            use()
    assert reindex(home, "kb", embedder=CharEmbedder()).error is None
    assert search_kb(home, "kb", '"相続税"').results


# --- documents by name -------------------------------------------------------------


@pytest.mark.parametrize(("name", "found"), [
    ("就業規則", ["就業規則 2026.md"]), ("就業規則2026.md", ["就業規則 2026.md"]),
    ("ＬＥＡＶＥ", ["leave.md"]), ("休暇の手引", ["leave.md"]), ("nothing", []),
])
def test_a_document_is_found_by_its_name_or_title(tmp_path, name, found):
    home = _home(tmp_path, {"就業規則 2026.md": "年休は10日。", "leave.md": "# 休暇の手引き\n\n年休。"})
    for query in ('"年休"', "年休"):
        r = search_kb(home, "kb", query, filters=SearchFilter(document=name),
                      embedder=CharEmbedder())
        assert sorted({h.citation.path for h in r.results}) == found
        assert r.matched.documents == len(found)


def test_a_hidden_file_name_is_not_searched(tmp_path):
    home = _home(tmp_path, {"secret.md": "# 休暇\n\n年休。", "plain.txt": "年休。"})

    def names(document):
        r = search_kb(home, "kb", '"年休"', filters=SearchFilter(document=document),
                      hidden_attributes=["file_path"])
        return [h.title for h in r.results]

    assert names("secret") == [] and names("休暇") == ["休暇"]
    assert names("plain") == ["plain.txt"]  # its title in the results


def test_an_empty_document_name_is_refused(tmp_path):
    home = _home(tmp_path, {"a.md": "年休。"})
    with pytest.raises(InvalidRequest, match="document is empty"):
        search_kb(home, "kb", '"年休"', filters=SearchFilter(document="　"))
