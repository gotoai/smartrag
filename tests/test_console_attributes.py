"""The console's 属性 topic: which attributes agents see."""

from __future__ import annotations

import re
import shutil
import sqlite3
from contextlib import closing

import pytest

from smartrag.core.indexing.sync import sync_kb
from smartrag.core.kb.attributes import load_folder
from smartrag.core.kb.lock import kb_lock
from smartrag.core.search import describe
from tests.test_attributes import LINK, ROWS, SCHEMA, publish
from tests.test_console import ORIGIN, TOKEN, _client
from tests.test_search_read import CharEmbedder

PAGE = "/projects/0/kbs/legal"


@pytest.fixture
def docs(tmp_path):
    return tmp_path / "docs"


@pytest.fixture
def console(agent_home, docs):
    publish(docs, ROWS, SCHEMA)
    sync_kb(agent_home, "legal", embedder=CharEmbedder())
    with _client(agent_home) as client:
        assert client.get(f"/?token={TOKEN}").status_code == 303
        yield client


def _boxes(html):
    return {m[1]: bool(m[2]) for m in re.finditer(
        r'<input type="checkbox" name="shown" value="([^"]+)"[^>]*?( checked)?>', html)}


def _save(console, listed, shown):
    return console.post(f"{PAGE}/attributes", headers=ORIGIN,
                        data={"listed": listed, "shown": shown})


def test_both_groups_are_listed_with_meaning_and_example(console, docs):
    html = console.get(PAGE).text
    assert _boxes(html) == dict.fromkeys(
        ["file_path", "file_type", "indexed_at", "link", "court", "judge_date", "kind"], True)
    assert html.index("基本属性") < html.index("拡張属性")
    assert "裁判所名" in html and "大阪地方裁判所" in html and LINK in html
    assert str(docs) in html
    assert "file_path も link も渡りません" not in html


def test_saving_hides_what_is_not_ticked(console, agent_home):
    listed = list(_boxes(console.get(PAGE).text))
    done = _save(console, listed, [n for n in listed if n not in ("file_path", "court")])
    assert done.status_code == 303
    assert done.headers["location"] == f"{PAGE}?saved=attributes#topic-attributes"
    assert agent_home.load("legal").agent.hidden_attributes == ["file_path", "court"]
    html = console.get(done.headers["location"]).text
    assert "属性の設定を保存しました" in html
    boxes = _boxes(html)
    assert [n for n, shown in boxes.items() if not shown] == ["file_path", "court"]
    _save(console, listed, listed)
    assert agent_home.load("legal").agent.hidden_attributes == []


def test_an_attribute_the_page_did_not_list_is_left_alone(console, agent_home):
    agent_home.set("legal", hide=["kind"])
    _save(console, ["file_path", "court"], ["file_path"])
    assert agent_home.load("legal").agent.hidden_attributes == ["kind", "court"]


def test_no_path_and_no_link_is_pointed_out(console, agent_home):
    agent_home.set("legal", hide=["file_path", "link"])
    assert "file_path も link も渡りません" in console.get(PAGE).text


def test_a_hidden_name_not_in_the_index_can_be_shown_again(console, agent_home):
    agent_home.set("legal", hide=["gone"])
    html = console.get(PAGE).text
    assert _boxes(html)["gone"] is False and "今の索引にはありません" in html
    _save(console, ["gone"], ["gone"])
    assert "gone" not in _boxes(console.get(PAGE).text)


def test_a_new_attribute_shows_when_it_was_added(console, agent_home, docs):
    assert "に追加</div>" not in console.get(PAGE).text
    publish(docs, [{**ROWS[0], "judge": "山田"}, *ROWS[1:]], SCHEMA)
    sync_kb(agent_home, "legal", embedder=CharEmbedder())
    html = console.get(PAGE).text
    assert _boxes(html)["judge"] and html.count("に追加</div>") == 1


def test_a_refused_save_keeps_the_ticks(console, agent_home):
    listed = list(_boxes(console.get(PAGE).text))
    with kb_lock(agent_home.kb_dir("legal"), "kb sync"):
        refused = _save(console, listed, ["file_path"])
    assert refused.status_code >= 400 and "保存できませんでした" in refused.text
    assert [n for n, shown in _boxes(refused.text).items() if shown] == ["file_path"]
    assert agent_home.load("legal").agent.hidden_attributes == []


def test_a_kb_without_attributes_lists_the_basic_ones(console, docs):
    shutil.rmtree(docs / ".attributes")
    html = console.get("/projects/0/kbs/later").text
    assert list(_boxes(html)) == ["file_path", "file_type", "indexed_at"]
    assert "ソースに .attributes フォルダがあれば" in html and "未同期" not in html


def test_attributes_can_be_chosen_before_the_first_sync(console, agent_home):
    page = "/projects/0/kbs/later"
    html = console.get(page).text
    assert list(_boxes(html)) == ["file_path", "file_type", "indexed_at", "link", "court",
                                  "judge_date", "kind"]
    assert html.count('<div class="detail">未同期</div>') == 4
    assert "裁判所名" in html and "東京地方裁判所" in html
    assert html.count("同期後に可") == 3  # not `link`

    console.post(f"{page}/attributes", headers=ORIGIN,
                 data={"listed": list(_boxes(html)), "shown": ["file_path", "link", "kind"]})
    assert agent_home.load("later").agent.hidden_attributes == [
        "file_type", "indexed_at", "court", "judge_date"]
    sync_kb(agent_home, "later", embedder=CharEmbedder())
    html = console.get(page).text
    assert "未同期" not in html and not _boxes(html)["court"] and _boxes(html)["kind"]


def test_an_attribute_added_to_the_folder_is_listed_before_the_next_sync(console, docs):
    assert "未同期" not in console.get(PAGE).text
    publish(docs, [{**ROWS[0], "judge": "山田"}, *ROWS[1:]], SCHEMA)
    html = console.get(PAGE).text
    assert "judge" in _boxes(html) and html.count('<div class="detail">未同期</div>') == 1


def test_an_attribute_only_of_missing_files_is_not_promised(console, docs):
    publish(docs, [*ROWS, {"path": "tax/later.md", "judge": "山田"}], SCHEMA)
    assert "judge" not in _boxes(console.get(PAGE).text)
    (docs / "tax" / "later.md").write_text("後で", encoding="utf-8")
    assert "judge" in _boxes(console.get(PAGE).text)


def test_a_folder_is_read_again_only_when_it_changed(console, docs, monkeypatch):
    reads = []
    monkeypatch.setattr(describe, "load_folder",
                        lambda *args: reads.append(1) or load_folder(*args))
    publish(docs, [{**ROWS[0], "judge": "山田"}], SCHEMA)
    for _ in range(3):
        assert "judge" in _boxes(console.get(PAGE).text)
    assert len(reads) == 1


def test_a_folder_that_cannot_be_read_is_reported(console, docs):
    (docs / ".attributes" / "attributes.jsonl").unlink()
    html = console.get(PAGE).text
    assert "の .attributes フォルダを読めませんでした: attributes.jsonl does not exist" in html
    assert "court" in _boxes(html)  # as the last sync applied it


def test_the_page_of_an_index_to_rebuild_still_opens(console, agent_home):
    with closing(sqlite3.connect(agent_home.kb_dir("legal") / "index.db")) as db, db:
        db.execute("UPDATE meta SET value = '0.0.9' WHERE key = 'package_version'")
    answer = console.get(PAGE)
    assert answer.status_code == 200 and "新規・再作成" in answer.text
    assert "court" in _boxes(answer.text)
