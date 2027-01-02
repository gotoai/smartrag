from __future__ import annotations

import json
import logging
import os
import re
import socket
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from smartrag.__about__ import __version__
from smartrag.core.kb.lock import LOCK_FILE
from smartrag.core.operations import Home
from smartrag.interfaces.console import create_console_app
from smartrag.interfaces.console.security import cookie_name, host_name

TOKEN = "t" * 40
PORT = 8610
BASE = f"http://127.0.0.1:{PORT}"
ORIGIN = {"Origin": BASE}


@pytest.fixture
def home(tmp_path):
    home = Home(tmp_path / "home")
    home.new("legal", title="法務")
    home.new("busy")
    (home.kb_dir("busy") / LOCK_FILE).write_text(json.dumps({
        "pid": os.getpid(), "host": socket.gethostname(), "command": "kb sync",
        "started_at": datetime(2026, 12, 7, 9, 30, tzinfo=timezone.utc).isoformat(),
    }), encoding="utf-8")
    home.new("broken")
    (home.kb_dir("broken") / "config.yaml").write_text("id: other\n", encoding="utf-8")
    return home


def _empty_index(home, kb_id):
    """An index with no documents yet, as a sync leaves one."""
    from smartrag.core.util.indexdb import SqliteIndex

    SqliteIndex.open(home.kb_dir(kb_id) / "index.db").close()


def _client(home, **kwargs):
    return TestClient(create_console_app(home.root, token=TOKEN, port=PORT, **kwargs),
                      base_url=BASE, follow_redirects=False)


@pytest.fixture
def console(home):
    with _client(home) as client:
        yield client


@pytest.fixture
def signed_in(console):
    response = console.get(f"/?token={TOKEN}")
    assert response.status_code == 303
    return console


# --- signing in ---------------------------------------------------------------------


def test_pages_need_a_session(console):
    for path in ["/", "/kbs", "/new-kb", "/settings"]:
        response = console.get(path)
        assert response.status_code == 401, path
        assert "トークン" in response.text and "ログイン" in response.text
        assert "legal" not in response.text
        assert "知識ベース一覧" not in response.text


def test_the_token_is_exchanged_for_a_cookie_and_leaves_the_address(console):
    response = console.get(f"/?token={TOKEN}&x=1")
    assert response.status_code == 303
    assert response.headers["location"] == "/?x=1"
    cookie = response.headers["set-cookie"]
    assert cookie.startswith(f"{cookie_name(PORT)}=")
    assert "HttpOnly" in cookie and "SameSite=strict" in cookie and "Path=/" in cookie
    assert TOKEN not in cookie
    assert console.get("/").headers["location"] == "/kbs"
    assert console.get("/kbs").status_code == 200


def test_a_wrong_token_is_refused_and_logged_without_the_token(console, caplog):
    caplog.set_level(logging.INFO, logger="smartrag.console")
    response = console.get("/?token=" + "w" * 40)
    assert response.status_code == 401
    assert "トークンが正しくありません" in response.text
    assert "console sign-in failed from" in caplog.text
    assert "w" * 40 not in caplog.text


def test_the_access_log_never_carries_the_token(console, caplog):
    caplog.set_level(logging.INFO, logger="smartrag.console")
    console.get(f"/?token={TOKEN}&x=1")
    assert TOKEN not in caplog.text
    assert '"GET /?x=1" 303' in caplog.text


def test_sign_in_form(console):
    response = console.post("/sign-in", data={"token": TOKEN}, headers=ORIGIN)
    assert response.status_code == 303
    assert response.headers["location"] == "/kbs"
    assert console.get("/kbs").status_code == 200


def test_sign_in_form_with_a_wrong_token(console):
    response = console.post("/sign-in", data={"token": "nope"}, headers=ORIGIN)
    assert response.status_code == 401
    assert "トークンが正しくありません" in response.text
    assert console.get("/kbs").status_code == 401


def test_sign_out_ends_the_session(signed_in):
    assert "ログアウト" in signed_in.get("/kbs").text
    session = signed_in.cookies.get(cookie_name(PORT))
    response = signed_in.post("/sign-out", headers=ORIGIN)
    assert response.status_code == 303
    signed_in.cookies.set(cookie_name(PORT), session)
    assert signed_in.get("/kbs").status_code == 401


# --- the pages of single kbs only ---------------------------------------------------


KB = "/projects/0/kbs/legal"


@pytest.fixture
def kb_only(home):
    with _client(home, kb_pages_only=True) as client:
        yield client


def _targets(page: str) -> set[str]:
    """Where a page's links and forms lead."""
    return set(re.findall(r'(?:href|action|data-job-status)="([^"]*)"', page))


def test_nothing_above_a_kb_is_served(kb_only):
    for signed_in in (False, True):
        for path in ("/", "/kbs", "/new-kb", "/settings"):
            assert kb_only.get(path).status_code == 404, (signed_in, path)
        for path in ("/new-kb", "/sign-out"):
            assert kb_only.post(path, headers=ORIGIN, data={"kb": "x"}).status_code == 404
        kb_only.get(f"{KB}?token={TOKEN}")


def test_a_kbs_page_has_no_way_out(kb_only, home):
    response = kb_only.get(f"{KB}?token={TOKEN}")
    assert response.status_code == 303 and response.headers["location"] == KB
    for query in ("", "?edit=basic", "?add=source", "?saved=basic"):
        page = kb_only.get(KB + query)
        assert page.status_code == 200 and "ログアウト" not in page.text
        out = {target for target in _targets(page.text)
               if not target.startswith((KB, "#", "/static/"))}
        assert out == set(), query
    saved = kb_only.post(f"{KB}/basic", headers=ORIGIN, data={"title": "新", "description": ""})
    assert saved.headers["location"] == f"{KB}?saved=basic" and home.load("legal").title == "新"


def test_an_error_page_has_no_way_out(kb_only):
    kb_only.get(f"{KB}?token={TOKEN}")
    page = kb_only.get("/projects/0/kbs/missing")
    assert page.status_code == 404 and "not_found" in page.text and "ログアウト" not in page.text
    assert all(target.startswith("/static/") for target in _targets(page.text))


def test_the_sign_in_form_leads_back_to_the_kb(kb_only):
    asked = kb_only.get(f"{KB}?edit=basic")
    assert asked.status_code == 401 and f'name="back" value="{KB}"' in asked.text
    assert _targets(asked.text) - {"/sign-in"} == {"/static/console.css"}
    wrong = kb_only.post("/sign-in", headers=ORIGIN, data={"token": "nope", "back": KB})
    assert wrong.status_code == 401 and f'name="back" value="{KB}"' in wrong.text
    right = kb_only.post("/sign-in", headers=ORIGIN, data={"token": TOKEN, "back": KB})
    assert right.status_code == 303 and right.headers["location"] == KB
    assert kb_only.get(KB).status_code == 200


@pytest.mark.parametrize("back", ["", "/kbs", "http://evil.example/", "//evil.example",
                                  "//evil.example/projects/0/kbs/legal"])
def test_the_sign_in_form_leads_nowhere_else(kb_only, back):
    response = kb_only.post("/sign-in", headers=ORIGIN, data={"token": TOKEN, "back": back})
    assert response.status_code == 200 and "ログインしました" in response.text
    assert kb_only.get(KB).status_code == 200


def test_without_the_option_the_sign_in_form_is_as_it_was(console):
    assert 'name="back"' not in console.get(KB).text
    response = console.post("/sign-in", headers=ORIGIN, data={"token": TOKEN, "back": KB})
    assert response.headers["location"] == "/kbs"


# --- the guard ----------------------------------------------------------------------


@pytest.mark.parametrize("host", ["evil.example", "evil.example:8610", "192.168.1.10:8610",
                                  "127.0.0.2:8610", "localhost.evil.example", ""])
def test_a_foreign_host_is_misdirected(signed_in, host):
    assert signed_in.get("/kbs", headers={"Host": host}).status_code == 421


@pytest.mark.parametrize("host", ["localhost:9000", "127.0.0.1", "[::1]:8610", "LOCALHOST:1"])
def test_any_port_on_a_loopback_name_is_accepted(signed_in, host):
    assert signed_in.get("/kbs", headers={"Host": host}).status_code == 200


def test_through_a_tunnel_the_origin_follows_the_host(signed_in):
    headers = {"Host": "localhost:9000", "Origin": "http://localhost:9000"}
    assert signed_in.post("/sign-out", headers=headers).status_code == 303


@pytest.mark.parametrize("origin", [None, "null", "http://evil.example",
                                    "http://127.0.0.1:9999", "https://127.0.0.1:8610"])
def test_a_change_needs_the_consoles_own_origin(signed_in, home, origin):
    headers = {} if origin is None else {"Origin": origin}
    assert signed_in.post("/sign-out", headers=headers).status_code == 403
    assert signed_in.post("/new-kb", data={"kb": "x"},
                          headers=headers).status_code == 403
    assert not home.kb_dir("x").exists()
    assert signed_in.get("/kbs").status_code == 200


def test_no_cors_and_strict_headers(signed_in):
    response = signed_in.get("/kbs", headers={"Origin": "http://evil.example"})
    assert response.status_code == 200
    assert not any(name.lower().startswith("access-control-") for name in response.headers)
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "same-origin"
    assert response.headers["cache-control"] == "no-store"


# --- the frame ----------------------------------------------------------------------


def test_title_bar_and_topics(signed_in):
    page = signed_in.get("/kbs").text
    assert f"Smart RAG <span class=\"version\">{__version__}</span>" in page
    assert '<html lang="ja">' in page
    assert '<a href="/kbs" class="active" aria-current="page">知識ベース一覧</a>' in page
    assert '<a href="/settings">設定情報</a>' in page and "環境情報" not in page
    page = signed_in.get("/settings").text
    assert '<a href="/settings" class="active" aria-current="page">設定情報</a>' in page
    assert signed_in.get("/env").status_code == 404


# --- 知識ベース一覧 ---------------------------------------------------------------------


def test_the_kbs_page_shows_each_kbs_state(signed_in):
    page = signed_in.get("/kbs").text
    assert ('<a class="button" href="/new-kb" target="_blank" rel="noopener">'
            '知識ベースを新規作成</a>') in page
    assert '<a href="/projects/0/kbs/legal"><code>legal</code></a>' in page
    assert '<a href="/projects/0/kbs/broken">' not in page
    assert "<code>legal</code>" in page and "法務" in page and "ローカル" in page
    assert "status-ok\">正常" in page
    assert "status-locked\">使用中" in page and "kb sync が実行中" in page
    assert f"pid {os.getpid()}" in page and "2026-12-07 09:30:00 UTC" in page
    assert "status-config_error\">設定エラー" in page and "title: Field required" in page


def test_the_kbs_page_escapes_what_it_shows(tmp_path):
    home = Home(tmp_path / "home")
    home.new("x", title="<script>alert(1)</script>")
    with _client(home) as client:
        client.get(f"/?token={TOKEN}")
        page = client.get("/kbs").text
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;" in page


def test_an_empty_home(tmp_path):
    with _client(Home(tmp_path / "missing")) as client:
        client.get(f"/?token={TOKEN}")
        page = client.get("/kbs").text
    assert "知識ベースはまだありません" in page
    assert "知識ベースを新規作成" in page
    assert "<table>" not in page


def test_projects_are_named_only_when_there_is_more_than_the_default(signed_in, home):
    assert "プロジェクト" not in signed_in.get("/kbs").text
    (home.root / "3").mkdir()  # no kbs in it
    assert "プロジェクト" not in signed_in.get("/kbs").text
    Home(home.root, 10).new("hr")
    Home(home.root, 7).new("legal", title="別の法務")
    page = signed_in.get("/kbs").text
    places = [page.index(text) for text in (
        "プロジェクト 0<", '"/projects/0/kbs/legal"', "プロジェクト 7<",
        '"/projects/7/kbs/legal"', "別の法務", "プロジェクト 10<", '"/projects/10/kbs/hr"')]
    assert places == sorted(places) and "プロジェクト 3<" not in page


def test_kbs_of_the_same_id_in_two_projects_stay_apart(signed_in, home, tmp_path):
    other = Home(home.root, 7)
    other.new("legal", title="別の法務")
    page = signed_in.get("/projects/7/kbs/legal").text
    assert "別の法務" in page and "<tr><th>プロジェクト</th><td>7</td></tr>" in page
    assert '<span class="sub">プロジェクト 7</span></h1>' in page
    assert "/projects/0/" not in page
    url = "/projects/7/kbs/legal"
    docs = tmp_path / "docs"
    docs.mkdir()
    for path, data, location in (
            ("basic", {"title": "七の法務", "description": "x"}, "?saved=basic"),
            ("embedding", {"provider": "openai", "model_openai": "text-embedding-3-small"},
             "?saved=embedding#topic-provider"),
            ("chunk", {"chunk_target": "300", "chunk_max": "500", "chunk_min": "80"},
             "?saved=chunk#topic-chunk"),
            ("sources", {"source_id": "a", "path": str(docs), "types": ["pdf"]},
             "?added=a#topic-sources"),
            ("sources/a/types", {"types": ["markdown"]}, "?updated=a#topic-sources")):
        response = signed_in.post(f"{url}/{path}", headers=ORIGIN, data=data)
        assert response.status_code == 303 and response.headers["location"] == url + location
    changed, kept = other.load("legal"), home.load("legal")
    assert (changed.title, changed.embedding.provider_id, len(changed.sources)) == (
        "七の法務", "openai", 1)
    assert (kept.title, kept.embedding.provider_id, len(kept.sources)) == ("法務", "gotoai", 0)
    assert signed_in.post(f"{url}/sources/a/remove", headers=ORIGIN).status_code == 303
    assert other.load("legal").sources == []


@pytest.mark.parametrize("only", [0, 7])
def test_a_console_limited_to_one_project(home, only):
    Home(home.root, 7).new("legal", title="別の法務")
    Home(home.root, 7).new("hr")
    other = 7 - only
    with _client(home, only_project=only) as client:
        client.get(f"/?token={TOKEN}")
        listed = client.get("/kbs").text
        assert f'"/projects/{only}/kbs/legal"' in listed and f"/projects/{other}/" not in listed
        form = client.get("/new-kb").text
        assert client.get(f"/projects/{other}/kbs/legal").status_code == 404
        assert client.post(f"/projects/{other}/kbs/legal/basic", headers=ORIGIN,
                           data={"title": "x"}).status_code == 404
        created = client.post("/new-kb", headers=ORIGIN, data={"kb": "made"})
        assert created.headers["location"] == f"/projects/{only}/kbs/made?created=1"
        page = client.get(created.headers["location"]).text
        refused = client.post("/new-kb", headers=ORIGIN,
                              data={"kb": "stray", "project": str(other)})
        assert refused.status_code == 400
        assert f"works on project {only} only" in refused.text
        same = client.post("/new-kb", headers=ORIGIN, data={"kb": "b", "project": str(only)})
        assert same.status_code == 303
    for text in (listed, form, page, refused.text):
        assert "プロジェクト" not in text and 'name="project"' not in text
    assert Home(home.root, only).load("made").title == "made"
    assert not Home(home.root, other).kb_dir("stray").exists()


@pytest.mark.parametrize("project", ["007", "-1", "x", "7.0", "９", "9" * 30, "9" * 5000, "5"])
def test_a_project_that_does_not_exist(signed_in, home, project):
    assert signed_in.get(f"/projects/{project}/kbs/legal").status_code == 404
    response = signed_in.post(f"/projects/{project}/kbs/legal/index/build", headers=ORIGIN)
    assert response.status_code == 404
    assert [p.name for p in home.root.iterdir()] == ["0"]


def test_a_project_page_needs_a_session(console):
    assert console.get("/projects/x/kbs/legal").status_code == 401


# --- 知識ベースを新規 -------------------------------------------------------------------


def test_the_new_kb_page_has_its_own_topics(signed_in):
    page = signed_in.get("/new-kb").text
    assert "<h1>知識ベースを新規作成</h1>" in page
    assert '<a class="back"' not in page and '<a href="/settings">' not in page
    assert '<a class="brand"' not in page and '<span class="brand">Smart RAG' in page
    topics = [("basic", "基本情報"), ("provider", "埋込APIプロバイダー"),
              ("chunk", "チャンク設定"), ("sources", "データソース"),
              ("index", "インデックス"), ("schedule", "スケジュール")]
    for key, label in topics:
        assert f'<a href="#topic-{key}" data-topic="{key}">{label}</a>' in page
        assert f'<section id="topic-{key}" class="section">' in page
    links = [page.index(f'data-topic="{key}"') for key, _ in topics]
    sections = [page.index(f'<section id="topic-{key}"') for key, _ in topics]
    assert links == sorted(links) and sections == sorted(sections)
    basic = page[page.index('id="topic-basic"'):page.index('id="topic-provider"')]
    assert '<button type="submit">作成</button>' in basic
    assert page.count("作成</button>") == 1
    assert " required" not in page


def test_the_provider_section_lists_the_providers_in_order(signed_in):
    page = signed_in.get("/new-kb").text
    section = page[page.index('id="topic-provider"'):page.index('id="topic-sources"')]
    labels = ["GotoAI", "Voyage AI", "OpenAI", "Google Gemini", "Cohere", "Mistral",
              "Custom (OpenAI API compatible)"]
    at = [section.index(f">{label}</option>") for label in labels]
    assert at == sorted(at)
    assert '<option value="gotoai" selected>GotoAI</option>' in section
    assert '<select id="provider" name="provider" form="kb-new">' in section
    assert '<input id="url-gotoai" value="https://embed.api.gotoai.com/v1" readonly>' in section
    assert '<input id="url-openai" value="https://api.openai.com/v1" readonly>' in section
    for provider, key in [("gotoai", "GOTOAI_EMBED_API_KEY"), ("voyage_ai", "VOYAGE_API_KEY"),
                          ("openai", "OPENAI_API_KEY"), ("google_gemini", "GOOGLE_API_KEY"),
                          ("cohere", "COHERE_API_KEY"), ("mistral", "MISTRAL_API_KEY")]:
        assert f'<input id="key-{provider}" value="${{{key}}}" readonly>' in section
    assert '<option value="ruri-v3-310m@8k" selected>ruri-v3-310m@8k（768次元）</option>' in section
    assert 'name="model_openai"' in section and "$0." not in section
    for name in ("custom_base_url", "custom_model", "custom_api_key", "custom_dimensions",
                 "custom_max_input_tokens", "custom_dialect"):
        assert f'name="{name}" form="kb-new"' in section


def test_css_shows_one_provider_block_per_catalog_provider(console):
    css = console.get("/static/console.css").text
    from smartrag.core.util.embedding.catalog import catalog

    for provider_id in catalog():
        assert f'option[value="{provider_id}"]:checked) .pblock-{provider_id}' in css


def test_creating_a_local_kb(signed_in, home, monkeypatch):
    monkeypatch.delenv("GOTOAI_EMBED_API_KEY", raising=False)
    response = signed_in.post("/new-kb", headers=ORIGIN, data={
        "kb": "hr", "title": "人事", "description": "就業規則と賃金規程",
        "provider": "gotoai", "model_gotoai": "harrier-oss-v1-0.6b@32k",
        "model_openai": "text-embedding-3-large", "custom_model": "ignored"})
    assert response.status_code == 303
    assert response.headers["location"] == "/projects/0/kbs/hr?created=1"
    config = home.load("hr")
    assert config.kind == "local" and config.title == "人事"
    assert config.description == "就業規則と賃金規程"
    assert config.embedding.provider_id == "gotoai"
    assert config.embedding.model_profile_id == "harrier-oss-v1-0.6b@32k"
    assert config.embedding.base_url is None
    page = signed_in.get(response.headers["location"]).text
    assert "知識ベース <code>hr</code> を作成しました" in page
    assert "<code>GOTOAI_EMBED_API_KEY</code>" in page
    assert '<h1>人事 <code class="sub">hr</code></h1>' in page
    assert "就業規則と賃金規程" in page and "<td>ローカル</td>" in page
    assert '<form id="kb-new"' not in page
    assert "を作成しました" not in signed_in.get("/projects/0/kbs/hr").text


def test_creating_a_kb_in_another_project(signed_in, home):
    assert '<input id="project" name="project" value="0"' in signed_in.get("/new-kb").text
    for typed, project in (("7", 7), ("８", 8), ("012", 12), ("9" * 30, 10**30 - 1)):
        response = signed_in.post("/new-kb", headers=ORIGIN,
                                  data={"project": typed, "kb": "legal"})
        assert response.headers["location"] == f"/projects/{project}/kbs/legal?created=1"
        assert Home(home.root, project).load("legal").title == "legal"
    assert home.load("legal").title == "法務"


@pytest.mark.parametrize("project", ["", "-1", "1.5", "x", "²", "9" * 256, "9" * 5000])
def test_a_bad_project_keeps_the_form(signed_in, home, project):
    response = signed_in.post("/new-kb", headers=ORIGIN,
                              data={"project": project, "kb": "hr", "title": "人事"})
    assert response.status_code == 400 and "non-negative integer" in response.text
    assert 'value="人事"' in response.text and f'name="project" value="{project}"' in response.text
    assert [p.name for p in home.root.iterdir()] == ["0"]


def test_creating_a_kb_with_another_provider(signed_in, home):
    response = signed_in.post("/new-kb", headers=ORIGIN, data={
        "kb": "c", "provider": "cohere", "model_cohere": "embed-v5.0-fast"})
    assert response.status_code == 303
    embedding = home.load("c").embedding
    assert (embedding.provider_id, embedding.model_profile_id) == ("cohere", "embed-v5.0-fast")
    assert embedding.api_key == "${COHERE_API_KEY}"


def test_creating_a_kb_with_a_custom_endpoint(signed_in, home):
    response = signed_in.post("/new-kb", headers=ORIGIN, data={
        "kb": "own", "provider": "custom", "custom_base_url": "http://127.0.0.1:9000/v1",
        "custom_model": "bge-m3", "custom_api_key": "${MY_EMBED_KEY}",
        "custom_dimensions": "1024", "custom_max_input_tokens": "8192"})
    assert response.status_code == 303
    embedding = home.load("own").embedding
    assert embedding.provider_id == "custom" and embedding.model_profile_id == "bge-m3"
    assert embedding.base_url == "http://127.0.0.1:9000/v1"
    assert embedding.api_key == "${MY_EMBED_KEY}"
    assert (embedding.dimensions, embedding.max_input_tokens) == (1024, 8192)
    page = signed_in.get("/projects/0/kbs/own").text
    assert '<option value="custom" selected>' in page
    assert 'value="http://127.0.0.1:9000/v1"' in page and 'value="bge-m3"' in page


def test_the_dialect_of_a_custom_endpoint(signed_in, home):
    fields = {"provider": "custom", "custom_model": "ruri-v3-310m@8k",
              "custom_dimensions": "768", "custom_max_input_tokens": "8192"}
    response = signed_in.post("/new-kb", headers=ORIGIN, data={
        "kb": "own", "custom_dialect": "openai_input_type", **fields})
    assert response.status_code == 303
    assert home.load("own").embedding.dialect == "openai_input_type"
    page = signed_in.get("/projects/0/kbs/own").text
    assert '<option value="openai_input_type" selected>' in page
    assert '<option value="openai_prefix"' not in page
    response = signed_in.post("/projects/0/kbs/own/embedding", headers=ORIGIN, data={
        "custom_dialect": "openai_plain", **fields})
    assert response.status_code == 303
    assert home.load("own").embedding.dialect == "openai_plain"


def test_prefix_templates_written_by_hand_survive_a_save(signed_in, home):
    fields = {"provider": "custom", "custom_dimensions": "768",
              "custom_max_input_tokens": "8192", "custom_dialect": "openai_input_type"}
    signed_in.post("/new-kb", headers=ORIGIN, data={"kb": "own", "custom_model": "m", **fields})
    path = home.kb_dir("own") / "config.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace(
        "dialect: openai_input_type",
        "dialect: openai_prefix\n  prefix: {query: 'Q: {text}', document: 'D: {text}'}"),
        encoding="utf-8")
    assert '<option value="openai_prefix" selected>' in signed_in.get("/projects/0/kbs/own").text
    response = signed_in.post("/projects/0/kbs/own/embedding", headers=ORIGIN, data={
        **fields, "custom_model": "m2", "custom_dialect": "openai_prefix"})
    assert response.status_code == 303
    embedding = home.load("own").embedding
    assert embedding.model_profile_id == "m2" and embedding.prefix.query == "Q: {text}"


def test_creating_a_kb_with_only_an_id(signed_in, home):
    response = signed_in.post("/new-kb", headers=ORIGIN, data={"kb": "minimal"})
    assert response.status_code == 303
    config = home.load("minimal")
    assert config.title == "minimal"
    assert config.embedding.provider_id == "gotoai"


def test_the_form_makes_only_local_kbs(signed_in, home):
    page = signed_in.get("/new-kb").text
    assert "リモート" not in page and 'name="kind"' not in page


def test_the_page_of_a_remote_kb(signed_in, home):
    home.new("factory", remote="https://rag.example.jp/v1/projects/3/mcp", remote_kb="plant",
             token_env="FACTORY_TOKEN")
    page = signed_in.get("/projects/0/kbs/factory").text
    assert "<code>https://rag.example.jp/v1/projects/3/mcp</code>" in page and "<code>plant</code>" in page
    assert "<code>${FACTORY_TOKEN}</code>" in page
    home.new("open", remote="https://rag.example.jp/v1/projects/3/mcp")
    page = signed_in.get("/projects/0/kbs/open").text
    assert "<th>トークン</th><td>なし</td>" in page
    assert "埋め込みはリモートのサーバーが行います" in page
    assert 'id="kb-embedding"' not in page


@pytest.mark.parametrize("hint", [None, "キーは Kari の設定で<入力>します。"])
def test_the_starting_app_can_say_where_keys_are_set(home, hint, monkeypatch):
    monkeypatch.delenv("GOTOAI_EMBED_API_KEY", raising=False)
    client = _client(home, key_hint=hint)
    client.get(f"/?token={TOKEN}")
    client.post("/new-kb", headers=ORIGIN, data={"kb": "hr"})
    pages = [client.get("/projects/0/kbs/hr?created=1").text, client.get("/new-kb").text]
    for page in pages:
        assert ("キーは Kari の設定で&lt;入力&gt;します。" in page) == bool(hint)
        assert ("を起動します" in page) != bool(hint)
    assert ("を再起動してください" in pages[0]) != bool(hint)


@pytest.mark.parametrize(("data", "status", "code"), [
    ({"kb": "legal"}, 409, "conflict"),
    ({"kb": "Bad Id"}, 400, "invalid_request"),
    ({"kb": "m", "provider": "gotoai", "model_gotoai": "no-such-model"}, 400,
     "invalid_request"),
    ({"kb": "m", "provider": "custom", "custom_model": "bge-m3"}, 400, "invalid_request"),
    ({"kb": "m", "provider": "custom", "custom_model": "bge-m3", "custom_dimensions": "1024",
      "custom_max_input_tokens": "8192", "custom_api_key": "sk-secret"}, 400,
     "invalid_request"),
    ({"kb": "m", "provider": "custom", "custom_model": "x", "custom_dimensions": "many"}, 400,
     "invalid_request"),
])
def test_a_refused_kb_keeps_the_form(signed_in, home, data, status, code):
    data = {"title": "残す<タイトル>", **data}
    response = signed_in.post("/new-kb", headers=ORIGIN, data=data)
    assert response.status_code == status
    assert "作成できませんでした" in response.text
    assert f"<code>{code}</code>" in response.text
    assert 'value="残す&lt;タイトル&gt;"' in response.text
    if data.get("provider"):
        assert f'<option value="{data["provider"]}" selected>' in response.text
    assert not any(home.kb_dir(k).exists() for k in ("r", "m"))


def test_creating_needs_a_session(console, home):
    response = console.post("/new-kb", headers=ORIGIN, data={"kb": "x"})
    assert response.status_code == 401
    assert not home.kb_dir("x").exists()


def test_the_kb_page_has_no_way_back_to_the_list(signed_in):
    page = signed_in.get("/projects/0/kbs/legal").text
    assert '<a class="back"' not in page and 'href="/kbs"' not in page
    assert '<a class="brand"' not in page


def test_the_provider_can_be_changed_until_the_first_sync(signed_in, home):
    page = signed_in.get("/projects/0/kbs/legal").text
    section = page[page.index('id="topic-provider"'):page.index('id="topic-sources"')]
    assert '<form id="kb-embedding" method="post" action="/projects/0/kbs/legal/embedding#topic-provider"' \
        in section
    assert '<button type="submit">保存</button>' in section and " disabled" not in section
    response = signed_in.post("/projects/0/kbs/legal/embedding", headers=ORIGIN, data={
        "provider": "voyage_ai", "model_voyage_ai": "voyage-4-lite"})
    assert response.status_code == 303
    assert response.headers["location"] == "/projects/0/kbs/legal?saved=embedding#topic-provider"
    embedding = home.load("legal").embedding
    assert (embedding.provider_id, embedding.model_profile_id) == ("voyage_ai", "voyage-4-lite")
    page = signed_in.get("/projects/0/kbs/legal?saved=embedding").text
    assert "埋め込みの設定を保存しました" in page
    assert '<option value="voyage_ai" selected>' in page


def test_a_refused_provider_change_keeps_the_choice(signed_in, home):
    response = signed_in.post("/projects/0/kbs/legal/embedding", headers=ORIGIN, data={
        "provider": "custom", "custom_model": "bge-m3"})
    assert response.status_code == 400
    assert "保存できませんでした" in response.text
    assert '<option value="custom" selected>' in response.text
    assert home.load("legal").embedding.provider_id == "gotoai"


def test_an_indexed_kb_keeps_its_provider(signed_in, home):
    _empty_index(home, "legal")
    page = signed_in.get("/projects/0/kbs/legal").text
    section = page[page.index('id="topic-provider"'):page.index('id="topic-sources"')]
    assert "保存</button>" not in section and "索引があるため変更できません" in section
    assert '<select id="provider" name="provider" form="kb-embedding" disabled>' in section
    response = signed_in.post("/projects/0/kbs/legal/embedding", headers=ORIGIN, data={
        "provider": "openai", "model_openai": "text-embedding-3-small"})
    assert response.status_code == 400
    assert "has an index" in response.text
    assert home.load("legal").embedding.provider_id == "gotoai"


def test_changing_the_provider_needs_a_session_and_the_origin(console, signed_in, home):
    data = {"provider": "openai", "model_openai": "text-embedding-3-small"}
    assert signed_in.post("/projects/0/kbs/legal/embedding", data=data).status_code == 403
    signed_in.post("/sign-out", headers=ORIGIN)
    assert signed_in.post("/projects/0/kbs/legal/embedding", headers=ORIGIN, data=data).status_code == 401
    assert home.load("legal").embedding.provider_id == "gotoai"


def test_the_kb_page_of_a_missing_or_broken_kb(signed_in):
    response = signed_in.get("/projects/0/kbs/nosuch?created=1")
    assert response.status_code == 404
    assert "<code>not_found</code>" in response.text and "を作成しました" not in response.text
    response = signed_in.get("/projects/0/kbs/broken")
    assert response.status_code == 500
    assert "<code>config_error</code>" in response.text


def test_a_kb_named_new_has_its_own_page(signed_in, home):
    home.new("new", title="新")
    assert '<h1>新 <code class="sub">new</code></h1>' in signed_in.get("/projects/0/kbs/new").text


# --- 設定情報 -------------------------------------------------------------------------


def test_the_settings_page_shows_the_home_in_effect_and_nothing_from_the_environment(
        home, monkeypatch):
    monkeypatch.setenv("SMARTRAG_HOME", "/somewhere/else")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-must-not-show")
    with _client(home) as client:
        client.get(f"/?token={TOKEN}")
        page = client.get("/settings").text
    assert "<h1>設定情報</h1>" in page
    assert "知識ベースホームディレクトリ" in page and f"<code>{home.root}</code>" in page
    assert "SMARTRAG_HOME" not in page and "/somewhere/else" not in page
    assert "sk-must-not-show" not in page and "環境変数" not in page and "設定元" not in page
    assert "まだありません" not in page


def test_the_settings_page_for_a_home_not_created_yet(tmp_path):
    with _client(Home(tmp_path / "missing")) as client:
        client.get(f"/?token={TOKEN}")
        page = client.get("/settings").text
    assert "まだありません" in page


# --- misc ---------------------------------------------------------------------------


def test_static_files_are_served(console):
    response = console.get("/static/console.css")
    assert response.status_code == 200
    assert "prefers-color-scheme" in response.text


@pytest.mark.parametrize(("host", "name"), [
    ("localhost:9000", "localhost"), ("127.0.0.1", "127.0.0.1"), ("[::1]:8610", "[::1]"),
    ("[::1]", "[::1]"), ("Example.COM:80", "example.com"),
])
def test_host_name(host, name):
    assert host_name(host) == name


# --- 基本情報: view and edit ------------------------------------------------------------


def _basic(page: str) -> str:
    return page[page.index('id="topic-basic"'):page.index('id="topic-provider"')]


def test_basic_info_has_an_edit_button(signed_in):
    basic = _basic(signed_in.get("/projects/0/kbs/legal").text)
    assert '<a class="button" href="/projects/0/kbs/legal?edit=basic">編集</a>' in basic
    assert "<form" not in basic


def test_the_edit_mode_offers_the_title_and_the_description(signed_in, home):
    home.set("legal", description="契約書と<規程>")
    basic = _basic(signed_in.get("/projects/0/kbs/legal?edit=basic").text)
    assert '<form id="kb-basic" method="post" action="/projects/0/kbs/legal/basic"' in basic
    assert '<input id="title" name="title" value="法務" autofocus>' in basic
    assert ">契約書と&lt;規程&gt;</textarea>" in basic
    assert '<button type="submit">保存</button>' in basic
    assert '<a href="/projects/0/kbs/legal">キャンセル</a>' in basic
    assert 'name="kb"' not in basic and 'name="kind"' not in basic
    assert "編集</a>" not in basic


def test_saving_the_basic_info(signed_in, home):
    response = signed_in.post("/projects/0/kbs/legal/basic", headers=ORIGIN,
                              data={"title": "法務ナレッジ", "description": "契約書と社内規程"})
    assert response.status_code == 303
    assert response.headers["location"] == "/projects/0/kbs/legal?saved=basic"
    config = home.load("legal")
    assert (config.title, config.description) == ("法務ナレッジ", "契約書と社内規程")
    page = signed_in.get("/projects/0/kbs/legal?saved=basic").text
    assert "基本情報を保存しました" in page
    assert '<h1>法務ナレッジ <code class="sub">legal</code></h1>' in page
    assert '<td class="pre">契約書と社内規程</td>' in page


@pytest.mark.parametrize(("data", "status", "code"), [
    ({"title": " ", "description": "残す"}, 400, "invalid_request"),
    ({"title": "法務", "description": "長" * 301}, 400, "invalid_request"),
])
def test_a_refused_edit_stays_in_edit_mode(signed_in, home, data, status, code):
    response = signed_in.post("/projects/0/kbs/legal/basic", headers=ORIGIN, data=data)
    assert response.status_code == status
    basic = _basic(response.text)
    assert "保存できませんでした" in basic and f"<code>{code}</code>" in basic
    assert f'value="{data["title"]}"' in basic and f'>{data["description"]}</textarea>' in basic
    assert home.load("legal").title == "法務"


def test_editing_a_locked_kb_is_refused(signed_in, home):
    from smartrag.core.kb.lock import kb_lock

    with kb_lock(home.kb_dir("legal"), "kb sync"):
        response = signed_in.post("/projects/0/kbs/legal/basic", headers=ORIGIN,
                                  data={"title": "新", "description": ""})
    assert response.status_code == 409
    assert "<code>kb_locked</code>" in response.text
    assert home.load("legal").title == "法務"


def test_editing_needs_the_origin_and_a_session(signed_in, home):
    data = {"title": "新", "description": ""}
    assert signed_in.post("/projects/0/kbs/legal/basic", data=data).status_code == 403
    signed_in.post("/sign-out", headers=ORIGIN)
    assert signed_in.post("/projects/0/kbs/legal/basic", headers=ORIGIN, data=data).status_code == 401
    assert home.load("legal").title == "法務"


# --- チャンク設定 ----------------------------------------------------------------------


def _provider_section(page: str) -> str:
    return page[page.index('id="topic-provider"'):page.index('id="topic-chunk"')]


def _chunk_section(page: str) -> str:
    return page[page.index('id="topic-chunk"'):page.index('id="topic-sources"')]


def test_the_chunk_settings_on_the_new_kb_page(signed_in):
    page = signed_in.get("/new-kb").text
    section = _chunk_section(page)
    assert "<h2>チャンク設定</h2>" in section
    assert 'name="chunk_' not in _provider_section(page)
    for name, label, default in [("chunk_target", "目標トークン数", 500),
                                 ("chunk_max", "最大トークン数", 768),
                                 ("chunk_min", "最小トークン数", 80)]:
        assert f'<label for="{name}">{label}</label>' in section
        assert (f'<input id="{name}" name="{name}" form="kb-new" type="number" min="50" '
                f'max="8000" value="{default}">') in section


def test_creating_a_kb_with_chunk_sizes(signed_in, home):
    response = signed_in.post("/new-kb", headers=ORIGIN, data={
        "kb": "hr", "provider": "gotoai", "model_gotoai": "ruri-v3-310m@8k",
        "chunk_target": "350", "chunk_max": "512", "chunk_min": "60"})
    assert response.status_code == 303
    chunk = home.load("hr").chunk
    assert (chunk.target_tokens, chunk.max_tokens, chunk.min_tokens) == (350, 512, 60)
    section = _chunk_section(signed_in.get("/projects/0/kbs/hr").text)
    assert '<form id="kb-chunk" method="post" action="/projects/0/kbs/hr/chunk#topic-chunk"' in section
    assert 'name="chunk_target" form="kb-chunk" type="number" min="50" max="8000" ' \
           'value="350"' in section
    assert '<button type="submit">保存</button>' in section


@pytest.mark.parametrize(("sizes", "message"), [
    ({"chunk_target": "500", "chunk_max": "400", "chunk_min": "80"}, "cannot be less than"),
    ({"chunk_target": "500", "chunk_max": "768", "chunk_min": "600"}, "cannot be greater than"),
    ({"chunk_target": "500", "chunk_max": "768", "chunk_min": "10"}, "greater than or equal to 50"),
    ({"chunk_target": "500", "chunk_max": "9000", "chunk_min": "80"}, "less than or equal to 8000"),
    ({"chunk_target": "many", "chunk_max": "768", "chunk_min": "80"}, "目標トークン数"),
])
def test_refused_chunk_sizes_keep_the_form(signed_in, home, sizes, message):
    response = signed_in.post("/new-kb", headers=ORIGIN, data={"kb": "hr", **sizes})
    assert response.status_code == 400
    assert message in response.text
    assert f'value="{sizes["chunk_max"]}"' in _chunk_section(response.text)
    assert not home.kb_dir("hr").exists()
    response = signed_in.post("/projects/0/kbs/legal/chunk", headers=ORIGIN, data=sizes)
    assert response.status_code == 400
    section = _chunk_section(response.text)
    assert "保存できませんでした" in section and message in section
    assert f'value="{sizes["chunk_max"]}"' in section
    assert home.load("legal").chunk.max_tokens == 768


def test_saving_chunk_sizes_on_the_kb_page(signed_in, home):
    response = signed_in.post("/projects/0/kbs/legal/chunk", headers=ORIGIN, data={
        "chunk_target": "400", "chunk_max": "600", "chunk_min": "100"})
    assert response.status_code == 303
    assert response.headers["location"] == "/projects/0/kbs/legal?saved=chunk#topic-chunk"
    chunk = home.load("legal").chunk
    assert (chunk.target_tokens, chunk.max_tokens, chunk.min_tokens) == (400, 600, 100)
    page = signed_in.get("/projects/0/kbs/legal?saved=chunk").text
    assert "チャンク設定を保存しました" in _chunk_section(page)
    assert "埋め込みの設定を保存しました" not in page


def test_saving_the_provider_keeps_the_chunk_sizes(signed_in, home):
    signed_in.post("/projects/0/kbs/legal/chunk", headers=ORIGIN, data={
        "chunk_target": "400", "chunk_max": "600", "chunk_min": "100"})
    response = signed_in.post("/projects/0/kbs/legal/embedding", headers=ORIGIN, data={
        "provider": "openai", "model_openai": "text-embedding-3-small"})
    assert response.status_code == 303
    assert home.load("legal").chunk.max_tokens == 600
    refused = signed_in.post("/projects/0/kbs/legal/embedding", headers=ORIGIN, data={
        "provider": "custom", "custom_model": "x"})
    assert 'value="600"' in _chunk_section(refused.text)


def test_too_large_a_chunk_for_the_model_is_refused(signed_in, home):
    response = signed_in.post("/projects/0/kbs/legal/chunk", headers=ORIGIN, data={
        "chunk_target": "5000", "chunk_max": "6000", "chunk_min": "80"})
    assert response.status_code == 400
    assert "input limit of 8192" in _chunk_section(response.text)


def test_an_indexed_kb_keeps_its_chunk_sizes(signed_in, home):
    _empty_index(home, "legal")
    section = _chunk_section(signed_in.get("/projects/0/kbs/legal").text)
    assert 'name="chunk_max" form="kb-chunk" type="number" min="50" max="8000" ' \
           'value="768" readonly>' in section
    assert "保存</button>" not in section and "索引があるため変更できません" in section
    response = signed_in.post("/projects/0/kbs/legal/chunk", headers=ORIGIN, data={"chunk_max": "600"})
    assert response.status_code == 400
    assert home.load("legal").chunk.max_tokens == 768


def test_a_remote_kb_has_no_chunk_settings(signed_in, home):
    home.new("factory", remote="https://rag.example.jp/v1/projects/3/mcp", token_env="FACTORY_TOKEN")
    section = _chunk_section(signed_in.get("/projects/0/kbs/factory").text)
    assert "チャンク分割はリモートのサーバーが行います" in section and "<form" not in section
    response = signed_in.post("/projects/0/kbs/factory/chunk", headers=ORIGIN, data={"chunk_max": "600"})
    assert response.status_code == 400


# --- データソース ------------------------------------------------------------------------


def _sources_section(page: str) -> str:
    return page[page.index('id="topic-sources"'):page.index('id="topic-attributes"')]


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """A home folder for the browser, with documents in it."""
    user = tmp_path / "user"
    (user / "規程" / "2024").mkdir(parents=True)
    (user / "contracts").mkdir()
    (user / ".hidden").mkdir()
    (user / "note.txt").write_text("x", encoding="utf-8")
    monkeypatch.setenv("HOME", str(user))
    return user


def _add(client, **data):
    form = {"source_id": "", "path": "", "types": list(ALL_TYPE_KEYS), **data}
    return client.post("/projects/0/kbs/legal/sources", headers=ORIGIN, data=form)


ALL_TYPE_KEYS = ("text", "markdown", "html", "markup", "structured", "rtf", "email", "tabular",
                 "excel", "pdf", "word", "powerpoint", "other")


def test_no_sources_yet(signed_in):
    section = _sources_section(signed_in.get("/projects/0/kbs/legal").text)
    assert '<a class="button" href="/projects/0/kbs/legal?add=source#topic-sources">データソースを追加</a>' \
        in section
    assert "データソースはまだありません" in section and "<table>" not in section


def test_the_add_view(signed_in, folders):
    section = _sources_section(signed_in.get("/projects/0/kbs/legal?add=source").text)
    assert "<h2>データソースを追加</h2>" in section
    assert 'name="source_id" value="source-1"' in section
    assert f"<code>{folders}</code>" in section
    assert '📁 contracts</button>' in section and '📁 規程</button>' in section
    assert ".hidden" not in section and "note.txt" not in section
    assert section.count('type="checkbox" name="types"') == 13
    assert section.count(" checked>") == 13
    assert "PDF（テキスト層のみ）" in section and "（.pdf）" in section
    assert "その他のテキストファイル" in section


def test_browsing_keeps_what_was_typed(signed_in, folders):
    response = _add(signed_in, source_id="kitei", types=["pdf", "word"],
                    browse=str(folders / "規程"))
    section = _sources_section(response.text)
    assert response.status_code == 200
    assert f"<code>{folders / '規程'}</code>" in section and "📁 2024</button>" in section
    assert 'name="source_id" value="kitei"' in section
    assert section.count(" checked>") == 2
    assert f'name="browse" value="{folders}"' in section  # 上へ


def test_picking_a_folder_fills_the_path(signed_in, folders):
    section = _sources_section(_add(signed_in, pick=str(folders / "contracts")).text)
    assert f'name="path" value="{folders / "contracts"}"' in section


def test_opening_a_typed_path(signed_in, folders):
    section = _sources_section(_add(signed_in, path="~/規程", action="open").text)
    assert f"<code>{folders / '規程'}</code>" in section
    section = _sources_section(_add(signed_in, path=str(folders / "nope"), action="open").text)
    assert "見つかりません" in section and f"<code>{folders}</code>" in section


def test_adding_a_source_with_every_type(signed_in, home, folders):
    response = _add(signed_in, source_id="kitei", path=str(folders / "規程"), action="save")
    assert response.status_code == 303
    assert response.headers["location"] == "/projects/0/kbs/legal?added=kitei#topic-sources"
    source = home.load("legal").sources[0]
    assert (source.id, source.include, source.exclude) == ("kitei", [], [])
    section = _sources_section(signed_in.get(response.headers["location"]).text)
    assert "データソース <code>kitei</code> を追加しました" in section
    assert f"<code>{folders / '規程'}</code>" in section and "<td>すべて</td>" in section


def test_adding_a_source_with_some_types(signed_in, home, folders):
    types = [t for t in ALL_TYPE_KEYS if t != "pdf"]
    assert _add(signed_in, source_id="a", path=str(folders / "規程"), types=types,
                action="save").status_code == 303
    assert _add(signed_in, source_id="b", path=str(folders / "contracts"),
                types=["pdf", "word"], action="save").status_code == 303
    a, b = home.load("legal").sources
    assert a.exclude == ["**/*.pdf"] and a.include == []
    assert b.include == ["**/*.pdf", "**/*.docx", "**/*.docm"]
    section = _sources_section(signed_in.get("/projects/0/kbs/legal").text)
    assert "<td>PDF、Word</td>" in section
    assert "Markdown、HTML" in section and "その他のテキストファイル" in section


@pytest.mark.parametrize(("data", "status", "message"), [
    ({"source_id": "kitei", "path": ""}, 400, "choose a folder"),
    ({"source_id": "Bad Id", "path": "{f}/規程"}, 400, "source id"),
    ({"source_id": "kitei", "path": "{f}/nope"}, 400, "does not exist"),
    ({"source_id": "kitei", "path": "{f}/規程", "types": []}, 400, "at least one file type"),
])
def test_a_refused_source_keeps_the_form(signed_in, home, folders, data, status, message):
    data = {**data, "path": data["path"].format(f=folders)}
    response = _add(signed_in, action="save", **data)
    assert response.status_code == status
    section = _sources_section(response.text)
    assert "追加できませんでした" in section and message in section
    assert f'name="source_id" value="{data["source_id"]}"' in section
    assert home.load("legal").sources == []


def test_a_second_source_on_the_same_folder_is_refused(signed_in, folders):
    _add(signed_in, source_id="a", path=str(folders / "規程"), action="save")
    response = _add(signed_in, source_id="b", path=str(folders / "規程"), action="save")
    assert response.status_code == 409 and "is already source &#39;a&#39;" in response.text
    page = signed_in.get("/projects/0/kbs/legal?add=source").text
    assert 'name="source_id" value="source-1"' in page


def test_an_overlapping_source_shows_the_warning(signed_in, folders):
    _add(signed_in, source_id="a", path=str(folders), action="save")
    response = _add(signed_in, source_id="b", path=str(folders / "規程"), action="save")
    assert response.status_code == 200
    section = _sources_section(response.text)
    assert "データソース <code>b</code> を追加しました" in section and "overlaps" in section


def test_adding_to_a_locked_kb(signed_in, home, folders):
    from smartrag.core.kb.lock import kb_lock

    with kb_lock(home.kb_dir("legal"), "kb sync"):
        response = _add(signed_in, source_id="a", path=str(folders), action="save")
    assert response.status_code == 409 and "<code>kb_locked</code>" in response.text


def test_sources_need_the_origin_and_a_session(signed_in, home, folders):
    data = {"source_id": "a", "path": str(folders), "types": ["pdf"], "action": "save"}
    assert signed_in.post("/projects/0/kbs/legal/sources", data=data).status_code == 403
    signed_in.post("/sign-out", headers=ORIGIN)
    assert signed_in.post("/projects/0/kbs/legal/sources", headers=ORIGIN, data=data).status_code == 401
    assert home.load("legal").sources == []


def test_sources_on_the_new_kb_page_and_a_remote_kb(signed_in, home):
    assert "「作成」の後に" in _sources_section(signed_in.get("/new-kb").text)
    home.new("factory", remote="https://rag.example.jp/v1/projects/3/mcp", token_env="FACTORY_TOKEN")
    section = _sources_section(signed_in.get("/projects/0/kbs/factory").text)
    assert "リモートのサーバーが管理します" in section and "追加</a>" not in section


def test_patterns_given_by_hand_are_listed_as_they_are(signed_in, home, folders):
    from smartrag.core.operations import add_source

    add_source(home, "legal", "raw", str(folders), exclude=["**/tmp/**"])
    assert "除く: **/tmp/**" in _sources_section(signed_in.get("/projects/0/kbs/legal").text)


# --- データソース: edit types, remove ----------------------------------------------------


def _index(home, folders):
    from smartrag.core.indexing.sync import sync_kb
    from tests.test_search_read import CharEmbedder

    (folders / "規程" / "休暇.md").write_text("# 休暇\n\n年休は10日。\n", encoding="utf-8")
    sync_kb(home, "legal", embedder=CharEmbedder())


def test_an_unindexed_source_offers_edit_and_remove(signed_in, home, folders):
    _add(signed_in, source_id="kitei", path=str(folders / "規程"), action="save")
    section = _sources_section(signed_in.get("/projects/0/kbs/legal").text)
    assert ('<a class="button secondary" href="/projects/0/kbs/legal?edit_source=kitei#topic-sources">'
            "対応ファイル種類を編集</a>") in section
    assert '<form method="post" action="/projects/0/kbs/legal/sources/kitei/remove#topic-sources">' \
        in section and "リストから削除</button>" in section


def test_editing_the_file_types(signed_in, home, folders):
    _add(signed_in, source_id="kitei", path=str(folders / "規程"), action="save")
    section = _sources_section(signed_in.get("/projects/0/kbs/legal?edit_source=kitei").text)
    assert "<h2>対応ファイル種類を編集</h2>" in section
    assert section.count(" checked>") == 13
    response = signed_in.post("/projects/0/kbs/legal/sources/kitei/types", headers=ORIGIN,
                              data={"types": ["pdf", "word"]})
    assert response.status_code == 303
    assert response.headers["location"] == "/projects/0/kbs/legal?updated=kitei#topic-sources"
    assert home.load("legal").sources[0].include == ["**/*.pdf", "**/*.docx", "**/*.docm"]
    section = _sources_section(signed_in.get(response.headers["location"]).text)
    assert "の対応ファイル種類を保存しました" in section and "<td>PDF、Word</td>" in section
    section = _sources_section(signed_in.get("/projects/0/kbs/legal?edit_source=kitei").text)
    assert section.count(" checked>") == 2


def test_a_refused_type_edit_keeps_the_choice(signed_in, home, folders):
    _add(signed_in, source_id="kitei", path=str(folders / "規程"), action="save")
    response = signed_in.post("/projects/0/kbs/legal/sources/kitei/types", headers=ORIGIN, data={})
    assert response.status_code == 400
    section = _sources_section(response.text)
    assert "at least one file type" in section and section.count(" checked>") == 0
    assert home.load("legal").sources[0].include == []


def test_removing_a_source(signed_in, home, folders):
    _add(signed_in, source_id="kitei", path=str(folders / "規程"), action="save")
    response = signed_in.post("/projects/0/kbs/legal/sources/kitei/remove", headers=ORIGIN)
    assert response.status_code == 303
    assert response.headers["location"] == "/projects/0/kbs/legal?removed=kitei#topic-sources"
    assert home.load("legal").sources == []
    section = _sources_section(signed_in.get(response.headers["location"]).text)
    assert "をリストから削除しました" in section and "データソースはまだありません" in section
    assert (folders / "規程").is_dir()


def test_an_indexed_source_can_still_be_changed(signed_in, home, folders):
    _add(signed_in, source_id="kitei", path=str(folders / "規程"), action="save")
    _index(home, folders)
    section = _sources_section(signed_in.get("/projects/0/kbs/legal").text)
    assert "索引済み（1 文書）" in section and "edit_source=kitei" in section
    assert "1 文書を今すぐ索引から取り除きます" in section
    section = _sources_section(signed_in.get("/projects/0/kbs/legal?edit_source=kitei").text)
    assert "このソースは索引済みです（1 文書）" in section
    response = signed_in.post("/projects/0/kbs/legal/sources/kitei/types", headers=ORIGIN,
                              data={"types": ["pdf"]})
    assert response.status_code == 303
    assert "「更新」で索引に反映されます" in signed_in.get(response.headers["location"]).text
    assert home.load("legal").sources[0].include == ["**/*.pdf"]
    assert home.status("legal").index.documents == 1  # until the next sync


def test_removing_an_indexed_source_takes_its_documents_out_at_once(signed_in, home, folders):
    _add(signed_in, source_id="kitei", path=str(folders / "規程"), action="save")
    _index(home, folders)
    response = signed_in.post("/projects/0/kbs/legal/sources/kitei/remove", headers=ORIGIN)
    assert response.status_code == 303
    assert home.load("legal").sources == []
    assert home.status("legal").index.documents == 0
    assert (folders / "規程" / "休暇.md").is_file()


def test_a_source_cannot_change_while_the_kb_is_locked(signed_in, home, folders):
    from smartrag.core.kb.lock import kb_lock

    _add(signed_in, source_id="kitei", path=str(folders / "規程"), action="save")
    with kb_lock(home.kb_dir("legal"), "kb sync"):
        for path, data in [("types", {"types": ["pdf"]}), ("remove", {})]:
            response = signed_in.post(f"/projects/0/kbs/legal/sources/kitei/{path}", headers=ORIGIN,
                                      data=data)
            assert response.status_code == 409 and "kb_locked" in response.text
    assert [s.id for s in home.load("legal").sources] == ["kitei"]


def test_changing_an_unknown_source(signed_in):
    assert signed_in.get("/projects/0/kbs/legal?edit_source=nosuch").status_code == 404
    response = signed_in.post("/projects/0/kbs/legal/sources/nosuch/remove", headers=ORIGIN)
    assert response.status_code == 404


def test_source_changes_need_the_origin_and_a_session(signed_in, home, folders):
    _add(signed_in, source_id="kitei", path=str(folders / "規程"), action="save")
    assert signed_in.post("/projects/0/kbs/legal/sources/kitei/remove").status_code == 403
    signed_in.post("/sign-out", headers=ORIGIN)
    assert signed_in.post("/projects/0/kbs/legal/sources/kitei/remove",
                          headers=ORIGIN).status_code == 401
    assert [s.id for s in home.load("legal").sources] == ["kitei"]


# --- ソース属性フォルダ -------------------------------------------------------------------


def test_the_add_view_names_the_source_and_its_attributes_folder(signed_in, folders):
    section = _sources_section(signed_in.get("/projects/0/kbs/legal?add=source").text)
    assert '<label for="path">ソースフォルダ</label>' in section
    assert '<label for="attributes_dir">ソース属性フォルダ</label>' in section
    assert ('<input id="attributes_dir" value="" placeholder="ソースフォルダを選ぶと表示されます" '
            'readonly>') in section
    assert 'name="attributes' not in section


def test_a_source_without_an_attributes_folder(signed_in, home, folders):
    section = _sources_section(_add(signed_in, pick=str(folders / "contracts")).text)
    assert f'value="{folders / "contracts" / ".attributes"}"' in section
    assert ("データ属性情報は見つかりませんでした。属性なしで索引します（エラーにはなりません）。"
            "後から作れば、次の同期で読み込みます。") in section
    response = _add(signed_in, source_id="c", path=str(folders / "contracts"), action="save")
    assert response.status_code == 303 and home.load("legal").sources[0].id == "c"


def test_a_source_with_an_attributes_folder(signed_in, folders):
    attributes = folders / "規程" / ".attributes"
    attributes.mkdir()
    (attributes / "attributes.jsonl").write_text('{"path": "a.md", "部署": "人事"}\n',
                                                 encoding="utf-8")
    (attributes / "schema.json").write_text("{}", encoding="utf-8")
    section = _sources_section(_add(signed_in, path="~/規程", action="open").text)
    assert f'value="{attributes}"' in section
    assert "属性情報が存在しています（attributes.jsonl、schema.json）。" in section


def test_an_attributes_folder_without_its_rows_file(signed_in, folders):
    (folders / "contracts" / ".attributes").mkdir()
    section = _sources_section(_add(signed_in, pick=str(folders / "contracts")).text)
    assert "attributes.jsonl がありません" in section


def test_the_schema_table(signed_in, folders):
    attributes = folders / "規程" / ".attributes"
    attributes.mkdir()
    (attributes / "attributes.jsonl").write_text('{"path": "a.md"}\n', encoding="utf-8")
    (attributes / "schema.json").write_text(json.dumps({"properties": {
        "部署": {"type": "string", "description": "担当部署", "enum": ["人事", "法務"]},
        "施行日": {"type": "string", "format": "date"},
        "版": {"type": "integer"},
        "title": {"type": "string"},
        "doc_id": {"type": "string", "description": "社内の文書番号"},
        "壊れ": {"description": "type がない"},
    }}, ensure_ascii=False), encoding="utf-8")
    section = _sources_section(_add(signed_in, pick=str(folders / "規程")).text)
    assert "<th>属性</th><th>タイプ</th><th>説明</th><th>備考</th>" in section
    assert ('<tr><td class="nowrap"><code>部署</code></td><td class="nowrap">文字列（string）</td>'
            "<td>担当部署</td><td>値: 人事、法務</td></tr>") in section
    assert "<td>形式: 日付（date）</td>" in section
    assert '<td class="nowrap">整数（integer）</td>' in section
    assert "文書のタイトルとして使います" in section
    assert "検索結果では _attr_doc_id になります" in section
    assert "<code>壊れ</code>" not in section and "has no `type`" in section
    assert "schema.json に書かれていない属性は、文字列として読みます" in section


def test_attributes_without_a_schema(signed_in, folders):
    attributes = folders / "規程" / ".attributes"
    attributes.mkdir()
    (attributes / "attributes.jsonl").write_text('{"path": "a.md"}\n', encoding="utf-8")
    section = _sources_section(_add(signed_in, pick=str(folders / "規程")).text)
    assert "属性情報が存在しています（attributes.jsonl）。" in section
    assert "schema.json がないため、すべての属性を文字列として読みます" in section
    assert 'class="schema"' not in section


def test_an_unreadable_schema(signed_in, folders):
    attributes = folders / "規程" / ".attributes"
    attributes.mkdir()
    (attributes / "attributes.jsonl").write_text('{"path": "a.md"}\n', encoding="utf-8")
    (attributes / "schema.json").write_text("{not json", encoding="utf-8")
    section = _sources_section(_add(signed_in, pick=str(folders / "規程")).text)
    assert "schema.json cannot be read" in section and 'class="schema"' not in section


# --- データ属性を確認 ---------------------------------------------------------------------


def _with_attributes(folders, name="規程", schema=True):
    attributes = folders / name / ".attributes"
    attributes.mkdir()
    (attributes / "attributes.jsonl").write_text('{"path": "休暇.md", "部署": "人事"}\n',
                                                 encoding="utf-8")
    if schema:
        (attributes / "schema.json").write_text(json.dumps({"properties": {
            "部署": {"type": "string", "description": "担当部署"}}}, ensure_ascii=False),
            encoding="utf-8")
    return attributes


def test_the_attributes_button_follows_the_attributes_folder(signed_in, folders):
    _with_attributes(folders)
    (folders / "contracts" / ".attributes").mkdir()  # a folder without attributes.jsonl
    _add(signed_in, source_id="kitei", path=str(folders / "規程"), action="save")
    _add(signed_in, source_id="keiyaku", path=str(folders / "contracts"), action="save")
    section = _sources_section(signed_in.get("/projects/0/kbs/legal").text)
    assert ('<a class="button secondary" href="/projects/0/kbs/legal?view_attributes=kitei#topic-sources">'
            "データ属性を確認</a>") in section
    assert "view_attributes=keiyaku" not in section
    assert ('<button type="button" class="secondary" disabled title="属性フォルダ'
            '（attributes.jsonl）がありません">データ属性を確認</button>') in section


def test_viewing_the_attributes(signed_in, folders):
    attributes = _with_attributes(folders)
    _add(signed_in, source_id="kitei", path=str(folders / "規程"), action="save")
    section = _sources_section(signed_in.get("/projects/0/kbs/legal?view_attributes=kitei").text)
    assert "<h2>データ属性を確認</h2>" in section
    assert '<a href="/projects/0/kbs/legal#topic-sources">データソース一覧に戻る</a>' in section
    assert f"<code>{attributes}</code>" in section
    assert "属性情報が存在しています（attributes.jsonl、schema.json）。" in section
    assert ('<tr><td class="nowrap"><code>部署</code></td><td class="nowrap">文字列（string）'
            "</td><td>担当部署</td>") in section
    assert "<form" not in section


def test_an_indexed_source_still_shows_its_attributes(signed_in, home, folders):
    _with_attributes(folders, schema=False)
    _add(signed_in, source_id="kitei", path=str(folders / "規程"), action="save")
    _index(home, folders)
    section = _sources_section(signed_in.get("/projects/0/kbs/legal").text)
    assert "索引済み（1 文書）" in section and "view_attributes=kitei" in section
    view = _sources_section(signed_in.get("/projects/0/kbs/legal?view_attributes=kitei").text)
    assert "schema.json がないため、すべての属性を文字列として読みます" in view


def test_viewing_the_attributes_of_an_unknown_source(signed_in):
    assert signed_in.get("/projects/0/kbs/legal?view_attributes=nosuch").status_code == 404
