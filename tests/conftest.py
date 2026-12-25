from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from smartrag.api import create_app
from smartrag.engine import demo_engine


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Tests never leave the machine: every HTTP request to a non-loopback host goes to a
    proxy on a closed local port and fails. Spawned worker processes inherit this."""
    for name in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(name, "127.0.0.1,localhost,::1")


@pytest.fixture
def engine():
    return demo_engine()


@pytest.fixture
def client(engine):
    with TestClient(create_app(engine)) as c:
        yield c


@pytest.fixture
def agent_home(tmp_path):
    """A home as an agent would find it: one usable kb (`legal`) and four it must not see
    (`nodesc` has no description, `empty` no index, `factory` is remote, `later` is
    described but not synced yet). One title is a Windows path, as Office files often
    carry, to check that no path reaches an agent."""
    import sqlite3

    from smartrag.core.indexing.sync import sync_kb
    from smartrag.core.kb.models import EndpointSettings
    from smartrag.core.operations import Home, add_source
    from tests.test_search_read import CharEmbedder

    home = Home(tmp_path / "home")
    root = tmp_path / "docs"
    (root / "tax").mkdir(parents=True)
    (root / "hr").mkdir()
    (root / "tax" / "相続.md").write_text(
        "# 相続税\n\n相続税の評価について。土地の評価は路線価による。\n\n"
        "## 更正\n\n更正処分の取消しを求める訴え。\n", encoding="utf-8")
    (root / "tax" / "電子.md").write_text(
        "# 電子申告\n\n電子申告の義務化は特定法人に適用される。\n", encoding="utf-8")
    (root / "hr" / "規程.txt").write_text(
        "第3章 休暇\n\n年休は10日。\n\n第4章 賃金\n\n賃金は毎月25日に支払う。\n", encoding="utf-8")
    own = EndpointSettings(base_url="${GOTOAI_EMBED_BASE_URL}")
    home.new("legal", description="税務と人事の資料:\n相続税、電子申告、休暇と賃金の規程。",
             endpoint=own)
    home.new("nodesc", endpoint=own)
    home.new("empty", description="Nothing synced yet.", endpoint=own)
    home.new("later", description="Synced only after the server starts.", endpoint=own)
    home.new("factory", description="A remote kb.", remote="https://rag.example.jp",
             token_env="FACTORY_TOKEN")
    for kb in ("legal", "nodesc", "later"):
        add_source(home, kb, "docs", str(root))
    for kb in ("legal", "nodesc"):
        sync_kb(home, kb, embedder=CharEmbedder())
    with sqlite3.connect(home.kb_dir("legal") / "index.db") as db:
        db.execute("UPDATE documents SET title = ? WHERE path = 'tax/相続.md'",
                   ("C:\\Users\\tanaka\\Documents\\相続.docx",))
    return home
