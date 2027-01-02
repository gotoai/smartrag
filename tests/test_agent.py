"""The agent's view of a home: usable kbs only, no paths, fail fast."""

from __future__ import annotations

import shutil

import pytest

from smartrag.core.errors import (
    ChunkSuperseded,
    ConfigError,
    CursorExpired,
    EmbedderUnavailable,
    InvalidRequest,
    NotFound,
)
from smartrag.core.indexing.sync import sync_kb
from smartrag.core.operations import add_source
from smartrag.interfaces.agent import (
    MAX_DESCRIPTION,
    AgentService,
    QueryEmbedders,
    agent_description,
    agent_error,
    safe_title,
)
from tests.own_endpoint import KEY_ENV, URL_ENV, own_endpoint
from tests.test_search_read import CharEmbedder


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _service(home, embedder=None, clock=None) -> AgentService:
    embedder = embedder or CharEmbedder()
    embedders = QueryEmbedders(lambda _config: embedder, clock=clock or Clock())
    return AgentService(home, embedders=embedders)


def _listed(service) -> list[str]:
    return [kb.kb_id for kb in service.list_kbs().kbs]


# --- which kbs ---------------------------------------------------------------------


def test_only_usable_kbs_are_listed(agent_home):
    service = _service(agent_home)
    assert [kb.model_dump() for kb in service.list_kbs().kbs] == [
        {"kb_id": "factory", "description": "A remote kb."},
        {"kb_id": "legal", "description": "税務と人事の資料: 相続税、電子申告、休暇と賃金の規程。"}]


def test_description_is_one_paragraph_cut_to_the_limit():
    text = agent_description("規程" * 200)
    assert len(text) == MAX_DESCRIPTION and text.endswith("…")
    assert agent_description("  a\n\n b  ") == "a b"


@pytest.mark.parametrize("kb_id", ["nodesc", "empty", "later", "nope", "../legal"])
def test_hidden_and_unknown_kbs_are_refused_alike(agent_home, kb_id):
    service = _service(agent_home)
    for call in (lambda: service.search(kb_id, "相続税"), lambda: service.describe_sources(kb_id),
                 lambda: service.read(kb_id, "d_x:y")):
        with pytest.raises(NotFound) as caught:
            call()
        assert agent_error(caught.value, kb_id).code == "not_found"


def test_a_kb_that_stops_qualifying_is_refused(agent_home):
    service = _service(agent_home)
    for leftover in agent_home.kb_dir("legal").glob("index.db*"):
        leftover.unlink()
    assert _listed(service) == ["factory"]
    with pytest.raises(NotFound):
        service.search("legal", "相続税")


def test_a_kb_that_qualifies_later_is_offered_without_a_restart(agent_home, tmp_path):
    service = _service(agent_home)
    sync_kb(agent_home, "later", embedder=CharEmbedder())
    assert _listed(service) == ["factory", "later", "legal"]
    found = service.search("later", "相続税").results[0]
    assert service.read("later", found.chunk_id).chunks
    assert service.describe_sources("later").documents == 3
    agent_home.set("nodesc", description="Now described.")
    assert _listed(service) == ["factory", "later", "legal", "nodesc"]

    agent_home.new("new", description="Made while the server runs.", **own_endpoint())
    add_source(agent_home, "new", "docs", str(tmp_path / "docs"))
    assert "new" not in _listed(service)
    sync_kb(agent_home, "new", embedder=CharEmbedder())
    assert service.search("new", "賃金").results


def test_a_deleted_kb_is_refused(agent_home):
    service = _service(agent_home)
    shutil.rmtree(agent_home.kb_dir("legal"))
    assert _listed(service) == ["factory"]
    with pytest.raises(NotFound):
        service.search("legal", "相続税")


# --- describe, search, read ----------------------------------------------------------


def test_describe_sources(agent_home):
    d = _service(agent_home).describe_sources("legal")
    assert d.documents == 3 and d.as_of
    assert [(s.source_id, s.documents, s.file_types) for s in d.sources] == [
        ("docs", 3, {"md": 2, "txt": 1})]
    assert d.sources[0].modified_from and d.sources[0].modified_to
    filters = {f.name: f for f in d.filters}
    assert filters["source"].values == ["docs"] and filters["file_type"].values == ["md", "txt"]
    assert set(filters) == {"source", "document", "file_type", "modified_after", "modified_before"}


def test_search_and_read_carry_the_full_path(agent_home, tmp_path):
    service = _service(agent_home)
    r = service.search("legal", "相続税の評価")
    top = r.results[0]
    assert top.title == "相続.docx" and top.citation.heading_path == ["相続税"]
    assert top.file_type == "md" and top.indexed_at and r.ranked_by == "meaning"
    full = str(tmp_path / "docs" / "tax" / "相続.md")
    assert top.citation.file_path == full
    read = service.read("legal", top.chunk_id, scope="document")
    assert read.title == "相続.docx" and read.scope == "document"
    assert read.chunks and len(read.chunks) == read.total_chunks
    assert read.citation.file_path == full
    for model in (r, read):
        assert not _keys(model.model_dump()) & {"path", "rel_path", "uri"}
        assert "C:\\" not in model.model_dump_json()  # a title is still never a path


def test_a_kb_can_hide_paths(agent_home, tmp_path):
    config = agent_home.kb_dir("legal") / "config.yaml"
    assert "hidden_attributes: []" in config.read_text(encoding="utf-8")  # spelled out
    agent_home.set("legal", hide=["file_path"])
    service = _service(agent_home)
    r = service.search("legal", "相続税の評価")
    read = service.read("legal", r.results[0].chunk_id, scope="document")
    for model in (r, read):
        dumped = model.model_dump_json()
        assert "tax/" not in dumped and str(tmp_path) not in dumped and "Users" not in dumped


def test_a_kb_can_hide_the_other_basic_attributes(agent_home):
    agent_home.set("legal", hide=["file_type", "indexed_at"])
    service = _service(agent_home)
    top = service.search("legal", "相続税の評価").results[0]
    read = service.read("legal", top.chunk_id)
    assert top.file_type is None and top.indexed_at is None and read.indexed_at is None
    assert top.citation.file_path and read.citation.file_path
    described = service.describe_sources("legal")
    assert described.documents == 3 and described.sources[0].file_types == {}
    assert "file_type" not in {f.name for f in described.filters}
    with pytest.raises(InvalidRequest, match="file_type is not a filter"):
        service.search("legal", "賃金", file_type=["txt"])


def _keys(value) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in _keys(v)}
    if isinstance(value, list):
        return {k for v in value for k in _keys(v)}
    return set()


def test_search_filters_and_dates(agent_home):
    service = _service(agent_home)
    only_txt = service.search("legal", "賃金", file_type=["txt"])
    assert {h.file_type for h in only_txt.results} == {"txt"}
    assert service.search("legal", "賃金", modified_after="2999-01-01").results == []
    assert service.search("legal", "賃金", modified_before="2999-01-01T00:00:00Z").results
    with pytest.raises(InvalidRequest, match="modified_after must be a date"):
        service.search("legal", "賃金", modified_after="last week")


def test_unknown_chunk_is_not_found(agent_home):
    with pytest.raises(NotFound) as caught:
        _service(agent_home).read("legal", "d_nothing:here")
    error = agent_error(caught.value, "legal")
    assert error.code == "not_found" and "chunk_id" in error.message


# --- the embedding endpoint ------------------------------------------------------------


def test_endpoint_down_degrades_with_a_fixed_sentence_and_fails_fast(agent_home):
    clock = Clock()
    down = CharEmbedder(fail=True)
    service = _service(agent_home, down, clock=clock)
    first = service.search("legal", '"賃金" 支払いの期限')
    assert first.ranked_by == "keyword" and "embedding service" in first.notice
    assert first.results and len(down.calls) == 1
    with pytest.raises(EmbedderUnavailable) as caught:
        service.search("legal", "相続税")
    error = agent_error(caught.value, "legal")
    assert error.code == "embedder_unavailable" and "double quotes" in error.hint
    assert len(down.calls) == 1  # skipped during the cooldown, no wait
    clock.now += 61
    with pytest.raises(EmbedderUnavailable):
        service.search("legal", "電子申告")
    assert len(down.calls) == 2


def test_without_an_endpoint_quoted_terms_are_found(agent_home, monkeypatch):
    monkeypatch.delenv(URL_ENV, raising=False)
    monkeypatch.delenv(KEY_ENV, raising=False)
    r = AgentService(agent_home).search("legal", '"賃金"')
    assert r.ranked_by == "keyword" and r.results and r.notice is None


def test_the_embedder_is_built_once_per_kb(agent_home):
    built: list[str] = []

    def factory(config):
        built.append(config.model_profile_id)
        return CharEmbedder()

    service = AgentService(agent_home, embedders=QueryEmbedders(factory))
    service.search("legal", "賃金")
    service.search("legal", "相続税")
    assert built == ["ruri-v3-310m@8k"]


# --- errors and titles -----------------------------------------------------------------


def test_errors_carry_no_library_text(agent_home):
    root = str(agent_home.root)
    cases = {
        NotFound(f"no kb 'x' in {root}", {"kb": "x", "home": root}): "not_found",
        ConfigError(f"{root}/x/config.yaml: broken"): "not_found",
        ChunkSuperseded("changed", {"doc_id": "d_1"}): "chunk_superseded",
        CursorExpired("expired"): "cursor_expired",
        RuntimeError(f"disk I/O error at {root}"): "internal_error",
    }
    for err, code in cases.items():
        error = agent_error(err, "x")
        assert error.code == code and error.hint
        assert root not in error.model_dump_json()
    assert agent_error(ChunkSuperseded("changed", {"doc_id": "d_1"})).details == {"doc_id": "d_1"}


@pytest.mark.parametrize(("title", "expected"), [
    ("C:\\Users\\tanaka\\見積.docx", "見積.docx"),
    ("\\\\fileserver\\share\\規程.pdf", "規程.pdf"),
    ("/home/tanaka/報告書.pdf", "報告書.pdf"),
    ("~/Documents/a.md", "a.md"),
    ("2024/03 決算報告", "2024/03 決算報告"),
    ("就業規則", "就業規則"),
])
def test_safe_title(title, expected):
    assert safe_title(title) == expected
