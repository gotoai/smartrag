"""What a reading says about pages, and what `describe` says about what is missing."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from smartrag.core.indexing.sync import sync_kb
from smartrag.core.operations import (
    ChunkSettings,
    Home,
    add_source,
    describe_kb,
    read_chunk,
    search_kb,
)
from smartrag.core.search.coverage import NO_TEXT, UNREADABLE, UNSUPPORTED
from smartrag.interfaces.agent import AgentService, QueryEmbedders
from tests.test_attributes import publish
from tests.test_extract_chunk import _pdf
from tests.test_search_read import CharEmbedder

SMALL = ChunkSettings(target_tokens=50, max_tokens=60, min_tokens=50)
SCHEMA = {"type": "object", "properties": {
    "decided": {"type": "string", "format": "date"}, "year": {"type": "integer"},
    "right": {"type": "string"}, "final": {"type": "boolean"}}}


@pytest.fixture
def home(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    pages = [[f"Page {n} opens. " + f"Reason {n} is given at length. " * 9] for n in range(1, 9)]
    _pdf(root / "long.pdf", pages)
    _pdf(root / "scan.pdf", [[], []])
    (root / "broken.pdf").write_bytes(b"%PDF-1.4 garbage")
    (root / "photo.zzz").write_bytes(bytes(range(256)))
    for name in ("a", "b", "c"):
        (root / f"{name}.md").write_text(f"# {name}\n\nReason.\n", encoding="utf-8")
    publish(root, [
        {"path": "long.pdf", "decided": "2020-04-01", "year": 2020, "right": "patent"},
        {"path": "a.md", "decided": "1990-01-18", "year": 1990, "final": True},
        {"path": "b.md", "decided": "2026-12-15", "right": None},
        {"path": "scan.pdf", "decided": "1900-01-01", "year": 1900, "right": "design"},
    ], SCHEMA)
    home = Home(tmp_path / "home")
    home.new("kb", description="Decisions.", chunk=SMALL)
    add_source(home, "kb", "docs", str(root))
    assert sync_kb(home, "kb", embedder=CharEmbedder()).error is None
    return home


def _service(home):
    return AgentService(home, QueryEmbedders(lambda _config: CharEmbedder()))


def test_a_reading_cites_the_pages_it_returns(home):
    hit = search_kb(home, "kb", '"Page 7"').results[0]
    assert hit.citation.page == 7
    first = read_chunk(home, "kb", hit.chunk_id, scope="document", max_chars=300)
    pages = [p for c in first.chunks for p in (c.page, c.page_end)]
    assert (first.citation.page, first.citation.page_end) == (min(pages), max(pages))
    assert first.citation.page == 1 and first.citation.page_end < 7
    assert first.asked_for.page == 7
    assert first.page == 1 and first.pages > 1
    last = read_chunk(home, "kb", hit.chunk_id, scope="document", max_chars=300,
                      page=first.pages)
    assert last.citation.page_end == 8 and last.next_cursor is None
    one = read_chunk(home, "kb", hit.chunk_id)
    assert one.citation.page == one.asked_for.page == 7 and one.pages == 1


def test_the_agent_tells_parts_from_pages(home):
    service = _service(home)
    hit = service.search("kb", '"Page 7"').results[0]
    read = service.read("kb", hit.chunk_id, scope="document")
    dumped = read.model_dump()
    assert "page" not in dumped and (dumped["part"], dumped["asked_for"]["page"]) == (1, 7)
    assert dumped["citation"]["page"] == 1


def test_shared_headings_are_cited(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "a.md").write_text("# T\n\n## A\n\n" + "One. " * 80 + "\n\n## B\n\n" + "Two. " * 80,
                               encoding="utf-8")
    home = Home(tmp_path / "home")
    home.new("kb", chunk=SMALL)
    add_source(home, "kb", "docs", str(root))
    sync_kb(home, "kb", embedder=CharEmbedder())
    hit = search_kb(home, "kb", '"Two"').results[0]
    read = read_chunk(home, "kb", hit.chunk_id, scope="document", max_chars=9000)
    assert read.citation.heading_path == ["T"] and read.asked_for.heading_path == ["T", "B"]


def test_agents_learn_what_is_missing(home):
    d = _service(home).describe_sources("kb")
    assert d.documents == 4
    assert d.sources[0].not_searchable == {NO_TEXT: 1, UNREADABLE: 1, UNSUPPORTED: 1}
    filters = {f.name: f for f in d.filters}
    # scan.pdf has attributes, and is not among the documents: it does not count.
    decided = filters["attributes.decided"]
    assert (decided.first, decided.last, decided.documents_without) == (
        "1990-01-18", "2026-12-15", 1)
    year = filters["attributes.year"]
    assert (year.first, year.last, year.documents_without) == (1990, 2020, 2)
    right = filters["attributes.right"]
    assert (right.first, right.last, right.documents_without) == (None, None, 3)
    assert filters["attributes.final"].documents_without == 3
    assert "photo" not in d.model_dump_json() and "broken" not in d.model_dump_json()


def test_the_owner_sees_it_too(home):
    from smartrag.interfaces.cli.main import app

    source = describe_kb(home, "kb").sources[0]
    keys = {k.name: k for k in source.attributes.keys}
    assert keys["decided"].documents == 3 and keys["decided"].last == "2026-12-15"
    text = CliRunner().invoke(app, ["run", "--home", str(home.root), "kb", "describe",
                                    "--kb", "kb"]).output
    assert f"1 {NO_TEXT}" in text
    assert "1990-01-18 to 2026-12-15; 1 documents without it" in text
    found = CliRunner().invoke(app, ["run", "--home", str(home.root), "--format", "json", "kb",
                                     "search", "--kb", "kb", '"Reason"', "--document", "LONG"])
    assert {r["title"] for r in json.loads(found.stdout)["results"]} == {"long.pdf"}


async def test_an_agent_opens_a_document_by_its_name(home):
    from mcp import Client

    from smartrag.interfaces.mcp import build_server

    server = build_server(home, embedders=QueryEmbedders(lambda _config: CharEmbedder()))
    async with Client(server) as client:
        found = await client.call_tool("search", {"kb_id": "kb", "query": "the reasons",
                                                  "document": "long.pdf"})
        none = await client.call_tool("search", {"kb_id": "kb", "query": "the reasons",
                                                 "document": "absent"})
    data = found.structured_content
    assert data["matched"]["documents"] == 1
    assert len(data["results"]) == min(10, data["matched"]["chunks"]) > 3
    assert none.structured_content["results"] == []
    assert none.structured_content["matched"] == {"chunks": 0, "documents": 0}
