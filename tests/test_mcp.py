"""`smartrag mcp`: the MCP adapter over the agent's view."""

from __future__ import annotations

import json
import sys
import threading

import anyio
from mcp import Client, StdioServerParameters

from smartrag.core.indexing.sync import sync_kb
from smartrag.core.operations import Home
from smartrag.interfaces.agent import QueryEmbedders
from smartrag.interfaces.mcp import build_server
from tests.test_search_read import CharEmbedder

TOOLS = {"list_kbs", "describe_sources", "search", "read"}


def _server(home):
    return build_server(home, embedders=QueryEmbedders(lambda _config: CharEmbedder()))


async def test_read_only_tools(agent_home):
    async with Client(_server(agent_home)) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == TOOLS
    for tool in tools.values():
        assert tool.annotations.read_only_hint and tool.annotations.idempotent_hint
        assert tool.annotations.destructive_hint is False and tool.output_schema
        if tool.name != "list_kbs":
            kb_id = tool.input_schema["properties"]["kb_id"]
            assert kb_id["type"] == "string" and "enum" not in kb_id  # kbs come and go
    search = tools["search"].input_schema["properties"]
    assert set(search) == {"kb_id", "query", "k", "cursor", "source", "file_type",
                           "modified_after", "modified_before", "attributes", "document", "partition_by",
                           "top", "compact"}
    assert set(tools["read"].input_schema["properties"]) == {"kb_id", "chunk_id", "scope",
                                                              "cursor"}


async def test_instructions_list_only_usable_kbs(agent_home):
    async with Client(_server(agent_home)) as client:
        text = client.instructions or ""
    assert "- legal: 税務と人事の資料: 相続税、電子申告、休暇と賃金の規程。" in text
    assert "- factory: A remote kb." in text
    for hidden in ("nodesc", "empty", "later"):
        assert f"- {hidden}:" not in text
    assert "exact term" in text and "AND, OR and parentheses" in text and "never writes the answer" in text


async def test_search_then_read(agent_home):
    async with Client(_server(agent_home)) as client:
        found = await client.call_tool("search", {"kb_id": "legal", "query": "相続税の評価"})
        assert not found.is_error
        data = found.structured_content
        top = data["results"][0]
        assert top["title"] == "相続.docx" and "path" not in top["citation"]
        assert top["citation"]["file_path"].endswith("相続.md")
        text = found.content[0].text
        assert "相続" in text and "\\u" not in text  # Japanese stays readable, and cheap
        assert json.loads(text)["results"][0]["chunk_id"] == top["chunk_id"]

        read = await client.call_tool("read", {"kb_id": "legal", "chunk_id": top["chunk_id"],
                                               "scope": "section"})
        assert not read.is_error and read.structured_content["chunks"]

        kbs = await client.call_tool("list_kbs", {})
        assert kbs.structured_content == {"kbs": [
            {"kb_id": "factory", "description": "A remote kb."},
            {"kb_id": "legal", "description": "税務と人事の資料: 相続税、電子申告、休暇と賃金の規程。"}]}
        described = await client.call_tool("describe_sources", {"kb_id": "legal"})
        assert described.structured_content["documents"] == 3


async def test_failures_are_results_the_model_reads(agent_home):
    async with Client(_server(agent_home)) as client:
        hidden = await client.call_tool("search", {"kb_id": "nodesc", "query": "賃金"})
        bad = await client.call_tool("search", {"kb_id": "legal", "query": "賃金", "k": 99})
        stale = await client.call_tool("read", {"kb_id": "legal", "chunk_id": "d_x:y"})
    assert hidden.is_error and bad.is_error and stale.is_error
    error = json.loads(hidden.content[0].text)["error"]
    assert error == {"code": "not_found", "message": "No knowledge base 'nodesc' is available.",
                     "hint": "Use a kb_id from list_kbs."}
    assert json.loads(bad.content[0].text)["error"]["code"] == "invalid_request"
    assert "chunk_id" in json.loads(stale.content[0].text)["error"]["message"]
    for result in (hidden, bad, stale):
        assert str(agent_home.root) not in result.content[0].text


async def test_starts_with_no_home(tmp_path):
    async with Client(_server(Home(tmp_path / "missing"))) as client:
        assert "No knowledge bases were available" in (client.instructions or "")
        listed = await client.call_tool("list_kbs", {})
    assert listed.structured_content == {"kbs": []}


async def test_a_kb_indexed_while_the_server_runs_is_offered(agent_home):
    async with Client(_server(agent_home)) as client:
        assert "- later:" not in client.instructions and "list_kbs gives" in client.instructions
        sync_kb(agent_home, "later", embedder=CharEmbedder())
        listed = await client.call_tool("list_kbs", {})
        found = await client.call_tool("search", {"kb_id": "later", "query": "相続税"})
    assert [kb["kb_id"] for kb in listed.structured_content["kbs"]] == [
        "factory", "later", "legal"]
    assert not found.is_error and found.structured_content["results"]


async def test_calls_run_side_by_side(agent_home):
    """Every search waits in the embedder until all of them, and a list_kbs, are there."""
    together = threading.Barrier(5)

    class Waiting(CharEmbedder):
        def embed(self, texts, side):
            together.wait(timeout=20)
            return super().embed(texts, side)

    server = build_server(agent_home, embedders=QueryEmbedders(lambda _config: Waiting()))
    found = []
    async with Client(server) as client, anyio.create_task_group() as calls:
        async def search(query):
            found.append(await client.call_tool("search", {"kb_id": "legal", "query": query}))

        for query in ("相続税", "賃金", "電子申告", "休暇"):
            calls.start_soon(search, query)
        assert not (await client.call_tool("list_kbs", {})).is_error
        await anyio.to_thread.run_sync(together.wait)
    assert len(found) == 4
    assert all(r.structured_content["ranked_by"] == "meaning" for r in found)


async def test_stdio_carries_only_the_protocol(agent_home):
    """The real command, as an MCP host spawns it: any stray print would break this. The
    child gets the SDK's minimal environment, so no embedding endpoint is configured and
    the search falls back to keywords, as it would with the endpoint down."""
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "smartrag", "mcp", "--home", str(agent_home.root)])
    async with Client(params) as client:
        assert "- legal:" in (client.instructions or "")
        assert {t.name for t in (await client.list_tools()).tools} == TOOLS
        result = await client.call_tool("search", {"kb_id": "legal", "query": '"賃金"'})
    assert not result.is_error
    assert result.structured_content["ranked_by"] == "keyword"
    assert result.structured_content["results"][0]["file_type"] == "txt"
