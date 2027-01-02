"""MCP over HTTP, and the kbs of another server: `serve --mcp=true` and `kind: remote`."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from contextlib import contextmanager

import httpx2
import pytest
import uvicorn
from mcp import Client
from mcp.server.mcpserver import MCPServer
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from typer.testing import CliRunner

from smartrag.__about__ import __version__
from smartrag.core.errors import (
    InvalidRequest,
    NotFound,
    RemoteAuthRequired,
    RemoteError,
    RemoteIncompatible,
    RemoteRateLimited,
    RemoteUnreachable,
)
from smartrag.core.operations import AttributeRange, Home
from smartrag.core.util import remote as remote_calls
from smartrag.interfaces.agent import AgentService, QueryEmbedders, agent_error
from smartrag.interfaces.cli.main import app as cli
from smartrag.interfaces.mcp import build_server, create_http_app
from tests.test_search_read import CharEmbedder

PATH = "/v1/projects/0/mcp"
TOKEN = "gtai_test-token"


def _embedders() -> QueryEmbedders:
    return QueryEmbedders(lambda _config: CharEmbedder())


@contextmanager
def serving(app, lifespan="on"):
    """The app on a free loopback port, in a thread. Yields its base URL."""
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning",
                                           lifespan=lifespan))
    thread = threading.Thread(target=lambda: asyncio.run(server.serve()), daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started:
        assert time.monotonic() < deadline and thread.is_alive(), "the server did not start"
        time.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    finally:
        server.should_exit = True
        thread.join(timeout=20)


@pytest.fixture
def served(agent_home):
    with serving(create_http_app(agent_home.root, embedders=_embedders())) as url:
        yield url


@pytest.fixture
def near(tmp_path):
    """The home of a user who has only remote kbs."""
    return Home(tmp_path / "near")


def _service(home) -> AgentService:
    return AgentService(home, _embedders())


def _answers(status: int, seen: list | None = None):
    async def answer(request):
        if seen is not None:
            seen.append(request.headers.get("authorization"))
        return PlainTextResponse("no", status_code=status)

    return Starlette(routes=[Route(PATH, answer, methods=["POST", "GET", "DELETE"])])


# --- the endpoint ------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_http_gives_what_stdio_gives(agent_home, served, mode):
    calls = [("list_kbs", {}), ("describe_sources", {"kb_id": "legal"}),
             ("search", {"kb_id": "legal", "query": '"相続税" 土地の評価'}),
             ("search", {"kb_id": "nodesc", "query": "賃金"}),
             ("search", {"kb_id": "legal", "query": "賃金", "k": "many"}),
             ("search", {"kb_id": "legal", "query": "賃金", "filetype": ["txt"]})]

    async def results(server, **more):
        async with Client(server, **more) as client:
            tools = [t.model_dump() for t in (await client.list_tools()).tools]
            return client.instructions, tools, [await client.call_tool(*call) for call in calls]

    def content(result):
        data = json.loads(result.content[0].text)
        data.pop("query_id", None)
        if "kbs" in data:  # over HTTP without the kbs of other servers
            data["kbs"] = [kb for kb in data["kbs"] if kb["kb_id"] != "factory"]
        return result.is_error, data

    about, tools, near_results = await results(build_server(agent_home, embedders=_embedders()))
    http_about, http_tools, http_results = await results(served + PATH, mode=mode)
    assert http_tools == tools
    assert [content(r) for r in http_results] == [content(r) for r in near_results]
    assert [r.is_error for r in http_results] == [False, False, False, True, True, True]
    assert "legal" in about and "legal" not in http_about and "list_kbs gives" in http_about


async def test_remote_kbs_are_not_offered_over_http(served):
    async with Client(served + PATH) as client:
        listed = await client.call_tool("list_kbs", {})
        asked = await client.call_tool("search", {"kb_id": "factory", "query": "賃金"})
    assert [kb["kb_id"] for kb in listed.structured_content["kbs"]] == ["legal"]
    assert json.loads(asked.content[0].text)["error"]["code"] == "not_found"


async def test_each_address_serves_its_own_project(tmp_path, agent_home):
    with serving(create_http_app(agent_home.root)) as url:
        async with Client(f"{url}/v1/projects/7/mcp") as client:
            assert (await client.call_tool("list_kbs", {})).structured_content == {"kbs": []}
            refused = await client.call_tool("describe_sources", {"kb_id": "legal"})
        async with Client(url + PATH) as client:
            assert (await client.call_tool("list_kbs", {})).structured_content["kbs"]
    assert refused.is_error
    assert not (agent_home.root / "7").exists()


def _post(url, **headers):
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    return httpx2.post(url, json=body, headers={
        "Accept": "application/json, text/event-stream", **headers}).status_code


@pytest.mark.parametrize("path", [
    "/", "/mcp", "/projects/0/mcp", "/v2/projects/0/mcp", "/v1/projects/00/mcp",
    "/v1/projects/-1/mcp", "/v1/projects/x/mcp", "/v1/projects/0/mcp/", "/v1/projects/0",
    "/v1/projects/1/%2e%2e/0/mcp", "/v1/projects/٣/mcp"])
def test_other_paths_are_not_found(served, path):
    assert _post(served + path) == 404


def test_one_project_only(agent_home):
    with serving(create_http_app(agent_home.root, only_project=0)) as url:
        assert _post(url + PATH) == 200
        assert _post(url + "/v1/projects/1/mcp") == 404


def test_only_posts_from_loopback_names(served):
    port = served.rsplit(":", 1)[1]
    assert _post(served + PATH, Host=f"localhost:{port}") == 200
    assert _post(served + PATH, Host="kb.example.com") == 421
    assert _post(served + PATH, Origin="https://evil.example") == 403
    for method in ("GET", "DELETE", "PUT"):
        assert httpx2.request(method, served + PATH).status_code == 405


async def test_an_argument_a_tool_does_not_have_is_refused(agent_home):
    async with Client(build_server(agent_home, embedders=_embedders())) as client:
        result = await client.call_tool("search", {"kb_id": "legal", "query": "賃金",
                                                   "filetype": ["txt"]})
        wrong = await client.call_tool("read", {"kb_id": "legal", "chunk_id": "x",
                                                "scope": "page"})
    error = json.loads(result.content[0].text)["error"]
    assert result.is_error and error["code"] == "invalid_request"
    assert "no argument 'filetype'" in error["message"] and "file_type" in error["message"]
    error = json.loads(wrong.content[0].text)["error"]
    assert error["code"] == "invalid_request" and error["message"].startswith("scope: ")


# --- a remote kb -------------------------------------------------------------------


def test_a_remote_kb_answers_like_a_local_one(agent_home, served, near):
    near.new("law", description="A kb of another server.", remote=served + PATH,
             remote_kb="legal")
    here, there = _service(agent_home), _service(near)
    assert [kb.model_dump() for kb in there.list_kbs().kbs] == [
        {"kb_id": "law", "description": "A kb of another server."}]

    def same(a, b):
        drop = {"kb_id", "query_id"}
        assert a.kb_id == "legal" and b.kb_id == "law"
        assert a.model_dump(exclude=drop) == b.model_dump(exclude=drop)

    same(here.describe_sources("legal"), there.describe_sources("law"))
    asked = [{}, {"k": 1}, {"file_type": ["md"], "document": "相続", "compact": True},
             {"modified_after": "2000-01-01"}, {"partition_by": "source", "top": 2}]
    for more in asked:
        same(here.search("legal", "相続税の評価", **more),
             there.search("law", "相続税の評価", **more))
    first = there.search("law", "相続税の評価", k=1)
    same(here.search("legal", "相続税の評価", k=1, cursor=first.next_cursor),
         there.search("law", "相続税の評価", k=1, cursor=first.next_cursor))
    chunk = first.results[0].chunk_id
    same(here.read("legal", chunk, scope="section"), there.read("law", chunk, scope="section"))


async def test_a_remote_kb_through_the_mcp_server(served, near):
    near.new("law", description="A kb of another server.", remote=served + PATH,
             remote_kb="legal")
    async with Client(build_server(near)) as client:
        found = await client.call_tool("search", {"kb_id": "law", "query": "相続税の評価"})
    assert not found.is_error and found.structured_content["kb_id"] == "law"
    assert found.structured_content["results"][0]["title"] == "相続.docx"


def test_attribute_ranges_are_sent_as_an_agent_writes_them(near, monkeypatch):
    sent = []

    def answer(endpoint, token_ref, tool, arguments):
        sent.append((tool, arguments))
        raise RemoteUnreachable("no")

    monkeypatch.setattr("smartrag.interfaces.agent.service.call_tool", answer)
    near.new("law", description="d", remote="https://kb.example.com" + PATH)
    with pytest.raises(RemoteUnreachable):
        _service(near).search("law", "q", attributes={
            "year": AttributeRange(start=2020), "court": ["東京", "大阪"]})
    assert sent == [("search", {"kb_id": "law", "query": "q", "k": 10, "top": 1, "attributes": {
        "year": {"from": 2020}, "court": ["東京", "大阪"]}})]


def test_the_servers_own_errors_are_passed_on(served, near):
    near.new("law", description="d", remote=served + PATH, remote_kb="legal")
    near.new("gone", description="d", remote=served + PATH, remote_kb="nodesc")
    service = _service(near)
    with pytest.raises(RemoteError) as caught:
        service.search("law", "相続税", k=99)
    error = agent_error(caught.value, "law")
    assert error.code == "invalid_request" and error.hint
    with pytest.raises(RemoteError) as caught:
        service.read("law", "d_x:y")
    assert agent_error(caught.value, "law").message == "No passage with this chunk_id exists."
    with pytest.raises(RemoteError) as caught:
        service.search("gone", "相続税")
    error = agent_error(caught.value, "gone")
    assert error.code == "not_found" and "'gone'" in error.message
    assert "nodesc" not in error.message and "Do not say" in error.hint


def test_an_argument_an_older_server_lacks_is_an_error(served):
    with pytest.raises(RemoteError, match="no argument 'newer_filter'"):
        remote_calls.call_tool(served + PATH, None, "search",
                               {"kb_id": "legal", "query": "相続税", "newer_filter": 1})


@pytest.mark.parametrize(("status", "error"), [
    (401, RemoteAuthRequired), (403, RemoteAuthRequired), (429, RemoteRateLimited),
    (404, RemoteUnreachable), (500, RemoteUnreachable), (503, RemoteUnreachable)])
def test_what_a_gateway_refuses(near, status, error):
    with serving(_answers(status), lifespan="off") as url:
        near.new("law", description="d", remote=url + PATH)
        service = _service(near)
        with pytest.raises(error, match=f"HTTP {status}") as caught:
            service.search("law", "相続税")
        assert [kb.kb_id for kb in service.list_kbs().kbs] == ["law"]
    told = agent_error(caught.value, "law")
    assert told.code == error.code and "'law'" in told.message
    assert "127.0.0.1" not in told.model_dump_json()


def test_a_server_that_is_down_or_slow(near, monkeypatch):
    near.new("law", description="d", remote="http://127.0.0.1:9" + PATH)
    with pytest.raises(RemoteUnreachable, match="cannot be reached"):
        _service(near).search("law", "相続税")

    async def wait(_request):
        await asyncio.sleep(3)
        return PlainTextResponse("late")

    with serving(Starlette(routes=[Route(PATH, wait, methods=["POST"])]), "off") as url, \
            pytest.raises(RemoteUnreachable, match="did not answer within 0.3 seconds"):
        remote_calls.call_tool(url + PATH, None, "list_kbs", {}, timeout=0.3)


def test_a_server_that_is_not_smart_rag():
    other = MCPServer(name="other")
    with serving(other.streamable_http_app(streamable_http_path=PATH)) as url, \
            pytest.raises(RemoteIncompatible, match="not a Smart RAG"):
        remote_calls.call_tool(url + PATH, None, "list_kbs", {})


def test_a_result_that_cannot_be_read(near, monkeypatch):
    monkeypatch.setattr("smartrag.interfaces.agent.service.call_tool",
                        lambda *_: remote_calls.RemoteAnswer({"results": "x"}, "9.9.9"))
    near.new("law", description="d", remote="https://kb.example.com" + PATH)
    with pytest.raises(RemoteIncompatible) as caught:
        _service(near).search("law", "相続税")
    assert agent_error(caught.value, "law").code == "remote_incompatible"


# --- the token ---------------------------------------------------------------------


def test_the_token_is_sent_only_when_the_kb_names_one(near, monkeypatch):
    seen: list = []
    monkeypatch.setenv("LAW_TOKEN", TOKEN)
    with serving(_answers(401, seen), lifespan="off") as url:
        near.new("private", description="d", remote=url + PATH, token_env="LAW_TOKEN")
        near.new("public", description="d", remote=url + PATH)
        for kb, expected in (("private", f"Bearer {TOKEN}"), ("public", None)):
            seen.clear()
            with pytest.raises(RemoteAuthRequired) as caught:
                _service(near).search(kb, "相続税")
            assert set(seen) == {expected}
            assert TOKEN not in str(caught.value)


@pytest.mark.parametrize("value", [None, "", "  ", "two words", "line\nbreak", "鍵"])
def test_a_token_that_cannot_be_sent_stops_the_call(near, monkeypatch, value):
    seen: list = []
    monkeypatch.delenv("LAW_TOKEN", raising=False)
    if value is not None:
        monkeypatch.setenv("LAW_TOKEN", value)
    with serving(_answers(200, seen), lifespan="off") as url:
        near.new("law", description="d", remote=url + PATH, token_env="LAW_TOKEN")
        with pytest.raises(RemoteAuthRequired, match="LAW_TOKEN") as caught:
            _service(near).search("law", "相続税")
    assert seen == []
    assert not (value or "").strip() or value not in str(caught.value)
    assert "LAW_TOKEN" not in agent_error(caught.value, "law").model_dump_json()


# --- setting one up ----------------------------------------------------------------


@pytest.mark.parametrize("address", [
    "https://kb.example.com", "https://kb.example.com/", "https://kb.example.com/projects/3/mcp",
    "https://kb.example.com/v2/projects/3/mcp", "https://kb.example.com/v1/projects/03/mcp",
    "https://kb.example.com/v1/projects/3/mcp/", "https://u:secret@kb.example.com" + PATH,
    "http://kb.example.com" + PATH, "ftp://kb.example.com" + PATH])
def test_addresses_that_are_refused(near, address):
    with pytest.raises(InvalidRequest, match=r"remote\.endpoint") as caught:
        near.new("law", remote=address)
    assert "secret" not in caught.value.message


def test_an_address_below_another_path(near):
    near.new("law", remote="https://example.com/kbs" + PATH)
    assert near.load("law").remote.token is None


def test_verify_a_remote_kb(served, near):
    near.new("law", remote=served + PATH, remote_kb="legal")
    near.new("lost", remote=served + PATH)
    found = near.verify("law")
    assert (found.remote_kb, found.server_version) == ("legal", __version__)
    assert found.description.startswith("税務と人事の資料")
    with pytest.raises(NotFound, match="offers no kb 'lost'; it has: legal"):
        near.verify("lost")
    result = CliRunner().invoke(cli, ["run", "--home", str(near.root), "kb", "verify",
                                      "--kb", "law"])
    assert result.exit_code == 0 and "offers kb 'legal'" in result.output
