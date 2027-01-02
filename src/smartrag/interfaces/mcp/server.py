"""The agent-facing MCP server, and `smartrag mcp`, which runs it over stdio. Over HTTP it is
run by `smartrag.interfaces.mcp.http`.

A thin adapter over `smartrag.interfaces.agent.AgentService`: read-only tools over the kbs
usable at each call. One process may outlive many chats, so nothing it says at startup
limits a later call: the instructions name the kbs of that moment and point to `list_kbs`,
and `kb_id` is a plain string in every schema. Each result
carries the model as structured content and as compact JSON text (Japanese unescaped);
each failure is a tool result with `isError` and `{"error": {code, message, hint}}`, so
the model reads it. An argument a tool does not have is such a failure too: ignoring it, as
the SDK does, would give unfiltered results for a misspelled filter. Tool functions are synchronous: the SDK runs each call in a worker
thread, so calls run side by side and a slow search never stalls the session.

Over stdio, stdout carries only the protocol. Logs go to stderr at warning level and never contain
query text (v1 keeps no query log).

No `from __future__ import annotations` here: the SDK reads the tools' signatures at
registration, so the annotations must be real objects.
"""

import json
import logging
from collections.abc import Callable
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import CallToolResult, TextContent, ToolAnnotations
from pydantic import BaseModel, Field, ValidationError
from starlette.requests import Request

from smartrag.__about__ import __version__
from smartrag.core.errors import InvalidRequest, SmartRAGError
from smartrag.core.operations import AttributeCondition, Home
from smartrag.core.util.remote import SERVER_NAME
from smartrag.interfaces.agent import AgentService, QueryEmbedders, agent_error
from smartrag.interfaces.agent.models import (
    AgentKb,
    AgentKbList,
    AgentReadResponse,
    AgentSearchResponse,
    KbDescription,
)

log = logging.getLogger("smartrag.mcp")

READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True,
                            open_world_hint=False)

QUERY = ("Up to 2,000 characters. \"Double quotes\" mark an exact term that every result "
         "contains; combine such terms with AND, OR and parentheses. Text without quotes is a "
         "meaning and ranks the results. Examples: \"季語\" finds that term; (\"松尾芭蕉\" OR "
         "\"与謝蕪村\") AND \"季語\" finds passages with 季語 and one of the others; "
         "\"正岡子規\" 俳句という呼び名が広まった経緯 finds passages with 正岡子規, those closest to "
         "the description first; 俳句という呼び名が広まった経緯 finds the passages closest to it. AND "
         "and OR only combine quoted terms; NOT is not supported.")

KbId = Annotated[str, Field(description="A kb_id from list_kbs.")]

ToolContext = Context[Any, Request]
"""What the SDK gives a tool about the call, outside the tool's own parameters."""


def instructions(kbs: list[AgentKb] | None) -> str:
    """The server instructions: the kbs usable at startup, one line each, and how to use
    them. None: they are not listed, only `list_kbs` is named."""
    lines = [("Smart RAG searches knowledge bases for evidence: passages with citations. "
              "It never writes the answer; you do, from the evidence."), ""]
    if kbs is None:
        lines.append("list_kbs gives the knowledge bases you can search.")
    elif kbs:
        lines.append("Knowledge bases when this server started (list_kbs gives the current "
                     "ones):")
        lines += [f"- {kb.kb_id}: {kb.description}" for kb in kbs]
    else:
        lines.append("No knowledge bases were available when this server started: list_kbs "
                     "gives the current ones.")
    lines += [
        "",
        "How to use them:",
        ("- Choose the knowledge base by its description; describe_sources tells you its "
         "sources, file types, dates, what document attributes mean, and the filters "
         "search accepts."),
        "- search returns passages; read widens one when you need more of it.",
        "- Cite what you use as (kb_id, doc_id, title, page).",
        ("- A citation's file_path is the file's full path, and its link the document's "
         "original web page: give them, when present, if the user wants to open or find the "
         "document."),
        ("- How you write a search query decides how it searches. \"In double quotes\" is an "
         "exact term: every result contains it. Text without quotes is a meaning: it ranks "
         "the results and always finds the nearest passages, even when nothing fits, so read "
         "them before you rely on them. Quote names, numbers, codes and set "
         "phrases; describe a topic without quotes; or do both in one query."),
        ("- Quoted terms combine with AND, OR and parentheses: (\"A\" OR \"B\") AND \"C\". All of "
         "them must stand in one passage, usually a few paragraphs. When such a search finds "
         "nothing, no passage has them together: search for the terms one by one, or with "
         "OR and other wordings, before you say that something is not there."),
        "- When a search result has a notice, tell the user.",
        ("- To cover many entities at once (a list of authors, say), search with "
         "partition_by set to the attribute that names them and their values in the "
         "attributes filter: "
         "each entity's best passages come back, pages of up to 100, ranked by one score. "
         "partitions.empty lists the values with no documents."),
        ("- To count documents by an attribute, search with partition_by once: "
         "partitions.values gives the number of documents for each value."),
    ]
    return "\n".join(lines)


HTTP_INSTRUCTIONS = instructions(None)
"""A server over HTTP runs for long and serves several projects, so it lists no kbs."""


def _failed(exc: Exception, kb_id: str | None = None) -> CallToolResult:
    error = agent_error(exc, kb_id).model_dump(exclude_defaults=True)
    text = json.dumps({"error": error}, ensure_ascii=False)
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=True)


class _Server(MCPServer):
    """Refuses arguments that do not fit a tool, in the same shape as its other failures."""

    async def call_tool(self, name: str, arguments: dict[str, Any],
                        context: Context[Any, Any] | None = None) -> Any:
        for tool in await self.list_tools():
            takes = tool.input_schema.get("properties", {})
            unknown = [key for key in arguments if key not in takes]
            if tool.name == name and unknown:
                return _failed(InvalidRequest(
                    f"{name} has no argument {', '.join(map(repr, unknown))}; "
                    f"it takes: {', '.join(takes) or 'none'}"))
        try:
            return await super().call_tool(name, arguments, context)
        except ToolError as exc:
            if not isinstance(exc.__cause__, ValidationError):
                raise
            return _failed(InvalidRequest("; ".join(
                f"{'.'.join(map(str, item['loc']))}: {item['msg']}"
                for item in exc.__cause__.errors())))


def _result(call: Callable[[], BaseModel], kb_id: str | None = None) -> CallToolResult:
    try:
        model = call()
    except Exception as exc:  # every failure becomes a result the model reads
        if not isinstance(exc, SmartRAGError):
            log.exception("tool call failed")
        return _failed(exc, kb_id)
    return CallToolResult(
        content=[TextContent(type="text", text=model.model_dump_json(exclude_none=True))],
        structured_content=model.model_dump(mode="json"))


def build_server(home: Home, *, embedders: QueryEmbedders | None = None) -> MCPServer:
    """The server over one project."""
    service = AgentService(home, embedders)
    return new_server(lambda _ctx: service, instructions(service.list_kbs().kbs))


def new_server(service_of: Callable[[ToolContext], AgentService], about: str) -> MCPServer:
    """The server whose calls are answered by `service_of` the call's context."""
    server = _Server(name=SERVER_NAME, title="Smart RAG", version=__version__,
                       instructions=about, log_level="WARNING")

    def list_kbs(ctx: ToolContext) -> Annotated[CallToolResult, AgentKbList]:
        return _result(lambda: service_of(ctx).list_kbs())

    def describe_sources(ctx: ToolContext,
                         kb_id: KbId) -> Annotated[CallToolResult, KbDescription]:
        return _result(lambda: service_of(ctx).describe_sources(kb_id), kb_id)

    def search(
        ctx: ToolContext,
        kb_id: KbId,
        query: Annotated[str, Field(description=QUERY)],
        k: Annotated[int, Field(description="Results per page: 1-50, or 1-100 for compact "
                                            "results.")] = 10,
        cursor: Annotated[str | None, Field(
            description="next_cursor from the previous page of the same search.")] = None,
        document: Annotated[str | None, Field(
            description="Only documents whose file name or title contains this text, e.g. "
                        "俳句.pdf or 松尾芭蕉: to search or open a document you know. "
                        "Matched 0 means that there is none.")] = None,
        source: Annotated[list[str] | None, Field(
            description="Only these sources (values from describe_sources).")] = None,
        file_type: Annotated[list[str] | None, Field(
            description="Only these file types, e.g. pdf, docx, xlsx.")] = None,
        modified_after: Annotated[str | None, Field(
            description="Only files modified on or after this date (YYYY-MM-DD).")] = None,
        modified_before: Annotated[str | None, Field(
            description="Only files modified before this date (YYYY-MM-DD).")] = None,
        attributes: Annotated[dict[str, AttributeCondition] | None, Field(
            description="Only documents whose attributes match: a value, a list of values "
                        "(any of them), or {\"from\": ..., \"to\": ...} for a number or "
                        "date (both ends included). Keys and shapes: the attributes.* "
                        "filters of describe_sources.")] = None,
        partition_by: Annotated[str | None, Field(
            description="Split the documents by this attribute (or `source`) and return each "
                        "value's best passages, e.g. author for one author at a time: "
                        "the way to cover many entities at once. Hits stay ordered by one "
                        "relevance score across all partitions.")] = None,
        top: Annotated[int, Field(description="With partition_by: passages per partition, "
                                              "1-10.")] = 1,
        compact: Annotated[bool | None, Field(
            description="Short hits without attributes or file paths: on by default with "
                        "partition_by, off without. read gives the full passage and "
                        "citation.")] = None,
    ) -> Annotated[CallToolResult, AgentSearchResponse]:
        return _result(lambda: service_of(ctx).search(
            kb_id, query, k=k, cursor=cursor, source=source or (), file_type=file_type or (),
            modified_after=modified_after, modified_before=modified_before,
            attributes=attributes, document=document, partition_by=partition_by, top=top,
            compact=compact),
            kb_id)

    def read(
        ctx: ToolContext,
        kb_id: KbId,
        chunk_id: Annotated[str, Field(description="A chunk_id from a search result.")],
        scope: Annotated[Literal["chunk", "neighbors", "section", "document"], Field(
            description="chunk: the passage; neighbors: with the passages on each side; "
                        "section: its whole section; document: the whole document.")]
        = "chunk",
        cursor: Annotated[str | None, Field(
            description="next_cursor from the previous page of the same read.")] = None,
    ) -> Annotated[CallToolResult, AgentReadResponse]:
        return _result(
            lambda: service_of(ctx).read(kb_id, chunk_id, scope=scope, cursor=cursor), kb_id)

    server.add_tool(list_kbs, title="List knowledge bases", annotations=READ_ONLY,
                    description="List the knowledge bases you can search, each with what it "
                                "holds. Choose one by its description.")
    server.add_tool(describe_sources, title="Describe a knowledge base", annotations=READ_ONLY,
                    description="Describe one knowledge base: its sources, file types, date "
                                "range and last sync, files that cannot be searched, what its "
                                "document attributes mean, and the filter values search "
                                "accepts.")
    server.add_tool(search, title="Search a knowledge base", annotations=READ_ONLY,
                    description="Search one knowledge base for evidence: ranked passages with "
                                "snippets and citations, never an answer. partition_by gives "
                                "each value's (e.g. each author's) best passages and its "
                                "number of documents. "
                                "matched counts the passages and documents that meet your "
                                "quoted terms and filters. The best 3 passages of each "
                                "document come first, the others after them. read widens a passage; next_cursor gives more results.")
    server.add_tool(read, title="Read a passage", annotations=READ_ONLY,
                    description="Read a passage from a search result, widened as far as you "
                                "need. The citation gives the pages of the text returned; "
                                "asked_for, those of the passage you named. Long reads come "
                                "in parts: pass next_cursor to continue.")
    return server


def run_stdio(home: Home) -> None:
    build_server(home).run("stdio")
