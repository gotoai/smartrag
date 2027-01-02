"""The agent's four operations over one home: what the MCP server exposes.

    list_kbs()                     usable kbs: id and description only
    describe_sources(kb_id)        sources, file types, dates, freshness, filters
    search(kb_id, query, ...)      exact terms and a meaning, chunks, 3 per document first; filters on
                                   document names and attributes; partitioned by a key, compact by default
    read(kb_id, chunk_id, ...)     a passage widened to its neighbours, section or document

Read-only. Results are the library's `kb search` and `kb read`, projected to what an
agent needs, without the attributes the kb hides (`smartrag.interfaces.agent.models`). Errors are the
library's `SmartRAGError`s; `smartrag.interfaces.agent.errors` turns them into what an agent sees.

Calls about a remote kb are forwarded to its server, which searches and projects: its results
are given as they are, under the kb's id here.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from smartrag.core.errors import InvalidRequest, RemoteError, RemoteIncompatible
from smartrag.core.kb.config import AgentConfig, RemoteConfig
from smartrag.core.operations import (
    AttributeCondition,
    CompactHit,
    Home,
    KbCitation,
    SearchFilter,
    SearchHit,
    read_chunk,
    search_kb,
)
from smartrag.core.util.remote import call_tool
from smartrag.interfaces.agent.catalog import AgentCatalog
from smartrag.interfaces.agent.embedders import QueryEmbedders
from smartrag.interfaces.agent.models import (
    AgentCitation,
    AgentCompactHit,
    AgentHit,
    AgentKbList,
    AgentPartitions,
    AgentReadChunk,
    AgentReadResponse,
    AgentSearchResponse,
    KbDescription,
    ReadScope,
)

T = TypeVar("T")
M = TypeVar("M", AgentSearchResponse, AgentReadResponse, KbDescription)

READ_WINDOW = 1
"""Chunks on each side for `scope=neighbors`: the library's default."""
READ_MAX_CHARS = 8000
"""Characters per page of a read."""

_ABSOLUTE = re.compile(r"^(?:[A-Za-z]:[\\/]|[\\/]|~[\\/])")


def safe_title(title: str) -> str:
    """A document title without a path. Office and PDF files often carry the full path
    they were saved under as their title (`C:\\Users\\tanaka\\見積.docx`): keep its last
    part, the file name, as the index already does for untitled files."""
    if _ABSOLUTE.match(title) or "\\" in title:
        return re.split(r"[\\/]", title.rstrip("\\/"))[-1] or title
    return title


def _shown(name: str, value: T, agent: AgentConfig) -> T | None:
    """An attribute's value, or None when the kb hides it from agents."""
    return None if name in agent.hidden_attributes else value


def _attributes(values: Mapping[str, Any], agent: AgentConfig) -> dict[str, Any]:
    return {name: value for name, value in values.items()
            if name not in agent.hidden_attributes}


def _citation(citation: KbCitation, agent: AgentConfig) -> AgentCitation:
    return AgentCitation(source_id=citation.source_id,
                         file_path=_shown("file_path", citation.file_path, agent),
                         page=citation.page,
                         page_end=citation.page_end, location=citation.location,
                         heading_path=citation.heading_path,
                         link=_shown("link", citation.link, agent))


def _moment(value: str | None, name: str) -> datetime | None:
    if value is None or not value.strip():
        return None
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        raise InvalidRequest(f"{name} must be a date (YYYY-MM-DD) or an ISO datetime, "
                             f"not {value!r}") from None


MEANING_NOT_USED = ("The embedding service is unavailable, so the unquoted text was not used: "
                    "the results contain the quoted terms and are ranked by them alone.")


def _plain(condition: Any) -> Any:
    """An attribute condition as JSON takes it."""
    return (condition.model_dump(mode="json", by_alias=True, exclude_none=True)
            if isinstance(condition, BaseModel) else condition)


def _forward(kb_id: str, remote: RemoteConfig, tool: str, arguments: Mapping[str, Any],
             model: type[M]) -> M:
    """The answer of the kb's server to one tool call. Arguments that are not given stay out,
    so their defaults are the server's."""
    given = {name: value for name, value in arguments.items() if value not in (None, [], {})}
    try:
        answer = call_tool(remote.endpoint, remote.token, tool, {"kb_id": remote.kb, **given})
    except RemoteError as exc:
        if exc.code == "not_found" and repr(remote.kb) in exc.message:
            raise RemoteError(exc.code, f"The server of knowledge base {kb_id!r} does not offer "
                                        "it now, so nothing was searched.",
                              "Tell the user that it is not available now. Do not say that "
                              "nothing was found.") from exc
        raise
    try:
        return model.model_validate({**answer.data, "kb_id": kb_id})
    except ValidationError as exc:
        raise RemoteIncompatible(
            f"the server at {remote.endpoint} gave a result this smartrag cannot read",
            {"server_version": answer.server_version}) from exc


class AgentService:
    def __init__(self, home: Home, embedders: QueryEmbedders | None = None, *,
                 forward: bool = True) -> None:
        """`forward=False` offers the home's own kbs only, none of another server."""
        self.home = home
        self.catalog = AgentCatalog(home, remote=forward)
        self.embedders = embedders or QueryEmbedders()

    def list_kbs(self) -> AgentKbList:
        return AgentKbList(kbs=self.catalog.kbs())

    def describe_sources(self, kb_id: str) -> KbDescription:
        self.catalog.require(kb_id)
        remote = self.home.load(kb_id).remote
        if remote is not None:
            return _forward(kb_id, remote, "describe_sources", {}, KbDescription)
        return self.catalog.describe(kb_id)

    def search(self, kb_id: str, query: str, *, k: int = 10, cursor: str | None = None,
               source: Sequence[str] = (), file_type: Sequence[str] = (),
               modified_after: str | None = None,
               modified_before: str | None = None,
               attributes: Mapping[str, AttributeCondition | Any] | None = None,
               document: str | None = None,
               partition_by: str | None = None, top: int = 1,
               compact: bool | None = None) -> AgentSearchResponse:
        self.catalog.require(kb_id)
        config = self.home.load(kb_id)
        if config.remote is not None:
            return _forward(kb_id, config.remote, "search", {
                "query": query, "k": k, "cursor": cursor, "document": document,
                "source": list(source), "file_type": list(file_type),
                "modified_after": modified_after, "modified_before": modified_before,
                "attributes": {key: _plain(value) for key, value in (attributes or {}).items()},
                "partition_by": partition_by, "top": top, "compact": compact,
            }, AgentSearchResponse)
        assert config.embedding is not None
        agent = config.agent
        if file_type and "file_type" in agent.hidden_attributes:
            raise InvalidRequest("file_type is not a filter of this knowledge base; "
                                 "describe_sources lists its filters")
        try:
            conditions = SearchFilter(attributes=dict(attributes or {})).attributes
        except ValidationError:
            raise InvalidRequest("each attribute filter is a value, a list of values, or "
                                 "{\"from\": ..., \"to\": ...}") from None
        filters = SearchFilter(source=list(source), file_type=list(file_type),
                               document=document or None,
                               modified_after=_moment(modified_after, "modified_after"),
                               modified_before=_moment(modified_before, "modified_before"),
                               attributes=conditions)
        r = search_kb(self.home, kb_id, query, limit=k, cursor=cursor, filters=filters,
                      partition_by=partition_by, top=top, compact=compact,
                      hidden_attributes=agent.hidden_attributes,
                      embedder=self.embedders.get(kb_id, config.embedding))
        results: list[AgentHit] | list[AgentCompactHit]
        if r.compact:
            results = [AgentCompactHit(rank=h.rank, partition=h.partition, score=h.score,
                                       chunk_id=h.chunk_id, doc_id=h.doc_id,
                                       title=safe_title(h.title), page=h.page,
                                       heading=h.heading, snippet=h.snippet,
                                       link=_shown("link", h.link, agent))
                       for h in r.results if isinstance(h, CompactHit)]
        else:
            results = [AgentHit(rank=h.rank, chunk_id=h.chunk_id, doc_id=h.doc_id,
                                partition=h.partition, title=safe_title(h.title),
                                snippet=h.snippet,
                                citation=_citation(h.citation, agent),
                                indexed_at=_shown("indexed_at", h.indexed_at, agent),
                                file_type=_shown("file_type", h.metadata.get("file_type", ""),
                                                 agent),
                                attributes=_attributes(h.attributes, agent))
                       for h in r.results if isinstance(h, SearchHit)]
        return AgentSearchResponse(
            kb_id=kb_id, query_id=r.query_id, query=r.query,
            condition=r.condition, matched=r.matched, ranked_by=r.ranked_by,
            notice=None if r.fallback_reason is None else MEANING_NOT_USED,
            partitions=None if r.partitions is None
            else AgentPartitions(**r.partitions.model_dump()),
            results=results, next_cursor=r.next_cursor)

    def read(self, kb_id: str, chunk_id: str, *, scope: ReadScope = "chunk",
             cursor: str | None = None) -> AgentReadResponse:
        self.catalog.require(kb_id)
        config = self.home.load(kb_id)
        if config.remote is not None:
            return _forward(kb_id, config.remote, "read", {
                "chunk_id": chunk_id, "scope": scope, "cursor": cursor}, AgentReadResponse)
        agent = config.agent
        r = read_chunk(self.home, kb_id, chunk_id, scope=scope, window=READ_WINDOW,
                       max_chars=READ_MAX_CHARS, cursor=cursor)
        return AgentReadResponse(
            kb_id=kb_id, chunk_id=r.chunk_id, doc_id=r.doc_id, scope=r.scope,
            title=safe_title(r.title), citation=_citation(r.citation, agent),
            asked_for=r.asked_for, attributes=_attributes(r.attributes, agent),
            indexed_at=_shown("indexed_at", r.indexed_at, agent),
            chunks=[AgentReadChunk(chunk_id=c.chunk_id, ordinal=c.ordinal, text=c.text,
                                   prefix=c.prefix, heading_path=c.heading_path, page=c.page,
                                   page_end=c.page_end, location=c.location)
                    for c in r.chunks],
            total_chunks=r.total_chunks, truncated=r.truncated, part=r.page, parts=r.pages,
            next_cursor=r.next_cursor)
