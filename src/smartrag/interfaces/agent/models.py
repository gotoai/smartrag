"""What an agent receives.

These are projections of the library's models, not new contracts: the same search and
read, with everything an agent does not need, or must not see, left out. A citation
names the source, the title and the place in the document, and gives the document's full
path (`file_path`) and its `link` from the document's attributes, so the user can open or
find it. What the kb lists in `agent.hidden_attributes` is left out: `file_path`,
`file_type`, `indexed_at`, `link` or any other attribute. The path relative to the source is
never given, since `file_path` contains it, and error messages never carry paths.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from smartrag.core.operations import Matched, Place

ReadScope = Literal["chunk", "neighbors", "section", "document"]


class AgentKb(BaseModel):
    kb_id: str = Field(description="The knowledge base's id: pass it to the other tools.")
    description: str = Field(description="What the knowledge base holds, and what it does not.")


class AgentKbList(BaseModel):
    kbs: list[AgentKb]


Attribute = str | int | float | bool | None


class AttributeInfo(BaseModel):
    name: str
    type: str | None = Field(default=None, description="string, number, integer or boolean.")
    format: str | None = Field(default=None, description="date (YYYY-MM-DD), date-time or uri.")
    description: str | None = Field(default=None,
                                    description="What it means, from the documents' publisher.")


class SourceSummary(BaseModel):
    source_id: str
    documents: int
    file_types: dict[str, int] = Field(
        default_factory=dict, description="Documents per file type. Empty when this knowledge "
                                          "base hides file types.")
    modified_from: str | None = Field(default=None, description="Oldest file date, YYYY-MM-DD.")
    modified_to: str | None = Field(default=None, description="Newest file date, YYYY-MM-DD.")
    not_searchable: dict[str, int] = Field(
        default_factory=dict, description="Files of this source that no search finds, counted "
                                          "by why. Say so when an answer depends on having "
                                          "seen everything.")
    attributes: list[AttributeInfo] = Field(
        default_factory=list, description="Document attributes search and read results carry "
                                          "for this source, and what they mean.")


class FilterInfo(BaseModel):
    name: str = Field(description="A search argument; `attributes.KEY` is KEY in the "
                                  "`attributes` argument.")
    values: Sequence[str | int | float | bool] | None = Field(default=None, description="The values this kb "
                                                                     "holds.")
    type: str | None = Field(default=None, description="For an attribute: string, number, "
                                                       "integer or boolean.")
    format: str | None = None
    shapes: list[str] | None = Field(
        default=None, description="For an attribute: value, list (any of the values) and "
                                  "range ({\"from\", \"to\"}, both ends included).")
    description: str | None = Field(default=None, description="What the attribute means, "
                                                               "from the documents' publisher.")
    first: str | int | float | bool | None = Field(
        default=None, description="For a number or date attribute: the smallest value.")
    last: str | int | float | bool | None = Field(default=None, description="The largest value.")
    documents_without: int | None = Field(
        default=None, description="For an attribute: documents that have no value for it. A "
                                  "filter on it leaves them out, whatever they say.")


class KbDescription(BaseModel):
    kb_id: str
    description: str
    as_of: str | None = Field(default=None, description="When the kb was last synced.")
    documents: int
    sources: list[SourceSummary]
    filters: list[FilterInfo] = Field(description="The filters `search` accepts.")


class AgentCitation(BaseModel):
    source_id: str
    file_path: str | None = Field(
        default=None, description="The file's full path, for the user to open or find it. "
                                  "Not given when this knowledge base hides it.")
    page: int | None = None
    page_end: int | None = None
    location: str | None = Field(default=None,
                                 description="A cell range or slide part, e.g. 見積!B4:E40.")
    heading_path: list[str] = Field(default_factory=list,
                                    description="The section the passage sits under.")
    link: str | None = Field(default=None, description="The document's original web page, "
                                                       "from its publisher. Not always given.")


class AgentHit(BaseModel):
    rank: int
    chunk_id: str = Field(description="Pass to `read` to widen this passage.")
    doc_id: str
    partition: Attribute = Field(default=None,
                                 description="The hit's value of partition_by, when given.")
    title: str
    snippet: str
    citation: AgentCitation
    indexed_at: str | None = Field(default=None, description="When the document was last "
                                                             "synced. Not always given.")
    file_type: str | None = None
    attributes: dict[str, Attribute] = Field(
        default_factory=dict, description="Facts about the document from its publisher, e.g. "
                                          "an author or a date; describe_sources says what each "
                                          "means.")


class AgentCompactHit(BaseModel):
    """A hit cut to what ranking and citing need; `read` gives the full passage and
    citation, and the document's attributes."""

    rank: int
    partition: Attribute = Field(default=None,
                                 description="The hit's value of partition_by, when given.")
    score: float = Field(description="Relevance over the whole search: higher is better, "
                                     "comparable across partitions.")
    chunk_id: str = Field(description="Pass to `read` to widen this passage.")
    doc_id: str
    title: str
    page: int | None = None
    heading: str | None = Field(default=None, description="The section the passage sits under.")
    snippet: str
    link: str | None = Field(default=None, description="The document's original web page, "
                                                     "from its publisher. Not always given.")


class AgentPartitionValue(BaseModel):
    value: Attribute
    documents: int


class AgentPartitions(BaseModel):
    key: str
    top: int = Field(description="Hits each partition contributes at most.")
    count: int = Field(description="Partitions: distinct values of the key among the "
                                   "documents the filters leave. next_cursor pages through "
                                   "all of them.")
    documents_without_key: int = Field(
        description="Documents the filters leave that have no value for the key: left out.")
    values: list[AgentPartitionValue] = Field(
        default_factory=list,
        description="How many documents of each value meet your quoted terms and filters, "
                    "most first: at most 50 of the `count` values. The same on every page.")
    empty: list[Attribute] = Field(
        default_factory=list,
        description="Values your attributes filter lists for the key that no document "
                    "matching the other filters has: nothing to find for them.")


class AgentSearchResponse(BaseModel):
    kb_id: str
    query_id: str
    query: str
    condition: str | None = Field(
        default=None, description="The quoted terms every result contains, as they were read. "
                                  "Null: the query had none, so the results are the nearest "
                                  "passages, however far they are.")
    matched: Matched | None = Field(
        default=None, description="How many passages (chunks), in how many documents, meet the "
                                  "condition and the filters; next_cursor pages through "
                                  "them, up to 200. Null without either.")
    ranked_by: Literal["keyword", "meaning"] = Field(
        description="`meaning`: closeness to the unquoted text. `keyword`: how much the quoted "
                    "terms stand out in the passage.")
    notice: str | None = Field(
        default=None, description="Something went differently from what the query asks: tell "
                                  "the user.")
    partitions: AgentPartitions | None = None
    results: list[AgentHit] | list[AgentCompactHit]
    next_cursor: str | None = None


class AgentReadChunk(BaseModel):
    chunk_id: str
    ordinal: int
    text: str
    prefix: str = Field(default="", description="A table's header row, for row chunks.")
    heading_path: list[str] = Field(default_factory=list)
    page: int | None = None
    page_end: int | None = None
    location: str | None = None


class AgentReadResponse(BaseModel):
    kb_id: str
    chunk_id: str
    doc_id: str
    scope: ReadScope
    title: str
    citation: AgentCitation = Field(description="Of the text returned here (`chunks`), from "
                                                "its first page to its last. To cite one "
                                                "passage, use that chunk's own pages.")
    asked_for: Place = Field(description="Where the passage you asked for (`chunk_id`) stands "
                                         "in the document. It may be in another part.")
    attributes: dict[str, Attribute] = Field(default_factory=dict)
    indexed_at: str | None = None
    chunks: list[AgentReadChunk]
    total_chunks: int = Field(description="Chunks in the whole scope, across all parts.")
    truncated: bool = False
    part: int = Field(description="Which part of a long reading this is, from 1: not a page of "
                                  "the document.")
    parts: int
    next_cursor: str | None = None


class AgentError(BaseModel):
    code: str
    message: str
    hint: str
    details: dict[str, str] = Field(default_factory=dict)
