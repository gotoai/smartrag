"""What `kb search` and `kb read` return.

These follow the Web API's search contract (`smartrag.engine.models`) and add what a kb-aware
search needs: the kb, the condition as it was read and how much meets it, what the results
are ranked by, each result's freshness, and page ranges and cell locations in citations.
When `serve` is rebuilt for kbs, it returns these same models.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

RankedBy = Literal["keyword", "meaning"]
Attribute = str | int | float | bool | None
GroupBy = Literal["chunk", "document"]
ReadScope = Literal["chunk", "neighbors", "section", "document"]


Scalar = str | int | float | bool


class AttributeRange(BaseModel):
    """A range over a number or date attribute, both ends included; either may be open."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    start: str | int | float | None = Field(default=None, alias="from")
    end: str | int | float | None = Field(default=None, alias="to")


AttributeCondition = Scalar | list[Scalar] | AttributeRange
"""One value, a list of values (OR), or a range."""


class SearchFilter(BaseModel):
    """Lists mean OR; different fields combine with AND. `attributes` filters on the
    documents' attributes (`smartrag.core.kb.attributes`)."""

    model_config = ConfigDict(extra="forbid")

    source: list[str] = Field(default_factory=list)
    file_type: list[str] = Field(default_factory=list)
    path_prefix: str | None = None
    document: str | None = Field(default=None, description="Text the document's file name or "
                                 "title contains.")
    modified_after: datetime | None = None
    modified_before: datetime | None = None
    attributes: dict[str, AttributeCondition] = Field(default_factory=dict)

    def is_empty(self) -> bool:
        return not (self.source or self.file_type or self.path_prefix or self.document
                    or self.modified_after or self.modified_before or self.attributes)


class KbCitation(BaseModel):
    """Where a passage came from. `path` is relative to the source root; `file_path` is
    the whole location, for opening the file."""

    source_id: str
    path: str
    file_path: str | None = Field(
        default=None, description="The file's full local path. Not given for a source "
                                  "whose documents are not local files.")
    page: int | None = None
    page_end: int | None = None
    location: str | None = Field(default=None,
                                 description="A cell range or slide part, e.g. 見積!B4:E40.")
    heading_path: list[str] = Field(default_factory=list)
    link: str | None = Field(default=None, description="The document's original URL, from its "
                                                     "source's attributes.")


class SearchHit(BaseModel):
    rank: int
    chunk_id: str
    doc_id: str
    partition: Attribute = Field(default=None,
                                 description="The hit's value of `partition_by`, when set.")
    score: float = Field(description="By what `ranked_by` says; higher is better.")
    title: str
    snippet: str
    highlights: list[tuple[int, int]] | None = None
    text: str | None = None
    citation: KbCitation
    indexed_at: str
    metadata: dict[str, str] = Field(default_factory=dict)
    attributes: dict[str, Attribute] = Field(
        default_factory=dict, description="The document's attributes, other than `title` "
                                          "and `link`.")


class CompactHit(BaseModel):
    """A hit cut to what ranking and citing need: no attributes (they are the same for
    every hit of a document), no file path (`read` returns the full citation), the last
    heading only, a short snippet."""

    rank: int
    partition: Attribute = Field(default=None,
                                 description="The hit's value of `partition_by`, when set.")
    score: float = Field(description="By what `ranked_by` says; higher is better.")
    chunk_id: str
    doc_id: str
    title: str
    page: int | None = None
    heading: str | None = Field(default=None, description="The section the passage sits under.")
    snippet: str
    link: str | None = Field(default=None, description="The document's original URL, from its "
                                                     "source's attributes.")


class PartitionValue(BaseModel):
    value: Attribute
    documents: int = Field(description="Documents with this value that meet the condition and "
                                       "the filters.")


class Partitions(BaseModel):
    """How a partitioned search split the documents the filters left."""

    key: str
    top: int = Field(description="Hits each partition contributes at most.")
    count: int = Field(description="Partitions: distinct values of the key among the "
                                   "documents the filters leave.")
    documents_without_key: int = Field(
        description="Documents the filters leave that have no value for the key: left out.")
    values: list[PartitionValue] = Field(
        default_factory=list,
        description="How many documents each value has, most first: at most 50 of the `count` "
                    "values.")
    empty: list[Attribute] = Field(
        default_factory=list,
        description="Values the filter on the key lists that no document left by the "
                    "filters has.")


class Matched(BaseModel):
    """What the condition and the filters leave."""

    chunks: int
    documents: int


class IndexDescription(BaseModel):
    embedding_model: str | None = None
    languages: list[str] = Field(default_factory=list)


class KbSearchResponse(BaseModel):
    kb: str
    query_id: str
    query: str
    condition: str | None = Field(
        default=None, description="The quoted terms every result meets, as they were read; "
                                  "null for a query without any.")
    matched: Matched | None = Field(
        default=None, description="How much meets the condition and the filters; null without "
                                  "either.")
    ranked_by: RankedBy = Field(
        description="`keyword`: BM25 over the quoted terms. `meaning`: cosine similarity to "
                    "the unquoted text. Scores of the two cannot be compared.")
    fallback_reason: str | None = Field(
        default=None, description="Why the unquoted text was not used and the results are "
                                  "ranked by keyword instead; only then set.")
    group_by: GroupBy
    partitions: Partitions | None = None
    compact: bool = False
    results: list[SearchHit | CompactHit]
    page: int
    next_cursor: str | None = None
    index: IndexDescription
    took_ms: int


class ReadChunk(BaseModel):
    chunk_id: str
    ordinal: int
    text: str
    prefix: str = Field(default="", description="A table's header row, for row chunks.")
    heading_path: list[str] = Field(default_factory=list)
    page: int | None = None
    page_end: int | None = None
    location: str | None = None


class Place(BaseModel):
    """Where a passage stands in its document."""

    page: int | None = None
    page_end: int | None = None
    location: str | None = None
    heading_path: list[str] = Field(default_factory=list)


class KbReadResponse(BaseModel):
    """The chunk asked for (`chunk_id`) widened to `scope`, cut into parts (`page` of
    `pages`) at chunk boundaries."""

    kb: str
    chunk_id: str
    doc_id: str
    scope: ReadScope
    title: str
    citation: KbCitation = Field(description="Of `chunks`: from the first one's page to the "
                                             "last one's, and what heading they share.")
    asked_for: Place = Field(description="Where the chunk `chunk_id` stands. It may be on "
                                         "another part of this reading.")
    attributes: dict[str, Attribute] = Field(default_factory=dict)
    indexed_at: str
    chunks: list[ReadChunk]
    total_chunks: int = Field(description="Chunks in the whole scope, across all parts.")
    truncated: bool = Field(default=False,
                            description="A single chunk was longer than max_chars and was cut.")
    page: int = Field(description="The part of this reading, from 1; not a page of the document.")
    pages: int = Field(description="How many parts the reading has.")
    next_cursor: str | None = None
