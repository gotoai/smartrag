"""The operations of Smart RAG: what the interfaces and other packages call.

    from smartrag.core.operations import Home, search_kb, sync_kb

The functions and the types they take and return, gathered from the modules that define
them; no logic of its own. Errors are in `smartrag.core.errors`. Nothing else in
`smartrag.core` imports from here.
"""

from smartrag.core.indexing.reindex import reindex
from smartrag.core.indexing.sync import sync_kb
from smartrag.core.kb.home import Home, list_projects, project_of, resolve_home
from smartrag.core.kb.models import (
    ChunkSettings,
    EndpointSettings,
    IndexInfo,
    KbCreated,
    KbList,
    KbRemoved,
    KbStatus,
    KbUpdated,
    KbVerified,
    ProjectList,
    SourceAdded,
    SourceList,
    SourceRemoved,
    SourceTestReport,
    SourceUpdated,
    SyncReport,
)
from smartrag.core.kb.runs import RunPage, RunRow, list_runs
from smartrag.core.kb.sources import (
    add_source,
    list_sources,
    remove_source,
    test_source,
    update_source,
)
from smartrag.core.search.describe import KbDescribed, describe_kb
from smartrag.core.search.models import (
    AttributeCondition,
    AttributeRange,
    CompactHit,
    KbCitation,
    KbReadResponse,
    KbSearchResponse,
    ReadChunk,
    SearchFilter,
    SearchHit,
    SideRanks,
)
from smartrag.core.search.query import search_kb
from smartrag.core.search.read import read_chunk
from smartrag.core.util.embedding.catalog import ProviderList, provider_list

__all__ = [
    "AttributeCondition",
    "AttributeRange",
    "ChunkSettings",
    "CompactHit",
    "EndpointSettings",
    "Home",
    "IndexInfo",
    "KbCitation",
    "KbCreated",
    "KbDescribed",
    "KbList",
    "KbReadResponse",
    "KbRemoved",
    "KbSearchResponse",
    "KbStatus",
    "KbUpdated",
    "KbVerified",
    "ProjectList",
    "ProviderList",
    "ReadChunk",
    "RunPage",
    "RunRow",
    "SearchFilter",
    "SearchHit",
    "SideRanks",
    "SourceAdded",
    "SourceList",
    "SourceRemoved",
    "SourceTestReport",
    "SourceUpdated",
    "SyncReport",
    "add_source",
    "describe_kb",
    "list_projects",
    "list_runs",
    "list_sources",
    "project_of",
    "provider_list",
    "read_chunk",
    "reindex",
    "remove_source",
    "resolve_home",
    "search_kb",
    "sync_kb",
    "test_source",
    "update_source",
]
