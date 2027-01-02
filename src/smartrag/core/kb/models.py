"""What the kb and source operations return.

The CLI prints these as text or as JSON (`--format json`); later adapters return the
same models, so each operation's result is defined once.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, PrivateAttr

from smartrag.core.kb.lock import LockHolder

KbKind = Literal["local", "remote"]


class KbSummary(BaseModel):
    kb: str
    title: str | None = None
    kind: KbKind | None = None
    status: Literal["ok", "config_error", "locked", "version_mismatch"]
    sources: int | None = None
    error: str | None = None


class KbList(BaseModel):
    home: str
    home_exists: bool
    project: int
    kbs: list[KbSummary]


class ProjectSummary(BaseModel):
    project: int
    kbs: int
    """How many kbs it holds."""


class ProjectList(BaseModel):
    home: str
    home_exists: bool
    projects: list[ProjectSummary]


class EndpointSettings(BaseModel):
    """What a kb may set about its provider beyond the provider and the model. A custom
    endpoint needs `dimensions` and `max_input_tokens`; `base_url` and `dialect` apply only
    to it; `api_key` is a `${VAR}` reference, never the key."""

    base_url: str | None = None
    api_key: str | None = None
    dimensions: int | None = None
    max_input_tokens: int | None = None
    dialect: str | None = None


class ChunkSettings(BaseModel):
    """Chunk sizes a kb sets, in tokens; one left out keeps its current or default value."""

    target_tokens: int | None = None
    max_tokens: int | None = None
    min_tokens: int | None = None


class KbCreated(BaseModel):
    kb: str
    kind: KbKind
    path: str
    config: str
    next_steps: list[str]


class IndexInfo(BaseModel):
    exists: bool
    path: str
    version: str | None = None
    """The version of the package that built it; None for one older than 0.1.0."""
    bytes: int | None = None
    documents: int | None = None
    ok: int | None = None
    skipped: int | None = None
    failed: int | None = None
    chunks: int | None = None
    vector_space: str | None = None
    last_sync_at: str | None = None


class EmbeddingInfo(BaseModel):
    """A local kb's embedding provider and model, and the vector space they give."""

    provider_id: str
    model_profile_id: str
    model_canonical_name: str
    vector_space: str


class KbVerified(BaseModel):
    """One test embedding through a kb's provider and model succeeded."""

    kb: str
    provider_id: str
    model_profile_id: str
    vector_space: str
    url: str
    took_ms: int


class RemoteVerified(BaseModel):
    """The server of a remote kb answered, and offers the kb."""

    kb: str
    endpoint: str
    remote_kb: str
    server_version: str
    description: str
    """The kb's description on the server."""
    took_ms: int


class EnvInfo(BaseModel):
    referenced: list[str]
    missing: list[str]


class RemoteInfo(BaseModel):
    endpoint: str
    kb: str


class KbStatus(BaseModel):
    kb: str
    title: str
    kind: KbKind
    path: str
    description: str
    embedding: EmbeddingInfo | None = None
    remote: RemoteInfo | None = None
    sources: int
    index: IndexInfo | None = None
    lock: LockHolder | None = None
    env: EnvInfo
    warnings: list[str] = Field(default_factory=list)


class KbUpdated(BaseModel):
    kb: str
    changed: list[str] = Field(description="The settings that changed; empty if none did.")
    title: str
    description: str
    hidden_attributes: list[str] = Field(default_factory=list,
                                         description="Attributes agents do not see.")
    notes: list[str] = Field(default_factory=list)


class KbRemoved(BaseModel):
    kb: str
    path: str
    index_deleted: bool
    files_left: str | None = Field(None, description=(
        "The directory of files that could not be deleted yet, normally none. The next "
        "`kb new` or `kb remove` in the project tries again."))


class SourceView(BaseModel):
    id: str
    dialect: str = Field(description="The kind of storage, e.g. local_folder.")
    location: dict[str, str] = Field(description="Where the source is in that storage, in "
                                                 "the dialect's own keys.")
    credentials: dict[str, str] = Field(
        default_factory=dict, description="As stored: references to environment variables, "
                                          "never their values.")
    root: str = Field(description="The location on one line.")
    root_exists: bool = Field(description="Whether the storage can be opened now.")
    include: list[str] = Field(default_factory=list)
    exclude: list[str] = Field(default_factory=list)
    documents: int | None = Field(
        default=None, description="Its documents in the index; None when the kb has no "
                                  "index yet.")


class SourceList(BaseModel):
    kb: str
    sources: list[SourceView]
    builtin_exclude: list[str]


class SourceAdded(BaseModel):
    kb: str
    source: SourceView
    warnings: list[str] = Field(default_factory=list)


class SourceUpdated(BaseModel):
    kb: str
    source: SourceView
    changed: list[str] = Field(description="The settings that changed; empty if none did.")
    warnings: list[str] = Field(default_factory=list)


class SourceRemoved(BaseModel):
    kb: str
    source: str
    root: str = Field(description="The location it had, on one line.")
    documents_removed: int | None = Field(
        default=None, description="None when the kb has no index, or one this version "
                                  "cannot use.")
    note: str | None = None


class AttributesSync(BaseModel):
    """What `sync` (or `reindex`) did with one source's attributes folder."""

    source: str
    folder: str
    status: Literal["applied", "unchanged", "removed", "kept", "none"] = Field(
        description="applied: read and written (a dry run: would be); unchanged: same as "
                    "applied before; removed: the folder is gone, so were the attributes; "
                    "kept: the rows file could not be read, or the listing was incomplete, "
                    "so the attributes applied before stay; none: no folder.")
    rows: int = Field(default=0, description="Rows read and matched to a file.")
    keys: list[str] = Field(default_factory=list, description="The attribute names, as "
                                                                "stored (escaped).")
    added: list[str] = Field(default_factory=list, description="Names new to a source that "
                             "already had attributes: agents see them unless the kb hides them.")
    has_schema: bool = False
    renamed: dict[str, str] = Field(default_factory=dict, description="Names that clash with "
                                    "Smart RAG's own fields, and what they became.")
    untyped: list[str] = Field(default_factory=list, description="Keys the schema does not "
                               "declare (all, without one): read as strings.")
    skipped_lines: int = 0
    dropped_values: int = 0
    documents_without_row: int = 0
    warnings: list[str] = Field(default_factory=list)


class PathError(BaseModel):
    path: str
    error: str


class SourceTestReport(BaseModel):
    """What a sync of this source would see. File contents are not read, except the first
    8 KiB of a file whose extension names no extractor, to tell whether it is text."""

    kb: str
    source: str
    dialect: str
    location: dict[str, str]
    root: str = Field(description="The location on one line.")
    ok: bool
    root_kind: Literal["directory", "file", "missing", "unreadable", "other"]
    files_matched: int = 0
    bytes_matched: int = 0
    supported_files: int = 0
    unsupported_files: int = 0
    too_large_files: int = Field(default=0, description="Supported files over the size "
                                 "limit, which a sync skips.")
    by_extension: dict[str, int] = Field(default_factory=dict)
    excluded: int = Field(default=0, description="Files and folders left out by the "
                          "source's exclude patterns or the built-in excludes. What is "
                          "under an excluded folder is not counted.")
    not_included: int = 0
    symlinks_skipped: int = Field(default=0, description="Symbolic links and other objects "
                                  "that are neither a file nor a folder.")
    errors: list[PathError] = Field(default_factory=list)
    errors_total: int = 0
    sample: list[str] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list)
    took_ms: int = 0
    _unsupported_kinds: set[str] = PrivateAttr(default_factory=set)


class SyncCounts(BaseModel):
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    moved: int = 0
    """Renamed or moved in the storage, with the content unchanged. Only for a storage
    whose objects keep their key; elsewhere such a file is one removed and one added."""
    removed: int = 0
    skipped: int = 0
    failed: int = 0


class SyncIssue(BaseModel):
    source: str
    path: str
    status: Literal["skipped", "failed"]
    reason: str


class SourceSync(BaseModel):
    source: str
    root: str
    files: int = 0
    complete: bool = True
    removed: int = 0
    note: str | None = None


class SyncReport(BaseModel):
    """One sync run. Counts cover this run only: a file skipped in an earlier run and
    unchanged since is `unchanged`, not `skipped` again."""

    kb: str
    operation: Literal["sync", "reindex"] = "sync"
    dry_run: bool
    started_at: str
    finished_at: str | None = None
    took_ms: int = 0
    provider_id: str
    model_profile_id: str
    vector_space: str
    pipeline_version_hash: str
    embedding_parallelism: int = 1
    """The most embedding requests in flight at once during this run."""
    adapt_to_rate_limit: bool = True
    """Rate limits were waited out rather than stopping the run."""
    rate_limit_waits: int = 0
    rate_limit_wait_ms: int = 0
    """Time spent waiting out rate limits, summed over the requests in flight."""
    storage_retries: int = 0
    """Reads tried again because the storage did not answer."""
    sources: list[SourceSync] = Field(default_factory=list)
    attributes: list[AttributesSync] = Field(default_factory=list)
    """Per source, its attributes folder."""
    counts: SyncCounts = Field(default_factory=SyncCounts)
    chunks_written: int = 0
    chunks_embedded: int = 0
    chunks_reused: int = 0
    tokens_estimated: int = 0
    """Smart RAG's estimate of the chunk text in the files processed this run, embedded or
    reused; for a dry run, only what would be embedded."""
    tokens_embedded: int = 0
    """Tokens sent for embedding: the provider's count where its answers gave one, else
    Smart RAG's estimate. Reused vectors cost nothing and are not counted."""
    tokens_embedded_estimated: int = 0
    """The part of `tokens_embedded` that Smart RAG estimated."""
    timings_ms: dict[str, int] = Field(default_factory=dict)
    paused_ms: int = 0
    """Time the run spent paused between documents; `took_ms` leaves it out."""
    issues: list[SyncIssue] = Field(default_factory=list)
    issues_total: int = 0
    interrupted: bool = False
    error: str | None = None
    created_index: bool = False
    """The run created the kb's index: its first sync."""
    reuse_unchanged: bool = False
    """A reindex that took the vectors of unchanged chunk texts from the old index."""
    report_path: str | None = None
