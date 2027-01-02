"""`smartrag run`: one command, non-interactive, then exit.

    smartrag run [--home DIR] [--format text|json] <subject> <verb> --kb ID [options]

Every verb maps to one of `smartrag.core.operations`; this module only
parses options and renders the result. `--kb` is required wherever a command acts on a
kb, with no default even when only one exists.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

import typer

from smartrag.core.errors import NotFound, SmartRAGError
from smartrag.core.kb.config import CONFIG_FILE, DEFAULT_MODEL, DEFAULT_PROVIDER
from smartrag.core.kb.connect import location_text
from smartrag.core.kb.sources import storage_settings
from smartrag.core.operations import (
    ChunkSettings,
    CompactHit,
    EndpointSettings,
    Home,
    KbCreated,
    KbList,
    KbReadResponse,
    KbRemoved,
    KbSearchResponse,
    KbStatus,
    KbUpdated,
    KbVerified,
    ProjectList,
    ProviderList,
    RemoteVerified,
    SearchFilter,
    SourceAdded,
    SourceList,
    SourceRemoved,
    SourceTestReport,
    SourceUpdated,
    SyncReport,
    add_source,
    list_projects,
    list_sources,
    provider_list,
    read_chunk,
    reindex,
    remove_source,
    resolve_home,
    search_kb,
    sync_kb,
    test_source,
    update_source,
)
from smartrag.core.search.filters import attr_options
from smartrag.core.util.chunking import CHUNK_TOKENS_HIGH, CHUNK_TOKENS_LOW
from smartrag.core.util.embedding.settings import MAX_EMBEDDING_PARALLELISM
from smartrag.core.util.refs import ENV_REF
from smartrag.core.util.storage import dialect_names, get_dialect
from smartrag.interfaces.cli.envoption import load_env_option
from smartrag.interfaces.cli.output import (
    OutputFormat,
    RunState,
    TrueFalse,
    bullets,
    confirm,
    emit_error,
    human_bytes,
    invoke,
    table,
)
from smartrag.interfaces.cli.parent import stop_when_stdin_closes
from smartrag.interfaces.cli.progress import ProgressBar, progress_lines

run_app = typer.Typer(help="Run one command and exit (non-interactive).",
                      no_args_is_help=True, add_completion=False)
project_app = typer.Typer(help="Projects: the numbered groups the kbs are in.",
                          no_args_is_help=True)
kb_app = typer.Typer(help="Knowledge bases: list, create, inspect, remove.",
                     no_args_is_help=True)
source_app = typer.Typer(help="A kb's sources: the places in a storage that `sync` follows.",
                         no_args_is_help=True)
provider_app = typer.Typer(help="Embedding providers and their models (the catalog).",
                           no_args_is_help=True)
run_app.add_typer(project_app, name="project")
run_app.add_typer(kb_app, name="kb")
run_app.add_typer(source_app, name="source")
run_app.add_typer(provider_app, name="provider")


@run_app.callback()
def run_options(
    ctx: typer.Context,
    home: Path = typer.Option(None, "--home", help="Folder holding all projects and kbs.",
                                show_default="$SMARTRAG_HOME or ~/.smartrag"),
    project: int = typer.Option(0, "--project", min=0, metavar="N",
                                help="The project the kbs belong to: a non-negative integer."),
    output: OutputFormat = typer.Option(OutputFormat.text, "--format",
                                        help="text for people, json for programs."),
    env_file: Path = typer.Option(None, "--env", metavar="FILE",
                                  help="Read environment variables from this file first; variables already set win."),
) -> None:
    load_env_option(env_file)
    ctx.obj = RunState(home=Home(resolve_home(home), project), format=output)


def _state(ctx: typer.Context) -> RunState:
    state = ctx.find_object(RunState)
    assert state is not None
    return state


class EmbeddingDialect(str, Enum):
    """`embedding.dialect`, but for `openai_prefix`, whose templates config.yaml holds."""

    openai_plain = "openai_plain"
    openai_input_type = "openai_input_type"


# --- project -------------------------------------------------------------------------


@project_app.command("list")
def project_list(ctx: typer.Context) -> None:
    """List every project of the home, whatever --project says."""
    state = _state(ctx)
    invoke(state, lambda: list_projects(state.home.root), _render_project_list)


# --- kb ------------------------------------------------------------------------------


@kb_app.command("list")
def kb_list(ctx: typer.Context) -> None:
    """List the kbs of the project."""
    state = _state(ctx)
    invoke(state, state.home.list, _render_kb_list)


@kb_app.command("new")
def kb_new(
    ctx: typer.Context,
    kb: str = typer.Option(..., "--kb", help="Id of the new kb: lowercase letters, digits, "
                                             "'-', '_'. Also its folder name."),
    title: str = typer.Option(None, "--title", help="Display name.", show_default="the id"),
    description: str = typer.Option("", "--description",
                                    help="What the kb contains; agents choose kbs by it."),
    provider: str = typer.Option(DEFAULT_PROVIDER, "--provider",
                                 help="Embedding provider (local kb); see `provider list`."),
    model: str = typer.Option(DEFAULT_MODEL, "--model",
                              help="The provider's model profile id (local kb); for custom, "
                                   "the model name the endpoint takes."),
    base_url: str = typer.Option(None, "--base-url",
                                 help="custom: the endpoint's URL, or a ${VAR} reference.",
                                 show_default="${SMARTRAG_EMBED_BASE_URL}"),
    api_key_env: str = typer.Option(None, "--api-key-env",
                                    help="The environment variable holding the provider's key "
                                         "(the name, not the key).",
                                    show_default="the provider's usual variable"),
    dimensions: int = typer.Option(None, "--dimensions", min=1,
                                   help="Vector size: shorter vectors for a model that allows "
                                        "them; required for custom."),
    max_input_tokens: int = typer.Option(None, "--max-input-tokens", min=1,
                                         help="custom, required: the model's input limit in "
                                              "tokens."),
    embedding_dialect: EmbeddingDialect = typer.Option(
        None, "--embedding-dialect",
        help="custom: how the endpoint tells queries from documents. openai_plain: it does "
             "not; openai_input_type: by an input_type field, as OumiGo does.",
        show_default="openai_plain"),
    chunk_target: int = typer.Option(None, "--chunk-target-tokens", min=CHUNK_TOKENS_LOW,
                                     max=CHUNK_TOKENS_HIGH,
                                     help="Chunk size aimed at, in tokens.", show_default="500"),
    chunk_max: int = typer.Option(None, "--chunk-max-tokens", min=CHUNK_TOKENS_LOW,
                                  max=CHUNK_TOKENS_HIGH,
                                  help="Largest chunk, not less than the target; with its "
                                       "heading path it must fit the model.",
                                  show_default="768"),
    chunk_min: int = typer.Option(None, "--chunk-min-tokens", min=CHUNK_TOKENS_LOW,
                                  max=CHUNK_TOKENS_HIGH,
                                  help="Smallest chunk, not greater than the target.",
                                  show_default="80"),
    remote: str = typer.Option(None, "--remote",
                               help="Make a remote kb: the https:// MCP address of its "
                                    "project, such as https://HOST/v1/projects/3/mcp."),
    remote_kb: str = typer.Option(None, "--remote-kb",
                                  help="The kb's id on the remote server.",
                                  show_default="the --kb id"),
    token_env: str = typer.Option(None, "--token-env",
                                  help="Environment variable holding your token for --remote, if its "
                                       "server needs one."),
) -> None:
    """Create a kb: its folder and config.yaml."""
    state = _state(ctx)
    endpoint = _endpoint(base_url, api_key_env, dimensions, max_input_tokens,
                         embedding_dialect)
    chunk = _chunk(chunk_target, chunk_max, chunk_min)
    invoke(state, lambda: state.home.new(kb, title=title, description=description,
                                         provider_id=provider, model_profile_id=model,
                                         endpoint=endpoint, chunk=chunk, remote=remote,
                                         remote_kb=remote_kb, token_env=token_env),
           _render_kb_created)


def _chunk(target: int | None, largest: int | None,
           smallest: int | None) -> ChunkSettings | None:
    settings = ChunkSettings(target_tokens=target, max_tokens=largest, min_tokens=smallest)
    return settings if settings.model_dump(exclude_none=True) else None


def _endpoint(base_url: str | None, api_key_env: str | None, dimensions: int | None,
              max_input_tokens: int | None,
              dialect: EmbeddingDialect | None) -> EndpointSettings | None:
    if api_key_env is not None and not ENV_REF.match(f"${{{api_key_env}}}"):
        raise typer.BadParameter("give the variable's name, e.g. MY_EMBED_KEY",
                                 param_hint="--api-key-env")
    settings = EndpointSettings(base_url=base_url,
                                api_key=f"${{{api_key_env}}}" if api_key_env else None,
                                dimensions=dimensions, max_input_tokens=max_input_tokens,
                                dialect=dialect.value if dialect else None)
    return settings if settings.model_dump(exclude_none=True) else None


@kb_app.command("set")
def kb_set(
    ctx: typer.Context,
    kb: str = typer.Option(..., "--kb", help="The kb's id."),
    title: str = typer.Option(None, "--title", help="The display name; not empty."),
    description: str = typer.Option(None, "--description",
                                    help="What the kb contains, and what it does not; at most "
                                         "300 characters. Agents choose a kb by it, and do not "
                                         "see a kb without one."),
    hide_attribute: list[str] = typer.Option(
        None, "--hide-attribute", metavar="NAME",
        help="Do not show agents this attribute, nor let them filter on it: file_path, "
             "file_type, indexed_at, link, or any other that `kb describe` lists; repeatable."),
    show_attribute: list[str] = typer.Option(None, "--show-attribute", metavar="NAME",
                                             help="Show agents this attribute again; repeatable."),
    provider: str = typer.Option(None, "--provider",
                                 help="Another embedding provider; only before the first sync."),
    model: str = typer.Option(None, "--model",
                              help="Another model; only before the first sync."),
    base_url: str = typer.Option(None, "--base-url",
                                 help="custom: the endpoint's URL, or a ${VAR} reference."),
    api_key_env: str = typer.Option(None, "--api-key-env",
                                    help="The environment variable holding the provider's key "
                                         "(the name, not the key)."),
    dimensions: int = typer.Option(None, "--dimensions", min=1,
                                   help="Vector size: shorter vectors for a model that allows "
                                        "them; required for custom."),
    max_input_tokens: int = typer.Option(None, "--max-input-tokens", min=1,
                                         help="custom, required: the model's input limit in "
                                              "tokens."),
    embedding_dialect: EmbeddingDialect = typer.Option(
        None, "--embedding-dialect",
        help="custom: how the endpoint tells queries from documents. openai_plain: it does "
             "not; openai_input_type: by an input_type field, as OumiGo does."),
    chunk_target: int = typer.Option(None, "--chunk-target-tokens", min=CHUNK_TOKENS_LOW,
                                     max=CHUNK_TOKENS_HIGH,
                                     help="Chunk size aimed at, in tokens."),
    chunk_max: int = typer.Option(None, "--chunk-max-tokens", min=CHUNK_TOKENS_LOW,
                                  max=CHUNK_TOKENS_HIGH,
                                  help="Largest chunk, not less than the target; with its "
                                       "heading path it must fit the model."),
    chunk_min: int = typer.Option(None, "--chunk-min-tokens", min=CHUNK_TOKENS_LOW,
                                  max=CHUNK_TOKENS_HIGH,
                                  help="Smallest chunk, not greater than the target."),
) -> None:
    """Change a kb's title, description or hidden attributes, or its provider, model and chunk sizes until its
    first sync, in config.yaml, keeping your comments and formatting. An option left out
    keeps its value; with another provider, the endpoint options start from that provider's
    defaults."""
    state = _state(ctx)
    endpoint = _endpoint(base_url, api_key_env, dimensions, max_input_tokens,
                         embedding_dialect)
    chunk = _chunk(chunk_target, chunk_max, chunk_min)
    embedding = (provider is not None or model is not None or endpoint is not None
                 or chunk is not None)
    basics = (title is not None or description is not None or bool(hide_attribute)
              or bool(show_attribute))
    if not basics and not embedding:
        raise typer.BadParameter("nothing to set: give --title, --description, "
                                 "--hide-attribute, --show-attribute, or --provider, "
                                 "--model, the endpoint options and the chunk sizes",
                                 param_hint="--description")

    def apply() -> KbUpdated:
        results = []
        if basics:
            results.append(state.home.set(kb, title=title, description=description,
                                          hide=hide_attribute or (), show=show_attribute or ()))
        if embedding:
            results.append(state.home.set_embedding(kb, provider_id=provider,
                                                    model_profile_id=model, endpoint=endpoint,
                                                    chunk=chunk))
        return KbUpdated(kb=kb, changed=[c for r in results for c in r.changed],
                         title=results[-1].title, description=results[-1].description,
                         hidden_attributes=state.home.load(kb).agent.hidden_attributes,
                         notes=[n for r in results for n in r.notes])

    invoke(state, apply, _render_kb_updated)


@kb_app.command("verify")
def kb_verify(ctx: typer.Context, kb: str = typer.Option(..., "--kb", help="The kb's id.")) -> None:
    """Check a kb's embedding provider with one short test embedding: the URL, the key,
    the model and the vector size. Sends a few tokens to the provider. For a remote kb, call
    its server instead: the address, the token, the version and the kb's id."""
    state = _state(ctx)
    invoke(state, lambda: state.home.verify(kb), _render_kb_verified)


@kb_app.command("status")
def kb_status(ctx: typer.Context, kb: str = typer.Option(..., "--kb", help="The kb's id.")) -> None:
    """Show a kb's settings, sources, index and warnings. Makes no network calls."""
    state = _state(ctx)
    invoke(state, lambda: state.home.status(kb), _render_kb_status)


@kb_app.command("describe")
def kb_describe(ctx: typer.Context,
                kb: str = typer.Option(..., "--kb", help="The kb's id.")) -> None:
    """Show what a kb holds: its basics, and per source its documents and the attributes the
    last sync applied, with what each means. Makes no network calls."""
    from smartrag.core.operations import describe_kb

    state = _state(ctx)
    invoke(state, lambda: describe_kb(state.home, kb), _render_kb_described)


@kb_app.command("remove")
def kb_remove(
    ctx: typer.Context,
    kb: str = typer.Option(..., "--kb", help="The kb's id."),
    yes: bool = typer.Option(False, "--yes", help="Do not ask for confirmation."),
) -> None:
    """Delete a kb: its config and index. The files of its sources are untouched."""
    state = _state(ctx)

    def action() -> KbRemoved:
        kb_dir = state.home.kb_dir(kb)
        if not (kb_dir / CONFIG_FILE).is_file():
            raise state.home.no_such_kb(kb)
        confirm(state, yes, f"Delete kb {kb!r} at {kb_dir}, including its index? "
                            "The files of its sources are not touched.")
        return state.home.remove(kb)

    invoke(state, action, _render_kb_removed)


@kb_app.command("sync")
def kb_sync(
    ctx: typer.Context,
    kb: str = typer.Option(..., "--kb", help="The kb's id."),
    source: str = typer.Option(None, "--source",
                               help="Sync only this source.", show_default="all"),
    dry_run: bool = typer.Option(False, "--dry-run",
                                 help="List, extract and chunk; embed and write nothing."),
    exit_with_parent: TrueFalse = typer.Option(
        TrueFalse.false, "--exit-with-parent", case_sensitive=False,
        help="true: stop cleanly when stdin closes, which is how a parent app (for example Kari) says "
             "it has gone."),
    refresh: float = typer.Option(1.0, "--refresh", min=0.1, metavar="SECONDS",
                                  help="How often the progress bar is redrawn."),
    embedding_parallelism: int = typer.Option(
        None, "--embedding-parallelism", min=1, max=MAX_EMBEDDING_PARALLELISM, metavar="N",
        help="Embedding requests in flight at once, each in a worker process; raise it for "
             "a remote endpoint.",
        show_default="$SMARTRAG_EMBEDDING_PARALLELISM, else the kb's embedding.parallelism"),
    adapt_to_rate_limit: TrueFalse = typer.Option(
        TrueFalse.true, "--adapt-to-rate-limit", case_sensitive=False,
        help="true: wait out the provider's rate limits (429, or 503 while a model starts): "
             "back off, honour Retry-After, split requests too big for a per-minute limit, "
             "keep fewer in flight. false: stop at the first one."),
) -> None:
    """Bring the kb's index in line with its sources: only what is new, changed or
    deleted since the last sync is processed.

    Exit codes: 0 done; 1 failed, or a source could not be read (the others are synced);
    3 done, but some files were skipped or failed; 130 interrupted. Running it again resumes where an interrupted sync stopped."""
    state = _state(ctx)
    if exit_with_parent:
        stop_when_stdin_closes()
    try:
        with _progress(state, refresh) as progress:
            report = sync_kb(state.home, kb, source=source, dry_run=dry_run,
                             progress=progress, embedding_parallelism=embedding_parallelism,
                             adapt_to_rate_limit=bool(adapt_to_rate_limit))
    except SmartRAGError as err:
        emit_error(state.format, err)
        raise typer.Exit(1) from None
    _print_report(state, report, _render_sync)
    raise typer.Exit(_sync_exit_code(report))


def _progress(state: RunState,
              refresh: float = 1.0) -> AbstractContextManager[Callable[[dict[str, object]], None]]:
    """JSON lines for programs; a progress bar on a terminal; else a line per document."""
    if state.format is OutputFormat.json:
        return nullcontext(lambda event: typer.echo(json.dumps(event, ensure_ascii=False)))
    if sys.stderr.isatty():
        return ProgressBar(refresh)
    return nullcontext(progress_lines)


def _print_report(state: RunState, report: SyncReport,
                  render: Callable[[Any], str]) -> None:
    if state.format is OutputFormat.json:
        typer.echo(report.model_dump_json())  # one line: the last line of the output
    else:
        typer.echo(render(report))


@kb_app.command("reindex")
def kb_reindex(
    ctx: typer.Context,
    kb: str = typer.Option(..., "--kb", help="The kb's id."),
    reuse_unchanged: TrueFalse = typer.Option(
        TrueFalse.false, "--reuse-unchanged", case_sensitive=False,
        help="true: a chunk whose text is the same as in the old index keeps its vector, and "
             "only the others are embedded. false: every chunk is embedded again."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Report the work; change nothing."),
    yes: bool = typer.Option(False, "--yes", help="Do not ask for confirmation."),
    exit_with_parent: TrueFalse = typer.Option(TrueFalse.false, "--exit-with-parent",
                                               case_sensitive=False,
                                               help="true: stop cleanly when stdin closes."),
    embedding_parallelism: int = typer.Option(
        None, "--embedding-parallelism", min=1, max=MAX_EMBEDDING_PARALLELISM, metavar="N",
        help="Embedding requests in flight at once, each in a worker process; raise it for "
             "a remote endpoint.",
        show_default="$SMARTRAG_EMBEDDING_PARALLELISM, else the kb's embedding.parallelism"),
    adapt_to_rate_limit: TrueFalse = typer.Option(
        TrueFalse.true, "--adapt-to-rate-limit", case_sensitive=False,
        help="true: wait out the provider's rate limits (429, or 503 while a model starts): "
             "back off, honour Retry-After, split requests too big for a per-minute limit, "
             "keep fewer in flight. false: stop at the first one."),
) -> None:
    """Build the index again from every file of the kb's sources, beside the live one, and
    swap it in when it is complete. Also how a kb changes its embedding model or its chunk
    sizes. A stopped reindex keeps the old index and starts from the beginning next time.

    Exit codes as `kb sync`."""
    state = _state(ctx)
    if exit_with_parent:
        stop_when_stdin_closes()
    try:
        if not dry_run:
            cost = ("only chunks whose text changed are embedded" if reuse_unchanged else
                    "every chunk embedded again, at the full embedding cost")
            confirm(state, yes, f"Reindex kb {kb!r}? Every file is read again and {cost}. "
                                "Search keeps working meanwhile. If the run is stopped, its "
                                "work is lost and the old index stays.")
        with _progress(state) as progress:
            report = reindex(state.home, kb, reuse_unchanged=bool(reuse_unchanged),
                             dry_run=dry_run, progress=progress,
                             embedding_parallelism=embedding_parallelism,
                             adapt_to_rate_limit=bool(adapt_to_rate_limit))
    except SmartRAGError as err:
        emit_error(state.format, err)
        raise typer.Exit(1) from None
    _print_report(state, report, _render_sync)
    raise typer.Exit(_sync_exit_code(report))


def _sync_exit_code(report: SyncReport) -> int:
    if report.interrupted:
        return 130
    if report.error:
        return 1
    if report.counts.skipped or report.counts.failed:
        return 3
    return 0


class GroupByOption(str, Enum):
    chunk = "chunk"
    document = "document"


class IncludeOption(str, Enum):
    highlights = "highlights"
    text = "text"


class ScopeOption(str, Enum):
    chunk = "chunk"
    neighbors = "neighbors"
    section = "section"
    document = "document"


_DATE_FORMATS = ["%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"]


@kb_app.command("search")
def kb_search(
    ctx: typer.Context,
    query: str = typer.Argument(..., help="What to look for. \"In double quotes\": an exact "
                                          "term every result contains; AND, OR and ( ) "
                                          "combine such terms. Without quotes: a meaning, "
                                          "which ranks the results."),
    kb: str = typer.Option(..., "--kb", help="The kb's id."),
    limit: int = typer.Option(10, "-k", "--limit", min=1, max=100,
                              help="Results per page: up to 50, or 100 compact."),
    page: int = typer.Option(None, "--page", min=1, help="Page number (for people)."),
    cursor: str = typer.Option(None, "--cursor",
                               help="The next_cursor of a previous JSON result (for programs)."),
    group_by: GroupByOption = typer.Option(GroupByOption.chunk, "--group-by",
                                           help="chunk: passages; document: one per file."),
    max_per_doc: int = typer.Option(3, "--max-per-doc", min=1, max=50,
                                    help="This many chunks of each document come first, its "
                                         "others after those of all documents."),
    source: list[str] = typer.Option(None, "--source", help="Only this source. Repeatable."),
    file_type: list[str] = typer.Option(None, "--type",
                                        help="Only this file type, e.g. pdf. Repeatable."),
    path: str = typer.Option(None, "--path", help="Only files whose path inside their source starts with "
                                                        "this; end it with / for a folder."),
    document: str = typer.Option(None, "--document",
                                 help="Only documents whose file name or title contains this."),
    modified_after: datetime = typer.Option(None, "--modified-after", formats=_DATE_FORMATS,
                                            help="Files modified on or after this date."),
    modified_before: datetime = typer.Option(None, "--modified-before", formats=_DATE_FORMATS,
                                             help="Files modified before this date."),
    attr: list[str] = typer.Option(None, "--attr",
                                   help="Only documents with this attribute: "
                                        "KEY=VALUE, or KEY=FROM..TO for a number or date "
                                        "(both ends included). Repeating a key means OR."),
    include: list[IncludeOption] = typer.Option(None, "--include",
                                                help="Extra fields: highlights, text. "
                                                     "Repeatable."),
    snippet_chars: int = typer.Option(None, "--snippet-chars", min=50, max=2000,
                                      help="Snippet length: 300, or 120 compact."),
    partition_by: str = typer.Option(None, "--partition-by",
                                     help="Split the documents by this attribute, or "
                                          "`source`, and take each value's best hits."),
    top: int = typer.Option(1, "--top", min=1, max=10,
                            help="With --partition-by: hits per partition."),
    compact: TrueFalse = typer.Option(None, "--compact", case_sensitive=False,
                                      help="Short hits: no attributes, no path, last heading. "
                                           "Default: true with --partition-by, else false."),
) -> None:
    """Search the kb for evidence: ranked chunks with snippets and citations. An empty
    result list is a success (exit 0)."""
    state = _state(ctx)
    if page is not None and cursor:
        raise typer.BadParameter("give --page or --cursor, not both", param_hint="--page")

    def run() -> KbSearchResponse:
        filters = SearchFilter(source=source or [], file_type=file_type or [],
                               path_prefix=path, document=document,
                               modified_after=modified_after,
                               modified_before=modified_before,
                               attributes=attr_options(state.home, kb, attr or []))
        return search_kb(
            state.home, kb, query, limit=limit, page=page, cursor=cursor,
            group_by=group_by.value, max_per_doc=max_per_doc,
            filters=filters,
            include=[i.value for i in include or []], snippet_chars=snippet_chars,
            partition_by=partition_by, top=top,
            compact=None if compact is None else bool(compact))

    invoke(state, run, _render_search)


@kb_app.command("read")
def kb_read(
    ctx: typer.Context,
    kb: str = typer.Option(..., "--kb", help="The kb's id."),
    chunk: str = typer.Option(..., "--chunk", help="A chunk_id from a search result."),
    scope: ScopeOption = typer.Option(ScopeOption.chunk, "--scope",
                                      help="chunk, neighbors, section or document."),
    window: int = typer.Option(1, "--window", min=0, max=20,
                               help="For --scope neighbors: chunks on each side."),
    max_chars: int = typer.Option(4000, "--max-chars", min=200, max=100_000,
                                  help="Characters per page; pages break between chunks."),
    page: int = typer.Option(None, "--page", min=1, help="Page number (for people)."),
    cursor: str = typer.Option(None, "--cursor",
                               help="The next_cursor of a previous JSON result (for programs)."),
) -> None:
    """Read a chunk, widened to its neighbours, its section or its whole document."""
    state = _state(ctx)
    if page is not None and cursor:
        raise typer.BadParameter("give --page or --cursor, not both", param_hint="--page")
    invoke(state, lambda: read_chunk(state.home, kb, chunk, scope=scope.value, window=window,
                                     max_chars=max_chars, page=page, cursor=cursor),
           _render_read)


# --- source --------------------------------------------------------------------------


@source_app.command("list")
def source_list(ctx: typer.Context,
                kb: str = typer.Option(..., "--kb", help="The kb's id.")) -> None:
    """List a kb's sources."""
    state = _state(ctx)
    invoke(state, lambda: list_sources(state.home, kb), _render_source_list)


def _json_object(text: str | None, option: str, dialect: str | None) -> dict[str, str] | None:
    """The value of `--location` or `--credentials`: one JSON object with text values."""
    if text is None:
        return None
    try:
        value = json.loads(text)
    except ValueError:
        value = None
    if not isinstance(value, dict) or not all(isinstance(v, str) for v in value.values()):
        keys = ""
        if dialect in dialect_names():
            block = getattr(get_dialect(dialect), option.lstrip("-"))
            keys = f"; {dialect} takes {', '.join(s.name for s in block) or 'none'}"
        raise typer.BadParameter(
            f"give one JSON object with text values, such as '{{\"key\": \"value\"}}'{keys}",
            param_hint=option)
    return value


def _storage_options(path: str | None, dialect: str | None, location: str | None,
                     credentials: str | None) -> tuple[dict[str, str] | None,
                                                       dict[str, str] | None]:
    """The parsed `--location` and `--credentials`, refused here when the dialect does not
    accept them, so that a wrong command line exits 2."""
    where = _json_object(location, "--location", dialect)
    signing = _json_object(credentials, "--credentials", dialect)
    try:
        storage_settings(path, dialect, where, signing)
    except SmartRAGError as err:
        raise typer.BadParameter(err.message) from None
    return where, signing


@source_app.command("add")
def source_add(
    ctx: typer.Context,
    path: str = typer.Argument(None, metavar="PATH",
                               help="A local folder or file: a path or a file:// URI. The "
                                    "short form of --dialect local_folder --location "
                                    "'{\"path\": PATH}'."),
    kb: str = typer.Option(..., "--kb", help="The kb's id."),
    source: str = typer.Option(..., "--source", help="Id for the new source."),
    dialect: str = typer.Option(None, "--dialect",
                                help=f"The kind of storage: {', '.join(dialect_names())}."),
    location: str = typer.Option(None, "--location", metavar="JSON",
                                 help="Where the source is in that storage: one JSON object "
                                      "with the dialect's keys."),
    credentials: str = typer.Option(None, "--credentials", metavar="JSON",
                                    help="What the dialect needs to sign in: one JSON object. "
                                         "A secret is written as ${VAR}, in single quotes."),
    include: list[str] = typer.Option(None, "--include",
                                      help="Only files this pattern matches, written as in a "
                                           ".gitignore file, e.g. '*.pdf'. Repeatable."),
    exclude: list[str] = typer.Option(None, "--exclude",
                                      help="Leave out what this pattern matches, written as "
                                           "in a .gitignore file, e.g. 'drafts/'. "
                                           "Repeatable."),
    allow_missing: TrueFalse = typer.Option(TrueFalse.false, "--allow-missing",
                                            case_sensitive=False,
                                            help="true: do not open the storage to check it "
                                                 "(e.g. a share that is not mounted)."),
) -> None:
    """Register a place that `sync` will follow, with its subfolders. Nothing is copied."""
    state = _state(ctx)
    where, signing = _storage_options(path, dialect, location, credentials)
    invoke(state, lambda: add_source(state.home, kb, source, path, dialect=dialect,
                                     location=where, credentials=signing,
                                     include=include or [], exclude=exclude or [],
                                     allow_missing=bool(allow_missing)),
           _render_source_added)


@source_app.command("set")
def source_set(
    ctx: typer.Context,
    kb: str = typer.Option(..., "--kb", help="The kb's id."),
    source: str = typer.Option(..., "--source", help="The source's id."),
    include: list[str] = typer.Option(None, "--include",
                                      help="Replace the include patterns. Repeatable; "
                                           "--include= (empty) clears them."),
    exclude: list[str] = typer.Option(None, "--exclude",
                                      help="Replace the exclude patterns. Repeatable; "
                                           "--exclude= (empty) clears them."),
    location: str = typer.Option(None, "--location", metavar="JSON",
                                 help="Replace the location: one JSON object with the "
                                      "dialect's keys."),
    credentials: str = typer.Option(None, "--credentials", metavar="JSON",
                                    help="Replace the credentials: one JSON object. A secret "
                                         "is written as ${VAR}, in single quotes."),
) -> None:
    """Change a source's settings, each as a whole; what is not given stays. The next sync
    adds the files that are now listed and removes the documents of those that no longer
    are."""
    state = _state(ctx)
    if include is None and exclude is None and location is None and credentials is None:
        raise typer.BadParameter("nothing to set: give --include, --exclude, --location or "
                                 "--credentials", param_hint="--include")
    where = _json_object(location, "--location", None)
    signing = _json_object(credentials, "--credentials", None)
    invoke(state, lambda: update_source(
        state.home, kb, source,
        include=None if include is None else [p for p in include if p],
        exclude=None if exclude is None else [p for p in exclude if p],
        location=where, credentials=signing), _render_source_updated)


@source_app.command("remove")
def source_remove(
    ctx: typer.Context,
    kb: str = typer.Option(..., "--kb", help="The kb's id."),
    source: str = typer.Option(..., "--source", help="The source's id."),
    yes: bool = typer.Option(False, "--yes", help="Do not ask for confirmation."),
) -> None:
    """Unregister a source and remove its documents from the index."""
    state = _state(ctx)

    def action() -> SourceRemoved:
        listed = list_sources(state.home, kb)
        match = next((s for s in listed.sources if s.id == source), None)
        if match is None:
            raise NotFound(f"kb {kb!r} has no source {source!r}", {"kb": kb, "source": source})
        confirm(state, yes, f"Remove source {source!r} ({match.root}) from kb {kb!r}, "
                            "with its documents in the index? Its files are not touched.")
        return remove_source(state.home, kb, source)

    invoke(state, action, _render_source_removed)


@source_app.command("test")
def source_test(
    ctx: typer.Context,
    kb: str = typer.Option(..., "--kb", help="The kb's id."),
    source: str = typer.Option(..., "--source", help="The source's id."),
    sample: int = typer.Option(10, "--sample", min=0, max=1000,
                               help="How many matching paths to list."),
) -> None:
    """Show which files a sync of this source would read. Changes nothing."""
    state = _state(ctx)
    invoke(state, lambda: test_source(state.home, kb, source, sample=sample),
           _render_source_test, failed=lambda report: not report.ok)


# --- provider ----------------------------------------------------------------------


@provider_app.command("list")
def provider_list_command(ctx: typer.Context) -> None:
    """List the embedding providers and models a kb can use. Makes no network calls."""
    state = _state(ctx)
    invoke(state, provider_list, _render_provider_list)


# --- text rendering ------------------------------------------------------------------


def _render_provider_list(result: ProviderList) -> str:
    blocks = []
    for p in result.providers:
        url = p.base_url or f"${{{p.base_url_env}}}"
        key = f"${{{p.api_key_env}}}" if p.api_key_env else "-"
        head = f"{p.provider_id}  {p.title}\n  url {url}\n  key {key}\n  {p.data_terms}"
        rows = [[m.model_profile_id, m.model_canonical_name, m.dimensions,
                 m.max_input_tokens, m.marking_id,
                 f"${m.price_per_mtok_usd:.2f}" if m.price_per_mtok_usd is not None
                 else None]
                for m in p.models]
        models = ("\n" + "\n".join("  " + line for line in table(
            ["MODEL", "CANONICAL NAME", "DIMS", "MAX TOKENS", "MARKING", "PER 1M"],
            rows).splitlines())) if rows else "\n  (the kb's config states the model)"
        blocks.append(head + models)
    return "\n\n".join(blocks)


def _render_kb_verified(result: KbVerified | RemoteVerified) -> str:
    if isinstance(result, RemoteVerified):
        return (f"kb {result.kb!r}: smartrag {result.server_version} answered in "
                f"{result.took_ms} ms and offers kb {result.remote_kb!r}\n"
                f"url   {result.endpoint}\nabout {result.description or '(no description)'}")
    return (f"kb {result.kb!r}: {result.provider_id} / {result.model_profile_id} answered "
            f"in {result.took_ms} ms\nspace {result.vector_space}\nurl   {result.url}")


def _render_project_list(result: ProjectList) -> str:
    if not result.projects:
        where = result.home if result.home_exists else f"{result.home} (does not exist yet)"
        return f"No projects in {where}."
    return f"home: {result.home}\n\n" + table(
        ["PROJECT", "KBS"], [[item.project, item.kbs] for item in result.projects])


def _render_kb_list(result: KbList) -> str:
    where = result.home if result.home_exists else f"{result.home} (does not exist yet)"
    if not result.kbs:
        return (f"No kbs in project {result.project} of {where}.\n"
                "Create one: smartrag run kb new --kb <id>")
    rows = []
    for item in result.kbs:
        status = item.status if item.error is None else f"{item.status}: {item.error}"
        rows.append([item.kb, item.title, item.kind, item.sources, status])
    return f"home: {result.home}\nproject: {result.project}\n\n" + table(["KB", "TITLE", "KIND", "SOURCES", "STATUS"], rows)


def _render_kb_created(result: KbCreated) -> str:
    return (f"Created {result.kind} kb {result.kb!r} at {result.path}\n"
            f"Config: {result.config}\n\nNext:\n{bullets(result.next_steps)}")


def _render_kb_updated(result: KbUpdated) -> str:
    head = (f"Updated kb {result.kb!r}: {', '.join(result.changed)}" if result.changed
            else f"kb {result.kb!r} already has these settings; nothing changed")
    text = head + f"\n\ntitle\n  {result.title}\n\ndescription\n" + ("\n".join(
        f"  {line}" for line in result.description.splitlines()) or "  (none)")
    if result.hidden_attributes:
        text += "\n\nhidden from agents\n  " + ", ".join(result.hidden_attributes)
    return text + ("\n\n" + "\n".join(result.notes) if result.notes else "")


def _render_kb_status(result: KbStatus) -> str:
    env = ", ".join(f"{name} ({'missing' if name in result.env.missing else 'set'})"
                    for name in result.env.referenced) or "-"
    if result.lock is None:
        lock = "free"
    elif result.lock.stale:
        lock = f"stale (left by pid {result.lock.pid})"
    else:
        lock = f"held by pid {result.lock.pid} ({result.lock.command or 'unknown'})"
    rows: list[list[object]] = [
        ["kb", result.kb], ["title", result.title], ["kind", result.kind],
        ["path", result.path],
    ]
    if result.remote is not None:
        rows += [["endpoint", result.remote.endpoint], ["remote kb", result.remote.kb]]
    else:
        index = result.index
        rows += [
            ["provider", result.embedding.provider_id if result.embedding else None],
            ["model", result.embedding.model_profile_id if result.embedding else None],
            ["vecspace", result.embedding.vector_space if result.embedding else None],
            ["sources", result.sources],
            ["index", _index_line(index)],
        ]
        if index is not None and index.exists:
            rows.append(["version", index.version or "older than 0.1.0"])
    rows += [["lock", lock], ["env", env]]
    text = "\n".join(f"{label:<11}{value}" for label, value in rows)
    description = result.description.strip()
    text += "\n\ndescription\n" + ("\n".join(f"  {line}" for line in description.splitlines())
                                   if description else "  (none)")
    if result.warnings:
        text += "\n\nwarnings\n" + bullets(result.warnings)
    return text


_LISTED_VALUES = 10
"""Values printed after a key in `kb describe`'s text; JSON lists up to 50."""


def _render_kb_described(result: Any) -> str:
    from smartrag.core.operations import KbDescribed

    assert isinstance(result, KbDescribed)
    s = result.status
    rows: list[list[object]] = [["kb", s.kb], ["title", s.title], ["kind", s.kind],
                                 ["path", s.path]]
    if s.remote is not None:
        rows += [["endpoint", s.remote.endpoint], ["remote kb", s.remote.kb]]
    elif s.embedding is not None:
        rows += [["model", f"{s.embedding.provider_id} {s.embedding.model_profile_id}"],
                 ["vecspace", s.embedding.vector_space], ["index", _index_line(s.index)]]
    lines = [f"{label:<11}{value}" for label, value in rows]
    description = s.description.strip()
    lines += ["", "description"] + ([f"  {line}" for line in description.splitlines()]
                                    if description else ["  (none)"])
    if result.hidden_attributes:
        lines += ["", "hidden from agents", f"  {', '.join(result.hidden_attributes)}"]
    for source in result.sources:
        lines += ["", f"source {source.source}",
                  f"  location    {location_text(source.location)} ({source.dialect})"]
        types = ", ".join(f"{t} {n:,}" for t, n in source.file_types.items())
        dates = (f"; modified {source.modified_from} to {source.modified_to}"
                 if source.modified_from else "")
        lines.append(f"  documents   {source.documents:,}" + (f": {types}" if types else "")
                     + dates)
        if source.not_searchable:
            lines.append("  not found   " + ", ".join(
                f"{n:,} {why}" for why, n in source.not_searchable.items()))
        a = source.attributes
        if a is None:
            lines.append("  attributes  none (no attributes folder at the last sync)")
            continue
        lines.append(f"  attributes  {a.rows:,} rows from {a.folder}, applied {a.applied_at}")
        width = max((len(k.name) for k in a.keys), default=0)
        for key in a.keys:
            kind = key.format or key.type or ""
            lines.append(f"    {key.name:<{width}}  {kind:<9}  {key.description or ''}".rstrip())
            facts = [f"{key.first} to {key.last}"] if key.first is not None else []
            if key.documents < source.documents:
                facts.append(f"{source.documents - key.documents:,} documents without it")
            if facts:
                lines.append(f"    {'':<{width}}  {'':<9}  {'; '.join(facts)}")
            values = key.values if key.values is not None else key.enum
            if values and len(values) <= _LISTED_VALUES:
                lines.append(f"    {'':<{width}}  {'':<9}  values: "
                             + ", ".join(json.dumps(v, ensure_ascii=False) if not
                                         isinstance(v, str) else v for v in values))
            elif values:
                lines.append(f"    {'':<{width}}  {'':<9}  {len(values)} values "
                             "(listed with --format json)")
    return "\n".join(lines)


def _index_line(index: object) -> str:
    from smartrag.core.operations import IndexInfo

    if not isinstance(index, IndexInfo) or not index.exists:
        return "not built"
    if index.documents is None:
        return human_bytes(index.bytes)
    return (f"{index.ok} documents, {index.chunks:,} chunks, {human_bytes(index.bytes)}"
            + (f" ({index.skipped} skipped, {index.failed} failed)"
               if index.skipped or index.failed else "")
            + (f"; last sync {index.last_sync_at}" if index.last_sync_at else ""))


def _render_kb_removed(result: KbRemoved) -> str:
    parts = [f"Deleted kb {result.kb!r} ({result.path})."]
    if result.index_deleted:
        parts.append("Removed its index.")
    parts.append("The files of its sources were not touched.")
    if result.files_left:
        parts.append(f"Some of the kb's own files could not be deleted yet: {result.files_left}. "
                     "The next `kb new` or `kb remove` tries again.")
    return " ".join(parts)


_OPERATION_TITLES = {"sync": "Synced", "reindex": "Reindexed"}
_STOPPED_TITLES = {"sync": "Sync incomplete:", "reindex": "Reindex stopped:"}


def _render_sync(r: SyncReport) -> str:
    c = r.counts
    head = ("Dry run:" if r.dry_run else
            _STOPPED_TITLES[r.operation] if r.error or r.interrupted else
            _OPERATION_TITLES[r.operation])
    lines = [f"{head} kb {r.kb!r} in {r.took_ms / 1000:.1f} s"]
    if r.error:
        lines.append(f"error: {r.error}")
    if r.interrupted:
        lines.append("interrupted: run it again to resume" if r.operation == "sync" else
                     "interrupted: the next reindex starts from the beginning")
    lines.append(f"documents  {c.added} added, {c.updated} updated, {c.unchanged} unchanged, "
                 f"{c.removed} removed, {c.skipped} skipped, {c.failed} failed"
                 + (f", {c.moved} moved" if c.moved else ""))
    if r.dry_run:
        reused = f"{r.chunks_reused:,} reused, " if r.reuse_unchanged else ""
        lines.append(f"chunks     {r.chunks_written:,} ({reused}about "
                     f"{r.tokens_estimated:,} tokens to embed)")
    else:
        lines.append(f"chunks     {r.chunks_written:,} written: {r.chunks_embedded:,} embedded, "
                     f"{r.chunks_reused:,} reused")
        counted = r.tokens_embedded - r.tokens_embedded_estimated
        lines.append(f"tokens     {r.tokens_embedded:,} embedded"
                     + ("" if not r.tokens_embedded else
                        " (counted by the provider)" if not r.tokens_embedded_estimated else
                        " (estimated by Smart RAG)" if not counted else
                        f" ({counted:,} counted by the provider, about "
                        f"{r.tokens_embedded_estimated:,} estimated)"))
    t = r.timings_ms
    lines.append("time       " + ", ".join(f"{k} {v / 1000:.1f} s" for k, v in t.items())
                 + (f" (embed summed over up to {r.embedding_parallelism} requests in flight)"
                    if r.embedding_parallelism > 1 and not r.dry_run else ""))
    if r.rate_limit_waits:
        lines.append(f"rate limit {r.rate_limit_waits} waits, "
                     f"{r.rate_limit_wait_ms / 1000:.0f} s in all"
                     + (" (summed over the requests in flight)"
                        if r.embedding_parallelism > 1 else ""))
    if r.storage_retries:
        lines.append(f"storage    {r.storage_retries} reads tried again")
    for s in r.sources:
        state = "" if s.complete else " (incomplete listing)"
        note = f": {s.note}" if s.note else ""
        lines.append(f"source     {s.source}: {s.files} files{state}"
                     + (f", {s.removed} removed" if s.removed else "") + note)
    lines += _attributes_lines(r)
    if r.issues:
        lines.append("problems")
        lines += [f"  {i.status}: {i.source}/{i.path}: {i.reason}" for i in r.issues[:20]]
        if r.issues_total > 20:
            where = "listed in the report" if r.report_path else "run with --format json"
            lines.append(f"  ... and {r.issues_total - 20} more ({where})")
    if r.report_path:
        lines.append(f"report     {r.report_path}")
    return "\n".join(lines)


def _attributes_lines(r: SyncReport) -> list[str]:
    lines: list[str] = []
    for a in r.attributes:
        folder = Path(a.folder).name + "/"
        if a.status == "none":
            text = f"none (no {folder} in the source folder)"
        elif a.status == "removed":
            text = f"{'would be removed' if r.dry_run else 'removed'}: {folder} is gone"
        elif a.status == "kept":
            text = "kept as applied before" if r.operation == "sync" else "none applied"
        else:
            verb = "would be applied" if r.dry_run and a.status == "applied" else a.status
            text = (f"{a.rows:,} rows {verb}"
                    + ("" if a.has_schema else ", no schema.json: every key read as a string")
                    + (f"; {a.documents_without_row:,} files have no row"
                       if a.documents_without_row else ""))
        lines.append(f"attributes {a.source}: {text}")
        lines += [f"           renamed {old} to {new}: Smart RAG uses the name"
                  for old, new in a.renamed.items()]
        if a.added:
            lines.append(f"           new: {', '.join(a.added)} (agents see new attributes "
                         "unless you hide them: kb set --hide-attribute)")
        lines += [f"           {warning}" for warning in a.warnings]
    return lines


def _pages(page: int | None, page_end: int | None) -> str:
    if page is None:
        return ""
    return f"p.{page}" if page_end in (None, page) else f"p.{page}–{page_end}"


def _render_search(r: KbSearchResponse) -> str:
    lines: list[str] = []
    if r.fallback_reason:
        lines.append(f"note: {r.fallback_reason}")
    if r.matched:
        lines.append(f"{r.condition or 'filters'}: {r.matched.chunks} chunks in "
                     f"{r.matched.documents} documents")
    if not r.results:
        lines.append(f"No results for {r.query!r} ({r.took_ms} ms).")
        return "\n".join(lines)
    if r.partitions:
        p = r.partitions
        lines.append(f"partitions by {p.key}: {p.count}, top {p.top} each"
                     + (f" · {p.documents_without_key} documents without {p.key}"
                        if p.documents_without_key else ""))
        lines.append("documents: " + ", ".join(f"{v.value} {v.documents}" for v in p.values)
                     + (f", and {p.count - len(p.values)} more values"
                        if p.count > len(p.values) else ""))
        if p.empty:
            lines.append(f"no documents for: {', '.join(str(v) for v in p.empty)}")
    for hit in r.results:
        score = f"    [{hit.score:.3f}]"
        lead = f"{hit.rank}. " + (f"[{hit.partition}] " if hit.partition is not None else "")
        if isinstance(hit, CompactHit):
            where = "  ".join(part for part in (_pages(hit.page, None), hit.heading or "")
                              if part)
            lines.append(f"{lead}{hit.title}  {where}".rstrip() + score)
            lines.append(f"   {hit.snippet}")
            lines.append(f"   chunk {hit.chunk_id}" + (f" · {hit.link}" if hit.link else ""))
            continue
        c = hit.citation
        where = "  ".join(part for part in (
            _pages(c.page, c.page_end), c.location or "", " > ".join(c.heading_path)) if part)
        lines.append(f"{lead}{hit.title}  {where}".rstrip() + score)
        lines.append(f"   {hit.snippet}")
        lines.append(f"   {c.source_id}/{c.path} · chunk {hit.chunk_id}")
        if c.link:
            lines.append(f"   {c.link}")
        if hit.attributes:
            lines.append("   " + " · ".join(f"{k}: {v}" for k, v in hit.attributes.items()))
        if hit.text:
            lines.append("   " + hit.text.replace("\n", "\n   "))
    more = f" · more: --page {r.page + 1}" if r.next_cursor else ""
    lines.append(f"page {r.page} · {len(r.results)} results · by {r.ranked_by} · {r.took_ms} ms{more}")
    return "\n".join(lines)


def _render_read(r: KbReadResponse) -> str:
    c = r.citation
    head = f"{r.title}  {c.source_id}/{c.path}  ({r.scope}, {r.total_chunks} chunks)"
    lines = [head]
    if c.link:
        lines.append(c.link)
    if r.attributes:
        lines.append(" · ".join(f"{k}: {v}" for k, v in r.attributes.items()))
    path: list[str] = []
    for chunk in r.chunks:
        if chunk.heading_path != path:
            path = chunk.heading_path
            if path:
                lines.append(f"── {' > '.join(path)}")
        marker = "  ".join(part for part in (_pages(chunk.page, chunk.page_end),
                                              chunk.location or "") if part)
        lines.append(f"[{chunk.ordinal}] {marker}".rstrip() + (" ◀" if chunk.chunk_id
                                                                == r.chunk_id else ""))
        if chunk.prefix:
            lines.append(chunk.prefix)
        lines.append(chunk.text)
    if r.truncated:
        lines.append("(a chunk longer than --max-chars was cut)")
    more = f" · more: --page {r.page + 1}" if r.next_cursor else ""
    here = _pages(c.page, c.page_end)
    lines.append(f"part {r.page} of {r.pages}" + (f" ({here})" if here else "") + more)
    return "\n".join(lines)


def _render_source_list(result: SourceList) -> str:
    rows = []
    for item in result.sources:
        root = item.root if item.root_exists else f"{item.root} (missing)"
        rows.append([item.id, item.dialect, root, ", ".join(item.include),
                     ", ".join(item.exclude), item.documents])
    text = table(["ID", "DIALECT", "LOCATION", "INCLUDE", "EXCLUDE", "DOCUMENTS"], rows)
    signing = [f"  {item.id}: " + ", ".join(f"{k}={v}" for k, v in item.credentials.items())
               for item in result.sources if item.credentials]
    if signing:
        text += "\n\nCredentials\n" + "\n".join(signing)
    return text + "\n\nAlways left out: " + ", ".join(result.builtin_exclude)


def _render_source_added(result: SourceAdded) -> str:
    item = result.source
    text = f"Added source {item.id!r} to kb {result.kb!r}: {item.root} ({item.dialect})"
    if not item.root_exists:
        text += "\n(the storage cannot be opened right now)"
    if result.warnings:
        text += "\n\nwarnings\n" + bullets(result.warnings)
    return text + (f"\n\nNext: smartrag run source test --kb {result.kb} --source {item.id}")


def _render_source_updated(result: SourceUpdated) -> str:
    item = result.source
    if not result.changed:
        return f"Source {item.id!r} of kb {result.kb!r} already has these settings."
    lines = [f"Updated source {item.id!r} of kb {result.kb!r}: {', '.join(result.changed)}",
             f"  location: {item.root}{'' if item.root_exists else ' (missing)'}",
             f"  include: {', '.join(item.include) or '(all)'}",
             f"  exclude: {', '.join(item.exclude) or '(none)'}"]
    if result.warnings:
        lines += ["", "warnings", bullets(result.warnings)]
    return "\n".join(lines) + "\n\nThe next `kb sync` applies the change."


def _render_source_removed(result: SourceRemoved) -> str:
    text = f"Removed source {result.source!r} ({result.root}) from kb {result.kb!r}."
    if result.documents_removed is not None:
        text += f" {result.documents_removed} documents were removed from the index."
    return f"{text}\n{result.note}" if result.note else text


def _render_source_test(r: SourceTestReport) -> str:
    lines = [f"source   {r.source} -> {r.root} ({r.dialect}, {r.root_kind})"]
    if r.root_kind in ("directory", "file"):
        lines.append(f"matched  {r.files_matched:,} files, {human_bytes(r.bytes_matched)} "
                     f"(supported {r.supported_files:,}, unsupported {r.unsupported_files:,})")
        if r.by_extension:
            kinds = sorted(r.by_extension.items(), key=lambda kv: (-kv[1], kv[0]))
            lines.append("by type  " + ", ".join(f"{ext} {count:,}" for ext, count in kinds))
        lines.append(f"skipped  excluded {r.excluded:,}, not included {r.not_included:,}, "
                     f"symlinks {r.symlinks_skipped:,}")
    if r.errors:
        lines.append("errors")
        lines += [f"  {e.path}: {e.error}" for e in r.errors]
        if r.errors_total > len(r.errors):
            lines.append(f"  ... and {r.errors_total - len(r.errors)} more")
    if r.sample:
        lines.append("sample")
        lines += [f"  {path}" for path in r.sample]
    if r.problems:
        lines.append("problems")
        lines.append(bullets(r.problems))
    lines.append(f"took {r.took_ms} ms")
    return "\n".join(lines)
