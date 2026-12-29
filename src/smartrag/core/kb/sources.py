"""A kb's sources: the places in some storage that `sync` follows.

A source names its storage by a dialect, a location and, where the storage needs a
sign-in, credentials (`smartrag.core.util.storage`). Its `include` and `exclude` are patterns in the
`.gitignore` idioms (`smartrag.core.util.storage.patterns`); subfolders are always included.

What a listing leaves out is the source's own `exclude`, then the built-in excludes,
which come last so that no pattern of a source takes them back, then the Smart RAG home
when it lies inside the source.

`test` lists a source the way a sync does and reports what it would see, without touching
the index and without reading file contents beyond the first 8 KiB of a file whose
extension names no extractor (enough to tell whether it is text).
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath

from pydantic import ValidationError

from smartrag.core.errors import Conflict, InvalidRequest, NotFound, VersionMismatch
from smartrag.core.kb.config import (
    KbConfig,
    SourceConfig,
    check_id,
    check_secret_refs,
    describe_validation_error,
)
from smartrag.core.kb.connect import (
    OPEN_ERRORS,
    availability,
    connect,
    local_root,
    location_text,
    problem_text,
)
from smartrag.core.kb.home import INDEX_FILE, Home
from smartrag.core.kb.limits import MAX_SIZE_ENV, read_limits
from smartrag.core.kb.lock import kb_lock
from smartrag.core.kb.models import (
    PathError,
    SourceAdded,
    SourceList,
    SourceRemoved,
    SourceTestReport,
    SourceUpdated,
    SourceView,
)
from smartrag.core.kb.tree import FolderTree, left_out
from smartrag.core.util.extract.sniff import NEVER_TEXT, SNIFF_BYTES, is_text_file, looks_binary
from smartrag.core.util.extract.units import EXTRACTOR_EXTENSIONS
from smartrag.core.util.ignoreparser import escape
from smartrag.core.util.storage import (
    LOCAL_FOLDER,
    AccessDenied,
    Connection,
    ObjectEntry,
    SourceUnavailable,
    StorageError,
    get_dialect,
)
from smartrag.core.util.storage.local import LocalFolder
from smartrag.core.util.storage.patterns import Matcher

#: Always left out, whatever a source's own patterns say: editor and OS litter, folders
#: that are never documents, generated files, and secrets.
BUILTIN_EXCLUDE = [
    "~$*",               # Office lock files
    ".~lock.*#",         # LibreOffice lock files
    ".DS_Store",
    "._*",               # macOS AppleDouble files
    "Thumbs.db",
    "desktop.ini",
    ".git/",
    ".svn/",
    "node_modules/",
    "__pycache__/",
    # Tool folders and generated files: text a sniff would accept, none of it knowledge.
    ".venv/",
    ".tox/",
    ".mypy_cache/",
    ".pytest_cache/",
    ".ruff_cache/",
    "package-lock.json",
    "pnpm-lock.yaml",
    "*.lock",            # yarn, Cargo, Poetry, uv, Gemfile, Composer
    "go.sum",
    "*.min.js",
    "*.min.css",
    # Attributes folders: what a publisher says about documents, not documents themselves.
    ".attributes/",
    # Secrets: never sent to an embedding provider or shown to an agent.
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    ".netrc",
    ".git-credentials",
    ".npmrc",
    ".pypirc",
    ".ssh/",
    ".gnupg/",
    ".aws/",
    ".kube/",
    ".docker/",
]

#: Extensions with an extractor of their own. A file with any other
#: extension, or none, is extracted as plain text when its bytes are text.
SUPPORTED_EXTENSIONS = EXTRACTOR_EXTENSIONS

_MAX_ERRORS_LISTED = 20


def builtin_excluded(path: str) -> bool:
    """Whether a built-in exclude covers the file at this path (relative, `/`-separated)."""
    return Matcher(exclude=BUILTIN_EXCLUDE).excludes_path(path)


def unsupported_reason(path: Path) -> str | None:
    """Why a sync would not extract the file, or None if it would. Reads at most the first
    8 KiB, and only of a file whose extension names no extractor. Raises `OSError`."""
    ext = path.suffix.lower()
    if ext in SUPPORTED_EXTENSIONS or is_text_file(path):
        return None
    return unsupported_type(ext)


def unsupported_type(ext: str) -> str:
    return f"unsupported file type {ext or '(no extension)'}"


def listing_patterns(home: Home, source: SourceConfig,
                     connection: Connection) -> tuple[list[str], list[str]]:
    """The `include` and `exclude` lists a listing of the source is given."""
    exclude = [*source.exclude, *BUILTIN_EXCLUDE]
    if isinstance(connection, LocalFolder) and connection.root_kind == "folder":
        root, home_root = connection.root.resolve(), home.root.resolve()
        if root in home_root.parents:
            exclude.append(f"/{escape(home_root.relative_to(root).as_posix())}/")
    return list(source.include), exclude


def _require_local(config: KbConfig) -> KbConfig:
    if config.kind == "remote":
        raise InvalidRequest(f"kb {config.id!r} is remote: its sources are managed by its "
                             "server", {"kb": config.id})
    return config


def _local(home: Home, kb_id: str) -> KbConfig:
    return _require_local(home.load(kb_id))


def _find(config: KbConfig, source_id: str) -> SourceConfig:
    for source in config.sources:
        if source.id == source_id:
            return source
    raise NotFound(f"kb {config.id!r} has no source {source_id!r}",
                   {"kb": config.id, "source": source_id})


def _view(source: SourceConfig) -> SourceView:
    return SourceView(id=source.id, dialect=source.dialect, location=dict(source.location),
                      credentials=dict(source.credentials),
                      root=location_text(source.location),
                      root_exists=availability(source) is None,
                      include=list(source.include), exclude=list(source.exclude))


# --- a source's settings -----------------------------------------------------------


def storage_settings(path: str | None, dialect: str | None,
                     location: Mapping[str, str] | None,
                     credentials: Mapping[str, str] | None,
                     ) -> tuple[str, dict[str, str], dict[str, str]]:
    """The dialect, location and credentials to store, from what a person gave: a bare
    path, which is a `local_folder` source, or a dialect with its location."""
    if path is not None:
        if location is not None or dialect not in (None, LOCAL_FOLDER.name):
            raise InvalidRequest("give a path, or a dialect with its location, not both")
        dialect, location = LOCAL_FOLDER.name, {"path": path}
    elif dialect is None or location is None:
        raise InvalidRequest("give a path, or a dialect with its location")
    try:
        found = get_dialect(dialect)
        found.check_settings(location, credentials)
        stored = found.normalized(location)
        check_secret_refs(found, stored, dict(credentials or {}))
    except ValueError as exc:
        raise InvalidRequest(str(exc), {"dialect": dialect}) from exc
    return dialect, stored, dict(credentials or {})


def _place(home: Home, kb_id: str, config: KbConfig, source: SourceConfig) -> list[str]:
    """Refuse a location the kb cannot take; return warnings about one it can."""
    path = local_root(source)
    if path is not None:
        kb_dir = home.kb_dir(kb_id).resolve()
        if path == kb_dir or kb_dir in path.parents:
            raise InvalidRequest("a source cannot be inside the kb's own directory")
    warnings: list[str] = []
    for existing in config.sources:
        if existing.id == source.id:
            continue
        if (existing.dialect, existing.location) == (source.dialect, source.location):
            raise Conflict(f"{location_text(source.location)} is already source "
                           f"{existing.id!r}", {"kb": kb_id, "source": existing.id})
        other = local_root(existing)
        if path is not None and other is not None and (other in path.parents
                                                       or path in other.parents):
            warnings.append(f"overlaps source {existing.id!r} ({other}): files in both "
                            "are indexed twice unless one excludes them")
    if path is not None:
        home_root = home.root.resolve()
        if home_root == path or path in home_root.parents:
            warnings.append(f"the Smart RAG home {home_root} is inside this source; "
                            "it is always skipped")
    return warnings


def _source(**settings: object) -> SourceConfig:
    try:
        return SourceConfig(**settings)  # type: ignore[arg-type]
    except ValidationError as exc:
        raise InvalidRequest(describe_validation_error(exc)) from exc


# --- the sources of a sync --------------------------------------------------------------


@dataclass
class SyncTarget:
    source: str
    config: SourceConfig
    root: Path | None
    """The folder or file of a local source."""


def sync_targets(config: KbConfig, source_id: str | None) -> list[SyncTarget]:
    """The kb's sources, or just the one asked for."""
    targets = [SyncTarget(source.id, source, local_root(source)) for source in config.sources]
    if source_id is None:
        return targets
    chosen = [t for t in targets if t.source == source_id]
    if not chosen:
        raise NotFound(f"kb {config.id!r} has no source {source_id!r}",
                       {"kb": config.id, "source": source_id})
    return chosen


# --- source list -------------------------------------------------------------------


def list_sources(home: Home, kb_id: str) -> SourceList:
    config = _local(home, kb_id)
    views = [_view(s) for s in config.sources]
    counts = _document_counts(home.kb_dir(kb_id) / INDEX_FILE)
    if counts is not None:
        for view in views:
            view.documents = counts.get(view.id, 0)
    return SourceList(kb=kb_id, sources=views, builtin_exclude=list(BUILTIN_EXCLUDE))


def _document_counts(index_path: Path) -> dict[str, int] | None:
    """Documents per source in the index, or None when there is no index yet, or only one
    of another version."""
    if not index_path.is_file():
        return None
    from smartrag.core.util.indexdb import SqliteIndex

    try:
        store = SqliteIndex.open(index_path, readonly=True)
    except VersionMismatch:
        return None
    try:
        return store.document_counts()
    finally:
        store.close()


# --- source set --------------------------------------------------------------------


def update_source(home: Home, kb_id: str, source_id: str, *, include: list[str] | None = None,
                  exclude: list[str] | None = None,
                  location: Mapping[str, str] | None = None,
                  credentials: Mapping[str, str] | None = None) -> SourceUpdated:
    """Change a source's settings, each as a whole; a setting left out stays. The next
    sync adds the files that are now listed and removes the documents of those that no
    longer are."""
    _find(_local(home, kb_id), source_id)
    warnings: list[str] = []
    with kb_lock(home.kb_dir(kb_id), "source set"):
        document = home.document(kb_id)
        config = _require_local(document.model)
        current = _find(config, source_id)
        updates: dict[str, object] = {}
        if include is not None:
            updates["include"] = list(include)
        if exclude is not None:
            updates["exclude"] = list(exclude)
        if location is not None or credentials is not None:
            _dialect, stored, signing = storage_settings(
                None, current.dialect,
                current.location if location is None else location,
                current.credentials if credentials is None else credentials)
            updates.update(location=stored, credentials=signing)
        source = _source(**{**current.model_dump(), **updates})
        changed = [name for name in updates if getattr(source, name) != getattr(current, name)]
        if "location" in changed:
            warnings = _place(home, kb_id, config, source)
        if changed:
            document.set_source(source)
            document.save()
    return SourceUpdated(kb=kb_id, source=_view(source), changed=changed, warnings=warnings)


# --- source add --------------------------------------------------------------------


def add_source(home: Home, kb_id: str, source_id: str, path: str | None = None, *,
               dialect: str | None = None, location: Mapping[str, str] | None = None,
               credentials: Mapping[str, str] | None = None,
               include: list[str] | None = None, exclude: list[str] | None = None,
               allow_missing: bool = False) -> SourceAdded:
    """Register a source: a bare `path`, which is a `local_folder` source, or a `dialect`
    with its `location`. The storage is opened once to check it, unless `allow_missing`."""
    try:
        check_id(source_id, "source id")
    except ValueError as exc:
        raise InvalidRequest(str(exc), {"source": source_id}) from exc
    _local(home, kb_id)
    dialect, stored, signing = storage_settings(path, dialect, location, credentials)
    source = _source(id=source_id, dialect=dialect, location=stored, credentials=signing,
                     include=list(include or []), exclude=list(exclude or []))
    if not allow_missing:
        problem = availability(source)
        if problem is not None:
            raise InvalidRequest(
                f"{problem}; check the location, or pass --allow-missing=true for a "
                "storage that cannot be reached right now",
                {"location": dict(source.location)})

    with kb_lock(home.kb_dir(kb_id), "source add"):
        document = home.document(kb_id)
        config = _require_local(document.model)
        if any(existing.id == source_id for existing in config.sources):
            raise Conflict(f"kb {kb_id!r} already has a source {source_id!r}",
                           {"kb": kb_id, "source": source_id})
        warnings = _place(home, kb_id, config, source)
        document.add_source(source)
        document.save()
    return SourceAdded(kb=kb_id, source=_view(source), warnings=warnings)


# --- source remove -----------------------------------------------------------------


def remove_source(home: Home, kb_id: str, source_id: str) -> SourceRemoved:
    _find(_local(home, kb_id), source_id)
    removed: int | None = None
    note = None
    with kb_lock(home.kb_dir(kb_id), "source remove"):
        document = home.document(kb_id)
        source = _find(_require_local(document.model), source_id)
        index_path = home.kb_dir(kb_id) / INDEX_FILE
        if index_path.is_file():
            from smartrag.core.util.indexdb import SqliteIndex

            try:
                store = SqliteIndex.open(index_path)
            except VersionMismatch as exc:
                note = f"the index was not changed: {exc.message}"
            else:
                try:
                    removed = store.delete_source(source_id)
                    store.collect_garbage()
                    if removed:
                        store.bump_generation()
                finally:
                    store.close()
        else:
            note = "the kb has no index yet"
        document.remove_source(source_id)
        document.save()
    return SourceRemoved(kb=kb_id, source=source_id, root=location_text(source.location),
                         documents_removed=removed, note=note)


# --- source test -------------------------------------------------------------------


def test_source(home: Home, kb_id: str, source_id: str, *, sample: int = 10) -> SourceTestReport:
    source = _find(_local(home, kb_id), source_id)
    limits = read_limits()
    started = time.monotonic()
    report = SourceTestReport(kb=kb_id, source=source_id, dialect=source.dialect,
                              location=dict(source.location),
                              root=location_text(source.location), ok=False,
                              root_kind="missing")
    try:
        connection = connect(source)
    except SourceUnavailable as exc:
        report.problems.append(str(exc))
    except AccessDenied as exc:
        report.root_kind = "unreadable"
        report.problems.append(str(exc))
    except OPEN_ERRORS as exc:
        report.root_kind = "other"
        report.problems.append(problem_text(exc))
    else:
        try:
            report.root_kind = "directory" if connection.root_kind == "folder" else "file"
            _list(report, home, source, connection, sample, limits.max_bytes)
            report.ok = True
        except StorageError as exc:
            report.problems.append(str(exc))
        finally:
            connection.close()

    if report.errors_total:
        report.problems.append(f"{_count(report.errors_total, 'path')} could not be read")
    if report.ok and report.files_matched == 0:
        report.problems.append("no files match: check the include and exclude patterns")
    if report.unsupported_files:
        kinds = sorted(report._unsupported_kinds)
        report.problems.append(f"{_count(report.unsupported_files, 'file')} of types v1 "
                               f"cannot extract ({', '.join(kinds)}); a sync will skip them")
    if report.too_large_files:
        report.problems.append(f"{_count(report.too_large_files, 'file')} larger than "
                               f"{limits.max_size_mb} MB ({MAX_SIZE_ENV}); a sync will "
                               "skip them")
    report.took_ms = int((time.monotonic() - started) * 1000)
    return report


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


test_source.__test__ = False  # type: ignore[attr-defined]  # a library function, not a pytest test


def _error(report: SourceTestReport, key: str, reason: str) -> None:
    report.errors_total += 1
    if len(report.errors) < _MAX_ERRORS_LISTED:
        report.errors.append(PathError(path=key, error=reason))


def _list(report: SourceTestReport, home: Home, source: SourceConfig,
          connection: Connection, sample: int, max_bytes: int) -> None:
    include, exclude = listing_patterns(home, source, connection)
    listing = connection.list_object(connection.root_key, recursive=True, include=include,
                                     exclude=exclude)
    tree = FolderTree(connection.root_key)
    unlocated: list[ObjectEntry] = []
    for entry in listing.entries():
        if entry.kind == "folder":
            tree.put(entry.key, entry.parent_key, entry.name)
        elif entry.path is None:  # its folders may still come
            unlocated.append(entry)
        else:
            _consider(report, connection, entry, sample, max_bytes)
    outcome = listing.outcome
    report.excluded = outcome.excluded
    report.not_included = outcome.not_included
    matcher = Matcher(include, exclude)
    for entry in unlocated:
        path, _ = tree.locate(entry.parent_key, entry.name)
        if path is None:
            _error(report, entry.name, "the storage did not report the folder it is in")
        elif matcher.excludes_path(path):
            report.excluded += 1
        elif left_out(matcher, path):
            report.not_included += 1
        else:
            _consider(report, connection, replace(entry, path=path), sample, max_bytes)
    report.symlinks_skipped = outcome.skipped
    for problem in outcome.errors[:_MAX_ERRORS_LISTED - len(report.errors)]:
        report.errors.append(PathError(path=problem.key, error=problem.reason))
    report.errors_total += outcome.errors_total


def _is_text(connection: Connection, entry: ObjectEntry, ext: str) -> bool:
    if ext in NEVER_TEXT:
        return False
    with connection.read_object(entry.key, byte_range=(0, SNIFF_BYTES)) as content:
        return not looks_binary(content.read())


def _consider(report: SourceTestReport, connection: Connection, entry: ObjectEntry,
              sample: int, max_bytes: int) -> None:
    ext = PurePosixPath(entry.name).suffix.lower()
    try:
        supported = ext in SUPPORTED_EXTENSIONS or _is_text(connection, entry, ext)
    except StorageError as exc:
        _error(report, entry.path or entry.key, str(exc))
        return
    kind = ext or "(none)"
    report.files_matched += 1
    report.bytes_matched += entry.size or 0
    report.by_extension[kind] = report.by_extension.get(kind, 0) + 1
    if supported:
        report.supported_files += 1
        report.too_large_files += (entry.size or 0) > max_bytes
    else:
        report.unsupported_files += 1
        report._unsupported_kinds.add(kind)
    if len(report.sample) < sample:
        report.sample.append(entry.path or entry.key)
