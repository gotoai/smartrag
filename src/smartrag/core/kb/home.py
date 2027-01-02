"""The Smart RAG home: one directory per project, and in it one per knowledge base.

```
<home>/
  0/                     project 0, the default
    legal/
      config.yaml        this kb's settings (secrets only as ${ENV} references)
      index.db           SQLite index, created by the first sync
      cache/  runs/      derived vector cache; per-run sync reports
      history.db         one row per run, for listing and paging (`smartrag.core.kb.runs`)
      smartrag.lock      held by a sync or a config change
    factory/
      config.yaml        kind: remote — the server's address and a token reference only
  7/                     another project
    legal/               a kb id is unique within its project only
```

`--home` > `$SMARTRAG_HOME` > `~/.smartrag`. A project's id is a non-negative integer, and
its directory is named by the id in decimal. A kb's id is its directory name. A `Home`
works inside one project.
"""

from __future__ import annotations

import os
import re
import secrets
import shutil
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from smartrag.core.errors import (
    ConfigError,
    Conflict,
    InvalidRequest,
    KbLocked,
    NotFound,
    SmartRAGError,
    VersionMismatch,
)
from smartrag.core.kb.attributes import BASIC
from smartrag.core.kb.config import (
    CONFIG_FILE,
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    ID_PATTERN,
    MAX_DESCRIPTION,
    ConfigDocument,
    KbConfig,
    RemoteConfig,
    check_description,
    check_id,
    describe_validation_error,
    description_length,
)
from smartrag.core.kb.connect import availability
from smartrag.core.kb.lock import kb_lock, read_lock
from smartrag.core.kb.models import (
    ChunkSettings,
    EmbeddingInfo,
    EndpointSettings,
    EnvInfo,
    IndexInfo,
    KbCreated,
    KbList,
    KbRemoved,
    KbStatus,
    KbSummary,
    KbUpdated,
    KbVerified,
    ProjectList,
    ProjectSummary,
    RemoteInfo,
    RemoteVerified,
)
from smartrag.core.util.chunking import ChunkConfig
from smartrag.core.util.embedding.catalog import CUSTOM, catalog
from smartrag.core.util.embedding.resolve import resolve
from smartrag.core.util.embedding.settings import EmbeddingConfig
from smartrag.core.util.refs import ENV_REF

HOME_ENV = "SMARTRAG_HOME"
DEFAULT_HOME = "~/.smartrag"
DEFAULT_PROJECT = 0
_PROJECT_DIR = re.compile(r"0|[1-9][0-9]{0,254}")
"""A project id has no upper bound of its own; 255 characters is the longest name a
directory can have."""
INDEX_FILE = "index.db"
REINDEX_FILE = f"{INDEX_FILE}.reindex"
"""The new index while `kb reindex` builds it. A run that ends removes it."""
LOCAL_SUBDIRS = ("cache", "runs")

_REMOVED = ".removed-"
"""How the directory of a removed kb is named until its files are deleted. No kb id starts
with a dot."""

_IN_USE_WAIT_SECONDS = 3.0
"""How long `kb remove` waits for open files to be closed, which only Windows needs."""


def resolve_home(explicit: str | Path | None = None) -> Path:
    raw = explicit or os.environ.get(HOME_ENV) or DEFAULT_HOME
    return Path(raw).expanduser().absolute()


def project_of(name: str) -> int | None:
    """The project a directory name stands for, or None: `7` is one, `007` is not."""
    return int(name) if _PROJECT_DIR.fullmatch(name) else None


def list_projects(root: Path) -> ProjectList:
    """Every project of the home, in the order of the ids, one without kbs included."""
    ids = ([project_of(entry.name) for entry in root.iterdir() if entry.is_dir()]
           if root.is_dir() else [])
    return ProjectList(home=str(root), home_exists=root.is_dir(), projects=[
        ProjectSummary(project=project, kbs=len(Home(root, project).kb_ids()))
        for project in sorted(i for i in ids if i is not None)])


class Home:
    def __init__(self, root: Path, project: int = DEFAULT_PROJECT) -> None:
        if isinstance(project, bool) or not isinstance(project, int) or project < 0:
            raise ValueError(f"a project id is a non-negative integer, not {project!r}")
        self.root = root
        self.project = project

    @property
    def project_dir(self) -> Path:
        return self.root / str(self.project)

    def no_such_kb(self, kb_id: str) -> NotFound:
        return NotFound(f"no kb {kb_id!r} in project {self.project} of {self.root}",
                        {"kb": kb_id, "project": self.project, "home": str(self.root)})

    # --- locating ------------------------------------------------------------------

    def kb_dir(self, kb_id: str) -> Path:
        try:
            check_id(kb_id, "kb id")
        except ValueError as exc:
            raise InvalidRequest(str(exc), {"kb": kb_id}) from exc
        return self.project_dir / kb_id

    def document(self, kb_id: str) -> ConfigDocument:
        """The kb's config.yaml, editable in place."""
        kb_dir = self.kb_dir(kb_id)
        if not (kb_dir / CONFIG_FILE).is_file():
            raise self.no_such_kb(kb_id)
        document = ConfigDocument.load(kb_dir / CONFIG_FILE)
        if document.model.id != kb_id:
            raise ConfigError(
                f"{kb_dir / CONFIG_FILE}: id {document.model.id!r} does not match its "
                f"directory name {kb_id!r}", {"kb": kb_id})
        return document

    def load(self, kb_id: str) -> KbConfig:
        return self.document(kb_id).model

    def _exists(self, kb_id: str) -> Conflict:
        return Conflict(f"kb {kb_id!r} already exists in project {self.project} of {self.root}",
                        {"kb": kb_id, "project": self.project})

    # --- kb list -------------------------------------------------------------------

    def kb_ids(self) -> tuple[str, ...]:
        if not self.project_dir.is_dir():
            return ()
        return tuple(sorted(entry.name for entry in self.project_dir.iterdir()
                            if entry.is_dir() and ID_PATTERN.match(entry.name)
                            and (entry / CONFIG_FILE).is_file()))

    def list(self) -> KbList:
        return KbList(home=str(self.root), home_exists=self.root.is_dir(),
                      project=self.project, kbs=[self._summary(kb) for kb in self.kb_ids()])

    def _summary(self, kb_id: str) -> KbSummary:
        try:
            config = self.load(kb_id)
        except ConfigError as exc:
            return KbSummary(kb=kb_id, status="config_error", error=exc.message)
        from smartrag.core.util.indexdb import version_mismatch

        index = self.kb_dir(kb_id) / INDEX_FILE
        mismatch = version_mismatch(index) if index.is_file() else None
        holder = read_lock(self.kb_dir(kb_id))
        return KbSummary(
            kb=kb_id, title=config.title, kind=config.kind,
            status="locked" if holder is not None and not holder.stale else
            "version_mismatch" if mismatch is not None else "ok",
            error=mismatch.message if mismatch is not None else None,
            sources=len(config.sources) if config.kind == "local" else None)

    # --- kb new --------------------------------------------------------------------

    def new(self, kb_id: str, *, title: str | None = None, description: str = "",
            provider_id: str = DEFAULT_PROVIDER, model_profile_id: str = DEFAULT_MODEL,
            endpoint: EndpointSettings | None = None, chunk: ChunkSettings | None = None,
            remote: str | None = None,
            remote_kb: str | None = None, token_env: str | None = None) -> KbCreated:
        """Create the kb's folder and config.yaml. `endpoint` adds the provider settings a
        kb may set beyond the provider and model (a custom endpoint needs them); `chunk`
        its chunk sizes, the defaults otherwise."""
        kb_dir = self.kb_dir(kb_id)
        if kb_dir.exists():
            raise self._exists(kb_id)
        description = _checked_description(description)
        config = self._new_config(kb_id, title, description, provider_id, model_profile_id,
                                  endpoint or EndpointSettings(), chunk, remote, remote_kb,
                                  token_env)

        created_root = not self.root.exists()
        self.root.mkdir(parents=True, exist_ok=True)
        if created_root:
            os.chmod(self.root, 0o700)
        self.project_dir.mkdir(mode=0o700, exist_ok=True)
        self._delete_removed()
        try:
            kb_dir.mkdir(mode=0o700)
        except FileExistsError as exc:
            raise self._exists(kb_id) from exc
        try:
            if config.kind == "local":
                for name in LOCAL_SUBDIRS:
                    (kb_dir / name).mkdir(mode=0o700)
            ConfigDocument.create(kb_dir / CONFIG_FILE, config).save()
        except BaseException:
            shutil.rmtree(kb_dir, ignore_errors=True)
            raise
        return KbCreated(kb=kb_id, kind=config.kind, path=str(kb_dir),
                         config=str(kb_dir / CONFIG_FILE), next_steps=_next_steps(config))

    @staticmethod
    def _new_config(kb_id: str, title: str | None, description: str, provider_id: str,
                    model_profile_id: str, endpoint: EndpointSettings,
                    chunk: ChunkSettings | None, remote: str | None,
                    remote_kb: str | None, token_env: str | None) -> KbConfig:
        if token_env is not None and not ENV_REF.match(f"${{{token_env}}}"):
            raise InvalidRequest(f"--token-env must be an environment variable name, "
                                 f"not {token_env!r}")
        try:
            if remote is not None:
                if chunk is not None and chunk.model_dump(exclude_none=True):
                    raise InvalidRequest("chunk sizes apply to a local kb; a remote kb's "
                                         "server chunks its documents")
                return KbConfig(
                    id=kb_id, title=title or kb_id, description=description, kind="remote",
                    remote=RemoteConfig(endpoint=remote, kb=remote_kb or kb_id,
                                        token=f"${{{token_env}}}" if token_env else None))
            if remote_kb is not None or token_env is not None:
                raise InvalidRequest("--remote-kb and --token-env apply only with --remote")
            return KbConfig(id=kb_id, title=title or kb_id, description=description,
                            embedding=_new_embedding(provider_id, model_profile_id, endpoint),
                            chunk=_new_chunk(ChunkConfig(), chunk))
        except ConfigError as exc:
            raise InvalidRequest(exc.message, {"kb": kb_id}) from exc
        except ValidationError as exc:
            raise InvalidRequest(describe_validation_error(exc), {"kb": kb_id}) from exc

    # --- kb verify -----------------------------------------------------------------

    def verify(self, kb_id: str) -> KbVerified | RemoteVerified:
        """A local kb: one short test embedding through its provider and model, which checks
        the URL, the key, the model and the vector size. A remote kb: one call to its server,
        which checks the address, the token, the version and that the kb is there."""
        from smartrag.core.util.embedding.api import open_embedder

        config = self.load(kb_id)
        if config.remote is not None:
            return _verify_remote(kb_id, config.remote)
        assert config.embedding is not None
        embedder = open_embedder(config.embedding, timeout=30.0, attempts=1)
        started = time.monotonic()
        embedder.verify()
        return KbVerified(kb=kb_id, provider_id=embedder.spec.provider_id,
                          model_profile_id=embedder.spec.model_profile_id,
                          vector_space=embedder.spec.space.key, url=embedder.url,
                          took_ms=int((time.monotonic() - started) * 1000))

    # --- kb status -----------------------------------------------------------------

    def status(self, kb_id: str) -> KbStatus:
        config = self.load(kb_id)
        kb_dir = self.kb_dir(kb_id)
        missing = config.missing_env()
        warnings: list[str] = []
        if not config.description.strip():
            warnings.append("no description: agents do not see this kb until it has one; "
                            f"set it with `smartrag run kb set --kb {kb_id} --description`")
        elif description_length(config.description) > MAX_DESCRIPTION:
            warnings.append(f"the description is {description_length(config.description)} "
                            f"characters; agents see only the first {MAX_DESCRIPTION}")
        if missing:
            warnings.append(f"environment variables not set: {', '.join(missing)}")
        holder = read_lock(kb_dir)
        if holder is not None and holder.stale:
            warnings.append(f"stale lock left by pid {holder.pid}; the next writer takes "
                            "it over")

        status = KbStatus(
            kb=kb_id, title=config.title, kind=config.kind, path=str(kb_dir),
            description=config.description, sources=len(config.sources), lock=holder,
            env=EnvInfo(referenced=config.env_refs(), missing=missing), warnings=warnings)
        warnings = status.warnings  # the model holds a copy; keep appending to that one

        if config.kind == "remote":
            assert config.remote is not None
            status.remote = RemoteInfo(endpoint=config.remote.endpoint, kb=config.remote.kb)
            return status

        assert config.embedding is not None
        spec = resolve(config.embedding)
        status.embedding = EmbeddingInfo(
            provider_id=spec.provider_id, model_profile_id=spec.model_profile_id,
            model_canonical_name=spec.model_canonical_name, vector_space=spec.space.key)
        index = kb_dir / INDEX_FILE
        status.index = IndexInfo(exists=index.is_file(), path=str(index),
                                 bytes=index.stat().st_size if index.is_file() else None)
        if not index.is_file():
            warnings.append("no index yet: run `smartrag run kb sync`")
        else:
            _index_status(status.index, config, warnings)
        if (kb_dir / REINDEX_FILE).is_file() and (holder is None or holder.stale):
            warnings.append(f"a `kb reindex` that was killed left {REINDEX_FILE}; it is not "
                            "used, and the next reindex removes it")
        if not config.sources:
            warnings.append("no sources: add one with `smartrag run source add`")
        for source in config.sources:
            problem = availability(source)
            if problem is not None:
                warnings.append(f"source {source.id!r}: {problem}")
        return status

    # --- kb set --------------------------------------------------------------------

    def set(self, kb_id: str, *, title: str | None = None,
            description: str | None = None, hide: Sequence[str] = (),
            show: Sequence[str] = ()) -> KbUpdated:
        """Change the settings people write: the title, the description, and which
        attributes agents see (`hide` and `show` name attributes; the others stay as they
        are). Edits config.yaml in place, under the kb lock."""
        if title is None and description is None and not hide and not show:
            raise InvalidRequest("nothing to set: give --title, --description, "
                                 "--hide-attribute or --show-attribute")
        if both := [name for name in hide if name in show]:
            raise InvalidRequest(f"both hidden and shown: {', '.join(both)}")
        new_title = _checked_title(title) if title is not None else None
        text = _checked_description(description) if description is not None else None
        # NotFound before taking a lock in a folder that is not a kb
        if self.document(kb_id).model.kind != "local" and (hide or show):
            raise InvalidRequest(f"kb {kb_id!r} is remote: its server decides which attributes "
                                 "agents see", {"kb": kb_id})
        changed: list[str] = []
        with kb_lock(self.kb_dir(kb_id), "kb set"):
            document = self.document(kb_id)
            if new_title is not None and document.model.title != new_title:
                document.set_title(new_title)
                changed.append("title")
            if text is not None and document.model.description != text:
                document.set_description(text)
                changed.append("description")
            hidden = document.model.agent.hidden_attributes
            wanted = [name for name in dict.fromkeys([*hidden, *hide]) if name not in show]
            if wanted != hidden:
                try:
                    document.set_hidden_attributes(wanted)
                except ConfigError as exc:
                    raise InvalidRequest(exc.message, exc.details) from exc
                changed.append("hidden_attributes")
            if changed:
                document.save()
        notes = []
        if unknown := [n for n in hide if n not in BASIC and n not in self._attributes(kb_id)]:
            notes.append(f"Not in the index now: {', '.join(unknown)}. Hidden if a sync "
                         "brings it.")
        if text is not None and not text:
            notes.append("With no description, agents do not see this kb.")
        elif changed:
            notes.append("A running `smartrag mcp` lists the change at once, and puts it in "
                         "its instructions when it restarts.")
        return KbUpdated(kb=kb_id, changed=changed, title=document.model.title,
                         description=document.model.description,
                         hidden_attributes=document.model.agent.hidden_attributes, notes=notes)

    def _attributes(self, kb_id: str) -> frozenset[str]:
        """The attributes the last sync applied, by their stored names."""
        from smartrag.core.util.indexdb import SqliteIndex

        path = self.kb_dir(kb_id) / INDEX_FILE
        if not path.is_file():
            return frozenset()
        try:
            store = SqliteIndex.open(path, readonly=True)
        except SmartRAGError:
            return frozenset()
        try:
            return frozenset(key for applied in store.attribute_sets().values()
                             for key in applied.keys)
        finally:
            store.close()

    def set_embedding(self, kb_id: str, *, provider_id: str | None = None,
                      model_profile_id: str | None = None,
                      endpoint: EndpointSettings | None = None,
                      chunk: ChunkSettings | None = None) -> KbUpdated:
        """Change the kb's provider, model and chunk sizes, allowed until its first sync: an
        index holds vectors of one model, cut by one set of sizes. A provider or model left
        out stays as it is; so do the other settings when the provider stays, and only
        `parallelism` carries over when it changes. A chunk size left out stays. Both
        sections are checked together, since the largest chunk must fit the model."""
        document = self.document(kb_id)
        kb_dir = self.kb_dir(kb_id)
        if document.model.kind != "local" or document.model.embedding is None:
            raise InvalidRequest(f"kb {kb_id!r} is remote: its server does the embedding",
                                 {"kb": kb_id})
        with kb_lock(kb_dir, "kb set"):
            if (kb_dir / INDEX_FILE).exists():
                raise InvalidRequest(
                    f"kb {kb_id!r} has an index, so its model and chunk sizes are fixed "
                    "here; to change them, edit config.yaml and run "
                    f"`smartrag run kb reindex --kb {kb_id}`", {"kb": kb_id})
            document = self.document(kb_id)
            current = document.model.embedding
            assert current is not None
            provider = provider_id or current.provider_id
            model = model_profile_id or current.model_profile_id
            same_provider = provider == current.provider_id
            settings = endpoint or EndpointSettings()
            by_hand: dict[str, Any] = {}
            if same_provider:
                settings = EndpointSettings(**{
                    name: getattr(current, name) if value is None else value
                    for name, value in settings.model_dump().items()})
                by_hand = _custom_by_hand(current, model, settings.dialect)
            try:
                embedding = _new_embedding(provider, model, settings, by_hand)
                embedding = embedding.model_copy(update={"parallelism": current.parallelism})
                if same_provider and current.batch_size != embedding.batch_size:
                    embedding = EmbeddingConfig.model_validate(
                        {**embedding.model_dump(exclude_none=True),
                         "batch_size": current.batch_size})
                current_chunk = document.model.chunk or ChunkConfig()
                new_chunk = _new_chunk(current_chunk, chunk)
            except ValidationError as exc:
                raise InvalidRequest(describe_validation_error(exc), {"kb": kb_id}) from exc
            changed = ([] if embedding == current else ["embedding"]) + \
                ([] if new_chunk == current_chunk else ["chunk"])
            if changed:
                try:
                    document.set_embedding(embedding, new_chunk)
                except ConfigError as exc:
                    raise InvalidRequest(exc.message, {"kb": kb_id}) from exc
                document.save()
        missing = document.model.missing_env()
        notes = [f"Set {', '.join(missing)} in the environment."] if missing else []
        return KbUpdated(kb=kb_id, changed=changed, title=document.model.title,
                         description=document.model.description, notes=notes)

    # --- kb remove -----------------------------------------------------------------

    def remove(self, kb_id: str) -> KbRemoved:
        """Delete the kb's directory: config, index, cache and reports. A kb whose config
        cannot be read is removed too. The files of its sources are never touched.

        The directory is renamed first, so the kb is either all there or gone, and its id
        free. Files that cannot be deleted then are left to the next `kb new` or
        `kb remove`."""
        kb_dir = self.kb_dir(kb_id)
        if kb_dir.is_symlink():
            raise InvalidRequest(f"{kb_dir} is a symbolic link; remove it by hand")
        if not (kb_dir / CONFIG_FILE).is_file():
            raise self.no_such_kb(kb_id)
        with kb_lock(kb_dir, "kb remove"):
            index_existed = (kb_dir / INDEX_FILE).is_file()
            removed = self.project_dir / f"{_REMOVED}{kb_id}-{secrets.token_hex(4)}"
            _rename_when_unused(kb_dir, removed)
        self._delete_removed()
        return KbRemoved(kb=kb_id, path=str(kb_dir), index_deleted=index_existed,
                         files_left=str(removed) if removed.exists() else None)

    def _delete_removed(self) -> None:
        """Delete the files of removed kbs, those an earlier `kb remove` left included."""
        for removed in self.project_dir.glob(f"{_REMOVED}*"):
            shutil.rmtree(removed, ignore_errors=True)


def _rename_when_unused(kb_dir: Path, target: Path) -> None:
    """Windows renames no directory in which a file is open, as in one being searched."""
    deadline = time.monotonic() + _IN_USE_WAIT_SECONDS
    while True:
        try:
            kb_dir.rename(target)
            return
        except PermissionError as exc:
            if time.monotonic() >= deadline:
                raise KbLocked(
                    f"kb {kb_dir.name!r} was not deleted, and nothing in it has changed: "
                    f"{exc.strerror}. If one of its files is open, for example in a search, "
                    "try again in a moment", {"kb": kb_dir.name}) from exc
        time.sleep(0.1)


def _custom_by_hand(current: EmbeddingConfig, model_profile_id: str,
                    dialect: str | None) -> dict[str, Any]:
    """What a custom endpoint's section holds that no option sets, kept while it still
    applies: the prefix templates with their dialect, and the model's names with the model."""
    kept: dict[str, Any] = {}
    if dialect == current.dialect and current.prefix is not None:
        kept["prefix"] = current.prefix.model_dump()
    if model_profile_id == current.model_profile_id:
        kept["model_canonical_name"] = current.model_canonical_name
        kept["model_embedding_compatibility_id"] = current.model_embedding_compatibility_id
    return {name: value for name, value in kept.items() if value is not None}


def _new_embedding(provider_id: str, model_profile_id: str, endpoint: EndpointSettings,
                   by_hand: dict[str, Any] | None = None) -> EmbeddingConfig:
    """A kb's embedding section. Each variable the provider reads is written out, so the
    file shows what to set; a URL from the catalog is not. A custom endpoint's model is
    named by its id, unless the kb states another canonical name (`by_hand`)."""
    if not model_profile_id.strip():
        raise InvalidRequest("give the model: its profile id, or a custom endpoint's model name")
    provider = catalog().get(provider_id)
    if provider is None:
        return EmbeddingConfig(provider_id=provider_id, model_profile_id=model_profile_id)
    fields = {**(by_hand or {}), **endpoint.model_dump(exclude_none=True)}
    fields.setdefault("api_key", f"${{{provider.api_key_env}}}" if provider.api_key_env
                      else None)
    if provider.base_url is None:
        fields.setdefault("base_url", f"${{{provider.base_url_env}}}")
    if provider_id == CUSTOM:
        fields.setdefault("model_canonical_name", model_profile_id)
    return EmbeddingConfig(provider_id=provider_id, model_profile_id=model_profile_id,
                           **{k: v for k, v in fields.items() if v is not None})


def _new_chunk(base: ChunkConfig, settings: ChunkSettings | None) -> ChunkConfig:
    """`base` with the sizes `settings` gives; checked, so a bad size raises
    ValidationError."""
    given = settings.model_dump(exclude_none=True) if settings is not None else {}
    return ChunkConfig.model_validate({**base.model_dump(), **given})


def _checked_title(text: str) -> str:
    title = " ".join(text.split())
    if not title:
        raise InvalidRequest("the title cannot be empty")
    return title


def _checked_description(text: str) -> str:
    try:
        return check_description(text)
    except ValueError as exc:
        raise InvalidRequest(str(exc), {"limit": MAX_DESCRIPTION}) from exc


def _verify_remote(kb_id: str, remote: RemoteConfig) -> RemoteVerified:
    from smartrag.core.util.remote import call_tool

    started = time.monotonic()
    answer = call_tool(remote.endpoint, remote.token, "list_kbs", {})
    offered = {kb["kb_id"]: str(kb.get("description", "")) for kb in answer.data.get("kbs", [])}
    if remote.kb not in offered:
        raise NotFound(f"the server at {remote.endpoint} offers no kb {remote.kb!r}; it has: "
                       f"{', '.join(sorted(offered)) or 'none'}",
                       {"kb": kb_id, "remote_kb": remote.kb, "offered": sorted(offered)})
    return RemoteVerified(kb=kb_id, endpoint=remote.endpoint, remote_kb=remote.kb,
                          server_version=answer.server_version, description=offered[remote.kb],
                          took_ms=int((time.monotonic() - started) * 1000))


def _next_steps(config: KbConfig) -> list[str]:
    missing = config.missing_env()
    steps: list[str] = []
    if missing:
        steps.append(f"Set {', '.join(missing)} in the environment.")
    if config.kind == "local":
        steps.append(f"Add a folder: smartrag run source add --kb {config.id} "
                     f"--source <id> <folder>")
    if not config.description.strip():
        steps.append(f"Describe it: smartrag run kb set --kb {config.id} --description "
                     "\"...\" (agents choose a kb by it, and do not see one without it)")
    check = "verify" if config.kind == "remote" else "status"
    steps.append(f"Check it: smartrag run kb {check} --kb {config.id}")
    return steps


def _index_status(info: IndexInfo, config: KbConfig, warnings: list[str]) -> None:
    from smartrag.core.util.indexdb.store import VERSION_KEY, SqliteIndex

    try:
        store = SqliteIndex.open(Path(info.path), readonly=True)
    except VersionMismatch as exc:
        info.version = exc.details["index_version"]
        warnings.append(exc.message)
        return
    except Exception as exc:  # noqa: BLE001 - status must report, not fail
        warnings.append(f"the index cannot be read: {exc}")
        return
    try:
        stats = store.stats()
        info.last_sync_at = store.meta("last_sync_at")
        info.version = store.meta(VERSION_KEY)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"the index cannot be read: {exc}")
        return
    finally:
        store.close()
    info.documents, info.ok, info.chunks = stats.documents, stats.ok, stats.chunks
    info.skipped, info.failed = stats.skipped, stats.failed
    info.vector_space = stats.vector_space
    assert config.embedding is not None
    space = resolve(config.embedding).space.key
    if stats.vector_space and stats.vector_space != space:
        warnings.append(f"the index holds vectors in {stats.vector_space!r} but the config's "
                        f"model gives {space!r}: run `kb reindex`")
    if stats.skipped or stats.failed:
        warnings.append(f"{stats.skipped} documents skipped and {stats.failed} failed; "
                        "the last sync report in runs/ lists them")
