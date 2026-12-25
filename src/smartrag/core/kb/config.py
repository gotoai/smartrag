"""A knowledge base's `config.yaml`: its schema, and how it is read and written.

One config per kb. The schema enforces three rules from the design
rather than leaving them to whoever edits the file:

* **Secrets appear only as `${ENV_VAR}` references.** `embedding.api_key`,
  `remote.token` and the credentials a source's dialect marks as secret are rejected if
  they hold anything else, so a key pasted into the file fails loudly instead of sitting
  in plain text in the user's home.
* **A remote kb is one hop and nothing more.** `kind: remote` carries an endpoint, the
  kb's id on that server and a token reference; it has no sources, no store and
  no field through which a further hop could be expressed. Unknown keys are refused, so
  such a field cannot be added by hand either.
* **Remote kbs use TLS**, except on a loopback address, where plain HTTP is allowed for
  development.

The file is edited in place (`ConfigDocument`): a command changes only the keys it owns,
and the user's comments, key order and quoting survive.
"""

from __future__ import annotations

import ipaddress
import os
import re
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq
from ruamel.yaml.error import YAMLError
from ruamel.yaml.scalarstring import LiteralScalarString

from smartrag.core.errors import ConfigError
from smartrag.core.util.embedding.resolve import resolve
from smartrag.core.util.storage import Dialect, check_patterns, get_dialect

CONFIG_FILE = "config.yaml"
CONFIG_VERSION = 2
DEFAULT_PROVIDER = "gotoai"
DEFAULT_MODEL = "ruri-v3-310m@8k"
"""What `kb new` writes when no provider and model are given."""
MAX_DESCRIPTION = 300
"""Characters of a kb's description, counted as agents see it (one paragraph). Agents
choose a kb by it, and the MCP server puts it in every session's instructions."""

#: Lowercase only: a kb id is a directory name, and macOS and Windows file systems
#: ignore case, so `Legal` and `legal` would be two ids for one directory.
ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
ENV_REF = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")
_ENV_REF_ANYWHERE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

_HEADER = (
    "Smart RAG knowledge base. `smartrag run` edits this file in place and keeps comments.\n"
    "Secrets appear only as ${ENV_VAR} references, never as values."
)


def check_id(value: str, what: str) -> str:
    if not ID_PATTERN.match(value):
        raise ValueError(
            f"invalid {what} {value!r}: use 1-64 lowercase letters, digits, '-' or '_', "
            "starting with a letter or digit")
    return value


def description_length(text: str) -> int:
    """Its length as agents see it: whitespace runs, line breaks included, count as one."""
    return len(" ".join(text.split()))


def check_description(text: str) -> str:
    """The description, stripped. Enforced where it is written (`kb new`, `kb set`), not on
    load: a longer hand-edited one still loads, and `kb status` warns."""
    text = text.strip()
    length = description_length(text)
    if length > MAX_DESCRIPTION:
        raise ValueError(f"the description is {length} characters; the limit is "
                         f"{MAX_DESCRIPTION}, since agents read it in every session")
    return text


def _secret_ref(value: str | None) -> str | None:
    if value is not None and not ENV_REF.match(value):
        raise ValueError(
            "must be an environment variable reference such as ${OPENAI_API_KEY}, never "
            "the secret itself")
    return value


def _is_loopback_host(host: str | None) -> bool:
    if host is None:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


MAX_EMBEDDING_PARALLELISM = 4
"""The most embedding requests a run may keep in flight, whatever sets it: each is a worker
process of its own (about 60 MB), and an embedding endpoint gains little from more."""


class PrefixConfig(_Strict):
    """A custom endpoint's query and document templates, each with `{text}`."""

    query: str
    document: str


class EmbeddingConfig(_Strict):
    """Where this kb's vectors come from: a provider and one of its
    models from Smart RAG's catalog, plus this kb's own settings. Everything else (the
    URL of a cloud provider, the dialect, the limits) comes from the catalog, so it is
    never copied here. The index records the resulting vector space."""

    provider_id: str
    model_profile_id: str
    """The model as the provider names it, sent as `model` in each request."""
    base_url: str | None = None
    """`gotoai` and `custom` only: the endpoint's base (`…/v1`) or its full
    `…/v1/embeddings` URL. `gotoai` defaults to GotoAI's endpoint, `custom` to
    `${SMARTRAG_EMBED_BASE_URL}`; every other provider's URL is fixed by the catalog."""
    api_key: str | None = None
    """A `${VAR}` reference. Defaults to the provider's usual variable, e.g.
    `${OPENAI_API_KEY}`. Leave the variable unset or empty for an endpoint without
    authentication: then no Authorization header is sent at all."""
    dimensions: int | None = Field(default=None, ge=1)
    """Shorter vectors, for a model that allows them. Required for `custom`."""
    batch_size: int = Field(default=32, ge=1, le=2048)
    """Texts per request, within the provider's per-request limit."""
    parallelism: int = Field(default=1, ge=1, le=MAX_EMBEDDING_PARALLELISM)
    """The most embedding requests `sync` keeps in flight at once, each in its own worker
    process, at most `MAX_EMBEDDING_PARALLELISM`. 1 sends them one at a time, with no
    worker processes. A remote endpoint, where each request waits for a network round
    trip, indexes faster with more. `--embedding-parallelism` overrides it for one run."""

    # --- `custom` only: what the catalog states for every other provider ------------
    model_canonical_name: str | None = None
    """The Hugging Face repo id of an open model; `@<vendor>/<model>` for a closed one."""
    model_embedding_compatibility_id: str | None = None
    """Defaults to `model_canonical_name`; set it when several models share vectors."""
    max_input_tokens: int | None = Field(default=None, ge=1)
    dialect: Literal["openai_plain", "openai_input_type", "openai_prefix"] | None = None
    """How queries and documents are marked: not at all (the default), by
    `input_type: query | document`, or by `prefix` templates."""
    prefix: PrefixConfig | None = None

    @field_validator("api_key")
    @classmethod
    def _api_key_is_ref(cls, value: str | None) -> str | None:
        return _secret_ref(value)

    @model_validator(mode="after")
    def _in_catalog(self) -> EmbeddingConfig:
        try:
            resolve(self)
        except ConfigError as exc:
            raise ValueError(exc.message) from exc
        return self


CHUNK_TOKENS_LOW = 50
CHUNK_TOKENS_HIGH = 8000
"""The range of each chunk size (`target_tokens`, `max_tokens`, `min_tokens`)."""


class ChunkConfig(_Strict):
    """Chunking budget, counted in the embedding model's own tokenizer."""

    target_tokens: int = Field(default=500, ge=CHUNK_TOKENS_LOW, le=CHUNK_TOKENS_HIGH)
    max_tokens: int = Field(default=768, ge=CHUNK_TOKENS_LOW, le=CHUNK_TOKENS_HIGH)
    min_tokens: int = Field(default=80, ge=CHUNK_TOKENS_LOW, le=CHUNK_TOKENS_HIGH)
    overlap: int = Field(default=0, ge=0)
    max_opath_info_ratio: float = Field(default=0.5, ge=0, le=1)
    """The most of `max_tokens` the embedded OPath (heading path) may take."""

    @property
    def max_embed_tokens(self) -> int:
        """The longest text embedded: a full chunk and its OPath."""
        return self.max_tokens + int(self.max_opath_info_ratio * self.max_tokens)

    @model_validator(mode="after")
    def _ordered(self) -> ChunkConfig:
        if self.max_tokens < self.target_tokens:
            raise ValueError(f"chunk.max_tokens {self.max_tokens} cannot be less than "
                             f"chunk.target_tokens {self.target_tokens}")
        if self.min_tokens > self.target_tokens:
            raise ValueError(f"chunk.min_tokens {self.min_tokens} cannot be greater than "
                             f"chunk.target_tokens {self.target_tokens}")
        if self.overlap >= self.min_tokens:
            raise ValueError("chunk.overlap must be smaller than chunk.min_tokens")
        return self


def check_secret_refs(dialect: Dialect, location: dict[str, str],
                      credentials: dict[str, str]) -> None:
    """Raise `ValueError` unless every setting the dialect marks as secret is a `${VAR}`
    reference."""
    for block, settings, values in (("location", dialect.location, location),
                                    ("credentials", dialect.credentials, credentials)):
        for setting in settings:
            if setting.secret and setting.name in values:
                try:
                    _secret_ref(values[setting.name])
                except ValueError as exc:
                    raise ValueError(f"{block}.{setting.name} {exc}") from exc


class SourceConfig(_Strict):
    """A place in some storage that `sync` follows, with its subfolders.

    `dialect` names the kind of storage; `location` and `credentials` hold the dialect's
    own keys (`smartrag.core.util.storage`). `include` and `exclude` are patterns in the
    `.gitignore` idioms (`smartrag.core.util.storage.patterns`)."""

    id: str
    dialect: str
    location: dict[str, str]
    credentials: dict[str, str] = Field(default_factory=dict)
    include: list[str] = Field(default_factory=list)
    exclude: list[str] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def _valid_id(cls, value: str) -> str:
        return check_id(value, "source id")

    @model_validator(mode="after")
    def _fits_dialect(self) -> SourceConfig:
        dialect = get_dialect(self.dialect)
        dialect.check_settings(self.location, self.credentials)
        check_secret_refs(dialect, self.location, self.credentials)
        return self

    @field_validator("include", "exclude")
    @classmethod
    def _patterns(cls, value: list[str]) -> list[str]:
        check_patterns(value)
        return value


class RemoteConfig(_Strict):
    """The single hop to a Smart RAG server. The server embeds queries with its own
    credentials; only the user's token for that server is held here."""

    endpoint: str
    kb: str = Field(description="The kb's id on the remote server.")
    token: str

    @field_validator("kb")
    @classmethod
    def _valid_kb(cls, value: str) -> str:
        return check_id(value, "remote kb id")

    @field_validator("token")
    @classmethod
    def _token_is_ref(cls, value: str) -> str:
        _secret_ref(value)
        return value

    @field_validator("endpoint")
    @classmethod
    def _tls(cls, value: str) -> str:
        parsed = urlparse(value)
        if parsed.scheme == "https" and parsed.hostname:
            return value
        if parsed.scheme == "http" and _is_loopback_host(parsed.hostname):
            return value
        raise ValueError("remote.endpoint must be an https:// URL "
                         "(plain http:// is allowed only on a loopback address)")


class AgentConfig(_Strict):
    """What agents see of this kb, beyond what they always see: every document's attributes,
    including its `link` (`smartrag.core.kb.attributes`)."""

    show_paths: bool = True
    """Give agents each document's full path in citations. Turn off for a kb whose folder
    names are themselves sensitive."""

    @model_validator(mode="before")
    @classmethod
    def _no_attribute_list(cls, data: Any) -> Any:
        if isinstance(data, dict) and "attributes" in data:
            raise ValueError("agent.attributes is no longer used: agents see every attribute "
                             "in a source's attributes folder; remove the line")
        return data


class KbConfig(_Strict):
    version: int = CONFIG_VERSION
    id: str
    title: str
    description: str = ""
    kind: Literal["local", "remote"] = "local"
    embedding: EmbeddingConfig | None = None
    chunk: ChunkConfig | None = None
    sources: list[SourceConfig] = Field(default_factory=list)
    remote: RemoteConfig | None = None
    agent: AgentConfig = Field(default_factory=AgentConfig)

    @field_validator("id")
    @classmethod
    def _valid_id(cls, value: str) -> str:
        return check_id(value, "kb id")

    @field_validator("version")
    @classmethod
    def _known_version(cls, value: int) -> int:
        if value != CONFIG_VERSION:
            raise ValueError(f"config version {value} is not supported "
                             f"(this smartrag reads version {CONFIG_VERSION})")
        return value

    @model_validator(mode="after")
    def _shape_matches_kind(self) -> KbConfig:
        if self.kind == "local":
            if self.remote is not None:
                raise ValueError("a local kb has no `remote` section")
            if self.embedding is None:
                raise ValueError("a local kb needs an `embedding` section")
            if self.chunk is None:
                self.chunk = ChunkConfig()
            limit = resolve(self.embedding).max_input_tokens
            if self.chunk.max_embed_tokens > limit:
                raise ValueError(
                    f"chunk.max_tokens {self.chunk.max_tokens} with its OPath "
                    f"({self.chunk.max_embed_tokens} tokens) is over the embedding model's "
                    f"input limit of {limit} tokens")
            seen: set[str] = set()
            for source in self.sources:
                if source.id in seen:
                    raise ValueError(f"source id {source.id!r} appears twice")
                seen.add(source.id)
        else:
            if self.remote is None:
                raise ValueError("a remote kb needs a `remote` section")
            extra = [name for name in ("embedding", "chunk")
                     if getattr(self, name) is not None]
            if self.sources:
                extra.append("sources")
            if extra:
                raise ValueError(
                    f"a remote kb's sources and embedding are managed by its server; "
                    f"remove: {', '.join(extra)}")
        return self

    def env_refs(self) -> list[str]:
        """Every `${VAR}` this config references, in order of first appearance, including
        the embedding provider's variables when the config leaves them to the catalog."""
        names: list[str] = []
        values = _strings(self.model_dump(mode="json"))
        if self.embedding is not None:
            spec = resolve(self.embedding)
            values += [spec.base_url] + ([spec.api_key] if spec.api_key else [])
        for value in values:
            for name in _ENV_REF_ANYWHERE.findall(value):
                if name not in names:
                    names.append(name)
        return names

    def missing_env(self, environ: dict[str, str] | None = None) -> list[str]:
        env = os.environ if environ is None else environ
        return [name for name in self.env_refs() if not env.get(name)]


def resolve_refs(value: str, environ: dict[str, str] | None = None) -> str:
    """`value` with every `${VAR}` replaced from the environment."""
    env = os.environ if environ is None else environ
    missing = [name for name in _ENV_REF_ANYWHERE.findall(value) if not env.get(name)]
    if missing:
        raise ConfigError(f"environment variable(s) not set: {', '.join(missing)}",
                          {"missing": missing})
    return _ENV_REF_ANYWHERE.sub(lambda m: env[m.group(1)], value)


def resolve_optional_ref(value: str | None, environ: dict[str, str] | None = None) -> str | None:
    """An optional secret such as `embedding.api_key`: None when the config names none, or
    when a variable it refers to is unset, empty or only whitespace. The caller then sends
    no credential at all, rather than an empty one, which some servers reject."""
    if not value:
        return None
    env = os.environ if environ is None else environ
    if any(not env.get(name, "").strip() for name in _ENV_REF_ANYWHERE.findall(value)):
        return None
    return resolve_refs(value, environ).strip() or None


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for item in value.values() for s in _strings(item)]
    if isinstance(value, list):
        return [s for item in value for s in _strings(item)]
    return []


def describe_validation_error(error: ValidationError) -> str:
    lines = []
    for item in error.errors():
        where = ".".join(str(part) for part in item["loc"]) or "config"
        message = str(item["msg"]).removeprefix("Value error, ")
        lines.append(f"{where}: {message}")
    return "; ".join(lines)


def parse_config(data: Any, origin: str) -> KbConfig:
    if not isinstance(data, dict):
        raise ConfigError(f"{origin}: expected a mapping at the top level")
    if data.get("version") == 1:
        raise ConfigError(f"{origin}: this kb was made by smartrag 0.0.x, which this "
                          "version does not read; make the kb again", {"path": origin})
    try:
        return KbConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"{origin}: {describe_validation_error(exc)}",
                          {"path": origin}) from exc


def _yaml() -> YAML:
    yaml = YAML()  # round-trip: keeps comments, key order and quoting
    yaml.preserve_quotes = True
    yaml.indent(mapping=2, sequence=4, offset=2)
    yaml.width = 4096  # never fold a long path onto a second line
    return yaml


def _plain(value: Any) -> Any:
    """Round-trip containers and string subclasses as plain Python, for validation."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, str):
        return str(value)
    return value


def _block_seq(items: list[Any]) -> CommentedSeq:
    seq = CommentedSeq(items)
    seq.fa.set_block_style()
    return seq


def _source_map(source: SourceConfig) -> CommentedMap:
    node = CommentedMap([("id", source.id), ("dialect", source.dialect),
                         ("location", CommentedMap(source.location))])
    if source.credentials:
        node["credentials"] = CommentedMap(source.credentials)
    if source.include:
        node["include"] = _block_seq(list(source.include))
    if source.exclude:
        node["exclude"] = _block_seq(list(source.exclude))
    return node


class ConfigDocument:
    """A kb's `config.yaml` as the user sees it, plus its validated model.

    Edits go to the YAML tree, not to a fresh dump of the model, so anything a command
    does not own — comments, key order, quoting, blank lines — is written back as it was.
    Every edit is re-validated before it can be saved."""

    def __init__(self, path: Path, data: CommentedMap, model: KbConfig) -> None:
        self.path = path
        self.data = data
        self.model = model

    @classmethod
    def load(cls, path: Path) -> ConfigDocument:
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise ConfigError(f"{path} does not exist", {"path": str(path)}) from exc
        except OSError as exc:
            raise ConfigError(f"{path} cannot be read: {exc}", {"path": str(path)}) from exc
        try:
            data = _yaml().load(text)
        except YAMLError as exc:
            raise ConfigError(f"{path} is not valid YAML: {exc}", {"path": str(path)}) from exc
        model = parse_config(_plain(data), str(path))
        assert isinstance(data, CommentedMap)
        return cls(path, data, model)

    @classmethod
    def create(cls, path: Path, model: KbConfig) -> ConfigDocument:
        """A new file, with a header and a short guide comment on the keys people edit."""
        data = CommentedMap()
        data["version"] = model.version
        data["id"] = model.id
        data["title"] = model.title
        description = model.description
        data["description"] = (LiteralScalarString(description) if "\n" in description
                               else description)
        data["kind"] = model.kind
        data.yaml_set_start_comment(_HEADER)
        data.yaml_set_comment_before_after_key(
            "description", before="What this kb contains, and what it does not. Agents choose "
                                  "a kb by this text.")
        if model.kind == "remote":
            assert model.remote is not None
            data["remote"] = CommentedMap(model.remote.model_dump(mode="json"))
            data.yaml_set_comment_before_after_key(
                "remote", before="The one hop to a Smart RAG server, which embeds and searches. "
                                 "Only the name of your token's variable is stored.")
        else:
            assert model.embedding is not None and model.chunk is not None
            data["embedding"] = CommentedMap(model.embedding.model_dump(mode="json",
                                                                        exclude_none=True))
            data.yaml_set_comment_before_after_key(
                "embedding", before="Where vectors come from: a provider and one of its "
                                    "models (`smartrag run provider list`). A model in "
                                    "another vector space means `kb reindex`. "
                                    "parallelism: embedding requests in flight at once "
                                    "during sync; raise it for a remote endpoint.")
            data["chunk"] = CommentedMap(model.chunk.model_dump(mode="json"))
            data["sources"] = _block_seq([_source_map(s) for s in model.sources])
            data.yaml_set_comment_before_after_key(
                "sources", before="What `kb sync` follows, subfolders included. Edit with "
                                  "`smartrag run source add|set|remove`, or by hand. "
                                  "include and exclude are patterns as in a .gitignore "
                                  "file.")
            data["agent"] = CommentedMap(model.agent.model_dump(mode="json"))
            data.yaml_set_comment_before_after_key(
                "agent", before="What agents see beyond every document's attributes. "
                                "show_paths: each document's full path in citations; false "
                                "for a kb whose folder names are sensitive.")
        document = cls(path, data, model)
        document._revalidate()
        return document

    def add_source(self, source: SourceConfig) -> None:
        sources = self.data.get("sources")
        if not isinstance(sources, CommentedSeq):
            sources = _block_seq([])
            self.data["sources"] = sources
        elif not sources:
            sources.fa.set_block_style()  # `sources: []` would otherwise stay inline
        sources.append(_source_map(source))
        self._revalidate()

    def set_source(self, source: SourceConfig) -> None:
        """Replace the source with the same id, where it stands in the list."""
        sources = self.data.get("sources")
        if isinstance(sources, CommentedSeq):
            for index, item in enumerate(sources):
                if isinstance(item, dict) and item.get("id") == source.id:
                    sources[index] = _source_map(source)
                    break
        self._revalidate()

    def set_title(self, text: str) -> None:
        self.data["title"] = text
        self._revalidate()

    def set_description(self, text: str) -> None:
        value = LiteralScalarString(text) if "\n" in text else text
        if "description" in self.data:
            self.data["description"] = value
        else:
            keys = list(self.data)
            at = keys.index("title") + 1 if "title" in keys else len(keys)
            self.data.insert(at, "description", value)
        self._revalidate()

    def set_embedding(self, embedding: EmbeddingConfig, chunk: ChunkConfig | None = None) -> None:
        """Replace the embedding section, and the chunk section with it when given: the
        two are checked together, since the largest chunk must fit the model."""
        self.data["embedding"] = CommentedMap(embedding.model_dump(mode="json",
                                                                   exclude_none=True))
        if chunk is not None:
            self.data["chunk"] = CommentedMap(chunk.model_dump(mode="json"))
        self._revalidate()

    def remove_source(self, source_id: str) -> None:
        sources = self.data.get("sources")
        if isinstance(sources, CommentedSeq):
            for index, item in enumerate(sources):
                if isinstance(item, dict) and item.get("id") == source_id:
                    del sources[index]
                    break
        self._revalidate()

    def _revalidate(self) -> None:
        self.model = parse_config(_plain(self.data), str(self.path))

    def save(self) -> None:
        """Write atomically, readable by the owner only: the file names env variables, and
        the directory beside it holds the index of the user's documents."""
        tmp = self.path.with_name(f".{self.path.name}.tmp-{os.getpid()}")
        try:
            with open(tmp, "w", encoding="utf-8") as handle:
                _yaml().dump(self.data, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.path)
        finally:
            tmp.unlink(missing_ok=True)


def load_config(path: Path) -> KbConfig:
    return ConfigDocument.load(path).model
