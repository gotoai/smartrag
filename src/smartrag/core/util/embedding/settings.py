"""The `embedding` section of a kb's config: the provider, its model, and the kb's own
settings. `resolve` combines it with the catalog."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from smartrag.core.errors import ConfigError
from smartrag.core.util.embedding.resolve import resolve
from smartrag.core.util.refs import secret_ref

MAX_EMBEDDING_PARALLELISM = 4
"""The most embedding requests a run may keep in flight, whatever sets it: each is a worker
process of its own (about 60 MB), and an embedding endpoint gains little from more."""


class PrefixConfig(BaseModel):
    """A custom endpoint's query and document templates, each with `{text}`."""

    model_config = ConfigDict(extra="forbid")

    query: str
    document: str


class EmbeddingConfig(BaseModel):
    """Where this kb's vectors come from: a provider and one of its
    models from Smart RAG's catalog, plus this kb's own settings. Everything else (the
    URL of a cloud provider, the dialect, the limits) comes from the catalog, so it is
    never copied here. The index records the resulting vector space."""

    model_config = ConfigDict(extra="forbid")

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
        return secret_ref(value)

    @model_validator(mode="after")
    def _in_catalog(self) -> EmbeddingConfig:
        try:
            resolve(self)
        except ConfigError as exc:
            raise ValueError(exc.message) from exc
        return self
