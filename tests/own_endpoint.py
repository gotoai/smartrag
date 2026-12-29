"""The settings of a kb whose embeddings come from one's own OumiGo deployment."""

from __future__ import annotations

from typing import Any

from smartrag.core.kb.models import EndpointSettings

URL_ENV = "SMARTRAG_EMBED_BASE_URL"
KEY_ENV = "SMARTRAG_EMBED_API_KEY"


def own_endpoint() -> dict[str, Any]:
    """Arguments of `Home.new`."""
    return {"provider_id": "custom", "model_profile_id": "ruri-v3-310m@8k",
            "endpoint": EndpointSettings(dimensions=768, max_input_tokens=8192,
                                         dialect="openai_input_type")}
