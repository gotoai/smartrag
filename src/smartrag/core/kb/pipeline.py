"""The pipeline version hash: whether two indexes were built the same way."""

from __future__ import annotations

import hashlib
import json

from smartrag.core.kb.config import KbConfig
from smartrag.core.util.chunking import CHUNKER_VERSION
from smartrag.core.util.extract.units import EXTRACTOR_VERSION
from smartrag.core.util.indexdb import LEXIFY_VERSION
from smartrag.core.util.tokens import TOKEN_ESTIMATOR


def pipeline_version_hash(config: KbConfig) -> str:
    """A hash of everything that shapes a document's chunks. An index is built with one
    value of it. A check code, not a version: it has no order."""
    assert config.chunk is not None
    payload = {"extract": EXTRACTOR_VERSION, "tokens": TOKEN_ESTIMATOR,
               "lexify": LEXIFY_VERSION, "chunker": CHUNKER_VERSION,
               "chunk": config.chunk.model_dump()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
