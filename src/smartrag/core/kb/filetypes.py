"""File types a source can be limited to, as groups of extensions.

Choosing types is a way to write a source's `include` and `exclude` patterns:

* every type chosen: no patterns, so the source takes every file Smart RAG can read,
  including text files it recognises by their bytes;
* the other text files chosen, some types not: each type not chosen is excluded;
* the other text files not chosen: only the chosen types are included, since text
  recognised by its bytes has no extension to name.

Patterns match case-insensitively, so `**/*.pdf` also takes `REPORT.PDF`.
"""

from __future__ import annotations

from collections.abc import Collection

from smartrag.core.errors import InvalidRequest

FILE_TYPES: dict[str, tuple[str, ...]] = {
    "text": (".txt", ".text", ".log"),
    "markdown": (".md", ".markdown", ".mdx"),
    "html": (".html", ".htm", ".xhtml"),
    "markup": (".rst", ".adoc", ".asciidoc"),
    "structured": (".json", ".jsonl", ".yaml", ".yml", ".xml"),
    "rtf": (".rtf",),
    "email": (".eml",),
    "tabular": (".csv", ".tsv", ".tab"),
    "excel": (".xlsx", ".xlsm", ".xls", ".xlsb"),
    "pdf": (".pdf",),
    "word": (".docx", ".docm"),
    "powerpoint": (".pptx", ".pptm"),
}
OTHER_TEXT = "other"
"""Files with no extractor of their own, indexed when their bytes are text."""
ALL_TYPES: tuple[str, ...] = (*FILE_TYPES, OTHER_TEXT)


def _patterns(types: Collection[str]) -> list[str]:
    return [f"**/*{ext}" for key in FILE_TYPES if key in types for ext in FILE_TYPES[key]]


def type_patterns(types: Collection[str]) -> tuple[list[str], list[str]]:
    """The `(include, exclude)` patterns that limit a source to `types`."""
    unknown = sorted(set(types) - set(ALL_TYPES))
    if unknown:
        raise InvalidRequest(f"unknown file types: {', '.join(unknown)}; known: "
                             f"{', '.join(ALL_TYPES)}")
    if not types:
        raise InvalidRequest("choose at least one file type")
    if set(types) == set(ALL_TYPES):
        return [], []
    if OTHER_TEXT in types:
        return [], _patterns(set(FILE_TYPES) - set(types))
    return _patterns(types), []


def types_of(include: list[str], exclude: list[str]) -> list[str] | None:
    """The types a source's patterns stand for, or None when they are not ones
    `type_patterns` writes (patterns given by hand)."""
    if include:
        types = [key for key in FILE_TYPES if set(_patterns([key])) <= set(include)]
    else:
        types = [key for key in FILE_TYPES if not set(_patterns([key])) <= set(exclude)]
        types.append(OTHER_TEXT)
    try:
        return types if type_patterns(types) == (include, exclude) else None
    except InvalidRequest:
        return None
