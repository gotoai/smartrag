"""Packing extracted units into chunks.

* The document's **canonical text** is its units joined by newlines; a chunk is a span
  `[start, end)` of it, so snippets, highlights and neighbour expansion need no copy.
* Units are packed greedily up to `target_tokens`, never past `max_tokens`.
* A **heading** ends the current chunk if it already holds `min_tokens`; otherwise the
  heading joins it. Every chunk records its **OPath** (outline path, after XPath in
  the DOM): the headings in force where it starts, `title > … > section`. It is prepended to
  the text that gets embedded.
* **A heading no OPath carries in full** goes into the text: one with nothing under it, or
  one longer than an OPath entry. It starts the next chunk, or ends the last one; many
  of them, such as a table of contents, or ones next to a larger table, get chunks of
  their own.
* **The embedded OPath is at most `max_opath_info_ratio` of `max_tokens`:** the full
  OPath; if that is too long, its top level and last two (a document's title and the
  section the chunk is in); if that is still too long, none. So the embedded text is at
  most `max_tokens` × (1 + ratio). Citations and the keyword index keep the full OPath.
* **A table that fits in `max_tokens`** (header and rows) is packed whole, like text, with
  its header inline, so the many small tables of a financial report do not each become a
  chunk of their own. It never straddles two chunks: if it does not fit in the current
  one, it starts the next.
* **A larger table** gets chunks of its own: its rows share a chunk only with rows of the
  same table, and every such chunk repeats the table's header row as its `prefix`.
* A unit longer than `max_tokens` is split at sentence ends (`。！？.!?` and line breaks);
  a single sentence that is still too long is cut into windows that overlap slightly.
* A small last chunk is merged into the one before it when they belong together.

Token counts are estimates (`smartrag.core.util.tokens`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field, model_validator

from smartrag.core.util.extract.units import Unit
from smartrag.core.util.tokens import estimate_tokens

CHUNKER_VERSION = "5"  # 2: tables that fit in a chunk packed whole with the text around them;
#                        3: the embedded OPath shortened to fit its budget;
#                           heading lines inside a chunk count towards its size;
#                        5: headings no OPath carries are part of the text
_SENTENCE_END = re.compile(r"(?<=[。！？!?])|(?<=\.)\s+|\n")
_MAX_HEADING_CHARS = 80
_WINDOW_OVERLAP_TOKENS = 32


CHUNK_TOKENS_LOW = 50
CHUNK_TOKENS_HIGH = 8000
"""The range of each chunk size (`target_tokens`, `max_tokens`, `min_tokens`)."""


class ChunkConfig(BaseModel):
    """Chunking budget, counted in the embedding model's own tokenizer. The
    `chunk` section of a kb's config."""

    model_config = ConfigDict(extra="forbid")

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


@dataclass
class Chunk:
    ordinal: int
    start: int
    end: int
    text: str
    tokens: int
    heading_path: list[str] = field(default_factory=list)
    prefix: str = ""
    """A table's header row, for row chunks."""
    page: int | None = None
    page_end: int | None = None
    location: str | None = None
    embed_opath: list[str] | None = None
    """The OPath as embedded (`fit_opath`); None embeds the full OPath."""

    def embed_text(self) -> str:
        """What is embedded: the OPath, then the table header, then the text."""
        parts = []
        path = self.heading_path if self.embed_opath is None else self.embed_opath
        if path:
            parts.append(" > ".join(path))
        if self.prefix:
            parts.append(self.prefix)
        parts.append(self.text)
        return "\n".join(parts)


@dataclass
class _Piece:
    unit: Unit
    start: int
    end: int
    tokens: int


@dataclass
class _Waiting:
    """A heading read since the last chunk ended."""

    piece: _Piece
    parents: list[str]


def canonical_text(units: list[Unit]) -> tuple[str, list[tuple[int, int]]]:
    spans = []
    position = 0
    for unit in units:
        spans.append((position, position + len(unit.text)))
        position += len(unit.text) + 1
    return "\n".join(unit.text for unit in units), spans


def chunk_units(units: list[Unit], config: ChunkConfig) -> tuple[str, list[Chunk]]:
    text, spans = canonical_text(units)
    headers = {u.group: u.text for u in units if u.kind == "header" and u.group is not None}
    pieces: list[_Piece] = []
    for unit, (start, end) in zip(units, spans):
        tokens = estimate_tokens(unit.text)
        if unit.kind not in ("heading", "header") and tokens > config.max_tokens:
            pieces += _split(unit, start, end, text, config.max_tokens)
        else:
            pieces.append(_Piece(unit, start, end, tokens))

    chunks: list[Chunk] = []
    path: list[tuple[int, str]] = []
    path_pieces: list[_Piece] = []  # the headings of `path`
    waiting: list[_Waiting] = []
    last_group: int | None = None  # the table of the last chunk, if it is rows of one
    current: list[_Piece] = []
    current_path: list[str] = []
    current_group: int | None = None
    current_tokens = 0

    def flush() -> None:
        nonlocal current, current_tokens, last_group
        if current:
            body = [p for p in current if p.unit.kind != "heading"] or current
            first, last = current[0], current[-1]
            pages = [p.unit.page for p in current if p.unit.page is not None]
            prefix = headers.get(current_group, "") if current_group is not None else ""
            chunks.append(Chunk(
                ordinal=len(chunks), start=first.start, end=last.end,
                text=text[first.start:last.end], tokens=current_tokens,
                heading_path=list(current_path), prefix=prefix,
                page=min(pages) if pages else None, page_end=max(pages) if pages else None,
                location=_location(body)))
            last_group = current_group
        current, current_tokens = [], 0

    tables: dict[int, int] = {}  # group -> tokens of its header and rows
    for piece in pieces:
        if piece.unit.kind in ("header", "row") and piece.unit.group is not None:
            tables[piece.unit.group] = tables.get(piece.unit.group, 0) + piece.tokens

    def place_headings(body_tokens: int | None) -> None:
        """Before a chunk starts: put the waiting headings its OPath does not carry in
        full into its text, or into chunks of their own. `body_tokens` is the size of the
        text that opens the chunk; None when no text does (a table, the document's end)."""
        nonlocal waiting, current, current_path, current_group, current_tokens
        headings, waiting = waiting, []
        carried = {p.start for p in path_pieces
                   if len(p.unit.text.strip()) <= _MAX_HEADING_CHARS}
        bare = [i for i, h in enumerate(headings)
                if not h.piece.unit.generated and h.piece.start not in carried]
        if not bare:
            return
        joined = [h.piece for h in headings[bare[0]:]]
        run = joined[:bare[-1] - bare[0] + 1]
        tokens = sum(p.tokens for p in joined)
        if (body_tokens is not None and sum(p.tokens for p in run) < config.min_tokens
                and tokens + body_tokens <= config.max_tokens):
            current, current_tokens = joined, tokens
            return
        current_path, current_group = headings[bare[0]].parents, None
        for piece in run:
            for part in ([piece] if piece.tokens <= config.max_tokens else
                         _split(piece.unit, piece.start, piece.end, text, config.max_tokens)):
                if current and current_tokens + part.tokens > config.max_tokens:
                    flush()
                current.append(part)
                current_tokens += part.tokens
                if current_tokens >= config.target_tokens:
                    flush()
        flush()

    def close_with_headings() -> None:
        """The headings after the last text: a few end the last chunk."""
        path_pieces.clear()  # no text follows that would carry them
        while waiting and waiting[-1].piece.unit.generated:
            waiting.pop()
        if not waiting:
            return
        tokens = sum(h.piece.tokens for h in waiting)
        last = chunks[-1] if chunks and last_group is None else None
        if (last is None or tokens >= config.min_tokens
                or last.tokens + tokens > config.max_tokens
                or text[last.end:waiting[0].piece.start].strip()):
            place_headings(None)
            return
        last.end = waiting[-1].piece.end
        last.text = text[last.start:last.end]
        last.tokens += tokens
        pages = [p for p in (last.page_end, waiting[-1].piece.unit.page) if p is not None]
        last.page_end = max(pages) if pages else None

    def add_block(block: list[_Piece]) -> None:
        """Text, or a small table whole: never split between two chunks."""
        nonlocal current_path, current_group, current_tokens
        tokens = sum(p.tokens for p in block)
        if current and (current_group is not None
                        or current_tokens + tokens > config.max_tokens):
            flush()
        if not current:
            place_headings(tokens)
            current_path = [h for _level, h in path]
            current_group = None
        current.extend(block)
        current_tokens += tokens
        if current_tokens >= config.target_tokens:
            flush()

    i = 0
    while i < len(pieces):
        piece = pieces[i]
        unit = piece.unit
        i += 1
        group = unit.group if unit.kind in ("header", "row") else None
        if group is not None and tables.get(group, config.max_tokens + 1) <= config.max_tokens:
            block = [piece]
            while i < len(pieces) and pieces[i].unit.kind in ("header", "row") \
                    and pieces[i].unit.group == group:
                block.append(pieces[i])
                i += 1
            add_block(block)
            continue
        if unit.kind == "header":
            continue
        if unit.kind == "heading":
            if current_tokens >= config.min_tokens:
                flush()
            heading = unit.text.strip()[:_MAX_HEADING_CHARS]
            kept = [n for n, (level, _h) in enumerate(path) if level < unit.level]
            parents = [path[n][1] for n in kept]
            path = [path[n] for n in kept] + [(unit.level, heading)]
            path_pieces = [path_pieces[n] for n in kept] + [piece]
            if current:
                if current_tokens + piece.tokens > config.max_tokens:
                    flush()
                else:  # its line is in the chunk's text, so it counts
                    current.append(piece)
                    current_tokens += piece.tokens
            if not current:
                waiting.append(_Waiting(piece, parents))
            continue
        group = unit.group if unit.kind == "row" else None
        if current and (group != current_group or current_tokens + piece.tokens
                        > config.max_tokens):
            flush()
        if not current:
            place_headings(piece.tokens if group is None else None)
            current_path = [h for _level, h in path]
            current_group = group
            if group is not None and group in headers:
                current_tokens = estimate_tokens(headers[group])
        current.append(piece)
        current_tokens += piece.tokens
        if current_tokens >= config.target_tokens:
            flush()
    flush()
    close_with_headings()
    chunks = _merge_small_tail(chunks, text, config)
    budget = int(config.max_opath_info_ratio * config.max_tokens)
    for chunk in chunks:
        chunk.embed_opath = fit_opath(chunk.heading_path, budget)
    return text, chunks


def fit_opath(path: list[str], budget: int) -> list[str]:
    """The OPath to embed within `budget` tokens: the full one; else its top level and
    last two; else none."""
    for candidate in ([path, path[:1] + path[-2:]] if len(path) > 3 else [path]):
        if candidate and estimate_tokens(" > ".join(candidate)) <= budget:
            return candidate
    return []


def _location(body: list[_Piece]) -> str | None:
    rows = [p.unit.row for p in body if p.unit.row is not None]
    where = body[0].unit.location
    if rows and where:
        first, last = min(rows), max(rows)
        return f"{where}, row {first}" if first == last else f"{where}, rows {first}-{last}"
    return where


def _merge_small_tail(chunks: list[Chunk], text: str, config: ChunkConfig) -> list[Chunk]:
    if len(chunks) < 2:
        return chunks
    last, before = chunks[-1], chunks[-2]
    same_context = (last.prefix == before.prefix and last.heading_path == before.heading_path)
    if (last.tokens < config.min_tokens and same_context
            and before.tokens + last.tokens <= config.max_tokens):
        before.end = last.end
        before.text = text[before.start:before.end]
        before.tokens += last.tokens
        before.page_end = max(p for p in (before.page_end, last.page_end) if p is not None) \
            if (before.page_end or last.page_end) else None
        return chunks[:-1]
    return chunks


def _split(unit: Unit, start: int, end: int, text: str, max_tokens: int) -> list[_Piece]:
    """Sentences packed up to `max_tokens`; an over-long sentence in overlapping windows."""
    spans: list[tuple[int, int]] = []
    cursor = start
    for match in _SENTENCE_END.finditer(text, start, end):
        if match.end() > cursor and match.start() >= cursor:
            spans.append((cursor, match.end()))
            cursor = match.end()
    if cursor < end:
        spans.append((cursor, end))

    pieces: list[_Piece] = []
    group_start: int | None = None
    group_end = start
    group_tokens = 0
    for s, e in spans:
        tokens = estimate_tokens(text[s:e])
        if tokens > max_tokens:
            if group_start is not None:
                pieces.append(_Piece(unit, group_start, group_end, group_tokens))
                group_start, group_tokens = None, 0
            pieces += _windows(unit, s, e, text, max_tokens)
            continue
        if group_start is not None and group_tokens + tokens > max_tokens:
            pieces.append(_Piece(unit, group_start, group_end, group_tokens))
            group_start, group_tokens = None, 0
        if group_start is None:
            group_start = s
        group_end, group_tokens = e, group_tokens + tokens
    if group_start is not None:
        pieces.append(_Piece(unit, group_start, group_end, group_tokens))
    return [p for p in pieces if text[p.start:p.end].strip()]


def _windows(unit: Unit, start: int, end: int, text: str, max_tokens: int) -> list[_Piece]:
    # Characters per window at the densest rate (1.5 Japanese characters per token), so a
    # window never exceeds the budget whatever the script.
    size = max(1, int(max_tokens * 1.5))
    step = max(1, size - int(_WINDOW_OVERLAP_TOKENS * 1.5))
    pieces = []
    position = start
    while position < end:
        stop = min(end, position + size)
        pieces.append(_Piece(unit, position, stop, estimate_tokens(text[position:stop])))
        if stop == end:
            break
        position += step
    return pieces
