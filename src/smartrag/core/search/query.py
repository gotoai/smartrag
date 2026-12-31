"""`kb search`: exact terms and a meaning over one kb.

1. The query is read (`grammar`): quoted terms are a condition, the rest is a meaning.
2. The filters and the condition say which chunks are considered. A condition is met within
   one chunk: its text, the header of its table, or its heading path.
3. One score orders them. With a meaning: the cosine similarity of the chunk's vector and
   the meaning's. With a condition alone: BM25 over its distinct terms, where a term in a
   heading counts twice. The two are never mixed, and neither depends on the page asked
   for, so pages follow on from each other.
4. At most `max_per_doc` chunks per document come first, so that one long document cannot
   fill the page; the other chunks follow, best first, so nothing is out of reach. For
   `group_by=document`, one chunk per document and no more.
5. The requested page, with the part of each chunk that shows the most of the query.

With `partition_by`, the documents the filters leave are split by a key (an attribute or
`source`), and each partition contributes its best `top` hits, in the order of the one score.

If the embedding endpoint cannot be reached, a query with a condition is ranked by BM25, with
the reason in `fallback_reason`; a query that is only a meaning fails. Results are evidence
only: there is no answer field.
"""

from __future__ import annotations

import json
import math
import re
import time
import uuid
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from smartrag.core.errors import ConfigError, EmbedderUnavailable, InvalidRequest
from smartrag.core.kb.home import Home
from smartrag.core.search.cursors import binding as request_binding
from smartrag.core.search.cursors import decode_cursor, encode_cursor
from smartrag.core.search.filters import (
    Partitioning,
    documents_clause,
    filter_sql,
    matching_documents,
    named_documents,
    partitioning,
)
from smartrag.core.search.grammar import ParsedQuery, parse_query
from smartrag.core.search.models import (
    CompactHit,
    GroupBy,
    IndexDescription,
    KbCitation,
    KbSearchResponse,
    Matched,
    Partitions,
    PartitionValue,
    SearchFilter,
    SearchHit,
)
from smartrag.core.search.open_kb import OpenKb, open_kb
from smartrag.core.search.query_vectors import QueryVectorCache
from smartrag.core.util.embedding.api import Embedder, open_embedder, resolve
from smartrag.core.util.indexdb import Findable, fts_phrase, lexify, pieces_of
from smartrag.core.util.indexdb.vectors import load_vectors

DEPTH_CAP = 200
PARTITION_DEPTH_CAP = 10_000
"""Hits a partitioned search pages through: 1,000 listed values (the filter's limit) at
`MAX_TOP` each."""
MAX_LIMIT = 50
MAX_COMPACT_LIMIT = 100
"""A page of compact hits (about 300 characters each) is smaller than 50 full ones."""
MAX_PARTITION_VALUES = 50
"""Partitions a response counts the documents of: a key can have a value per document."""
MAX_TOP = 10
"""Hits per partition: past ten, a search filtered to that one value serves better."""
COMPACT_SNIPPET = 120
MAX_QUERY_CHARS = 2000
_BM25_WEIGHTS = "2.0, 1.0"  # heading, body
_MIN_FTS_IDF = 1e-6  # what FTS5's bm25() uses for a term in over half of the chunks
_SENTENCE_END = re.compile(r"[。．!?！？\n]\s*|\.\s+")

Ranked = tuple[int, float]
"""A chunk's id and score."""
Span = tuple[int, int]


def search_kb(home: Home, kb_id: str, query: str, *, limit: int = 10, page: int | None = None,
              cursor: str | None = None,
              group_by: GroupBy = "chunk", max_per_doc: int = 3,
              filters: SearchFilter | None = None, include: Iterable[str] = (),
              snippet_chars: int | None = None, partition_by: str | None = None,
              top: int = 1, compact: bool | None = None,
              hidden_attributes: Collection[str] = (),
              embedder: Embedder | None = None) -> KbSearchResponse:
    """`compact` is on by default with `partition_by`, off without; `snippet_chars`
    defaults to 300 characters, 120 for compact hits. Neither a filter nor `partition_by`
    may use one of `hidden_attributes`; leaving them out of the results is the caller's."""
    started = time.monotonic()
    filters = filters or SearchFilter()
    include = set(include)
    compact = partition_by is not None if compact is None else compact
    if snippet_chars is None:
        snippet_chars = COMPACT_SNIPPET if compact else 300
    _validate(query, limit, page, cursor, max_per_doc, snippet_chars, include, partition_by,
              top, compact)
    parsed = parse_query(query)
    kb = open_kb(home, kb_id, check_space=True)
    try:
        bound = request_binding("kb-search", kb_id, query, filters.model_dump(mode="json"),
                                group_by, max_per_doc, partition_by, top)
        offset = (decode_cursor(cursor, bound, kb.store.generation()) if cursor
                  else ((page or 1) - 1) * limit)
        depth = PARTITION_DEPTH_CAP if partition_by else DEPTH_CAP
        if offset >= depth:
            raise InvalidRequest(f"results are available to a depth of {depth}; "
                                 "refine the query instead of paging further")
        # Before the index is pinned, so that a slow endpoint does not hold it.
        q: np.ndarray | None = None
        fallback_reason: str | None = None
        by_meaning = bool(parsed.meaning)
        if by_meaning:
            try:
                q = _query_vector(kb, parsed.meaning, embedder)
            except EmbedderUnavailable as exc:
                if not parsed.groups:
                    raise
                fallback_reason = f"the embedding endpoint is unavailable ({exc.message}); " \
                                  "the unquoted text was not used"
                by_meaning = False
        kb.store.pin()
        generation = kb.store.generation()
        if cursor:
            decode_cursor(cursor, bound, generation)  # a sync may have ended meanwhile
        where, args = filter_sql(filters)
        if filters.attributes:
            clause, extra = documents_clause(
                matching_documents(kb.store, filters.attributes, hidden_attributes))
            where, args = f"{where} AND {clause}", args + extra
        if filters.document is not None:
            clause, extra = documents_clause(named_documents(
                kb.store, filters.document, hide_file_names="file_path" in hidden_attributes))
            where, args = f"{where} AND {clause}", args + extra
        split: Partitioning | None = None
        if partition_by:
            docs = [row[0] for row in kb.store.db.execute(
                f"SELECT d.doc_id FROM documents d WHERE {where}", args)]
            split = partitioning(kb.store, partition_by, docs, filters.attributes,
                                 hidden_attributes)
            clause, extra = documents_clause(sorted(split.of))
            where, args = f"{where} AND {clause}", args + extra

        left: _Chunks | None = None
        terms: list[_Term] = []
        if parsed.groups:
            terms = _find(kb, parsed, scored=not by_meaning)
            left = _Chunks.among(kb, where, args, _meeting(parsed, terms))
        elif split is not None or not filters.is_empty():
            left = _Chunks.read(kb, where, args)
        if by_meaning:
            scored = _similarity(kb, q, left)
        else:
            assert left is not None
            scored = left.ids, _bm25(terms, left)

        per_doc = None if group_by == "document" else max_per_doc
        need = offset + limit + 1
        counts: list[PartitionValue] = []
        if split is not None and left is not None:
            value_of = _document_values(kb, split)
            counts = _count_values(left, split, value_of)
            ordered = _select_partitioned(scored, left, value_of, per_doc, top, need)
        else:
            ordered = _best(kb, scored, left, per_doc, need)
        window = ordered[offset:offset + limit]
        end = offset + len(window)
        more = end < len(ordered) and end < depth
        hits = _hydrate(kb, window, offset, parsed, terms, include, snippet_chars, split, compact)
        assert kb.config.embedding is not None
        return KbSearchResponse(
            kb=kb_id, query_id="q_" + uuid.uuid4().hex[:12], query=query,
            condition=parsed.condition,
            matched=None if left is None else Matched(
                chunks=left.ids.size, documents=np.unique(left.docs).size),
            ranked_by="meaning" if by_meaning else "keyword",
            fallback_reason=fallback_reason, group_by=group_by,
            partitions=None if split is None else Partitions(
                key=split.key, top=top, count=len(set(split.of.values())),
                documents_without_key=split.without_key, values=counts,
                empty=[split.display(v) for v in split.empty]),
            compact=compact, results=hits,
            page=offset // limit + 1,
            next_cursor=encode_cursor(end, bound, generation) if more else None,
            index=IndexDescription(embedding_model=kb.store.meta("model_profile_id")
                                   or kb.config.embedding.model_profile_id),
            took_ms=int((time.monotonic() - started) * 1000))
    finally:
        kb.close()


def _validate(query: str, limit: int, page: int | None, cursor: str | None, max_per_doc: int,
              snippet_chars: int, include: set[str], partition_by: str | None, top: int,
              compact: bool) -> None:
    if not query.strip():
        raise InvalidRequest("the query is empty")
    if len(query) > MAX_QUERY_CHARS:
        raise InvalidRequest(f"the query is longer than {MAX_QUERY_CHARS} characters")
    most = MAX_COMPACT_LIMIT if compact else MAX_LIMIT
    if not 1 <= limit <= most:
        raise InvalidRequest(f"limit must be between 1 and {most}"
                             + ("" if compact else f" ({MAX_COMPACT_LIMIT} for compact results)"))
    if page is not None and cursor:
        raise InvalidRequest("give a page or a cursor, not both")
    if page is not None and page < 1:
        raise InvalidRequest("page must be 1 or more")
    if not 1 <= max_per_doc <= 50:
        raise InvalidRequest("max_per_doc must be between 1 and 50")
    if not 50 <= snippet_chars <= 2000:
        raise InvalidRequest("snippet_chars must be between 50 and 2000")
    if partition_by is not None and not partition_by.strip():
        raise InvalidRequest("partition_by is empty")
    if not 1 <= top <= MAX_TOP:
        raise InvalidRequest(f"top must be between 1 and {MAX_TOP}")
    if top != 1 and partition_by is None:
        raise InvalidRequest("top is the number of hits per partition: give partition_by")
    unknown = include - {"highlights", "text"}
    if unknown:
        raise InvalidRequest(f"unknown include: {', '.join(sorted(unknown))}")
    if compact and include:
        raise InvalidRequest("compact results carry no highlights or text; "
                             "give compact=false, or read the chunk")


# --- which chunks ------------------------------------------------------------------


_NONE = np.zeros(0, dtype=np.int64)
_FEW = 5000

Scored = tuple[np.ndarray, np.ndarray]
"""Chunk ids and their scores."""


@dataclass
class _Chunks:
    """The chunks a search's filters leave, sorted by id, each with its document's rowid.
    Read from the chunks' `(doc_id)` index alone: a chunk's row holds its vector, and
    reading a row per chunk is what makes a join to millions of chunks slow."""

    ids: np.ndarray
    docs: np.ndarray

    @classmethod
    def read(cls, kb: OpenKb, where: str, args: list[object]) -> _Chunks:
        rows = kb.store.db.execute(
            f"SELECT c.id, d.rowid FROM chunks c JOIN documents d ON d.doc_id = c.doc_id "
            f"WHERE {where}", args)
        pairs = np.fromiter(((row[0], row[1]) for row in rows),
                            dtype=[("id", np.int64), ("doc", np.int64)])
        pairs.sort(order="id")
        return cls(np.ascontiguousarray(pairs["id"]), np.ascontiguousarray(pairs["doc"]))

    @classmethod
    def among(cls, kb: OpenKb, where: str, args: list[object], ids: np.ndarray) -> _Chunks:
        """As `read`, and only those of `ids`."""
        if ids.size <= _FEW:
            return cls.read(kb, f"{where} AND c.id IN (SELECT value FROM json_each(?))",
                            [*args, json.dumps(ids.tolist())])
        every = cls.read(kb, where, args)
        keep = np.isin(every.ids, ids, assume_unique=True)
        return cls(every.ids[keep], every.docs[keep])

    def positions(self, ids: np.ndarray) -> np.ndarray:
        """Where `ids` sit in `self.ids`; -1 for those not left."""
        if not self.ids.size:
            return np.full(ids.size, -1, dtype=np.int64)
        at = np.minimum(np.searchsorted(self.ids, ids), self.ids.size - 1)
        return np.where(self.ids[at] == ids, at, -1)


@dataclass
class _Term:
    """A quoted term and the chunks that contain it, sorted by id."""

    text: str
    ids: np.ndarray
    scores: np.ndarray | None


def _find(kb: OpenKb, parsed: ParsedQuery, *, scored: bool) -> list[_Term]:
    """Each distinct term of the condition, in the FTS index of the whole kb: a filter
    changes neither how rare a term is nor its score."""
    total = int(kb.store.db.execute("SELECT count(*) FROM chunks").fetchone()[0])
    found: list[_Term] = []
    for term in parsed.terms:
        columns = f"rowid, bm25(chunk_fts, {_BM25_WEIGHTS})" if scored else "rowid, 0.0"
        rows = kb.store.db.execute(f"SELECT {columns} FROM chunk_fts WHERE chunk_fts MATCH ? "
                                   "ORDER BY rowid", (fts_phrase(term),))
        pairs = np.fromiter(((row[0], row[1]) for row in rows),
                            dtype=[("id", np.int64), ("score", np.float64)])
        ids = np.ascontiguousarray(pairs["id"])
        # FTS5 weighs a term in over half of the chunks as next to nothing. Its score holds
        # that weight as a factor, so it is replaced with one that stays positive.
        n = ids.size
        fts_idf = max(math.log((total - n + 0.5) / (n + 0.5)), _MIN_FTS_IDF)
        idf = math.log(1 + (total - n + 0.5) / (n + 0.5))
        found.append(_Term(term, ids, -pairs["score"] / fts_idf * idf if scored else None))
    return found


def _meeting(parsed: ParsedQuery, terms: list[_Term]) -> np.ndarray:
    """The chunks that hold at least one term of every group."""
    ids_of = {lexify(term.text): term.ids for term in terms}
    met: np.ndarray | None = None
    for group in parsed.groups:
        any_of = np.unique(np.concatenate([ids_of[lexify(term)] for term in group]))
        met = any_of if met is None else np.intersect1d(met, any_of, assume_unique=True)
    return _NONE if met is None else met


# --- their scores ------------------------------------------------------------------


def _bm25(terms: list[_Term], left: _Chunks) -> np.ndarray:
    scores = np.zeros(left.ids.size, dtype=np.float64)
    for term in terms:
        if term.scores is None:
            continue
        at = left.positions(term.ids)
        scores[at[at >= 0]] += term.scores[at >= 0]
    return scores


def _query_vector(kb: OpenKb, query: str, embedder: Embedder | None) -> np.ndarray | None:
    """The query's unit vector; None when the index holds no vectors to compare it with."""
    if kb.store.db.execute(
            "SELECT 1 FROM chunks WHERE embedding IS NOT NULL LIMIT 1").fetchone() is None:
        return None
    assert kb.config.embedding is not None
    space = resolve(kb.config.embedding).space.key
    cache = QueryVectorCache(kb.kb_dir / "cache")
    q = cache.get(space, query)
    if q is None:
        if embedder is None:
            embedder = open_embedder(kb.config.embedding)
        q = np.asarray(embedder.embed([query], "query")[0], dtype=np.float32)
        cache.put(space, query, q)
    return q / (float(np.linalg.norm(q)) or 1.0)


def _similarity(kb: OpenKb, q: np.ndarray | None, left: _Chunks | None) -> Scored:
    """The cosine similarity of the query's vector to every chunk left. Without `q` the
    index holds no vectors."""
    assert kb.config.embedding is not None
    if q is None:
        return _NONE, np.zeros(0)
    vectors = load_vectors(kb.store, kb.kb_dir / "cache", resolve(kb.config.embedding).space.key)
    if not vectors.rows:
        return _NONE, np.zeros(0)
    if q.shape[0] != vectors.dimensions:
        raise ConfigError(f"the query vector has {q.shape[0]} dimensions but the index holds "
                          f"{vectors.dimensions}")
    return vectors.scores(q, None if left is None else left.ids)


# --- the best of them --------------------------------------------------------------


def _ranked(scored: Scored, most: int | None = None) -> Scored:
    """Best first, chunks of the same score in the order they were indexed. At least the
    `most` best, and all that share the last one's score."""
    ids, scores = scored
    scores = np.round(scores.astype(np.float64), 6)
    if most is not None and most < ids.size:
        keep = scores >= np.partition(scores, ids.size - most)[ids.size - most]
        ids, scores = ids[keep], scores[keep]
    order = np.lexsort((ids, -scores))
    return ids[order], scores[order]


def _best(kb: OpenKb, scored: Scored, left: _Chunks | None, per_doc: int | None,
          need: int) -> list[Ranked]:
    """The first `need` of the results. `per_doc` as `_select` takes it."""
    most = max(200, 4 * need)
    while True:
        ranked = _ranked(scored, most)
        whole = ranked[0].size == scored[0].size
        kept = _select(kb, ranked, left, per_doc, need, whole=whole)
        if len(kept) >= need or whole:
            return kept
        most *= 8  # long documents filled the list


def _select(kb: OpenKb, ranked: Scored, left: _Chunks | None, per_doc: int | None,
            need: int, *, whole: bool) -> list[Ranked]:
    """The first `need` chunks: the best, at most `per_doc` of each document, and after all
    of those, the others. Without `per_doc`, one chunk of each document and no others.
    What comes after the last of the former is known only when `ranked` is the `whole`
    list."""
    docs_of = _documents(kb) if left is None else (
        lambda ids: left.docs[left.positions(ids)].tolist())
    taken: dict[object, int] = {}
    kept: list[Ranked] = []
    others: list[Ranked] = []
    for start in range(0, ranked[0].size, 500):
        ids, scores = ranked[0][start:start + 500], ranked[1][start:start + 500]
        for rowid, score, doc in zip(ids.tolist(), scores.tolist(), docs_of(ids), strict=True):
            if doc is None:
                continue
            if taken.get(doc, 0) >= (per_doc or 1):
                if len(others) < need:
                    others.append((rowid, score))
                continue
            taken[doc] = taken.get(doc, 0) + 1
            kept.append((rowid, score))
            if len(kept) >= need:
                return kept
    if whole and per_doc is not None:
        kept += others[:need - len(kept)]
    return kept


def _documents(kb: OpenKb) -> Callable[[np.ndarray], list[object]]:
    """Gives each chunk's document; None for a chunk whose document is not searchable."""
    def look_up(ids: np.ndarray) -> list[object]:
        marks = ",".join("?" * ids.size)
        doc_of = dict(kb.store.db.execute(
            f"SELECT c.id, d.rowid FROM chunks c JOIN documents d ON d.doc_id = c.doc_id "
            f"WHERE c.id IN ({marks}) AND d.status = 'ok'", ids.tolist()).fetchall())
        return [doc_of.get(rowid) for rowid in ids.tolist()]
    return look_up


def _document_values(kb: OpenKb, split: Partitioning) -> dict[int, object]:
    """Each document's value of the key, by the document's rowid, as `_Chunks.docs` has it."""
    return {int(row[0]): split.of[row[1]] for row in kb.store.db.execute(
        "SELECT rowid, doc_id FROM documents WHERE doc_id IN (SELECT value FROM json_each(?))",
        (json.dumps(sorted(split.of)),))}


def _count_values(left: _Chunks, split: Partitioning,
                  value_of: dict[int, object]) -> list[PartitionValue]:
    """The documents left for each value, most first. A value whose documents do not meet
    the query's condition counts 0."""
    counts = dict.fromkeys(value_of.values(), 0)
    for doc in np.unique(left.docs).tolist():
        counts[value_of[doc]] += 1
    most = sorted(counts.items(), key=lambda item: (-item[1], str(item[0])))
    return [PartitionValue(value=split.display(value), documents=n)
            for value, n in most[:MAX_PARTITION_VALUES]]


def _select_partitioned(scored: Scored, left: _Chunks, value_of: dict[int, object],
                        per_doc: int | None, top: int, need: int) -> list[Ranked]:
    """The first `need` of what the partitions contribute, best first. A partition gives its
    best `top` chunks, chosen as `_select` chooses. Every ranked chunk is among those left,
    so its document comes from `left`, without reading chunk rows."""
    ids, scores = _ranked(scored)
    docs = left.docs[left.positions(ids)]
    # Only then can a document's other chunks fill a partition.
    refill = per_doc is not None and top > per_doc
    taken: dict[int, int] = {}
    filled: dict[object, int] = {}
    others: dict[object, list[int]] = {}
    kept: list[int] = []
    for i, doc in enumerate(docs.tolist()):
        value = value_of[doc]
        if filled.get(value, 0) >= top:
            continue
        if taken.get(doc, 0) >= (per_doc or 1):
            if refill and len(held := others.setdefault(value, [])) < top:
                held.append(i)
            continue
        taken[doc] = taken.get(doc, 0) + 1
        filled[value] = filled.get(value, 0) + 1
        kept.append(i)
        if len(kept) >= need and not refill:
            break
    for value, held in others.items():
        kept += held[:top - filled[value]]
    return [(int(ids[i]), float(scores[i])) for i in sorted(kept)[:need]]


# --- results -----------------------------------------------------------------------


def _hydrate(kb: OpenKb, window: list[Ranked], offset: int, parsed: ParsedQuery,
             terms: list[_Term], include: set[str], snippet_chars: int, split: Partitioning | None,
             compact: bool) -> list[SearchHit | CompactHit]:
    if not window:
        return []
    ids = [rowid for rowid, _score in window]
    marks = ",".join("?" * len(ids))
    rows = {int(row["id"]): row for row in kb.store.db.execute(
        f"SELECT c.id, c.chunk_id, c.doc_id, c.prefix, c.heading_path, c.page, c.page_end, "
        f"c.location, d.source_id, d.path, d.title, d.file_type, d.indexed_at, "
        f"substr(ct.text, c.start + 1, c.end - c.start) AS text "
        f"FROM chunks c JOIN documents d ON d.doc_id = c.doc_id "
        f"JOIN contents ct ON ct.content_hash = d.content_hash "
        f"AND ct.file_type = d.file_type WHERE c.id IN ({marks})", ids)}
    attributes = kb.attributes((row["source_id"], row["path"]) for row in rows.values())
    rarest_first = [term.text for term in sorted(terms, key=lambda term: term.ids.size)]
    pieces = pieces_of(parsed.meaning)
    hits: list[SearchHit | CompactHit] = []
    for position, (rowid, score) in enumerate(window, offset + 1):
        row = rows[rowid]
        doc = attributes.get((row["source_id"], row["path"]))
        text = str(row["text"])
        findable = Findable(text)
        snippet, highlights = make_snippet(text, [findable.term(t) for t in rarest_first],
                                           [findable.piece(p) for p in pieces], snippet_chars)
        title = (doc.title if doc else None) or row["title"] or row["path"].rsplit("/", 1)[-1]
        partition = None if split is None else split.display(split.of[row["doc_id"]])
        headings = json.loads(row["heading_path"])
        if compact:
            hits.append(CompactHit(
                rank=position, partition=partition, score=score,
                chunk_id=row["chunk_id"], doc_id=row["doc_id"], title=title,
                page=row["page"], heading=headings[-1] if headings else None,
                snippet=snippet, link=doc.link if doc else None))
            continue
        prefix = str(row["prefix"] or "")
        hits.append(SearchHit(
            rank=position, chunk_id=row["chunk_id"], doc_id=row["doc_id"],
            partition=partition, score=score, title=title,
            snippet=snippet, highlights=highlights if "highlights" in include else None,
            text=(f"{prefix}\n{text}" if prefix else text) if "text" in include else None,
            citation=KbCitation(source_id=row["source_id"], path=row["path"],
                                file_path=kb.file_path(row["source_id"], row["path"]), page=row["page"],
                                page_end=row["page_end"], location=row["location"],
                                heading_path=headings, link=doc.link if doc else None),
            indexed_at=row["indexed_at"], metadata={"file_type": row["file_type"]},
            attributes=doc.attributes if doc else {}))
    return hits


def make_snippet(text: str, terms: Sequence[Sequence[Span]], pieces: Sequence[Sequence[Span]],
                 size: int) -> tuple[str, list[Span]]:
    """The `size` characters that show the most of the query, and the places to highlight in
    them. `terms` are the places of its quoted terms, the rarest first: each outweighs all
    that follow it. Then the window with the most different `pieces` of its meaning wins, then
    the first one. It starts with a sentence if one starts shortly before."""
    flat = text.replace("\r", " ").replace("\n", " ")
    # A term's weight is more than that of all later terms and pieces together.
    weights = [(len(pieces) + 1) << (len(terms) - i - 1) for i in range(len(terms))]
    places = sorted((start, end, i, weight)
                    for i, (spans, weight) in enumerate(
                        zip([*terms, *pieces], [*weights, *[1] * len(pieces)], strict=True))
                    for start, end in spans)
    best, first, last = 0, 0, 0
    inside: dict[int, int] = {}
    total = 0
    lo = 0
    for start, end, i, weight in places:
        while lo < len(places) and end - places[lo][0] > size and places[lo][0] < start:
            _start, _end, gone, lost = places[lo]
            lo += 1
            inside[gone] -= 1
            total -= lost if not inside[gone] else 0
        total += weight if not inside.get(i) else 0
        inside[i] = inside.get(i, 0) + 1
        if total > best:
            best, first, last = total, places[lo][0], end
    begin = max(0, first - max(0, size - (last - first)) // 3)
    for m in _SENTENCE_END.finditer(text, begin, first):
        begin = m.end()  # the sentence of the first place
    begin = max(0, min(begin, len(flat) - size))
    end = min(len(flat), begin + size)
    lead = "…" if begin > 0 else ""
    snippet = lead + flat[begin:end] + ("…" if end < len(flat) else "")
    shown = sorted((s - begin + len(lead), e - begin + len(lead))
                   for spans in terms or pieces for s, e in spans if s >= begin and e <= end)
    merged: list[Span] = []
    for s, e in shown:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return snippet, merged
