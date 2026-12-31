"""Hybrid FTS5 + sqlite-vec retrieval with Reciprocal Rank Fusion and hard token caps."""

from __future__ import annotations

import re
from collections.abc import Sequence

from folio.config import (
    DEFAULT_READ_MAX_TOKENS,
    DEFAULT_TOP_K,
    HARD_READ_MAX_TOKENS,
    MAX_NEIGHBOR_CHUNKS,
    MAX_SNIPPET_TOKENS,
    MAX_TOP_K,
    RRF_K,
    RRF_WEIGHT_FTS,
    RRF_WEIGHT_VEC,
)
from folio.embeddings import EmbeddingProvider
from folio.models import (
    ChunkRecord,
    DocumentNotFoundError,
    PassageResponse,
    SearchResponse,
    SearchStub,
)
from folio.storage import FolioStorage
from folio.tokens import CHARS_PER_TOKEN, estimate_tokens, truncate_to_tokens

_QUERY_TERM_RE = re.compile(r"[A-Za-z0-9_]+")
_WS_COLLAPSE_RE = re.compile(r"\s+")


def sanitize_fts_terms(query: str) -> list[str]:
    """Extract safe alphanumeric FTS5 query terms preserving first-seen order."""
    seen: set[str] = set()
    terms: list[str] = []
    for raw in _QUERY_TERM_RE.findall(query):
        key = raw.lower()
        if key not in seen:
            seen.add(key)
            terms.append(raw)
    return terms


def build_fts_queries(query: str) -> tuple[str, str | None]:
    """Return ``(and_query, or_fallback_query)`` safely quoted for SQLite FTS5."""
    terms = sanitize_fts_terms(query)
    if not terms:
        return ("", None)
    quoted = [f'"{term}"' for term in terms]
    and_query = " ".join(quoted)
    or_query = " OR ".join(quoted) if len(quoted) > 1 else None
    return (and_query, or_query)


def build_compact_snippet(
    text: str,
    query: str,
    *,
    max_tokens: int = MAX_SNIPPET_TOKENS,
) -> str:
    """Create a query-centered compact snippet strictly bounded to ``<= max_tokens``."""
    compact = _WS_COLLAPSE_RE.sub(" ", text).strip()
    if not compact:
        return ""

    max_chars = max(1, max_tokens * CHARS_PER_TOKEN)
    if len(compact) <= max_chars:
        return compact

    terms = sanitize_fts_terms(query)
    preferred_terms = [t for t in terms if len(t) >= 2] or terms
    lower = compact.lower()

    match_pos = -1
    for term in preferred_terms:
        idx = lower.find(term.lower())
        if idx != -1 and (match_pos == -1 or idx < match_pos):
            match_pos = idx

    if match_pos == -1:
        snippet, _ = truncate_to_tokens(compact, max_tokens)
        return snippet

    # Center window with ~1/3 context before the match and ~2/3 after it.
    usable = max(16, max_chars - 6)
    win_start = max(0, match_pos - usable // 3)
    win_end = min(len(compact), win_start + usable)
    if win_end == len(compact):
        win_start = max(0, win_end - usable)

    if win_start > 0:
        next_space = compact.find(" ", win_start)
        if next_space != -1 and next_space < match_pos:
            win_start = next_space + 1

    if win_end < len(compact):
        prev_space = compact.rfind(" ", win_start, win_end)
        if prev_space != -1 and prev_space > win_start + int(usable * 0.6):
            win_end = prev_space

    prefix = "..." if win_start > 0 else ""
    suffix = "..." if win_end < len(compact) else ""
    candidate = f"{prefix}{compact[win_start:win_end].strip()}{suffix}"
    bounded, _ = truncate_to_tokens(candidate, max_tokens)
    return bounded


def fuse_rrf(
    fts_results: Sequence[tuple[ChunkRecord, float]],
    vec_results: Sequence[tuple[ChunkRecord, float]],
    *,
    rrf_k: int = RRF_K,
    w_fts: float = RRF_WEIGHT_FTS,
    w_vec: float = RRF_WEIGHT_VEC,
) -> list[tuple[ChunkRecord, float]]:
    """Fuse ranked FTS5 and dense vector lists using Reciprocal Rank Fusion (Spec 03)."""
    chunks_by_id: dict[str, ChunkRecord] = {}
    scores: dict[str, float] = {}
    fts_ranks: dict[str, int] = {}

    for rank, (chunk, _bm25) in enumerate(fts_results, start=1):
        chunks_by_id[chunk.chunk_id] = chunk
        fts_ranks[chunk.chunk_id] = rank
        scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + (w_fts / (rrf_k + rank))

    for rank, (chunk, _dist) in enumerate(vec_results, start=1):
        chunks_by_id[chunk.chunk_id] = chunk
        scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + (w_vec / (rrf_k + rank))

    ordered_ids = sorted(
        chunks_by_id.keys(),
        key=lambda cid: (
            -scores[cid],
            fts_ranks.get(cid, 10**9),
            chunks_by_id[cid].doc_id,
            chunks_by_id[cid].page_number,
            chunks_by_id[cid].chunk_index,
        ),
    )
    return [(chunks_by_id[cid], scores[cid]) for cid in ordered_ids]


def hybrid_search(
    storage: FolioStorage,
    embedder: EmbeddingProvider,
    query: str,
    *,
    doc_id: str | None = None,
    page: int | None = None,
    section: str | None = None,
    top_k: int = DEFAULT_TOP_K,
    rrf_k: int = RRF_K,
    w_fts: float = RRF_WEIGHT_FTS,
    w_vec: float = RRF_WEIGHT_VEC,
) -> SearchResponse:
    """Run hybrid FTS5 BM25 + sqlite-vec RRF search returning compact stubs only."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return SearchResponse(query=query, total_candidates=0, results=())

    clamped_top_k = max(1, min(top_k, MAX_TOP_K))
    candidate_k = max(clamped_top_k * 4, 20)

    and_query, or_query = build_fts_queries(cleaned_query)
    fts_hits: list[tuple[ChunkRecord, float]] = []
    if and_query:
        fts_hits = storage.search_fts(
            and_query,
            limit=candidate_k,
            doc_id=doc_id,
            page=page,
            section=section,
        )
        if not fts_hits and or_query:
            fts_hits = storage.search_fts(
                or_query,
                limit=candidate_k,
                doc_id=doc_id,
                page=page,
                section=section,
            )

    vec_hits: list[tuple[ChunkRecord, float]] = []
    if storage.count_vectors() > 0:
        query_vec = embedder.embed_query(cleaned_query)
        vec_hits = storage.search_vec(
            query_vec,
            limit=candidate_k,
            doc_id=doc_id,
            page=page,
            section=section,
        )

    fused = fuse_rrf(fts_hits, vec_hits, rrf_k=rrf_k, w_fts=w_fts, w_vec=w_vec)
    stubs = tuple(
        SearchStub(
            doc_id=chunk.doc_id,
            page=chunk.page_number,
            section=chunk.section_path,
            chunk_id=chunk.chunk_id,
            snippet=build_compact_snippet(chunk.text, cleaned_query, max_tokens=MAX_SNIPPET_TOKENS),
            score=score,
        )
        for chunk, score in fused[:clamped_top_k]
    )

    return SearchResponse(
        query=cleaned_query,
        total_candidates=len(fused),
        results=stubs,
    )


def read_passage(
    storage: FolioStorage,
    doc_id: str,
    *,
    chunk_id: str | None = None,
    page: int | None = None,
    page_end: int | None = None,
    max_tokens: int = DEFAULT_READ_MAX_TOKENS,
    neighbor_chunks: int = 0,
) -> PassageResponse:
    """Hydrate exact verbatim page or chunk text with strict ``max_tokens`` enforcement."""
    if storage.get_document(doc_id) is None:
        raise DocumentNotFoundError(f"Document {doc_id!r} not found.")

    clamped_max_tokens = max(1, min(max_tokens, HARD_READ_MAX_TOKENS))
    clamped_neighbors = max(0, min(neighbor_chunks, MAX_NEIGHBOR_CHUNKS))

    if chunk_id is not None:
        chunk = storage.get_chunk(chunk_id)
        if chunk is None or chunk.doc_id != doc_id:
            raise DocumentNotFoundError(f"Chunk {chunk_id!r} not found in document {doc_id!r}.")
        if clamped_neighbors > 0:
            group = storage.get_chunk_neighbors(
                doc_id, chunk.page_number, chunk.chunk_index, clamped_neighbors
            )
            full_text = "\n\n".join(c.text for c in group)
            chunk_ids = tuple(c.chunk_id for c in group)
        else:
            full_text = chunk.text
            chunk_ids = (chunk.chunk_id,)

        total_tokens = estimate_tokens(full_text)
        bounded_text, truncated = truncate_to_tokens(full_text, clamped_max_tokens)
        return PassageResponse(
            doc_id=doc_id,
            page=chunk.page_number,
            page_end=chunk.page_number,
            section=chunk.section_path,
            chunk_ids=chunk_ids,
            text=bounded_text,
            returned_tokens=estimate_tokens(bounded_text),
            total_tokens=total_tokens,
            truncated=truncated,
        )

    if page is not None:
        if page < 1:
            raise ValueError("page must be >= 1")
        end_p = page if page_end is None else max(page, page_end)
        pages = storage.get_pages(doc_id, page_start=page, page_end=end_p)
        if not pages:
            raise DocumentNotFoundError(
                f"Page range {page}..{end_p} not found in document {doc_id!r}."
            )

        if len(pages) == 1:
            full_text = pages[0].raw_text
        else:
            full_text = "\n\n".join(f"[Page {p.page_number}]\n{p.raw_text}" for p in pages)

        page_chunk_ids: list[str] = []
        for p in pages:
            page_chunk_ids.extend(
                c.chunk_id for c in storage.get_chunks_by_doc(doc_id, page_number=p.page_number)
            )

        total_tokens = estimate_tokens(full_text)
        bounded_text, truncated = truncate_to_tokens(full_text, clamped_max_tokens)
        return PassageResponse(
            doc_id=doc_id,
            page=pages[0].page_number,
            page_end=pages[-1].page_number,
            section=pages[0].section_path,
            chunk_ids=tuple(page_chunk_ids),
            text=bounded_text,
            returned_tokens=estimate_tokens(bounded_text),
            total_tokens=total_tokens,
            truncated=truncated,
        )

    raise ValueError("Either chunk_id or page must be specified for read_passage.")
