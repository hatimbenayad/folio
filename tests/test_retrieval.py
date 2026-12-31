"""Unit and integration tests for local embeddings and hybrid RRF retrieval (Issue #5)."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from folio.config import HARD_READ_MAX_TOKENS, MAX_SNIPPET_TOKENS
from folio.embeddings import FastEmbedProvider, HashEmbedder, create_embedder
from folio.ingest import ingest_paths
from folio.models import ChunkRecord, DocumentNotFoundError
from folio.retrieval import (
    build_compact_snippet,
    fuse_rrf,
    hybrid_search,
    read_passage,
    sanitize_fts_terms,
)
from folio.storage import FolioStorage
from folio.tokens import estimate_tokens

PdfFactory = Callable[..., Path]


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_hash_embedder_deterministic_and_normalized() -> None:
    embedder = HashEmbedder(dimension=384)
    v1 = embedder.embed_query("sqlite vector hybrid search")
    v2 = embedder.embed_query("sqlite vector hybrid search")
    v_other = embedder.embed_query("banana smoothie recipe")

    assert len(v1) == 384
    assert v1 == v2
    assert math.sqrt(sum(x * x for x in v1)) == pytest.approx(1.0, abs=1e-6)
    assert _cosine(v1, embedder.embed_documents(["hybrid vector search in sqlite"])[0]) > _cosine(
        v1, v_other
    )


def test_fastembed_provider_bge_prefix_and_lazy_client() -> None:
    seen_inputs: list[list[str]] = []

    class _FakeClient:
        def embed(self, items: list[str]) -> list[list[float]]:
            seen_inputs.append(items)
            return [[3.0, 4.0] for _ in items]

    provider = FastEmbedProvider(model_name="BAAI/bge-small-en-v1.5", dimension=2)
    provider._client = _FakeClient()

    q_vec = provider.embed_query("hybrid retrieval")
    assert q_vec == pytest.approx([0.6, 0.8])
    assert seen_inputs[0][0].startswith("Represent this sentence for searching relevant passages:")

    d_vecs = provider.embed_documents(["doc one", "doc two"])
    assert len(d_vecs) == 2
    assert seen_inputs[1] == ["doc one", "doc two"]


def test_create_embedder_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FOLIO_EMBEDDER", "hash")
    assert isinstance(create_embedder(), HashEmbedder)
    assert isinstance(create_embedder("fastembed"), FastEmbedProvider)
    with pytest.raises(ValueError, match="Unknown embedder"):
        create_embedder("nonexistent")


def test_rrf_formula_and_deterministic_ordering() -> None:
    def _chunk(cid: str, page: int) -> ChunkRecord:
        return ChunkRecord(
            chunk_id=cid,
            doc_id="doc-a",
            page_number=page,
            chunk_index=0,
            section_path="",
            text="sample",
            char_start=0,
            char_end=6,
            token_count=2,
            chunk_type="text",
            parse_tier=1,
            content_hash="h",
        )

    c1 = _chunk("doc-a:p1:c0", 1)
    c2 = _chunk("doc-a:p2:c0", 2)
    c3 = _chunk("doc-a:p3:c0", 3)

    # c1 ranked #1 in FTS and #2 in Vec -> 1/61 + 1/62
    # c2 ranked #2 in FTS and #1 in Vec -> 1/62 + 1/61 (tie broken by FTS rank: c1 wins!)
    # c3 ranked #3 in Vec only -> 1/63
    fused = fuse_rrf([(c1, -2.0), (c2, -1.0)], [(c2, 0.1), (c1, 0.2), (c3, 0.3)], rrf_k=60)
    assert [c.chunk_id for c, _ in fused] == ["doc-a:p1:c0", "doc-a:p2:c0", "doc-a:p3:c0"]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[2][1] == pytest.approx(1 / 63)


def test_fts_sanitization_and_snippet_token_cap() -> None:
    assert sanitize_fts_terms('SQLite: (FTS5*) "BM25" + RRF-60?') == [
        "SQLite",
        "FTS5",
        "BM25",
        "RRF",
        "60",
    ]

    long_chunk = (
        ("Introduction filler sentence. " * 25)
        + ("CRITICAL TARGET: Reciprocal Rank Fusion sets k=60 by default. ")
        + ("Trailing filler sentence. " * 25)
    )
    snippet = build_compact_snippet(long_chunk, "Reciprocal Rank Fusion k=60")
    assert "Reciprocal Rank Fusion" in snippet
    assert estimate_tokens(snippet) <= MAX_SNIPPET_TOKENS


def test_hybrid_search_filters_and_read_passage_caps(tmp_path: Path, make_pdf: PdfFactory) -> None:
    long_page = " ".join(f"architecture_detail_{i}" for i in range(180))
    pdf1 = make_pdf(
        "engine.pdf",
        [
            "Page 1 Overview: Folio runs 100% locally with zero paid APIs and SQLite WAL.",
            "Page 2 Retrieval: Reciprocal Rank Fusion combines BM25 keyword and cosine vectors.",
            f"Page 3 Appendix: {long_page}",
        ],
        title="Engine Guide",
        toc=[(1, "Overview", 1), (1, "Retrieval", 2), (1, "Appendix", 3)],
    )
    pdf2 = make_pdf(
        "pricing.pdf",
        [
            "Page 1 Billing: Reciprocal Rank Fusion is never billed because Folio is free.",
        ],
        title="Pricing Note",
        toc=[(1, "Billing", 1)],
    )

    embedder = HashEmbedder(dimension=384)
    db_path = tmp_path / ".folio" / "memory.db"

    with FolioStorage(db_path, embedding_dim=384, embedding_model=embedder.model_name) as store:
        report = ingest_paths(store, [pdf1, pdf2], embed_fn=embedder.embed_documents)
        assert report.added == 2

        engine_doc = store.get_document_by_path(pdf1.resolve().as_posix())
        assert engine_doc is not None

        # Unfiltered hybrid search with nasty punctuation still works cleanly.
        res = hybrid_search(store, embedder, 'Reciprocal: "Rank" (Fusion)? *BM25*', top_k=5)
        assert res.total_candidates >= 2
        assert len(res.results) >= 2
        assert res.results[0].doc_id == engine_doc.doc_id
        assert res.results[0].page == 2
        assert res.results[0].section == "Retrieval"
        for stub in res.results:
            assert estimate_tokens(stub.snippet) <= MAX_SNIPPET_TOKENS

        # Metadata filter by doc_id and section.
        filtered = hybrid_search(
            store,
            embedder,
            "Reciprocal Rank Fusion",
            doc_id=engine_doc.doc_id,
            section="Retrieval",
        )
        assert len(filtered.results) == 1
        assert filtered.results[0].page == 2

        # read_passage by chunk_id returns exact verbatim chunk.
        target_chunk_id = filtered.results[0].chunk_id
        passage = read_passage(store, engine_doc.doc_id, chunk_id=target_chunk_id, max_tokens=200)
        assert passage.truncated is False
        assert "Reciprocal Rank Fusion combines BM25" in passage.text
        assert passage.page == 2

        # read_passage by page enforces hard max_tokens truncation.
        truncated = read_passage(store, engine_doc.doc_id, page=3, max_tokens=40)
        assert truncated.truncated is True
        assert truncated.returned_tokens <= 40
        assert truncated.total_tokens > 40

        # Requesting absurd max_tokens clamps safely to HARD_READ_MAX_TOKENS without crashing.
        clamped = read_passage(store, engine_doc.doc_id, page=1, page_end=2, max_tokens=999999)
        assert clamped.page == 1
        assert clamped.page_end == 2
        assert "[Page 2]" in clamped.text
        assert clamped.returned_tokens <= HARD_READ_MAX_TOKENS

        # Missing doc or chunk raises DocumentNotFoundError.
        with pytest.raises(DocumentNotFoundError):
            read_passage(store, "missing-doc", page=1)
        with pytest.raises(DocumentNotFoundError):
            read_passage(store, engine_doc.doc_id, chunk_id="missing:p1:c0")
        with pytest.raises(ValueError, match="Either chunk_id or page"):
            read_passage(store, engine_doc.doc_id)


def test_fastembed_real_import_available() -> None:
    """Ensure fastembed package is importable without downloading weights."""
    import fastembed

    assert hasattr(fastembed, "TextEmbedding")
    _: Any = fastembed.TextEmbedding
