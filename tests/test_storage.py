"""Unit tests for Folio's single-file SQLite storage engine (Issue #3)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from folio.models import (
    ChunkRecord,
    DocumentRecord,
    EmbeddingDimensionMismatchError,
    LedgerClaim,
    PageRecord,
    TocEntry,
)
from folio.storage import FolioStorage, make_chunk_id, make_doc_id, utc_now_iso


def _unit_vec(dim: int, hot_index: int) -> list[float]:
    vec = [0.0] * dim
    vec[hot_index] = 1.0
    return vec


def _sample_bundle(
    doc_id: str,
    file_path: str,
    content_hash: str,
    text_p1: str,
    text_p2: str,
) -> tuple[DocumentRecord, list[PageRecord], list[ChunkRecord]]:
    now = utc_now_iso()
    doc = DocumentRecord(
        doc_id=doc_id,
        file_path=file_path,
        content_hash=content_hash,
        title="Storage Spec",
        author="Folio",
        page_count=2,
        toc=(TocEntry(1, "Overview", 1), TocEntry(1, "Vectors", 2)),
        parse_tier=1,
        file_size_bytes=2048,
        file_mtime=1700000000.0,
        indexed_at=now,
        updated_at=now,
    )
    pages = [
        PageRecord(
            doc_id=doc_id,
            page_number=1,
            raw_text=text_p1,
            char_count=len(text_p1),
            has_embedded_text=True,
            needs_deep_parse=False,
            parse_tier=1,
            section_path="Overview",
        ),
        PageRecord(
            doc_id=doc_id,
            page_number=2,
            raw_text=text_p2,
            char_count=len(text_p2),
            has_embedded_text=True,
            needs_deep_parse=True,
            parse_tier=1,
            section_path="Vectors",
        ),
    ]
    chunks = [
        ChunkRecord(
            chunk_id=make_chunk_id(doc_id, 1, 0),
            doc_id=doc_id,
            page_number=1,
            chunk_index=0,
            section_path="Overview",
            text=text_p1,
            char_start=0,
            char_end=len(text_p1),
            token_count=max(1, len(text_p1) // 4),
            chunk_type="text",
            parse_tier=1,
            content_hash=hashlib.sha256(text_p1.encode()).hexdigest(),
        ),
        ChunkRecord(
            chunk_id=make_chunk_id(doc_id, 2, 0),
            doc_id=doc_id,
            page_number=2,
            chunk_index=0,
            section_path="Vectors",
            text=text_p2,
            char_start=0,
            char_end=len(text_p2),
            token_count=max(1, len(text_p2) // 4),
            chunk_type="text",
            parse_tier=1,
            content_hash=hashlib.sha256(text_p2.encode()).hexdigest(),
        ),
    ]
    return doc, pages, chunks


def test_initialize_schema_and_dimension_guard(tmp_path: Path) -> None:
    db_path = tmp_path / ".folio" / "memory.db"
    with FolioStorage(db_path, embedding_dim=8) as store:
        stats = store.get_stats()
        assert stats["schema_version"] == 1
        assert stats["embedding_dim"] == 8
        assert stats["documents"] == 0
        assert db_path.is_file()

    # Re-opening with mismatched dimension must fail cleanly.
    with pytest.raises(EmbeddingDimensionMismatchError), FolioStorage(db_path, embedding_dim=16):
        pass


def test_upsert_fts_vec_and_deduplication(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.db"
    dim = 8
    doc_path = "C:/docs/spec.pdf"
    doc_id = make_doc_id(doc_path)
    h1 = hashlib.sha256(b"version-1").hexdigest()

    doc, pages, chunks = _sample_bundle(
        doc_id,
        doc_path,
        h1,
        "Folio stores PDFs in SQLite WAL mode with FTS5 indexing.",
        "Dense cosine similarity vectors live in sqlite-vec virtual tables.",
    )
    embeddings = [_unit_vec(dim, 0), _unit_vec(dim, 1)]

    with FolioStorage(db_path, embedding_dim=dim) as store:
        assert store.check_dedup(doc_path, h1) == ("added", None)
        persisted = store.upsert_document_bundle(doc, pages, chunks, embeddings)
        assert len(persisted) == 2
        assert all(c.chunk_rowid is not None for c in persisted)

        # Identical file path + hash -> skipped_unchanged.
        action, existing = store.check_dedup(doc_path, h1)
        assert action == "skipped_unchanged"
        assert existing is not None and existing.doc_id == doc_id

        # Different path + identical hash -> skipped_duplicate.
        action_dup, dup_doc = store.check_dedup("C:/docs/spec_copy.pdf", h1)
        assert action_dup == "skipped_duplicate"
        assert dup_doc is not None and dup_doc.doc_id == doc_id

        # Same path + different hash -> updated.
        h2 = hashlib.sha256(b"version-2").hexdigest()
        action_upd, upd_doc = store.check_dedup(doc_path, h2)
        assert action_upd == "updated"
        assert upd_doc is not None and upd_doc.doc_id == doc_id

        # Verify FTS5 trigger synced chunks automatically.
        fts_hits = store.search_fts('"SQLite" "FTS5"', limit=5)
        assert len(fts_hits) == 1
        assert fts_hits[0][0].chunk_id == make_chunk_id(doc_id, 1, 0)

        # Verify sqlite-vec cosine search finds exact vector match.
        vec_hits = store.search_vec(_unit_vec(dim, 1), limit=2)
        assert len(vec_hits) == 2
        assert vec_hits[0][0].chunk_id == make_chunk_id(doc_id, 2, 0)
        assert vec_hits[0][1] == pytest.approx(0.0, abs=1e-5)

        # Metadata filtering on vector search.
        filtered_hits = store.search_vec(_unit_vec(dim, 1), limit=5, page=1)
        assert len(filtered_hits) == 1
        assert filtered_hits[0][0].page_number == 1


def test_transactional_replace_and_remove_preserves_ledger(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.db"
    dim = 4
    doc_path = "C:/docs/report.pdf"
    doc_id = make_doc_id(doc_path)
    h1 = hashlib.sha256(b"r1").hexdigest()
    h2 = hashlib.sha256(b"r2").hexdigest()

    doc1, pages1, chunks1 = _sample_bundle(
        doc_id,
        doc_path,
        h1,
        "Original revenue was 10M USD.",
        "Original margin was 20 percent.",
    )
    doc2, pages2, chunks2 = _sample_bundle(
        doc_id,
        doc_path,
        h2,
        "Revised revenue is 12M USD.",
        "Revised margin is 25 percent.",
    )

    with FolioStorage(db_path, embedding_dim=dim) as store:
        store.upsert_document_bundle(doc1, pages1, chunks1, [_unit_vec(dim, 0), _unit_vec(dim, 1)])

        # Record a ledger claim referencing page 1.
        now = utc_now_iso()
        store.insert_claim(
            LedgerClaim(
                claim_id="clm_test00000001",
                claim_text="Revenue is 10M USD",
                doc_id=doc_id,
                page_number=1,
                chunk_id=make_chunk_id(doc_id, 1, 0),
                verbatim_quote="Original revenue was 10M USD.",
                status="verified",
                conflicts_with_claim_id=None,
                topic="finance",
                verification_note="exact_chunk_match",
                created_at=now,
                updated_at=now,
                verified_at=now,
            )
        )

        # Replace document with v2 -> old FTS & vec rows must be gone, new ones active.
        store.upsert_document_bundle(doc2, pages2, chunks2, [_unit_vec(dim, 2), _unit_vec(dim, 3)])
        assert store.count_chunks(doc_id) == 2
        assert store.count_vectors() == 2
        assert store.search_fts('"Original"') == []
        assert len(store.search_fts('"Revised"')) == 2

        # Ledger claim survives re-index for auditability.
        assert store.get_claim("clm_test00000001") is not None

        # Remove document -> pages, chunks, FTS, and vectors cleaned; ledger preserved.
        assert store.remove_document(doc_id) is True
        assert store.remove_document(doc_id) is False
        assert store.count_chunks() == 0
        assert store.count_vectors() == 0
        assert store.search_fts('"Revised"') == []
        assert store.get_claim("clm_test00000001") is not None
