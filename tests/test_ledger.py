"""Unit and integration tests for Folio's verifiable Evidence Ledger (Issue #6)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from folio.ingest import ingest_paths
from folio.ledger import list_claims, list_conflicts, record_claim, verify_ledger
from folio.models import LedgerValidationError, LedgerVerificationError
from folio.storage import FolioStorage

PdfFactory = Callable[..., Path]


def test_record_verify_downgrade_and_immutability(tmp_path: Path, make_pdf: PdfFactory) -> None:
    pdf_path = make_pdf(
        "spec.pdf",
        ["The default Reciprocal Rank Fusion parameter k is strictly 60 across all queries."],
    )
    db_path = tmp_path / ".folio" / "memory.db"

    with FolioStorage(db_path, embedding_dim=4) as store:
        ingest_paths(store, [pdf_path])
        doc = store.list_documents()[0]
        chunk = store.get_chunks_by_doc(doc.doc_id)[0]
        original_page = store.get_page(doc.doc_id, 1)
        assert original_page is not None
        original_raw_text = original_page.raw_text
        original_chunk_text = chunk.text

        # Exact verbatim quote (even with extra whitespace) -> verified.
        verified = record_claim(
            store,
            doc_id=doc.doc_id,
            page_number=1,
            chunk_id=chunk.chunk_id,
            verbatim_quote="Reciprocal   Rank   Fusion parameter k is strictly 60",
            claim_text="Default RRF k parameter is 60.",
            topic="retrieval",
        )
        assert verified.status == "verified"
        assert verified.verification_note == "exact_chunk_match"
        assert verified.verified_at is not None

        # Non-matching quote with strict=False -> auto-downgraded to uncertain.
        downgraded = record_claim(
            store,
            doc_id=doc.doc_id,
            page_number=1,
            chunk_id=chunk.chunk_id,
            verbatim_quote="RRF parameter k is 100",
            claim_text="Hallucinated RRF value.",
            status="verified",
            strict=False,
        )
        assert downgraded.status == "uncertain"
        assert downgraded.verification_note == "downgraded_quote_not_found_in_chunk"
        assert downgraded.verified_at is None

        # Non-matching quote with strict=True -> raises LedgerVerificationError.
        with pytest.raises(LedgerVerificationError, match="Verbatim quote not found"):
            record_claim(
                store,
                doc_id=doc.doc_id,
                page_number=1,
                chunk_id=chunk.chunk_id,
                verbatim_quote="nonexistent text",
                claim_text="Strict failure",
                strict=True,
            )

        # Wrong page_number or chunk_id -> raises LedgerVerificationError.
        with pytest.raises(LedgerVerificationError, match="does not exist"):
            record_claim(
                store,
                doc_id=doc.doc_id,
                page_number=1,
                chunk_id="fake:p1:c0",
                verbatim_quote="Reciprocal Rank Fusion",
                claim_text="Invalid chunk",
            )
        with pytest.raises(LedgerVerificationError, match="belongs to"):
            record_claim(
                store,
                doc_id=doc.doc_id,
                page_number=2,
                chunk_id=chunk.chunk_id,
                verbatim_quote="Reciprocal Rank Fusion",
                claim_text="Wrong page",
            )

        # Validation guards.
        with pytest.raises(LedgerValidationError):
            record_claim(
                store,
                doc_id=doc.doc_id,
                page_number=1,
                chunk_id=chunk.chunk_id,
                verbatim_quote="   ",
                claim_text="Empty quote",
            )

        # Immutability invariant: raw extracted passages MUST NEVER change.
        after_page = store.get_page(doc.doc_id, 1)
        after_chunk = store.get_chunk(chunk.chunk_id)
        assert after_page is not None and after_page.raw_text == original_raw_text
        assert after_chunk is not None and after_chunk.text == original_chunk_text


def test_conflict_linking_cross_session_persistence_and_reverification(
    tmp_path: Path, make_pdf: PdfFactory
) -> None:
    pdf_v1 = make_pdf(
        "report_q1.pdf",
        ["Q1 report states annual battery capacity reached 450 MWh in total."],
    )
    pdf_v2 = make_pdf(
        "report_q2.pdf",
        ["Q2 audit revises annual battery capacity downward to 390 MWh in total."],
    )
    db_path = tmp_path / ".folio" / "memory.db"

    # Session 1: ingest and record contradictory claims.
    with FolioStorage(db_path, embedding_dim=4) as store:
        ingest_paths(store, [pdf_v1, pdf_v2])
        doc1 = store.get_document_by_path(pdf_v1.resolve().as_posix())
        doc2 = store.get_document_by_path(pdf_v2.resolve().as_posix())
        assert doc1 is not None and doc2 is not None
        c1 = store.get_chunks_by_doc(doc1.doc_id)[0]
        c2 = store.get_chunks_by_doc(doc2.doc_id)[0]

        claim_a = record_claim(
            store,
            doc_id=doc1.doc_id,
            page_number=1,
            chunk_id=c1.chunk_id,
            verbatim_quote="annual battery capacity reached 450 MWh",
            claim_text="Annual battery capacity is 450 MWh.",
            topic="capacity",
        )
        claim_b = record_claim(
            store,
            doc_id=doc2.doc_id,
            page_number=1,
            chunk_id=c2.chunk_id,
            verbatim_quote="annual battery capacity downward to 390 MWh",
            claim_text="Audit revised annual battery capacity to 390 MWh.",
            conflicts_with_claim_id=claim_a.claim_id,
            topic="capacity",
        )
        assert claim_b.status == "conflicting"
        assert claim_b.conflicts_with_claim_id == claim_a.claim_id

        # Record an uncontested verified claim on pdf_v1 too.
        standalone = record_claim(
            store,
            doc_id=doc1.doc_id,
            page_number=1,
            chunk_id=c1.chunk_id,
            verbatim_quote="Q1 report states",
            claim_text="Source is the Q1 report.",
            topic="meta",
        )
        doc1_id = doc1.doc_id
        standalone_id = standalone.claim_id

    # Session 2 (fresh connection after full close): verify recall & conflict tracking.
    with FolioStorage(db_path, embedding_dim=4) as store:
        conflicts = list_conflicts(store)
        assert len(conflicts) == 2
        assert all(c.status == "conflicting" for c in conflicts)
        assert {c.conflicts_with_claim_id for c in conflicts} == {
            claim_a.claim_id,
            claim_b.claim_id,
        }

        cap_claims = list_claims(store, topic="capacity")
        assert len(cap_claims) == 2

        audit_ok = verify_ledger(store)
        assert audit_ok.total_checked == 3
        assert audit_ok.valid_quotes == 3
        assert audit_ok.downgraded_count == 0
        assert audit_ok.conflicting_count == 2
        assert audit_ok.stale_claim_ids == ()

        # Modify pdf_v1 on disk so standalone claim quote disappears -> re-verify catches staleness.
        make_pdf(
            "report_q1.pdf",
            ["Completely rewritten document about solar irradiance benchmarks."],
        )
        ingest_paths(store, [pdf_v1])

        audit_stale = verify_ledger(store, doc_id=doc1_id)
        assert audit_stale.downgraded_count == 1
        assert standalone_id in audit_stale.stale_claim_ids
        refreshed = store.get_claim(standalone_id)
        assert refreshed is not None
        assert refreshed.status == "uncertain"
        assert refreshed.verification_note == "stale_quote_mismatch"
