"""Unit and integration tests for Tier 1 PyMuPDF ingestion pipeline (Issue #4)."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

from folio.ingest import build_page_sections, chunk_page_text, extract_pdf_tier1, ingest_paths
from folio.models import TocEntry
from folio.storage import FolioStorage

PdfFactory = Callable[..., Path]


def test_build_page_sections_hierarchical_stack() -> None:
    toc = [
        TocEntry(1, "1 Introduction", 1),
        TocEntry(1, "2 Architecture", 2),
        TocEntry(2, "2.1 Storage", 2),
        TocEntry(2, "2.2 Retrieval", 4),
        TocEntry(1, "3 Conclusion", 5),
    ]
    sections = build_page_sections(5, toc)
    assert sections[1] == "1 Introduction"
    assert sections[2] == "2 Architecture > 2.1 Storage"
    assert sections[3] == "2 Architecture > 2.1 Storage"
    assert sections[4] == "2 Architecture > 2.2 Retrieval"
    assert sections[5] == "3 Conclusion"


def test_chunk_page_text_preserves_exact_offsets_and_bounds() -> None:
    paragraphs = [
        f"Paragraph {i}: " + " ".join(f"token{i}_{j}" for j in range(60)) for i in range(6)
    ]
    raw_text = "\n\n".join(paragraphs)

    chunks = chunk_page_text(
        doc_id="demo-123456",
        page_number=3,
        raw_text=raw_text,
        section_path="2 Architecture",
        target_tokens=150,
        max_tokens=220,
        overlap_tokens=30,
    )
    assert len(chunks) >= 3
    for i, chunk in enumerate(chunks):
        assert chunk.chunk_id == f"demo-123456:p3:c{i}"
        assert chunk.page_number == 3
        assert chunk.section_path == "2 Architecture"
        assert chunk.token_count <= 220
        # Exact immutable slice guarantee.
        assert raw_text[chunk.char_start : chunk.char_end] == chunk.text
        if i > 0:
            assert chunk.char_start > chunks[i - 1].char_start


def test_extract_pdf_tier1_toc_and_scanned_page_detection(make_pdf: PdfFactory) -> None:
    pdf_path = make_pdf(
        "architecture.pdf",
        [
            "Chapter 1 Overview. Folio keeps all PDF indexes inside one portable SQLite file.",
            "",  # Blank/scanned page with no embedded text layer.
            "Chapter 2 Storage. Pages never cross chunk boundaries so citations stay exact.",
        ],
        title="Folio Architecture Guide",
        author="Folio Team",
        toc=[(1, "Overview", 1), (1, "Storage", 3)],
    )

    doc, pages, chunks = extract_pdf_tier1(pdf_path)
    assert doc.title == "Folio Architecture Guide"
    assert doc.author == "Folio Team"
    assert doc.page_count == 3
    assert len(doc.toc) == 2

    # Page 1 has embedded text, no deep parse needed.
    assert pages[0].page_number == 1
    assert pages[0].has_embedded_text is True
    assert pages[0].needs_deep_parse is False
    assert pages[0].section_path == "Overview"

    # Page 2 has no embedded text -> flagged for Tier 2 without running OCR.
    assert pages[1].page_number == 2
    assert pages[1].has_embedded_text is False
    assert pages[1].needs_deep_parse is True

    # Page 3 carries Storage section.
    assert pages[2].page_number == 3
    assert pages[2].has_embedded_text is True
    assert pages[2].section_path == "Storage"

    # Only pages 1 and 3 produce chunks; none cross pages.
    assert {c.page_number for c in chunks} == {1, 3}
    for chunk in chunks:
        page_text = pages[chunk.page_number - 1].raw_text
        assert page_text[chunk.char_start : chunk.char_end] == chunk.text


def test_ingest_incremental_dedup_update_prune_and_errors(
    tmp_path: Path, make_pdf: PdfFactory
) -> None:
    corpus_dir = tmp_path / "corpus"
    pdf_a = make_pdf(
        "alpha.pdf",
        ["Alpha version one mentions local SQLite FTS5 indexing clearly."],
        subdir="corpus",
    )
    pdf_b = make_pdf(
        "beta.pdf",
        ["Beta paper discusses vector search using sqlite-vec cosine similarity."],
        subdir="corpus",
    )
    dup_a = corpus_dir / "alpha_duplicate.pdf"
    shutil.copy2(pdf_a, dup_a)

    corrupt = corpus_dir / "corrupt.pdf"
    corrupt.write_bytes(b"not a valid pdf")

    db_path = tmp_path / ".folio" / "memory.db"
    with FolioStorage(db_path, embedding_dim=4) as store:
        # First directory ingest: alpha added, alpha_duplicate skipped as duplicate,
        # beta added, corrupt recorded as error without aborting batch.
        report1 = ingest_paths(
            store,
            [corpus_dir],
            embed_fn=lambda texts: [[1.0, 0.0, 0.0, 0.0] for _ in texts],
            deep=True,
        )
        assert report1.added == 2
        assert report1.skipped_duplicate == 1
        assert report1.errors == 1
        assert report1.deep_status.startswith("unavailable")
        assert store.count_vectors() == store.count_chunks()

        alpha_doc = store.get_document_by_path(pdf_a.resolve().as_posix())
        assert alpha_doc is not None
        original_doc_id = alpha_doc.doc_id

        # Second ingest with no changes -> both unchanged.
        corrupt.unlink()
        dup_a.unlink()
        report2 = ingest_paths(store, [corpus_dir])
        assert report2.added == 0
        assert report2.skipped_unchanged == 2
        assert report2.errors == 0

        # Update alpha.pdf on disk -> re-indexed with identical doc_id.
        make_pdf(
            "alpha.pdf",
            ["Alpha version two updates the latency budget to 25 milliseconds."],
            subdir="corpus",
        )
        report3 = ingest_paths(
            store,
            [pdf_a],
            embed_fn=lambda texts: [[0.0, 1.0, 0.0, 0.0] for _ in texts],
        )
        assert report3.updated == 1
        updated_doc = store.get_document(original_doc_id)
        assert updated_doc is not None
        assert updated_doc.content_hash != alpha_doc.content_hash
        assert len(store.search_fts('"milliseconds"')) == 1
        assert store.search_fts('"version" "one"') == []

        # Delete beta.pdf and ingest directory with prune=True.
        pdf_b.unlink()
        report4 = ingest_paths(store, [corpus_dir], prune=True)
        assert report4.pruned == 1
        assert len(store.list_documents()) == 1
