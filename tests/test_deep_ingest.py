"""Tests for Tier 2 Docling deep ingestion, GPU/CPU routing, and background upgrades (Issue #9)."""

from __future__ import annotations

import importlib
import json
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from folio.cli import app
from folio.deep_ingest import (
    Accelerator,
    chunk_deep_page,
    detect_accelerator,
    extract_blocks_from_docling_document,
    upgrade_documents_tier2,
)
from folio.embeddings import HashEmbedder
from folio.engine import FolioEngine
from folio.models import DeepBlock, DeepPageResult
from folio.storage import FolioStorage

PdfFactory = Callable[..., Path]


class _FakeDeepParser:
    """Deterministic offline Tier 2 parser emitting Markdown tables, equations, and OCR text."""

    def __init__(
        self,
        pages_by_num: dict[int, DeepPageResult],
        *,
        gate: threading.Event | None = None,
        started: threading.Event | None = None,
    ) -> None:
        self._pages = pages_by_num
        self._gate = gate
        self._started = started
        self.calls: list[tuple[Path, tuple[int, ...] | None, str, bool]] = []

    def parse_pages(
        self,
        pdf_path: Path,
        page_numbers: Sequence[int] | None = None,
        *,
        device: Accelerator = "cpu",
        enable_ocr: bool = True,
    ) -> dict[int, DeepPageResult]:
        self.calls.append(
            (
                pdf_path,
                tuple(page_numbers) if page_numbers is not None else None,
                device,
                enable_ocr,
            )
        )
        if self._started is not None:
            self._started.set()
        if self._gate is not None:
            self._gate.wait(timeout=5.0)
        if page_numbers is None:
            return dict(self._pages)
        return {p: self._pages[p] for p in page_numbers if p in self._pages}


def test_detect_accelerator_env_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FOLIO_DEVICE", "cuda")
    assert detect_accelerator() == "cuda"
    assert detect_accelerator("cpu") == "cpu"

    monkeypatch.delenv("FOLIO_DEVICE", raising=False)
    real_import = importlib.import_module

    # Simulate missing torch -> graceful CPU fallback.
    def _no_torch(name: str, package: str | None = None) -> object:
        if name == "torch":
            raise ImportError("no torch")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _no_torch)
    assert detect_accelerator("auto") == "cpu"

    # Simulate CUDA available via mock torch.
    fake_torch_cuda = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, package=None: (
            fake_torch_cuda if name == "torch" else real_import(name, package)
        ),
    )
    assert detect_accelerator("auto") == "cuda"

    # Simulate MPS available when CUDA is absent.
    fake_torch_mps = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
    )
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, package=None: (
            fake_torch_mps if name == "torch" else real_import(name, package)
        ),
    )
    assert detect_accelerator("auto") == "mps"


def test_extract_blocks_from_mock_docling_document() -> None:
    @dataclass
    class _Prov:
        page_no: int

    class SectionHeaderItem:
        label = "section_header"
        level = 2
        text = "Benchmark Results"
        prov = (_Prov(page_no=2),)

    class TableItem:
        label = "table"
        prov = (_Prov(page_no=2),)

        def export_to_markdown(self, doc: object = None) -> str:
            _ = doc
            return "| Metric | Value |\n| --- | --- |\n| Latency | 18 ms |"

    class FormulaItem:
        label = "formula"
        text = r"E = mc^2"
        prov = (_Prov(page_no=2),)

    class TextItem:
        label = "text"
        text = "Scanned OCR paragraph recovered cleanly."
        prov = (_Prov(page_no=3),)

    class _FakeDoclingDoc:
        def iterate_items(self) -> list[tuple[object, int]]:
            return [
                (SectionHeaderItem(), 0),
                (TableItem(), 0),
                (FormulaItem(), 0),
                (TextItem(), 0),
            ]

    parsed = extract_blocks_from_docling_document(_FakeDoclingDoc(), page_numbers=[2, 3])
    assert set(parsed.keys()) == {2, 3}
    assert [b.chunk_type for b in parsed[2].blocks] == ["heading", "table", "equation"]
    assert "## Benchmark Results" in parsed[2].blocks[0].text
    assert "| Latency | 18 ms |" in parsed[2].blocks[1].text
    assert "$$" in parsed[2].blocks[2].text
    assert parsed[3].blocks[0].chunk_type == "text"


def test_chunk_deep_page_preserves_types_and_exact_offsets() -> None:
    deep_res = DeepPageResult(
        page_number=2,
        blocks=(
            DeepBlock("heading", "## Financial Table"),
            DeepBlock("table", "| Year | Revenue |\n| --- | --- |\n| 2026 | 42M |"),
            DeepBlock("equation", "$$\nRRF(c) = \\frac{1}{60 + r}\n$$"),
            DeepBlock("text", "Notes explain audited fiscal revenue figures."),
        ),
    )
    page_rec, chunks = chunk_deep_page(
        doc_id="report-abc123",
        page_number=2,
        page_result=deep_res,
        section_path="2 Financials",
        has_embedded_text=False,
    )
    assert page_rec.parse_tier == 2
    assert page_rec.needs_deep_parse is False
    assert [c.chunk_type for c in chunks] == ["heading", "table", "equation", "text"]
    assert all(c.parse_tier == 2 and c.page_number == 2 for c in chunks)
    for c in chunks:
        assert page_rec.raw_text[c.char_start : c.char_end] == c.text


def test_tier2_on_demand_upgrade_preserves_untouched_pages_and_ledger(
    tmp_path: Path, make_pdf: PdfFactory
) -> None:
    pdf_path = make_pdf(
        "mixed.pdf",
        [
            "Page 1 Executive Summary: Core engine stays on Tier 1 fast text extraction.",
            "",  # Page 2: scanned page flagged for Tier 2.
        ],
        title="Mixed Tier Report",
        toc=[(1, "Summary", 1), (1, "Scanned Table", 2)],
    )
    db_path = tmp_path / ".folio" / "memory.db"
    embedder = HashEmbedder(dimension=384)

    fake_parser = _FakeDeepParser(
        {
            2: DeepPageResult(
                page_number=2,
                blocks=(
                    DeepBlock(
                        "table",
                        "| Component | Throughput |\n| --- | --- |\n| QuantumMux | 9400 ops/s |",
                    ),
                    DeepBlock("equation", "$$\nT = \\frac{N}{\\lambda}\n$$"),
                ),
            )
        }
    )

    with FolioEngine(db_path=db_path, embedder=embedder) as engine:
        # 1. Initial Tier 1 ingest -> Page 1 immediately searchable, Page 2 flagged.
        r1 = engine.ingest([pdf_path])
        assert r1.added == 1
        doc = engine.doc_map()[0]
        assert doc.parse_tier == 1
        assert engine.storage.get_flagged_page_numbers(doc.doc_id) == [2]

        # Record a verified claim on Page 1 before Tier 2 upgrade.
        p1_chunk = engine.storage.get_chunks_by_doc(doc.doc_id, page_number=1)[0]
        claim = engine.add_claim(
            doc_id=doc.doc_id,
            page_number=1,
            chunk_id=p1_chunk.chunk_id,
            verbatim_quote="Core engine stays on Tier 1 fast text extraction.",
            claim_text="Page 1 stays at Tier 1.",
        )
        assert claim.status == "verified"

        # 2. Re-ingest same unchanged PDF with deep=True -> upgrades flagged Page 2 cleanly!
        r2 = engine.ingest([pdf_path], deep=True, deep_parser=fake_parser, deep_device="cpu")
        assert r2.skipped_unchanged == 1
        assert r2.deep_status == "upgraded (1 pages on cpu)"
        assert len(fake_parser.calls) == 1
        assert fake_parser.calls[0][1] == (2,)
        assert fake_parser.calls[0][3] is True  # OCR enabled because page 2 lacked embedded text.

        # Page 1 remains untouched at parse_tier=1; Page 2 is now parse_tier=2 with table+equation!
        p1_after = engine.storage.get_page(doc.doc_id, 1)
        p2_after = engine.storage.get_page(doc.doc_id, 2)
        assert p1_after is not None and p1_after.parse_tier == 1
        assert p2_after is not None and p2_after.parse_tier == 2
        assert p2_after.needs_deep_parse is False
        assert engine.doc_map(doc.doc_id)[0].parse_tier == 2

        # Hybrid search now finds the OCR'd Markdown table on Page 2!
        hits = engine.search("QuantumMux 9400 throughput")
        assert len(hits.results) >= 1
        assert hits.results[0].page == 2
        assert hits.results[0].section == "Scanned Table"

        p2_chunks = engine.storage.get_chunks_by_doc(doc.doc_id, page_number=2)
        assert [c.chunk_type for c in p2_chunks] == ["table", "equation"]

        # Page 1 Evidence Ledger claim remains 100% valid after Tier 2 upgrade!
        audit = engine.verify_ledger()
        assert audit.valid_quotes == 1
        assert audit.stale_claim_ids == ()


def test_tier2_background_upgrade_allows_concurrent_tier1_queries(
    tmp_path: Path, make_pdf: PdfFactory
) -> None:
    pdf_path = make_pdf(
        "async_doc.pdf",
        [
            "Page 1 Instant: Available immediately via Tier 1 PyMuPDF search.",
            "",  # Page 2 flagged for background Tier 2.
        ],
    )
    db_path = tmp_path / ".folio" / "memory.db"
    embedder = HashEmbedder(dimension=384)
    started = threading.Event()
    gate = threading.Event()
    parser = _FakeDeepParser(
        {
            2: DeepPageResult(
                page_number=2,
                blocks=(
                    DeepBlock("text", "Background OCR discovered secret telemetry token ZETA99."),
                ),
            )
        },
        gate=gate,
        started=started,
    )

    with FolioEngine(db_path=db_path, embedder=embedder) as engine:
        engine.ingest([pdf_path])
        doc_id = engine.doc_map()[0].doc_id

        # Kick off Tier 2 in background thread.
        fut = engine.upgrade_deep_background(doc_id=doc_id, parser=parser, device="cpu")
        assert started.wait(timeout=5.0)

        # While Tier 2 is blocked inside parser, Tier 1 search works concurrently without blocking!
        mid_search = engine.search("Tier 1 PyMuPDF search")
        assert len(mid_search.results) == 1
        assert mid_search.results[0].page == 1

        # Release background parser and await completion.
        gate.set()
        bg_report = fut.result(timeout=10.0)
        assert bg_report.upgraded_docs == 1
        assert bg_report.upgraded_pages == 1

        # Immediately searchable from the main connection via SQLite WAL!
        after_search = engine.search("secret telemetry token ZETA99")
        assert len(after_search.results) >= 1
        assert after_search.results[0].page == 2


def test_cli_upgrade_reports_unavailable_gracefully_without_docling(
    tmp_path: Path, make_pdf: PdfFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FOLIO_EMBEDDER", "hash")
    monkeypatch.setattr("folio.deep_ingest.is_docling_available", lambda: False)

    pdf = make_pdf("scan.pdf", ["Intro page text for Tier 1.", ""])
    db_path = tmp_path / ".folio" / "memory.db"
    runner = CliRunner()

    r_ing = runner.invoke(app, ["ingest", str(pdf), "--db", str(db_path), "--json"])
    assert r_ing.exit_code == 0, r_ing.stdout

    r_upg = runner.invoke(app, ["upgrade", "--db", str(db_path), "--json"])
    assert r_upg.exit_code == 0, r_upg.stdout
    data = json.loads(r_upg.stdout)
    assert data["upgraded_docs"] == 0
    assert "folio-pdf[deep]" in data["status"]

    # Also verify direct helper when no docs exist with custom parser.
    with FolioStorage(db_path, embedding_dim=384) as store:
        empty_report = upgrade_documents_tier2(
            store,
            doc_ids=[],
            parser=_FakeDeepParser({}),
        )
        assert empty_report.status == "no_flagged_pages"
