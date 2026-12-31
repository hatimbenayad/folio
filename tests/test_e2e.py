"""End-to-end test suite for Folio MVP (Issue #8).

Covers multi-PDF ingestion, exact page citation accuracy, scanned-page detection,
cross-session context-loss recovery, contradiction tracking, incremental revisions,
and live stdio MCP server execution across all 5 tools.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from typer.testing import CliRunner

from folio.cli import app
from folio.config import MAX_SNIPPET_TOKENS
from folio.embeddings import HashEmbedder
from folio.engine import FolioEngine
from folio.tokens import estimate_tokens

PdfFactory = Callable[..., Path]


def _build_e2e_corpus(tmp_path: Path, make_pdf: PdfFactory) -> tuple[Path, Path, Path]:
    """Generate a deterministic multi-PDF corpus with TOC, scanned page, and conflicting claims."""
    corpus_dir = tmp_path / "papers"
    long_appendix = "\n\n".join(
        f"Appendix clause {i}: " + " ".join(f"compliance_metric_{i}_{j}" for j in range(18))
        for i in range(8)
    )
    doc_a = make_pdf(
        "architecture_spec.pdf",
        [
            "System Overview: Folio operates 100% locally with zero paid APIs and zero Docker.",
            "Storage Layer: SQLite WAL mode combines FTS5 BM25 and sqlite-vec cosine search.",
            "",  # Page 3: scanned/image-only page without embedded text layer.
            "Latency Benchmark: Maximum p99 retrieval latency is 42 milliseconds on consumer CPU.",
            f"Detailed Compliance Appendix.\n\n{long_appendix}",
        ],
        title="Folio Architecture Specification",
        author="Folio Engineering",
        toc=[
            (1, "1 System", 1),
            (2, "1.1 Storage", 2),
            (1, "2 Benchmarks", 4),
            (2, "2.1 Latency", 4),
            (1, "3 Appendix", 5),
        ],
        subdir="papers",
    )
    doc_b = make_pdf(
        "audit_addendum.pdf",
        [
            (
                "Independent Audit Findings: "
                "Measured p99 retrieval latency at 88 milliseconds under load."
            ),
            "Audit Recommendation: Keep read_passage capped at 800 tokens by default.",
        ],
        title="Independent Performance Audit",
        author="QA Lab",
        toc=[(1, "Findings", 1), (1, "Recommendations", 2)],
        subdir="papers",
    )
    # Exact byte-for-byte duplicate to verify SHA-256 deduplication.
    shutil.copy2(doc_a, corpus_dir / "architecture_spec_copy.pdf")
    return (corpus_dir, doc_a, doc_b)


def test_e2e_ingestion_toc_and_exact_page_citation_accuracy(
    tmp_path: Path, make_pdf: PdfFactory
) -> None:
    corpus_dir, doc_a, _doc_b = _build_e2e_corpus(tmp_path, make_pdf)
    db_path = tmp_path / ".folio" / "memory.db"

    with FolioEngine(db_path=db_path, embedder=HashEmbedder(dimension=384)) as engine:
        report = engine.ingest([corpus_dir])
        assert report.added == 2
        assert report.skipped_duplicate == 1
        assert report.errors == 0

        docs = engine.doc_map()
        assert len(docs) == 2
        spec_doc = engine.storage.get_document_by_path(doc_a.resolve().as_posix())
        assert spec_doc is not None
        assert spec_doc.page_count == 5
        assert len(spec_doc.toc) == 5

        # Scanned page 3 flagged for Tier 2 without running OCR or blocking indexing.
        p3 = engine.storage.get_page(spec_doc.doc_id, 3)
        assert p3 is not None
        assert p3.has_embedded_text is False
        assert p3.needs_deep_parse is True
        assert engine.storage.get_chunks_by_doc(spec_doc.doc_id, page_number=3) == []

        # Hybrid search pinpoints exact page 4 and hierarchical section breadcrumb.
        search_res = engine.search(
            "Maximum p99 retrieval latency 42 milliseconds",
            doc_id=spec_doc.doc_id,
            top_k=3,
        )
        assert len(search_res.results) >= 1
        top = search_res.results[0]
        assert top.doc_id == spec_doc.doc_id
        assert top.page == 4
        assert top.section == "2 Benchmarks > 2.1 Latency"
        for stub in search_res.results:
            assert estimate_tokens(stub.snippet) <= MAX_SNIPPET_TOKENS

        # Verbatim hydration returns exact text from page 4 and honors max_tokens cap on page 5.
        p4_passage = engine.read_passage(spec_doc.doc_id, chunk_id=top.chunk_id, max_tokens=200)
        assert "42 milliseconds on consumer CPU." in p4_passage.text
        assert p4_passage.truncated is False

        p5_capped = engine.read_passage(spec_doc.doc_id, page=5, max_tokens=50)
        assert p5_capped.truncated is True
        assert p5_capped.returned_tokens <= 50
        assert p5_capped.total_tokens > 50


def test_e2e_context_loss_recovery_across_sessions_and_agents(
    tmp_path: Path, make_pdf: PdfFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FOLIO_EMBEDDER", "hash")
    corpus_dir, doc_a, _doc_b = _build_e2e_corpus(tmp_path, make_pdf)
    db_path = tmp_path / ".folio" / "memory.db"
    runner = CliRunner()

    # Session 1 (Agent A via CLI): ingest, discover citation, record verified claim.
    r_ing = runner.invoke(app, ["ingest", str(corpus_dir), "--db", str(db_path), "--json"])
    assert r_ing.exit_code == 0, r_ing.stdout

    r_search = runner.invoke(
        app,
        ["search", "SQLite WAL FTS5 BM25 sqlite-vec", "--db", str(db_path), "--json"],
    )
    assert r_search.exit_code == 0
    hit = json.loads(r_search.stdout)["results"][0]
    assert hit["page"] == 2

    r_read = runner.invoke(
        app,
        [
            "read",
            hit["doc_id"],
            "--chunk",
            hit["chunk_id"],
            "--max-tokens",
            "300",
            "--db",
            str(db_path),
            "--json",
        ],
    )
    assert r_read.exit_code == 0
    passage = json.loads(r_read.stdout)
    quote = "SQLite WAL mode combines FTS5 BM25 and sqlite-vec cosine search."
    assert quote in passage["text"]

    r_add = runner.invoke(
        app,
        [
            "ledger",
            "add",
            "--doc",
            hit["doc_id"],
            "--page",
            "2",
            "--chunk",
            hit["chunk_id"],
            "--quote",
            quote,
            "--claim",
            "Folio uses SQLite WAL with FTS5 BM25 and sqlite-vec cosine search.",
            "--topic",
            "storage",
            "--db",
            str(db_path),
            "--json",
        ],
    )
    assert r_add.exit_code == 0, r_add.stdout
    saved_claim = json.loads(r_add.stdout)
    assert saved_claim["status"] == "verified"

    # Simulate total context loss / switching to a fresh Agent B process reading the same DB.
    with FolioEngine(db_path=db_path, embedder=HashEmbedder(dimension=384)) as fresh_engine:
        recalled = fresh_engine.list_claims(topic="storage")
        assert len(recalled) == 1
        entry = recalled[0]
        assert entry.claim_id == saved_claim["claim_id"]
        assert entry.page_number == 2
        assert entry.status == "verified"

        # Trace directly back to immutable raw text on page 2.
        traced = fresh_engine.read_passage(entry.doc_id, chunk_id=entry.chunk_id, max_tokens=300)
        assert entry.verbatim_quote in traced.text

        audit = fresh_engine.verify_ledger()
        assert audit.total_checked == 1
        assert audit.valid_quotes == 1
        assert audit.stale_claim_ids == ()
        assert doc_a.is_file()


def test_e2e_contradiction_tracking_and_revision_staleness(
    tmp_path: Path, make_pdf: PdfFactory
) -> None:
    corpus_dir, doc_a, doc_b = _build_e2e_corpus(tmp_path, make_pdf)
    db_path = tmp_path / ".folio" / "memory.db"

    with FolioEngine(db_path=db_path, embedder=HashEmbedder(dimension=384)) as engine:
        engine.ingest([corpus_dir])
        spec_doc = engine.storage.get_document_by_path(doc_a.resolve().as_posix())
        audit_doc = engine.storage.get_document_by_path(doc_b.resolve().as_posix())
        assert spec_doc is not None and audit_doc is not None

        p4_chunk = engine.storage.get_chunks_by_doc(spec_doc.doc_id, page_number=4)[0]
        audit_chunk = engine.storage.get_chunks_by_doc(audit_doc.doc_id, page_number=1)[0]
        p1_chunk = engine.storage.get_chunks_by_doc(spec_doc.doc_id, page_number=1)[0]

        claim_spec = engine.add_claim(
            doc_id=spec_doc.doc_id,
            page_number=4,
            chunk_id=p4_chunk.chunk_id,
            verbatim_quote="Maximum p99 retrieval latency is 42 milliseconds on consumer CPU.",
            claim_text="Spec states p99 retrieval latency is 42 ms.",
            topic="latency",
        )
        claim_audit = engine.add_claim(
            doc_id=audit_doc.doc_id,
            page_number=1,
            chunk_id=audit_chunk.chunk_id,
            verbatim_quote="Measured p99 retrieval latency at 88 milliseconds under load.",
            claim_text="Independent audit measured p99 latency at 88 ms.",
            conflicts_with_claim_id=claim_spec.claim_id,
            topic="latency",
        )
        claim_overview = engine.add_claim(
            doc_id=spec_doc.doc_id,
            page_number=1,
            chunk_id=p1_chunk.chunk_id,
            verbatim_quote="Folio operates 100% locally with zero paid APIs",
            claim_text="Folio runs 100% locally without paid APIs.",
            topic="architecture",
        )

        # Both sides of the contradiction appear with mutual links.
        conflicts = engine.list_conflicts()
        assert len(conflicts) == 2
        assert {c.claim_id for c in conflicts} == {claim_spec.claim_id, claim_audit.claim_id}
        assert all(c.status == "conflicting" for c in conflicts)

        # Revise architecture_spec.pdf so page 1 changes completely and re-ingest.
        make_pdf(
            "architecture_spec.pdf",
            [
                "Revised Overview: Entirely rewritten introduction text.",
                "Storage Layer: SQLite WAL mode combines FTS5 BM25 and sqlite-vec cosine search.",
                "",
                (
                    "Latency Benchmark: "
                    "Maximum p99 retrieval latency is 42 milliseconds on consumer CPU."
                ),
                "Shortened appendix.",
            ],
            subdir="papers",
        )
        upd_report = engine.ingest([doc_a])
        assert upd_report.updated == 1

        # Re-verification detects the invalidated verified claim without deleting ledger history.
        verify_report = engine.verify_ledger()
        assert verify_report.downgraded_count == 1
        assert claim_overview.claim_id in verify_report.stale_claim_ids
        stale_row = engine.storage.get_claim(claim_overview.claim_id)
        assert stale_row is not None
        assert stale_row.status == "uncertain"
        assert stale_row.verification_note == "stale_quote_mismatch"


def test_e2e_mcp_stdio_real_subprocess_all_five_tools(tmp_path: Path, make_pdf: PdfFactory) -> None:
    corpus_dir, _doc_a, _doc_b = _build_e2e_corpus(tmp_path, make_pdf)
    db_path = tmp_path / ".folio" / "mcp_stdio.db"

    async def _run_stdio() -> None:
        env = dict(os.environ)
        env["FOLIO_EMBEDDER"] = "hash"
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "folio", "mcp", "--db", str(db_path)],
            env=env,
        )
        async with (
            stdio_client(params) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
        ):
            await session.initialize()

            # Verify exactly 5 tools over real MCP stdio JSON-RPC.
            tools_resp = await session.list_tools()
            names = [t.name for t in tools_resp.tools]
            assert len(names) == 5
            assert names == ["ingest", "doc_map", "search", "read_passage", "ledger"]

            def _json_result(res: object) -> dict[str, object]:
                content = getattr(res, "content", None)
                assert content is not None and len(content) >= 1
                return dict(json.loads(getattr(content[0], "text", "")))

            # 1. ingest
            ing = _json_result(await session.call_tool("ingest", {"paths": [str(corpus_dir)]}))
            assert ing["added"] == 2
            assert ing["skipped_duplicate"] == 1

            # 2. doc_map
            dmap = _json_result(await session.call_tool("doc_map", {}))
            docs = dmap["documents"]
            assert isinstance(docs, list) and len(docs) == 2

            # 3. search (compact stubs)
            sres = _json_result(
                await session.call_tool(
                    "search",
                    {"query": "p99 retrieval latency 42 milliseconds", "top_k": 3},
                )
            )
            stubs = sres["results"]
            assert isinstance(stubs, list) and len(stubs) >= 1
            hit = stubs[0]
            assert hit["page"] == 4
            assert estimate_tokens(str(hit["snippet"])) <= MAX_SNIPPET_TOKENS

            # 4. read_passage (bounded verbatim)
            pres = _json_result(
                await session.call_tool(
                    "read_passage",
                    {
                        "doc_id": hit["doc_id"],
                        "chunk_id": hit["chunk_id"],
                        "max_tokens": 200,
                    },
                )
            )
            assert "42 milliseconds" in str(pres["text"])

            # 5. ledger (add -> add conflict -> conflicts -> verify)
            c1 = _json_result(
                await session.call_tool(
                    "ledger",
                    {
                        "action": "add",
                        "doc_id": hit["doc_id"],
                        "page_number": 4,
                        "chunk_id": hit["chunk_id"],
                        "verbatim_quote": "Maximum p99 retrieval latency is 42 milliseconds",
                        "claim_text": "p99 latency is 42 ms per spec.",
                        "topic": "latency",
                    },
                )
            )
            assert c1["status"] == "verified"

            audit_search = _json_result(
                await session.call_tool("search", {"query": "88 milliseconds under load"})
            )
            audit_hit = audit_search["results"][0]
            c2 = _json_result(
                await session.call_tool(
                    "ledger",
                    {
                        "action": "add",
                        "doc_id": audit_hit["doc_id"],
                        "page_number": audit_hit["page"],
                        "chunk_id": audit_hit["chunk_id"],
                        "verbatim_quote": "88 milliseconds under load",
                        "claim_text": "Audit measured 88 ms under load.",
                        "conflicts_with_claim_id": c1["claim_id"],
                        "topic": "latency",
                    },
                )
            )
            assert c2["status"] == "conflicting"

            conflicts = _json_result(await session.call_tool("ledger", {"action": "conflicts"}))
            assert len(conflicts["conflicts"]) == 2

            verified = _json_result(await session.call_tool("ledger", {"action": "verify"}))
            assert verified["valid_quotes"] == 2
            assert verified["conflicting_count"] == 2

    asyncio.run(_run_stdio())
