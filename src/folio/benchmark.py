"""Reproducible benchmark suite comparing Raw PDF vs. Naive Markdown vs. Folio (Issue #10)."""

from __future__ import annotations

import json
import math
import platform
import re
import tempfile
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import pymupdf

from folio import __version__
from folio.embeddings import create_embedder
from folio.engine import FolioEngine
from folio.tokens import estimate_tokens, truncate_to_tokens

BenchmarkScale = Literal["small", "medium"]

_WORD_RE = re.compile(r"[a-z0-9]+")
_WS_RE = re.compile(r"\s+")


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


@dataclass(frozen=True, slots=True)
class BenchmarkQuery:
    """Single ground-truth evaluation query with exact document, page, and fact anchor."""

    query_id: str
    query: str
    expected_doc_stem: str
    expected_page: int
    required_fact: str
    category: str


@dataclass(frozen=True, slots=True)
class MethodMetrics:
    """Aggregated performance, token efficiency, and accuracy metrics for one retrieval method."""

    method: str
    ingest_ms: float
    mean_query_ms: float
    p95_query_ms: float
    mean_tokens_per_query: float
    total_query_tokens: int
    recall_at_1: float
    recall_at_k: float
    page_citation_accuracy: float
    token_reduction_vs_raw_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "ingest_ms": round(self.ingest_ms, 2),
            "mean_query_ms": round(self.mean_query_ms, 3),
            "p95_query_ms": round(self.p95_query_ms, 3),
            "mean_tokens_per_query": round(self.mean_tokens_per_query, 1),
            "total_query_tokens": self.total_query_tokens,
            "recall_at_1": round(self.recall_at_1, 4),
            "recall_at_k": round(self.recall_at_k, 4),
            "page_citation_accuracy": round(self.page_citation_accuracy, 4),
            "token_reduction_vs_raw_pct": round(self.token_reduction_vs_raw_pct, 2),
        }


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """Complete reproducible comparison report across Raw PDF, Naive Markdown, and Folio."""

    folio_version: str
    generated_at: str
    platform_info: str
    scale: BenchmarkScale
    embedder: str
    top_k: int
    context_budget_tokens: int
    doc_count: int
    page_count: int
    query_count: int
    raw_corpus_tokens: int
    methods: tuple[MethodMetrics, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "folio_version": self.folio_version,
            "generated_at": self.generated_at,
            "platform_info": self.platform_info,
            "scale": self.scale,
            "embedder": self.embedder,
            "top_k": self.top_k,
            "context_budget_tokens": self.context_budget_tokens,
            "doc_count": self.doc_count,
            "page_count": self.page_count,
            "query_count": self.query_count,
            "raw_corpus_tokens": self.raw_corpus_tokens,
            "methods": [m.to_dict() for m in self.methods],
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Folio Benchmark Report (`v{self.folio_version}`)",
            "",
            f"- **Corpus:** {self.doc_count} PDFs, {self.page_count} pages, "
            f"{self.raw_corpus_tokens:,} total tokens (`scale={self.scale}`)",
            f"- **Queries:** {self.query_count} ground-truth queries (`top_k={self.top_k}`, "
            f"raw context window budget={self.context_budget_tokens:,} tokens)",
            f"- **Embedder:** `{self.embedder}`",
            f"- **Environment:** {self.platform_info}",
            "",
            (
                "| Method | Ingest (ms) | Mean Query (ms) | p95 Query (ms) | "
                "Mean Tok / Query | Token Reduction vs Raw | Recall@1 | "
                f"Recall@{self.top_k} | Exact Page Citation |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for m in self.methods:
            lines.append(
                f"| **{m.method}** | {m.ingest_ms:.1f} | {m.mean_query_ms:.2f} | "
                f"{m.p95_query_ms:.2f} | {m.mean_tokens_per_query:,.1f} | "
                f"{m.token_reduction_vs_raw_pct:.1f}% | {m.recall_at_1 * 100:.1f}% | "
                f"{m.recall_at_k * 100:.1f}% | {m.page_citation_accuracy * 100:.1f}% |"
            )
        lines.extend(
            [
                "",
                "## Methodology",
                "",
                "- **raw_pdf:** Extracts full corpus text via `PyMuPDF` and stuffs it into context "
                "(capped at `context_budget_tokens`); provides no per-page retrieval localization.",
                "- **naive_markdown:** Flattens each PDF to unanchored Markdown, splits into "
                "fixed 1,600-char overlapping chunks across page boundaries, and returns full "
                f"top-{self.top_k} lexical chunks.",
                "- **folio:** Tier 1 `PyMuPDF` page-anchored indexing + hybrid SQLite FTS5 BM25 + "
                "`sqlite-vec` cosine RRF (`k=60`), returning compact `<=120`-token stubs plus "
                "bounded `read_passage` hydration (`max_tokens=400`) for the top hit.",
            ]
        )
        return "\n".join(lines) + "\n"


def _filler(domain: str, page_num: int, paragraphs: int = 3) -> str:
    blocks = []
    for p in range(1, paragraphs + 1):
        blocks.append(
            f"Section {page_num}.{p} ({domain} operational background): "
            f"This paragraph documents standard operating procedures, archival governance, "
            f"change-control metadata, telemetry sampling cadence, and cross-team review notes "
            f"recorded during internal verification cycle {page_num}{p} for {domain} stakeholders. "
            f"All procedural statements remain scoped to page {page_num} to prevent ambiguity "
            f"during long-horizon engineering audits and automated compliance checks."
        )
    return "\n\n".join(blocks)


def _write_pdf(
    out_path: Path,
    pages: Sequence[str],
    *,
    title: str,
    toc: Sequence[tuple[int, str, int]],
) -> Path:
    doc = cast(Any, pymupdf).open()
    for text in pages:
        page = doc.new_page(width=595, height=842)
        rect = cast(Any, pymupdf).Rect(36, 36, 559, 806)
        for fontsize in (10, 9, 8, 7):
            if page.insert_textbox(rect, text, fontsize=fontsize, fontname="helv") >= 0:
                break
    doc.set_metadata({"title": title, "author": "Folio Benchmark Generator"})
    doc.set_toc([[lvl, heading, pno] for lvl, heading, pno in toc])
    doc.save(out_path)
    doc.close()
    return out_path


def build_benchmark_corpus(
    corpus_dir: Path,
    *,
    scale: BenchmarkScale = "medium",
) -> tuple[list[Path], list[BenchmarkQuery]]:
    """Deterministically generate a multi-PDF corpus and ground-truth evaluation queries."""
    corpus_dir.mkdir(parents=True, exist_ok=True)

    specs: list[tuple[str, str, list[tuple[str, str]], list[tuple[int, str, int]]]] = [
        (
            "01_storage_architecture.pdf",
            "Storage Engine Specification",
            [
                (
                    "WAL Concurrency",
                    "SQLite journal mode is fixed to WAL with busy_timeout set to "
                    "5000 milliseconds so multiple agents read concurrently without lock failures.",
                ),
                (
                    "Deduplication",
                    "Every ingested PDF is fingerprinted with streaming SHA-256 over "
                    "64 KiB buffers to enforce zero duplicate document indexing.",
                ),
                (
                    "Vector Storage",
                    "Dense 384-dimensional float32 embeddings are stored in sqlite-vec virtual "
                    "tables configured with cosine distance metric.",
                ),
                (
                    "FTS5 Triggers",
                    "External-content FTS5 virtual tables use porter unicode61 tokenization "
                    "synchronized via AFTER INSERT, DELETE, and UPDATE triggers.",
                ),
                (
                    "Migrations",
                    "Versioned SQL migrations record monotonic integer versions in "
                    "schema_migrations and reject embedding dimension mismatches.",
                ),
                (
                    "Backup Checkpoints",
                    "Single-file portability lets teams snapshot .folio/memory.db via standard "
                    "filesystem copies after passive WAL checkpointing.",
                ),
            ],
            [
                (1, "1 WAL Concurrency", 1),
                (1, "2 Deduplication", 2),
                (1, "3 Vector Storage", 3),
                (1, "4 FTS5 Triggers", 4),
                (1, "5 Migrations", 5),
                (1, "6 Backup Checkpoints", 6),
            ],
        ),
        (
            "02_retrieval_ranking.pdf",
            "Hybrid Retrieval & Token Budget Spec",
            [
                (
                    "Reciprocal Rank Fusion",
                    "Hybrid ranking combines FTS5 BM25 and sqlite-vec ranks via Reciprocal Rank "
                    "Fusion with smoothing constant k_rrf equal to 60.",
                ),
                (
                    "Snippet Cap",
                    "Search responses return compact query-centered stubs strictly capped at "
                    "120 tokens per snippet to prevent retrieval bloat.",
                ),
                (
                    "Passage Ceiling",
                    "Verbatim passage hydration defaults to 800 tokens and enforces an absolute "
                    "hard ceiling of 4000 tokens per read_passage request.",
                ),
                (
                    "Query Sanitization",
                    "Special punctuation operators are stripped before FTS5 quoting so malformed "
                    "boolean expressions never trigger SQLite syntax errors.",
                ),
                (
                    "Neighbor Expansion",
                    "Optional neighbor_chunks expansion allows hydrating up to 2 adjacent chunks "
                    "strictly within the same 1-based page boundary.",
                ),
                (
                    "MCP Schema Tax",
                    "Exposing exactly 5 terse MCP tools keeps total upfront tool schema overhead "
                    "below 800 tokens for agent context efficiency.",
                ),
            ],
            [
                (1, "1 Reciprocal Rank Fusion", 1),
                (1, "2 Snippet Cap", 2),
                (1, "3 Passage Ceiling", 3),
                (1, "4 Query Sanitization", 4),
                (1, "5 Neighbor Expansion", 5),
                (1, "6 MCP Schema Tax", 6),
            ],
        ),
        (
            "03_clinical_trial_phase2.pdf",
            "Phase 2b Oncology Protocol NX-402",
            [
                (
                    "Study Design",
                    "Protocol NX-402 enrolled 248 randomized participants across 19 clinical sites "
                    "under double-blind placebo-controlled dosing.",
                ),
                (
                    "Dosage Regimen",
                    "Oral compound NX-402 is administered at 150 mg BID with meals for 28-day "
                    "treatment cycles until progression.",
                ),
                (
                    "Primary Endpoint",
                    "Median progression-free survival reached 11.4 months in the NX-402 arm "
                    "versus 6.2 months in the control arm (p < 0.001).",
                ),
                (
                    "Adverse Events",
                    "Grade 3 neutropenia occurred in 8.9 percent of treated subjects and resolved "
                    "within 10 days after temporary dose interruption.",
                ),
                (
                    "Biomarker Cohort",
                    "Patients with elevated FGFR3 expression exhibited an objective response rate "
                    "of 54.2 percent at week 24 imaging review.",
                ),
                (
                    "Pharmacokinetics",
                    "Steady-state plasma trough concentrations stabilized by day 7 with an "
                    "elimination half-life of 14.6 hours.",
                ),
            ],
            [
                (1, "1 Study Design", 1),
                (1, "2 Dosage Regimen", 2),
                (1, "3 Primary Endpoint", 3),
                (1, "4 Adverse Events", 4),
                (1, "5 Biomarker Cohort", 5),
                (1, "6 Pharmacokinetics", 6),
            ],
        ),
        (
            "04_financial_fy2026_10k.pdf",
            "Meridian Systems FY2026 Annual Filing",
            [
                (
                    "Executive Summary",
                    "Consolidated FY2026 revenue grew 23 percent year over year to 684.0 million "
                    "USD driven by enterprise platform expansion.",
                ),
                (
                    "Cloud Segment",
                    "Cloud infrastructure subscriptions generated 412.6 million USD representing "
                    "60.3 percent of total company revenue.",
                ),
                (
                    "R&D Expenditure",
                    "Research and development expenditure totaled 125.9 million USD equivalent to "
                    "18.4 percent of annual consolidated revenue.",
                ),
                (
                    "Debt Covenants",
                    "The senior revolving credit facility enforces a maximum net leverage covenant "
                    "ratio of 2.75x trailing adjusted EBITDA.",
                ),
                (
                    "Gross Margin",
                    "Non-GAAP software gross margin expanded by 190 basis points to 78.6 percent "
                    "following inference cluster optimization.",
                ),
                (
                    "Geographic Mix",
                    "EMEA regional billings contributed 29.5 percent of net new annual recurring "
                    "revenue during fiscal quarter four.",
                ),
            ],
            [
                (1, "1 Executive Summary", 1),
                (1, "2 Cloud Segment", 2),
                (1, "3 R&D Expenditure", 3),
                (1, "4 Debt Covenants", 4),
                (1, "5 Gross Margin", 5),
                (1, "6 Geographic Mix", 6),
            ],
        ),
        (
            "05_security_compliance_soc2.pdf",
            "SOC 2 Type II Security Policy Manual",
            [
                (
                    "Data Encryption",
                    "All customer records at rest are encrypted using AES-256-GCM with hardware "
                    "security module backed envelope keys.",
                ),
                (
                    "Key Rotation",
                    "Cryptographic data encryption keys undergo automated rotation cadence every "
                    "90 days with zero service downtime.",
                ),
                (
                    "Incident Response",
                    "Severity-1 security incidents mandate formal customer notification within "
                    "an SLA window of 4 hours from triage confirmation.",
                ),
                (
                    "Audit Retention",
                    "Immutable security audit logs are retained in write-once archival buckets "
                    "for a statutory period of 7 years.",
                ),
                (
                    "Disaster Recovery",
                    "Production transactional databases enforce a recovery point objective RPO of "
                    "15 minutes across geographically isolated regions.",
                ),
                (
                    "Access Reviews",
                    "Privileged IAM roles require quarterly manager recertification and mandatory "
                    "FIDO2 hardware token authentication.",
                ),
            ],
            [
                (1, "1 Data Encryption", 1),
                (1, "2 Key Rotation", 2),
                (1, "3 Incident Response", 3),
                (1, "4 Audit Retention", 4),
                (1, "5 Disaster Recovery", 5),
                (1, "6 Access Reviews", 6),
            ],
        ),
        (
            "06_audit_addendum_conflicts.pdf",
            "Independent Verification Addendum 2026",
            [
                (
                    "Latency Audit",
                    "Independent lab measurements observed cold-start retrieval latency of 88 "
                    "milliseconds before ONNX session warm-up.",
                ),
                (
                    "Financial Restatement Note",
                    "Preliminary auditor draft flagged deferred cloud billings of 408.1 million "
                    "USD prior to Q4 cut-off reconciliation.",
                ),
                (
                    "Clinical Safety Note",
                    "External safety board reviewed neutropenia incidence across elderly subgroups "
                    "and confirmed no protocol amendment required.",
                ),
                (
                    "Rotation Exception",
                    "Legacy HSM partition B temporarily operated on a 120 day key rotation cycle "
                    "until firmware upgrade completed in August.",
                ),
                (
                    "Backup Drill Result",
                    "Annual failover drill achieved actual recovery time of 11 minutes confirming "
                    "compliance with regional continuity targets.",
                ),
                (
                    "Sign-Off",
                    "Final attestation certificate AF-9921 was countersigned by lead external "
                    "auditors on December 15 2026.",
                ),
            ],
            [
                (1, "1 Latency Audit", 1),
                (1, "2 Financial Restatement Note", 2),
                (1, "3 Clinical Safety Note", 3),
                (1, "4 Rotation Exception", 4),
                (1, "5 Backup Drill Result", 5),
                (1, "6 Sign-Off", 6),
            ],
        ),
    ]

    active_specs = specs[:4] if scale == "small" else specs
    pages_per_doc = 4 if scale == "small" else 6

    pdf_paths: list[Path] = []
    for filename, title, page_items, toc in active_specs:
        sliced_items = page_items[:pages_per_doc]
        sliced_toc = [t for t in toc if t[2] <= pages_per_doc]
        page_texts = [
            f"{heading}\n\n{_filler(title, idx, paragraphs=2)}\n\n"
            f"Key Specification Fact: {fact}\n\n{_filler(title, idx, paragraphs=1)}"
            for idx, (heading, fact) in enumerate(sliced_items, start=1)
        ]
        pdf_paths.append(_write_pdf(corpus_dir / filename, page_texts, title=title, toc=sliced_toc))

    all_queries = [
        BenchmarkQuery(
            "q01",
            "What busy_timeout milliseconds setting does SQLite WAL mode use?",
            "01_storage_architecture",
            1,
            "busy_timeout set to 5000 milliseconds",
            "exact_lookup",
        ),
        BenchmarkQuery(
            "q02",
            "How are PDF files fingerprinted to prevent duplicate indexing?",
            "01_storage_architecture",
            2,
            "streaming SHA-256 over 64 KiB buffers",
            "exact_lookup",
        ),
        BenchmarkQuery(
            "q03",
            "What tokenization is configured on the FTS5 virtual table?",
            "01_storage_architecture",
            4,
            "porter unicode61 tokenization",
            "exact_lookup",
        ),
        BenchmarkQuery(
            "q04",
            "What is the smoothing constant k_rrf for Reciprocal Rank Fusion?",
            "02_retrieval_ranking",
            1,
            "k_rrf equal to 60",
            "exact_lookup",
        ),
        BenchmarkQuery(
            "q05",
            "What is the hard maximum token ceiling for read_passage?",
            "02_retrieval_ranking",
            3,
            "hard ceiling of 4000 tokens",
            "exact_lookup",
        ),
        BenchmarkQuery(
            "q06",
            "What is the oral dosage regimen for oncology compound NX-402?",
            "03_clinical_trial_phase2",
            2,
            "150 mg BID with meals",
            "clinical",
        ),
        BenchmarkQuery(
            "q07",
            "What was median progression-free survival in the NX-402 primary endpoint?",
            "03_clinical_trial_phase2",
            3,
            "11.4 months in the NX-402 arm",
            "clinical",
        ),
        BenchmarkQuery(
            "q08",
            "What maximum net leverage EBITDA ratio is enforced by debt covenants?",
            "04_financial_fy2026_10k",
            4,
            "2.75x trailing adjusted EBITDA",
            "financial",
        ),
        BenchmarkQuery(
            "q09",
            "How much revenue did cloud infrastructure subscriptions generate in FY2026?",
            "04_financial_fy2026_10k",
            2,
            "412.6 million USD",
            "financial",
        ),
        BenchmarkQuery(
            "q10",
            "What percent of revenue was spent on research and development?",
            "04_financial_fy2026_10k",
            3,
            "18.4 percent of annual consolidated revenue",
            "financial",
        ),
        BenchmarkQuery(
            "q11",
            "What encryption algorithm protects customer records at rest?",
            "05_security_compliance_soc2",
            1,
            "AES-256-GCM",
            "security",
        ),
        BenchmarkQuery(
            "q12",
            "How often do cryptographic encryption keys rotate automatically?",
            "05_security_compliance_soc2",
            2,
            "every 90 days",
            "morphology",
        ),
        BenchmarkQuery(
            "q13",
            "What is the Severity-1 security incident customer notification SLA?",
            "05_security_compliance_soc2",
            3,
            "SLA window of 4 hours",
            "security",
        ),
        BenchmarkQuery(
            "q14",
            "How many years are immutable security audit logs retained?",
            "05_security_compliance_soc2",
            4,
            "statutory period of 7 years",
            "morphology",
        ),
        BenchmarkQuery(
            "q15",
            "What recovery point objective RPO applies to production databases?",
            "05_security_compliance_soc2",
            5,
            "RPO of 15 minutes",
            "security",
        ),
        BenchmarkQuery(
            "q16",
            "What cold-start retrieval latency was measured in the independent addendum?",
            "06_audit_addendum_conflicts",
            1,
            "88 milliseconds before ONNX session warm-up",
            "conflict_disambiguation",
        ),
        BenchmarkQuery(
            "q17",
            "What temporary key rotation exception applied to legacy HSM partition B?",
            "06_audit_addendum_conflicts",
            4,
            "120 day key rotation cycle",
            "conflict_disambiguation",
        ),
        BenchmarkQuery(
            "q18",
            "What attestation certificate code was countersigned by external auditors?",
            "06_audit_addendum_conflicts",
            6,
            "certificate AF-9921",
            "exact_lookup",
        ),
    ]

    valid_stems = {p.stem for p in pdf_paths}
    active_queries = [
        q
        for q in all_queries
        if q.expected_doc_stem in valid_stems and q.expected_page <= pages_per_doc
    ]
    return (pdf_paths, active_queries)


def _p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return ordered[idx]


def _eval_raw_pdf(
    pdf_paths: Sequence[Path],
    queries: Sequence[BenchmarkQuery],
    *,
    context_budget_tokens: int,
) -> tuple[MethodMetrics, int]:
    t0 = time.perf_counter()
    doc_texts: list[str] = []
    for pdf_path in sorted(pdf_paths):
        with cast(Any, pymupdf).open(pdf_path) as doc:
            pages = [str(doc[i].get_text("text", sort=True) or "") for i in range(len(doc))]
            doc_texts.append(f"=== {pdf_path.stem} ===\n" + "\n\n".join(pages))
    full_corpus = "\n\n".join(doc_texts)
    ingest_ms = (time.perf_counter() - t0) * 1000.0
    raw_tokens = estimate_tokens(full_corpus)

    query_latencies: list[float] = []
    total_tokens = 0
    recall_k_hits = 0

    for q in queries:
        qs = time.perf_counter()
        prompt_payload, _truncated = truncate_to_tokens(full_corpus, context_budget_tokens)
        toks = estimate_tokens(prompt_payload)
        hit = _norm_ws(q.required_fact) in _norm_ws(prompt_payload)
        query_latencies.append((time.perf_counter() - qs) * 1000.0)
        total_tokens += toks
        if hit:
            recall_k_hits += 1

    n = max(1, len(queries))
    metrics = MethodMetrics(
        method="raw_pdf",
        ingest_ms=ingest_ms,
        mean_query_ms=sum(query_latencies) / n,
        p95_query_ms=_p95(query_latencies),
        mean_tokens_per_query=total_tokens / n,
        total_query_tokens=total_tokens,
        recall_at_1=recall_k_hits / n,
        recall_at_k=recall_k_hits / n,
        # Raw corpus dump does not localize citations to a specific (doc, page) anchor.
        page_citation_accuracy=0.0,
        token_reduction_vs_raw_pct=0.0,
    )
    return (metrics, raw_tokens)


@dataclass(frozen=True, slots=True)
class _NaiveChunk:
    doc_stem: str
    pages_spanned: tuple[int, ...]
    text: str
    term_counts: Counter[str]


def _eval_naive_markdown(
    pdf_paths: Sequence[Path],
    queries: Sequence[BenchmarkQuery],
    *,
    top_k: int,
    raw_mean_tokens: float,
) -> MethodMetrics:
    t0 = time.perf_counter()
    chunks: list[_NaiveChunk] = []
    chunk_size = 1600
    stride = 1400

    for pdf_path in sorted(pdf_paths):
        page_spans: list[tuple[int, int, int]] = []
        parts: list[str] = []
        cursor = 0
        with cast(Any, pymupdf).open(pdf_path) as doc:
            for idx in range(len(doc)):
                txt = str(doc[idx].get_text("text", sort=True) or "").strip()
                if parts:
                    parts.append("\n\n")
                    cursor += 2
                start = cursor
                parts.append(txt)
                cursor += len(txt)
                page_spans.append((idx + 1, start, cursor))

        flat_md = "".join(parts)
        pos = 0
        while pos < len(flat_md):
            end = min(len(flat_md), pos + chunk_size)
            slice_text = flat_md[pos:end]
            spanned = tuple(
                pno for pno, p_start, p_end in page_spans if p_end > pos and p_start < end
            )
            counts = Counter(_WORD_RE.findall(slice_text.lower()))
            chunks.append(
                _NaiveChunk(
                    doc_stem=pdf_path.stem,
                    pages_spanned=spanned,
                    text=slice_text,
                    term_counts=counts,
                )
            )
            if end >= len(flat_md):
                break
            pos += stride

    ingest_ms = (time.perf_counter() - t0) * 1000.0

    query_latencies: list[float] = []
    total_tokens = 0
    r1_hits = 0
    rk_hits = 0
    citation_hits = 0

    for q in queries:
        qs = time.perf_counter()
        q_terms = set(_WORD_RE.findall(q.query.lower()))
        scored = sorted(
            chunks,
            key=lambda c: sum(c.term_counts.get(t, 0) for t in q_terms),
            reverse=True,
        )[:top_k]
        returned_text = "\n\n---\n\n".join(c.text for c in scored)
        toks = estimate_tokens(returned_text)
        query_latencies.append((time.perf_counter() - qs) * 1000.0)
        total_tokens += toks

        fact_norm = _norm_ws(q.required_fact)
        if scored and fact_norm in _norm_ws(scored[0].text):
            r1_hits += 1
            # Cross-page chunk only gives unambiguous page citation if spanning 1 page.
            if scored[0].doc_stem == q.expected_doc_stem and scored[0].pages_spanned == (
                q.expected_page,
            ):
                citation_hits += 1
        if any(fact_norm in _norm_ws(c.text) for c in scored):
            rk_hits += 1

    n = max(1, len(queries))
    mean_toks = total_tokens / n
    reduction = (1.0 - (mean_toks / raw_mean_tokens)) * 100.0 if raw_mean_tokens > 0 else 0.0
    return MethodMetrics(
        method="naive_markdown",
        ingest_ms=ingest_ms,
        mean_query_ms=sum(query_latencies) / n,
        p95_query_ms=_p95(query_latencies),
        mean_tokens_per_query=mean_toks,
        total_query_tokens=total_tokens,
        recall_at_1=r1_hits / n,
        recall_at_k=rk_hits / n,
        page_citation_accuracy=citation_hits / n,
        token_reduction_vs_raw_pct=reduction,
    )


def _eval_folio(
    corpus_dir: Path,
    db_path: Path,
    queries: Sequence[BenchmarkQuery],
    *,
    embedder_kind: str,
    top_k: int,
    raw_mean_tokens: float,
) -> tuple[MethodMetrics, str]:
    embedder = create_embedder(embedder_kind)
    with FolioEngine(db_path=db_path, embedder=embedder) as engine:
        t0 = time.perf_counter()
        engine.ingest([corpus_dir])
        ingest_ms = (time.perf_counter() - t0) * 1000.0

        stem_by_doc_id = {doc.doc_id: Path(doc.file_path).stem for doc in engine.doc_map()}

        query_latencies: list[float] = []
        total_tokens = 0
        r1_hits = 0
        rk_hits = 0
        citation_hits = 0

        for q in queries:
            qs = time.perf_counter()
            search_res = engine.search(q.query, top_k=top_k)
            stubs_json = json.dumps(search_res.to_dict(), separators=(",", ":"))
            toks = estimate_tokens(stubs_json)

            top_passage_text = ""
            if search_res.results:
                top_stub = search_res.results[0]
                passage = engine.read_passage(
                    top_stub.doc_id,
                    chunk_id=top_stub.chunk_id,
                    max_tokens=400,
                )
                top_passage_text = passage.text
                toks += passage.returned_tokens

            query_latencies.append((time.perf_counter() - qs) * 1000.0)
            total_tokens += toks

            fact_norm = _norm_ws(q.required_fact)
            if search_res.results:
                top = search_res.results[0]
                top_stem = stem_by_doc_id.get(top.doc_id, "")
                if fact_norm in _norm_ws(top_passage_text):
                    r1_hits += 1
                    if top_stem == q.expected_doc_stem and top.page == q.expected_page:
                        citation_hits += 1

                found_in_k = False
                for stub in search_res.results:
                    if (
                        stem_by_doc_id.get(stub.doc_id, "") == q.expected_doc_stem
                        and stub.page == q.expected_page
                    ):
                        chunk = engine.storage.get_chunk(stub.chunk_id)
                        if chunk is not None and fact_norm in _norm_ws(chunk.text):
                            found_in_k = True
                            break
                if found_in_k:
                    rk_hits += 1

        n = max(1, len(queries))
        mean_toks = total_tokens / n
        reduction = (1.0 - (mean_toks / raw_mean_tokens)) * 100.0 if raw_mean_tokens > 0 else 0.0
        metrics = MethodMetrics(
            method="folio",
            ingest_ms=ingest_ms,
            mean_query_ms=sum(query_latencies) / n,
            p95_query_ms=_p95(query_latencies),
            mean_tokens_per_query=mean_toks,
            total_query_tokens=total_tokens,
            recall_at_1=r1_hits / n,
            recall_at_k=rk_hits / n,
            page_citation_accuracy=citation_hits / n,
            token_reduction_vs_raw_pct=reduction,
        )
        return (metrics, embedder.model_name)


def run_benchmark(
    *,
    scale: BenchmarkScale = "medium",
    embedder_kind: str = "hash",
    top_k: int = 5,
    context_budget_tokens: int = 8000,
    work_dir: Path | None = None,
) -> BenchmarkReport:
    """Execute the full Raw PDF vs. Naive Markdown vs. Folio comparison benchmark."""
    if scale not in ("small", "medium"):
        raise ValueError(f"Unsupported benchmark scale {scale!r}; expected 'small' or 'medium'.")

    clamped_top_k = max(1, min(top_k, 20))

    def _execute(root: Path) -> BenchmarkReport:
        corpus_dir = root / "corpus"
        db_path = root / ".folio" / "bench.db"
        pdf_paths, queries = build_benchmark_corpus(corpus_dir, scale=scale)

        page_count = 0
        for p in pdf_paths:
            with cast(Any, pymupdf).open(p) as doc:
                page_count += len(doc)

        raw_metrics, raw_corpus_tokens = _eval_raw_pdf(
            pdf_paths,
            queries,
            context_budget_tokens=context_budget_tokens,
        )
        naive_metrics = _eval_naive_markdown(
            pdf_paths,
            queries,
            top_k=clamped_top_k,
            raw_mean_tokens=raw_metrics.mean_tokens_per_query,
        )
        folio_metrics, embedder_name = _eval_folio(
            corpus_dir,
            db_path,
            queries,
            embedder_kind=embedder_kind,
            top_k=clamped_top_k,
            raw_mean_tokens=raw_metrics.mean_tokens_per_query,
        )

        return BenchmarkReport(
            folio_version=__version__,
            generated_at=datetime.now(UTC).isoformat(),
            platform_info=(
                f"{platform.system()} {platform.release()} / Python {platform.python_version()}"
            ),
            scale=scale,
            embedder=embedder_name,
            top_k=clamped_top_k,
            context_budget_tokens=context_budget_tokens,
            doc_count=len(pdf_paths),
            page_count=page_count,
            query_count=len(queries),
            raw_corpus_tokens=raw_corpus_tokens,
            methods=(raw_metrics, naive_metrics, folio_metrics),
        )

    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        return _execute(work_dir)

    with tempfile.TemporaryDirectory(prefix="folio-bench-") as tmp:
        return _execute(Path(tmp))


def query_as_dict(query: BenchmarkQuery) -> dict[str, Any]:
    """Serialize a BenchmarkQuery for diagnostic inspection."""
    return asdict(query)
