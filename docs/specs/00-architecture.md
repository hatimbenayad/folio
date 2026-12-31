# Spec 00: System Architecture & Boundaries

- **Status:** Normative (v0.1.0 MVP + v1.0.0 Forward Design)
- **Issue:** #1
- **Last Updated:** 2026-12-31

## 1. Mission & Non-Negotiable Engineering Constraints

**Folio** is a 100% local-first, verifiable PDF memory and retrieval engine purpose-built for AI coding agents (Claude Code, Codex, Antigravity, OpenCode, Cursor).

Every architectural decision MUST uphold five non-negotiable constraints:

1. **100% Local-First & Zero Paid APIs:**
   - Runs completely offline on consumer hardware (Windows with optional CUDA/GPU acceleration, macOS, Linux).
   - Zero external database servers, zero Docker containers, zero cloud vector stores, zero LLM token burn during ingestion.
2. **Single-File Portable SQLite Engine:**
   - One `.folio/memory.db` file per project (plus optional `--global` mode at `~/.folio/memory.db` or explicit `--db <path>`).
   - Combines relational metadata, full-text keyword search (**FTS5** / BM25), dense local vector search (**`sqlite-vec`**), and persistent cross-session **Evidence Ledger** inside a single atomic file.
3. **Two-Speed Ingestion Pipeline:**
   - **Tier 1 (Instant, Default):** `PyMuPDF` (`fitz`) extracts text, 1-based page anchors, hierarchical TOC/outlines, and layout heuristics in seconds. **Never runs OCR by default** on pages with an embedded text layer.
   - **Tier 2 (Deep Upgrade, On-Demand / Background, `folio[deep]`):** `Docling` upgrades flagged pages (scanned OCR-only pages, dense tables, multi-column layouts, equations) into structured Markdown without blocking initial usage, falling back cleanly to CPU when no GPU is present.
4. **Strict Token-Efficiency (Progressive Disclosure):**
   - Primary interface is a fast CLI (`folio`) paired with a universal `SKILL.md` (**<200 tokens**) to avoid prompt schema bloat.
   - Secondary interface is a lean stdio MCP server (`folio mcp`) exposing **at most 5 tools** (~800 tokens total across all schemas).
   - No search or hydration call may return unbounded raw text: `search` returns compact stubs (`<=120` tokens/snippet) and `read_passage` enforces a hard `max_tokens` cap.
5. **Verifiable Evidence Ledger & Source Immutability:**
   - Raw extracted text in `pages` and `chunks` is immutable ground truth (replaced only by re-ingesting the underlying PDF or upgrading parse tier).
   - Unverified summaries MUST NEVER overwrite raw passages.
   - Every ledger claim links to `(doc_id, page_number, chunk_id, verbatim_quote, status, conflicts_with_claim_id)` and is programmatically checked against stored source text.

---

## 2. System Component & Data Flow Diagram

```mermaid
flowchart LR
    subgraph Corpus["Local PDF Corpus"]
        PDF["PDF Files / Folders"]
    end

    subgraph Ingest["Two-Speed Ingestion"]
        T1["Tier 1: PyMuPDF (Instant, No Default OCR)"]
        T2["Tier 2: Docling [deep] (Tables / Equations / OCR)"]
        EMB["Local ONNX Embedder (FastEmbed / Hash Fallback)"]
    end

    subgraph DB["Single-File SQLite (.folio/memory.db)"]
        REL["documents & pages (Immutable Source Text)"]
        CHK["chunks (Page-Anchored)"]
        FTS["chunks_fts (FTS5 BM25)"]
        VEC["chunks_vec (sqlite-vec Cosine)"]
        LED["evidence_ledger (Cross-Session Claims)"]
    end

    subgraph Services["Core Engine Services"]
        RET["Hybrid Retrieval (RRF Fusion + Token Caps)"]
        VER["Ledger Verifier (Exact Quote & Conflict Tracking)"]
    end

    subgraph Agents["AI Agent Interfaces"]
        CLI["CLI (folio) + SKILL.md (<200 tok)"]
        MCP["Lean 5-Tool MCP Server (folio mcp)"]
    end

    PDF --> T1
    T1 -->|"Flag scanned/complex"| T2
    T1 --> REL
    T1 --> CHK
    T2 -.->|"Upgrade parse_tier=2"| CHK
    CHK -->|"FTS5 Triggers"| FTS
    CHK --> EMB --> VEC

    FTS --> RET
    VEC --> RET
    REL --> RET
    CHK --> VER
    VER <--> LED

    RET --> CLI
    RET --> MCP
    VER --> CLI
    VER --> MCP
```

---

## 3. Database Path Resolution

Folio resolves the active SQLite database path in deterministic precedence order:

1. Explicit CLI flag `--db <path>` or function argument `db_path`.
2. Environment variable `FOLIO_DB`.
3. CLI flag `--global` / `-g` -> `<user_home>/.folio/memory.db`.
4. Nearest ancestor directory containing `.folio/memory.db` starting from current working directory (up to filesystem root).
5. Default project path `<cwd>/.folio/memory.db` (parent directory `.folio/` created automatically on write/init).

---

## 4. Package Layout (`src/folio/`)

| Module | Responsibility | Spec Reference |
| --- | --- | --- |
| `folio/config.py` | DB path resolution, constants, environment overrides | Spec 00, 03 |
| `folio/models.py` | Frozen dataclasses / TypedDicts for documents, chunks, stubs, passages, claims | Spec 01–05 |
| `folio/tokens.py` | Deterministic zero-download token estimation and word-boundary truncation | Spec 03 |
| `folio/storage.py` | SQLite connection lifecycle, pragmas, `sqlite-vec` loading, migrations, CRUD | Spec 01 |
| `folio/ingest.py` | Tier 1 PyMuPDF extractor, TOC resolver, embedded-text detector, page-anchored chunker, Tier 2 hook | Spec 02 |
| `folio/embeddings.py` | `EmbeddingProvider` protocol, `FastEmbedProvider` (ONNX), `HashEmbedder` (offline test/air-gapped) | Spec 03 |
| `folio/retrieval.py` | Hybrid FTS5 + `sqlite-vec` search, RRF fusion, metadata filters, stub formatting, bounded `read_passage` | Spec 03 |
| `folio/ledger.py` | Evidence Ledger recording, verbatim quote verification, conflict linking, re-verification audit | Spec 04 |
| `folio/skill.py` | Packaged universal `SKILL.md` accessor & validator (<200 tokens) | Spec 05 |
| `folio/cli.py` | `typer` + `rich` CLI entry point (`folio`) with `--json` output mode | Spec 05 |
| `folio/mcp_server.py` | Official `mcp` SDK stdio server exposing exactly 5 lean tools (`folio mcp`) | Spec 05 |
| `folio/engine.py` | High-level `FolioEngine` facade coordinating storage, ingestion, retrieval, and ledger | Spec 00–05 |

---

## 5. Cross-Platform & Operational Guarantees

- **Filesystem paths:** Always manipulated via `pathlib.Path`. Stored `file_path` values use resolved canonical absolute paths serialized via `.as_posix()` on all platforms (preserving Windows drive letters such as `C:/...` cleanly without backslash escaping bugs).
- **Encoding:** All file I/O, JSON serialization, CLI stdout/stderr, and SQLite text use UTF-8 (`errors="replace"` only when sanitizing malformed PDF streams).
- **Concurrency:** SQLite WAL mode with `busy_timeout = 5000` allows concurrent read sessions (e.g., multiple agents querying the same `.folio/memory.db`) without `database is locked` errors.
- **Zero Side Effects on Read:** `doc_map`, `search`, `read_passage`, and `ledger list/conflicts` never modify source documents or extracted text.
