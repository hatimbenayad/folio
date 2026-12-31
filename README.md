# Folio

**100% free, local-first, verifiable PDF memory and retrieval engine for AI agents** (Claude Code, Codex, Antigravity, OpenCode, Cursor).

Folio turns folders of PDFs into a single portable SQLite memory file (`.folio/memory.db`) with **FTS5 BM25 + `sqlite-vec` hybrid search**, **exact 1-based page citations**, **hard token caps**, and a **verifiable cross-session Evidence Ledger**—with zero Docker, zero external servers, and zero paid APIs.

---

## Why Folio?

- **Zero Paid APIs & Zero Infrastructure:** Runs 100% offline on consumer laptops (Windows, macOS, Linux). Everything lives inside one `.folio/memory.db` file.
- **Two-Speed Ingestion:**
  - **Tier 1 (Instant, Default):** `PyMuPDF` extracts text, 1-based page anchors, and hierarchical TOC outlines in seconds—**never running OCR by default** on PDFs with embedded text.
  - **Tier 2 (Deep Upgrade, Optional `[deep]`):** `Docling` upgrades scanned/tabular/equation pages on-demand (`folio ingest --deep`, `folio upgrade`) or in the background (concurrent SQLite WAL) with automatic CUDA/MPS -> CPU fallback.
- **Zero Schema Tax & Retrieval Bloat:**
  - **CLI-first + Tiny `SKILL.md` (<200 tokens):** Coding agents with shell access pay almost zero upfront prompt tax.
  - **Lean 5-tool MCP Server (`folio mcp`):** Only 5 tools (`ingest`, `doc_map`, `search`, `read_passage`, `ledger`) totaling ~575 schema tokens.
  - **Bounded Progressive Disclosure:** `search` returns compact stubs (`<=120` tokens/snippet); `read_passage` enforces a hard `max_tokens` ceiling.
- **Verifiable Cross-Session Evidence Ledger:** Persists claims outside the LLM context window linked to `(doc_id, page_number, chunk_id, verbatim_quote, status, conflicts_with_claim_id)`. Quotes are programmatically checked against immutable raw passages—unverified claims can never overwrite source text or be recorded as `verified`.

---

## Architecture

```mermaid
flowchart LR
    PDF["PDF Corpus"] --> T1["Tier 1: PyMuPDF (Instant, No Default OCR)"]
    T1 --> DB[("Single-File SQLite\n.folio/memory.db")]
    T1 --> EMB["Local ONNX Embedder\n(FastEmbed bge-small-en-v1.5)"] --> DB

    subgraph DBContents["Inside .folio/memory.db"]
        REL["documents & pages (Immutable Raw Text)"]
        CHK["chunks (Page-Anchored)"]
        FTS["chunks_fts (FTS5 BM25)"]
        VEC["chunks_vec (sqlite-vec Cosine)"]
        LED["evidence_ledger (Verified Claims & Conflicts)"]
    end

    DB --> RET["Hybrid RRF Retrieval + Hard max_tokens Cap"]
    DB --> VER["Verbatim Quote Verifier & Conflict Tracker"]

    RET --> CLI["folio CLI + SKILL.md (<200 tok)"]
    VER --> CLI
    RET --> MCP["folio mcp (5 Tools, ~575 Schema Tok)"]
    VER --> MCP
```

---

## Installation

Requires Python 3.11+.

### Recommended: `uv tool install`

```bash
uv tool install git+https://github.com/hatimbenayad/folio.git
# With optional Tier 2 Docling deep parsing (tables, equations, scanned OCR):
uv tool install "folio-pdf[deep] @ git+https://github.com/hatimbenayad/folio.git"
```

### Alternative: `pipx` or `pip`

```bash
pipx install git+https://github.com/hatimbenayad/folio.git
# or inside a virtualenv
pip install git+https://github.com/hatimbenayad/folio.git
```

### Development Install (from source)

```bash
git clone https://github.com/hatimbenayad/folio.git
cd folio
uv sync --group dev
uv run folio version
```

> **Air-gapped / zero-download mode:** Set `FOLIO_EMBEDDER=hash` to use Folio's built-in deterministic local hash embedder without downloading the ~33 MB ONNX `BAAI/bge-small-en-v1.5` weights.

---

## 60-Second Quickstart

```bash
# 1. Initialize project-local memory (.folio/memory.db)
folio init

# 2. Ingest one or more PDFs or folders (Tier 1 instant + SHA-256 deduplication)
folio ingest ./papers/ --json

# 3. Inspect corpus map & hierarchical TOC outlines
folio map --json

# 4. Hybrid FTS5 + vector search (returns compact <=120-token stubs only)
folio search "p99 retrieval latency" --top-k 5 --json

# 5. Hydrate exact verbatim text with a hard token cap
folio read <doc_id> --chunk <chunk_id> --max-tokens 800 --json
# Or read a page range:
folio read <doc_id> --page 4 --page-end 5 --max-tokens 1200 --json

# 6. Persist verified claims & track contradictions across sessions
folio ledger add \
  --doc <doc_id> \
  --page 4 \
  --chunk <chunk_id> \
  --quote "Maximum p99 retrieval latency is 42 milliseconds on consumer CPU." \
  --claim "Spec guarantees <= 42 ms p99 retrieval latency on CPU." \
  --topic latency \
  --json

# Link a contradicting claim from another document
folio ledger add \
  --doc <other_doc_id> \
  --page 1 \
  --chunk <other_chunk_id> \
  --quote "Measured p99 retrieval latency at 88 milliseconds under load." \
  --claim "Independent audit measured 88 ms p99 latency under load." \
  --conflicts-with <first_claim_id> \
  --topic latency \
  --json

# Audit claims across sessions (flags stale claims if PDFs changed)
folio ledger conflicts --json
folio ledger verify --json
```

---

## CLI Command Reference

Global database selectors (available on every command):
- `--db <path>` — explicit SQLite database path (overrides `FOLIO_DB` env var)
- `--global` / `-g` — use shared `~/.folio/memory.db`
- `--json` — emit compact, deterministic UTF-8 JSON for AI agents

| Command | Purpose |
| --- | --- |
| `folio init` | Initialize `.folio/memory.db` |
| `folio ingest <paths...> [--deep] [--force-deep] [--prune]` | Ingest PDFs/folders with SHA-256 deduplication and optional Tier 2 upgrade |
| `folio upgrade [doc_id] [--force] [--device auto\|cuda\|mps\|cpu]` | Upgrade flagged/scanned/tabular pages using Tier 2 Docling deep parsing |
| `folio map [doc_id]` | List indexed documents, metadata, and TOC outlines |
| `folio search <query> [--doc ID] [--page N] [--section STR] [--top-k 5]` | Hybrid FTS5 + `sqlite-vec` RRF search (compact stubs only) |
| `folio read <doc_id> [--chunk ID] [--page N] [--page-end N] [--max-tokens 800] [--neighbors 0]` | Read exact verbatim text within hard `max_tokens` cap |
| `folio ledger add\|list\|verify\|conflicts` | Record verified claims, recall cross-session memory, and audit conflicts |
| `folio bench [--scale small\|medium] [--embedder fastembed\|hash]` | Run reproducible Raw PDF vs. Naive Markdown vs. Folio benchmark suite |
| `folio remove <doc_id>` | Remove a document, pages, chunks, FTS5 entries, and vectors |
| `folio status` | Show DB path, counts, schema version, and embedding model |
| `folio skill [--write PATH]` | Print or export the <200-token universal `SKILL.md` |
| `folio mcp` | Run the lean 5-tool MCP server over `stdio` |

---

## AI Agent Integration

### Option A (Recommended): CLI + Universal `SKILL.md` (<200 Tokens)

For terminal-capable coding agents, export Folio's tiny `SKILL.md` (184 tokens) into your agent's skills directory—zero MCP schema tax:

```bash
# Claude Code / Antigravity / Codex / OpenCode / Cursor
folio skill --write .agents/skills/folio-pdf-memory/SKILL.md
# or copy the repo root SKILL.md directly
```

### Option B: Lean 5-Tool MCP Server (`folio mcp`)

For MCP clients, add `folio mcp` over `stdio`. It exposes **exactly 5 tools** (`ingest`, `doc_map`, `search`, `read_passage`, `ledger`) totaling ~575 schema tokens.

#### Claude Code

```bash
claude mcp add folio -- folio mcp
```

#### Cursor (`.cursor/mcp.json`) / Antigravity / OpenCode

```json
{
  "mcpServers": {
    "folio": {
      "command": "folio",
      "args": ["mcp"]
    }
  }
}
```

#### Codex CLI (`~/.codex/config.toml`)

```toml
[mcp_servers.folio]
command = "folio"
args = ["mcp"]
```

> Pass `["mcp", "--global"]` or `["mcp", "--db", "/path/to/memory.db"]` in `args` to pin a specific database file.

---

## Specifications & Documentation

Folio is built using **AI-DLC + Specification-Driven Development (SDD)**. Every core invariant is formally specified under [`docs/specs/`](docs/specs/):

- [00-architecture.md](docs/specs/00-architecture.md) — system boundaries, constraints, path resolution, module map
- [01-storage-schema.md](docs/specs/01-storage-schema.md) — SQLite DDL, FTS5 sync triggers, `sqlite-vec` tables, deduplication
- [02-ingestion-pipeline.md](docs/specs/02-ingestion-pipeline.md) — Tier 1 PyMuPDF vs. Tier 2 Docling routing, page-anchored chunking
- [03-hybrid-retrieval.md](docs/specs/03-hybrid-retrieval.md) — RRF scoring formula, local embeddings, stub schema, token budgets
- [04-evidence-ledger.md](docs/specs/04-evidence-ledger.md) — verbatim quote verification, conflict tracking, staleness audits
- [05-agent-interface.md](docs/specs/05-agent-interface.md) — CLI contract, `<200`-token `SKILL.md`, 5-tool MCP schemas

---

## Benchmarks (Reproducible)

Run the built-in offline benchmark suite with a single command:

```bash
folio bench --scale medium --embedder fastembed --markdown-out benchmark.md --json-out benchmark.json
```

Measured on **6 multi-domain PDFs (36 pages, 14,383 tokens, 18 ground-truth queries)** using local ONNX `BAAI/bge-small-en-v1.5` on Windows 11 CPU (8,000-token raw context budget):

| Method | Ingest (ms) | Mean Query (ms) | p95 Query (ms) | Mean Tok / Query | Token Reduction vs Raw | Recall@1 | Recall@5 | Exact Page Citation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **raw_pdf** | 185.8 | 0.73 | 0.79 | 7,998.0 | 0.0% | 44.4% | 44.4% | 0.0% |
| **naive_markdown** | 185.6 | 0.06 | 0.11 | 1,985.7 | 75.2% | 94.4% | 100.0% | 16.7% |
| **folio** | 12,087.0\* | **9.33** | **11.51** | **993.1** | **87.6%** | **100.0%** | **100.0%** | **100.0%** |

\*Includes one-time cold ONNX model session initialization + embedding all 36 pages on CPU; incremental re-runs skip unchanged files via SHA-256 in milliseconds.

---

## Releases

- **`v0.1.0` — MVP:** Single-file SQLite WAL + FTS5 + `sqlite-vec`, Tier 1 `PyMuPDF` ingestion, local ONNX `FastEmbed` embeddings, hybrid RRF search, bounded `read_passage`, verifiable Evidence Ledger, CLI, `<200`-token `SKILL.md`, and lean 5-tool MCP server.
- **`v1.0.0` — Deep Intelligence & Benchmarks:** Tier 2 `Docling` deep ingestion (`folio-pdf[deep]`) for dense tables, equations, and OCR-only scanned pages (on-demand + concurrent WAL background upgrades with CUDA/MPS -> CPU fallback) and the reproducible `folio bench` benchmark suite.

---

## License

MIT License — see [LICENSE](LICENSE).
