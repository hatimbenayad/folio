# Spec 05: Agent Interfaces (CLI, `SKILL.md`, and Lean 5-Tool MCP)

- **Status:** Normative (v0.1.0 MVP)
- **Issue:** #1, #7
- **Last Updated:** 2026-12-31

## 1. Token-Efficiency Strategy

Loading verbose MCP tool definitions into every prompt creates severe upfront **schema tax**, and returning raw PDF pages causes **retrieval bloat**. Folio solves both with a dual-tier interface:

1. **CLI-First + Universal `SKILL.md` (<200 tokens):** Coding agents with shell access (Claude Code, Codex, Antigravity, OpenCode, Cursor) load a tiny `SKILL.md` and run `folio ... --json` commands with near-zero prompt overhead.
2. **Lean 5-Tool MCP Server (`folio mcp`):** For MCP-only clients or structured tool environments, Folio exposes **exactly 5 tools** with terse JSON schemas totaling **~800 tokens or fewer**.

---

## 2. CLI Specification (`folio`)

Built with `typer` + `rich`. Every data-returning command supports `--json` for compact, deterministic machine output, plus global database selectors `--db <path>` and `--global / -g`.

| Command | Arguments & Key Options | Behavior |
| --- | --- | --- |
| `folio init` | `[--db PATH] [--global]` | Initialize `.folio/memory.db` and report DB path & schema version. |
| `folio ingest` | `<paths...> [--deep] [--prune] [--json]` | Ingest PDF files/folders (Tier 1 immediate; optional Tier 2 deep hook). |
| `folio map` | `[doc_id] [--json]` | List indexed documents with page counts, parse tier, and hierarchical TOC outlines. |
| `folio search` | `<query> [--doc ID] [--page N] [--section STR] [--top-k 5] [--json]` | Hybrid FTS5 + `sqlite-vec` RRF search returning **compact stubs only** (`<=120` tok snippets). |
| `folio read` | `<doc_id> [--chunk ID] [--page N] [--page-end N] [--max-tokens 800] [--neighbors 0] [--json]` | Hydrate exact verbatim passage text with hard `max_tokens` cap (`<=4000`). |
| `folio ledger add` | `--doc ID --page N --chunk ID --quote STR --claim STR [--status verified\|uncertain\|conflicting] [--conflicts-with ID] [--topic STR] [--strict] [--json]` | Verify quote against chunk and persist Evidence Ledger claim. |
| `folio ledger list` | `[--doc ID] [--status STATUS] [--topic STR] [--limit 50] [--json]` | Recall persisted claims across sessions. |
| `folio ledger verify` | `[--doc ID] [--json]` | Re-verify stored claims against current chunks and flag stale entries. |
| `folio ledger conflicts` | `[--json]` | List all active contradictory claim pairs with source citations. |
| `folio remove` | `<doc_id> [--json]` | Remove document, pages, chunks, and vectors from index. |
| `folio status` | `[--json]` | Show DB path, document/page/chunk/claim counts, and embedding model. |
| `folio skill` | `[--write PATH]` | Print universal `SKILL.md` (or write it to a target path). |
| `folio mcp` | `[--db PATH] [--global]` | Run the 5-tool MCP server over stdio transport. |

---

## 3. Universal `SKILL.md` Specification (<200 Tokens)

Packaged at repository root `SKILL.md` and inside `folio/skill.py`. MUST stay strictly under **200 tokens** (verified in automated tests via both `estimate_tokens` and whitespace word count).

Canonical content:

```markdown
---
name: folio-pdf-memory
description: Local-first PDF memory & verifiable citations via folio CLI.
---

# Folio PDF Memory

Use `folio` CLI (`--json`) for offline PDF search and persistent verified claims. Follow progressive disclosure:

1. **Ingest:** `folio ingest <pdf-or-dir> --json`
2. **Map corpus/TOC:** `folio map [doc_id] --json`
3. **Search (compact stubs):** `folio search "<query>" [--doc ID] [--top-k 5] --json`
4. **Read verbatim (bounded):** `folio read <doc_id> --chunk <chunk_id> --max-tokens 800 --json` (or `--page N`)
5. **Evidence Ledger (cross-session memory):**
   - Recall: `folio ledger list [--topic STR] --json`
   - Record verified claim: `folio ledger add --doc ID --page N --chunk CID --quote "<exact>" --claim "<summary>" --json`
   - Record conflict: add `--conflicts-with <claim_id>`
   - Audit: `folio ledger verify --json`

Always cite `doc_id`, `page`, and `chunk_id`. Never guess quotes—copy verbatim from `folio read`.
```

Estimated size: ~175 words / ~190 tokens (tested strictly `< 200` tokens). We will tune phrasing cleanly in Issue #7 so `ceil(len(content) / 4) < 200`!

---

## 4. Lean 5-Tool MCP Server Specification (`folio mcp`)

Transport: `stdio` via the official Python `mcp` SDK (`FastMCP` / `Server`).
**Hard Limits:**
- Tool count: **exactly 5 tools** (never > 5).
- Combined JSON schema budget across all 5 tool definitions (`name` + `description` + `inputSchema`): **<= 850 tokens** (target ~600–800 tokens, tested in pytest).
- Every tool returns compact JSON text (`separators=(",", ":")` or minimal keys) with bounded output sizes.

### Tool Definitions

1. **`ingest`**
   - Description: `"Ingest PDF files or folders (Tier 1 instant; optional deep parse)."`
   - Schema:
     - `paths: list[str]` (required) — PDF file or directory paths
     - `deep: bool = False` — run Tier 2 deep parse if installed
     - `prune: bool = False` — remove deleted files under ingested folders
2. **`doc_map`**
   - Description: `"List indexed PDFs, metadata, and hierarchical TOC outlines."`
   - Schema:
     - `doc_id: str | None = None` — optional filter for one document
3. **`search`**
   - Description: `"Hybrid FTS5 + vector search returning compact stubs only (<=120 tok snippets)."`
   - Schema:
     - `query: str` (required)
     - `doc_id: str | None = None`
     - `page: int | None = None`
     - `section: str | None = None`
     - `top_k: int = 5` (clamped `1..20`)
4. **`read_passage`**
   - Description: `"Read exact verbatim page or chunk text with a hard max_tokens cap."`
   - Schema:
     - `doc_id: str` (required)
     - `chunk_id: str | None = None`
     - `page: int | None = None`
     - `page_end: int | None = None`
     - `max_tokens: int = 800` (clamped `1..4000`)
5. **`ledger`**
   - Description: `"Read, write, verify, or list conflicts in the persistent Evidence Ledger."`
   - Schema:
     - `action: Literal["list", "add", "verify", "conflicts"] = "list"`
     - `doc_id: str | None = None`
     - `page_number: int | None = None`
     - `chunk_id: str | None = None`
     - `verbatim_quote: str | None = None`
     - `claim_text: str | None = None`
     - `status: Literal["verified", "uncertain", "conflicting"] = "verified"`
     - `conflicts_with_claim_id: str | None = None`
     - `topic: str | None = None`
     - `limit: int = 50` (clamped `1..200`)
