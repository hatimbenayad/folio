# Spec 02: Two-Speed PDF Ingestion Pipeline

- **Status:** Normative (Tier 1 in v0.1.0 MVP; Tier 2 contract finalized for Issue #9)
- **Issue:** #1, #4, #9
- **Last Updated:** 2026-12-31

## 1. Design Goal

PDF ingestion must feel instantaneous on consumer laptops without sacrificing structural fidelity on hard documents. Folio separates ingestion into two speeds:

- **Tier 1 (Instant, Default — `PyMuPDF` / `fitz`):** Processes standard PDFs in milliseconds per page so the corpus is immediately searchable. **MUST NEVER invoke OCR by default** when an embedded text layer is present.
- **Tier 2 (Deep Upgrade, On-Demand / Background — `Docling`, `folio[deep]`):** Upgrades flagged pages (scanned/OCR-only pages, dense multi-column layouts, complex tables, LaTeX equations) into structured Markdown + table chunks without blocking initial Tier 1 queries.

---

## 2. Input Resolution & File Discovery

`ingest(paths, deep=False, prune=False)`:

- Accepts one or more file or directory paths.
- Directories are traversed recursively for files matching `*.pdf` (case-insensitive extension check `.lower() == ".pdf"`).
- Resolved canonical paths are deduplicated and sorted lexicographically for deterministic execution order.
- Unreadable, missing, or corrupt PDFs produce per-file error records in the `IngestReport` without crashing batch ingestion of valid PDFs.
- Compute streaming `sha256` (64 KiB buffer) before opening with `PyMuPDF` so unchanged/duplicate files short-circuit in microseconds.

---

## 3. Tier 1 Extraction Rules (`PyMuPDF`)

For each new or modified PDF:

1. **Metadata Extraction:**
   - `title`: PDF metadata `"title"` stripped; fallback to filename stem.
   - `author`: PDF metadata `"author"` stripped; fallback `""`.
   - `page_count`: `len(doc)`.
2. **Hierarchical TOC / Outline Extraction:**
   - Call `doc.get_toc(simple=True)` returning `[level, title, page_number]`.
   - Normalize entries to `{"level": int, "title": str, "page": int}` filtering invalid `page < 1` or `page > page_count`.
   - Store JSON array in `documents.toc_json`.
   - **Page-to-Section Mapping:** Walk pages `1..page_count` while maintaining an active heading stack ordered by `level`. For page `p`, push all TOC entries with `entry.page <= p` (popping stack entries with `stack_level >= entry.level`). Format active breadcrumb as `" > ".join(titles)` (empty string `""` if no TOC exists).
3. **Per-Page Text Extraction & Embedded-Text Detection:**
   - Page numbers are strictly **1-based** (`1..page_count`).
   - Extract text deterministically with `page.get_text("text", sort=True)`. Normalize `\r\n` and `\r` to `\n`.
   - Compute `non_ws_chars = len("".join(raw_text.split()))`.
   - **Embedded text detection:**
     - `MIN_EMBEDDED_CHARS = 20`
     - `has_embedded_text = 1` if `non_ws_chars >= MIN_EMBEDDED_CHARS` else `0`.
   - **Deep-parse flagging heuristic (`needs_deep_parse`):**
     - Set `needs_deep_parse = 1` if ANY of:
       1. `has_embedded_text == 0` (likely scanned/image-only page), OR
       2. Page contains `>= 1` large embedded image covering >40% of page area AND `non_ws_chars < 150`, OR
       3. Dense tabular/columnar heuristic: `>= 12` lines where `>= 60%` of non-empty lines contain multiple 3+ space internal column gaps (`re.search(r"\S {3,}\S", line)`).
     - Otherwise `needs_deep_parse = 0`.
   - **Strict Rule:** Tier 1 NEVER runs OCR or calls `Docling`.

---

## 4. Deterministic Page-Anchored Chunking

### Page-Number Invariant
> **Every chunk MUST belong to exactly one 1-based page (`page_number`). Chunks NEVER cross page boundaries.**

This guarantees 100% deterministic page citations without heuristic post-hoc attribution.

### Chunking Parameters
- `TARGET_CHUNK_TOKENS = 350` (~1,400 chars)
- `MAX_CHUNK_TOKENS = 450` (~1,800 chars)
- `OVERLAP_TOKENS = 40` (~160 chars)

### Algorithm (Per Page `raw_text`)
1. If `raw_text.strip()` is empty, emit `0` chunks for that page (the `pages` row is still stored with `has_embedded_text = 0`).
2. Split `raw_text` into atomic spans preserving exact `(start, end)` character offsets into `raw_text`:
   - First split on blank lines (`\n\s*\n+`).
   - Any paragraph exceeding `MAX_CHUNK_TOKENS` is further split on single newlines (`\n`), then sentence boundaries (`(?<=[.!?])\s+`), and finally whitespace boundaries so no single span exceeds `MAX_CHUNK_TOKENS`.
3. Greedily pack consecutive spans into a chunk until adding the next span would exceed `TARGET_CHUNK_TOKENS` (never exceeding `MAX_CHUNK_TOKENS`).
4. When starting the next chunk on the same page, optionally step back from the previous chunk's end by up to `OVERLAP_TOKENS` along span/word boundaries while staying strictly inside `[0, len(raw_text)]` and advancing `char_start` strictly forward (`next_start > prev_start`) to prevent infinite loops.
5. Trim leading/trailing whitespace from each chunk slice while adjusting `char_start` and `char_end` so `raw_text[char_start:char_end] == chunk.text` ALWAYS holds!
6. Assign:
   - `chunk_index = 0, 1, 2, ...`
   - `chunk_id = f"{doc_id}:p{page_number}:c{chunk_index}"`
   - `section_path` = page's active TOC section breadcrumb
   - `token_count = estimate_tokens(chunk.text)`
   - `chunk_type = "text"`
   - `parse_tier = 1`
   - `content_hash = sha256(chunk.text.encode("utf-8")).hexdigest()`

---

## 5. Tier 2 Deep Ingestion Contract (`Docling`, Issue #9)

Tier 2 is provided by `folio.deep_ingest` behind the optional `[deep]` dependency group (`pip install 'folio-pdf[deep]'`).

### Hardware Routing (`detect_accelerator`)
- Respects `FOLIO_DEVICE` (`cuda` | `mps` | `cpu` | `auto`).
- Otherwise probes `torch.cuda.is_available()` -> `"cuda"`, then `torch.backends.mps.is_available()` -> `"mps"`, and gracefully falls back to `"cpu"` when no GPU or PyTorch runtime is present.

### On-Demand & Background Modes
1. **On-Demand (`folio ingest <path> --deep` or `folio upgrade [doc_id]`):**
   - Tier 1 runs first for any new/modified PDFs so the corpus is immediately queryable.
   - If `docling` is not installed (default MVP install): completes Tier 1 without crashing and returns `deep_status = "unavailable (install optional extra: pip install 'folio-pdf[deep]')"`.
   - Targets pages flagged `needs_deep_parse = 1` (or all pages when `force_deep=True`), including already-ingested Tier 1 documents that still have flagged pages.
2. **Background Mode (`FolioEngine.upgrade_deep_background`):**
   - Runs Tier 2 in a worker thread with its own SQLite WAL connection so concurrent Tier 1 searches and reads never block while Docling processes complex pages.
3. **Structured Chunking & Atomic Replacement (`upgrade_pages_tier2`):**
   - Preserves strict 1-based `page_number` anchors and exact `pages.raw_text[char_start:char_end] == chunk.text` offsets.
   - Emits coherent `chunk_type = 'table'` (Markdown tables) and `chunk_type = 'equation'` blocks without shredding rows mid-table, while prose blocks follow deterministic page-anchored chunking with `parse_tier = 2`.
   - Atomically replaces chunks, FTS5 rows, and `sqlite-vec` vectors ONLY for upgraded pages while leaving untouched pages and `evidence_ledger` intact (`folio ledger verify` audits any changed quotes cleanly).

---

## 6. Update & Delete Lifecycle

- **Modified file (same `file_path`, changed `sha256`):**
  - Re-extract Tier 1, delete previous `chunks_vec`, `chunks`, and `pages` for `doc_id`, insert updated rows, update `documents.content_hash` and `updated_at` in a single SQLite transaction.
  - Preserve `evidence_ledger` rows so users can run `folio ledger verify` to identify any claims invalidated by the PDF revision.
- **Prune (`prune=True` on directory ingest):**
  - Any stored `documents` row whose `file_path` lies under the ingested directory root and no longer exists on disk is removed via `remove_document(doc_id)`.
- **Explicit removal (`remove(doc_id)`):**
  - Deletes `chunks_vec`, `chunks` (trigger cleans `chunks_fts`), `pages`, and `documents` atomically.
