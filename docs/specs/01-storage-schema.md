# Spec 01: Single-File SQLite Storage Schema

- **Status:** Normative (v0.1.0 MVP)
- **Issue:** #1, #3
- **Last Updated:** 2026-12-31

## 1. Connection & Pragma Policy

Every SQLite connection opened by `folio.storage.FolioStorage` MUST execute the following setup immediately upon opening:

1. Enable extension loading, invoke `sqlite_vec.load(conn)`, and immediately disable extension loading (`conn.enable_load_extension(False)`).
2. Configure `conn.row_factory = sqlite3.Row`.
3. Apply required pragmas:
   ```sql
   PRAGMA journal_mode = WAL;
   PRAGMA foreign_keys = ON;
   PRAGMA busy_timeout = 5000;
   PRAGMA synchronous = NORMAL;
   ```

If `sqlite-vec` fails to load on the host platform, raise a typed `StorageExtensionError` with actionable platform diagnostics.

---

## 2. Deterministic Identifiers

- **`doc_id`**: Derived from the canonical `file_path` (POSIX-normalized resolved path) so updating a PDF in place retains a stable document identifier:
  - `stem_slug`: lowercase ASCII `[a-z0-9-]` derived from filename stem, collapsed hyphens, truncated to 32 chars (fallback `"doc"`).
  - `path_hash`: first 6 lowercase hex chars of `sha256(canonical_file_path.encode("utf-8"))`.
  - Format: `f"{stem_slug}-{path_hash}"` (e.g., `attention-is-all-you-need-4f9c2a`).
- **`chunk_id`**: Deterministic per document, page, and chunk order:
  - Format: `f"{doc_id}:p{page_number}:c{chunk_index}"` (1-based `page_number`, 0-based `chunk_index` within page).
- **`claim_id`**: Unique identifier `f"clm_{uuid4().hex[:12]}"`.

---

## 3. Exact SQLite DDL (Migration v1)

Default embedding dimension is `384` (`BAAI/bge-small-en-v1.5`), parameterized during initial database creation and recorded in `meta`.

```sql
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    file_path TEXT NOT NULL UNIQUE,
    content_hash TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL DEFAULT '',
    author TEXT NOT NULL DEFAULT '',
    page_count INTEGER NOT NULL CHECK (page_count >= 0),
    toc_json TEXT NOT NULL DEFAULT '[]',
    parse_tier INTEGER NOT NULL DEFAULT 1 CHECK (parse_tier IN (1, 2)),
    file_size_bytes INTEGER NOT NULL CHECK (file_size_bytes >= 0),
    file_mtime REAL NOT NULL,
    indexed_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pages (
    page_id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL CHECK (page_number >= 1),
    raw_text TEXT NOT NULL,
    char_count INTEGER NOT NULL CHECK (char_count >= 0),
    has_embedded_text INTEGER NOT NULL DEFAULT 1 CHECK (has_embedded_text IN (0, 1)),
    needs_deep_parse INTEGER NOT NULL DEFAULT 0 CHECK (needs_deep_parse IN (0, 1)),
    parse_tier INTEGER NOT NULL DEFAULT 1 CHECK (parse_tier IN (1, 2)),
    section_path TEXT NOT NULL DEFAULT '',
    UNIQUE(doc_id, page_number)
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_rowid INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_id TEXT NOT NULL UNIQUE,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL CHECK (page_number >= 1),
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    section_path TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,
    char_start INTEGER NOT NULL CHECK (char_start >= 0),
    char_end INTEGER NOT NULL CHECK (char_end >= char_start),
    token_count INTEGER NOT NULL CHECK (token_count >= 0),
    chunk_type TEXT NOT NULL DEFAULT 'text' CHECK (chunk_type IN ('text', 'table', 'equation', 'heading')),
    parse_tier INTEGER NOT NULL DEFAULT 1 CHECK (parse_tier IN (1, 2)),
    content_hash TEXT NOT NULL,
    UNIQUE(doc_id, page_number, chunk_index)
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text,
    section_path,
    doc_id UNINDEXED,
    chunk_id UNINDEXED,
    content='chunks',
    content_rowid='chunk_rowid',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text, section_path, doc_id, chunk_id)
    VALUES (new.chunk_rowid, new.text, new.section_path, new.doc_id, new.chunk_id);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text, section_path, doc_id, chunk_id)
    VALUES ('delete', old.chunk_rowid, old.text, old.section_path, old.doc_id, old.chunk_id);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text, section_path, doc_id, chunk_id)
    VALUES ('delete', old.chunk_rowid, old.text, old.section_path, old.doc_id, old.chunk_id);
    INSERT INTO chunks_fts(rowid, text, section_path, doc_id, chunk_id)
    VALUES (new.chunk_rowid, new.text, new.section_path, new.doc_id, new.chunk_id);
END;

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
    chunk_rowid INTEGER PRIMARY KEY,
    embedding float[384] distance_metric=cosine
);

CREATE TABLE IF NOT EXISTS evidence_ledger (
    claim_id TEXT PRIMARY KEY,
    claim_text TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    page_number INTEGER NOT NULL CHECK (page_number >= 1),
    chunk_id TEXT NOT NULL,
    verbatim_quote TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('verified', 'uncertain', 'conflicting')),
    conflicts_with_claim_id TEXT REFERENCES evidence_ledger(claim_id) ON DELETE SET NULL,
    topic TEXT NOT NULL DEFAULT '',
    verification_note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    verified_at TEXT
);
```

### Indexes

```sql
CREATE INDEX IF NOT EXISTS idx_pages_doc_page ON pages(doc_id, page_number);
CREATE INDEX IF NOT EXISTS idx_pages_needs_deep ON pages(needs_deep_parse) WHERE needs_deep_parse = 1;
CREATE INDEX IF NOT EXISTS idx_chunks_doc_page ON chunks(doc_id, page_number, chunk_index);
CREATE INDEX IF NOT EXISTS idx_chunks_section ON chunks(doc_id, section_path);
CREATE INDEX IF NOT EXISTS idx_ledger_doc ON evidence_ledger(doc_id);
CREATE INDEX IF NOT EXISTS idx_ledger_status ON evidence_ledger(status);
CREATE INDEX IF NOT EXISTS idx_ledger_chunk ON evidence_ledger(chunk_id);
CREATE INDEX IF NOT EXISTS idx_ledger_topic ON evidence_ledger(topic);
```

---

## 4. Vector Synchronization & Transactional Deletion

Because SQLite virtual tables (`vec0`) should not be mutated inside row-level triggers during cascade deletes, `FolioStorage` MUST manage `chunks_vec` explicitly inside the same SQLite transaction whenever chunks are inserted, replaced, or removed:

- **Insert chunk + embedding:**
  1. Insert row into `chunks` (trigger automatically updates `chunks_fts`), retrieve `chunk_rowid`.
  2. Serialize `list[float]` to little-endian IEEE 754 `float32` bytes via `struct.pack(f"<{dim}f", *vec)` (or `sqlite_vec.serialize_float32`).
  3. `INSERT INTO chunks_vec(chunk_rowid, embedding) VALUES (?, ?)`.
- **Replace document pages/chunks (re-index) or delete document:**
  1. Query all `chunk_rowid` values belonging to `doc_id`.
  2. Delete those `chunk_rowid`s from `chunks_vec`.
  3. Delete existing `chunks` and `pages` for `doc_id` (trigger automatically removes `chunks_fts` entries).
  4. For re-index: update `documents` metadata/hash and insert fresh `pages`, `chunks`, and `chunks_vec` rows.
  5. For delete: delete row from `documents`.
  6. Note: `evidence_ledger` rows are **intentionally NOT cascade-deleted** on re-index or removal so cross-session claims remain auditable; `ledger verify` flags claims whose source document or chunk changed/disappeared as `uncertain`.

---

## 5. Content-Hash Deduplication Rules

Before parsing a PDF file at canonical `file_path` with computed `sha256` `content_hash`:

| Condition | Action | Outcome |
| --- | --- | --- |
| `file_path` exists AND stored `content_hash == new_hash` | Skip parsing and embedding | `skipped_unchanged` |
| `file_path` does NOT exist AND another row has `content_hash == new_hash` | Skip duplicate indexing; report existing `doc_id` | `skipped_duplicate` |
| `file_path` exists AND stored `content_hash != new_hash` | Re-parse and transactionally replace pages/chunks/vectors while preserving `doc_id` | `updated` |
| Neither `file_path` nor `content_hash` exists | Parse and insert full document, pages, chunks, vectors | `added` |

---

## 6. Schema Migration Strategy

- `schema_migrations` tracks applied integer versions (`1`, `2`, ...).
- On startup, `FolioStorage.initialize()` checks `MAX(version)` and applies pending idempotent migrations in ascending order inside transactions.
- `meta` stores `schema_version`, `embedding_model`, and `embedding_dim`. Opening a database with a mismatched `embedding_dim` raises `EmbeddingDimensionMismatchError` with instructions to re-index or match the configured model.
