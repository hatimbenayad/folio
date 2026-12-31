"""Single-file SQLite storage engine with FTS5, sqlite-vec, and content-hash deduplication."""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import sqlite3
import struct
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import sqlite_vec

from folio import __version__
from folio.config import DEFAULT_EMBEDDING_DIM, DEFAULT_EMBEDDING_MODEL, canonical_path_str
from folio.models import (
    ChunkRecord,
    ChunkType,
    ClaimStatus,
    DocumentNotFoundError,
    DocumentRecord,
    EmbeddingDimensionMismatchError,
    LedgerClaim,
    PageRecord,
    StorageExtensionError,
    TocEntry,
)

SCHEMA_VERSION = 1

DedupAction = Literal["added", "updated", "skipped_unchanged", "skipped_duplicate"]


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


def make_doc_id(file_path: Path | str) -> str:
    """Compute deterministic readable doc_id from canonical path per Spec 01."""
    canonical = canonical_path_str(file_path)
    stem = Path(canonical).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")[:32]
    if not slug:
        slug = "doc"
    path_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:6]
    return f"{slug}-{path_hash}"


def make_chunk_id(doc_id: str, page_number: int, chunk_index: int) -> str:
    """Compute deterministic page-anchored chunk_id per Spec 01."""
    return f"{doc_id}:p{page_number}:c{chunk_index}"


def serialize_vector(vec: Sequence[float], expected_dim: int | None = None) -> bytes:
    """Serialize float vector to little-endian IEEE 754 float32 bytes for sqlite-vec."""
    dim = len(vec)
    if expected_dim is not None and dim != expected_dim:
        raise EmbeddingDimensionMismatchError(
            f"Vector dimension {dim} does not match expected dimension {expected_dim}."
        )
    return struct.pack(f"<{dim}f", *vec)


def _schema_v1_ddl(embedding_dim: int) -> str:
    if not isinstance(embedding_dim, int) or embedding_dim <= 0:
        raise ValueError(f"embedding_dim must be a positive integer, got {embedding_dim!r}")

    return f"""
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
        chunk_type TEXT NOT NULL DEFAULT 'text'
            CHECK (chunk_type IN ('text', 'table', 'equation', 'heading')),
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
        embedding float[{embedding_dim}] distance_metric=cosine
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

    CREATE INDEX IF NOT EXISTS idx_pages_doc_page ON pages(doc_id, page_number);
    CREATE INDEX IF NOT EXISTS idx_pages_needs_deep
        ON pages(needs_deep_parse) WHERE needs_deep_parse = 1;
    CREATE INDEX IF NOT EXISTS idx_chunks_doc_page
        ON chunks(doc_id, page_number, chunk_index);
    CREATE INDEX IF NOT EXISTS idx_chunks_section ON chunks(doc_id, section_path);
    CREATE INDEX IF NOT EXISTS idx_ledger_doc ON evidence_ledger(doc_id);
    CREATE INDEX IF NOT EXISTS idx_ledger_status ON evidence_ledger(status);
    CREATE INDEX IF NOT EXISTS idx_ledger_chunk ON evidence_ledger(chunk_id);
    CREATE INDEX IF NOT EXISTS idx_ledger_topic ON evidence_ledger(topic);
    """


def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
    raw_toc = json.loads(str(row["toc_json"]))
    toc = tuple(
        TocEntry(level=int(item["level"]), title=str(item["title"]), page=int(item["page"]))
        for item in raw_toc
    )
    return DocumentRecord(
        doc_id=str(row["doc_id"]),
        file_path=str(row["file_path"]),
        content_hash=str(row["content_hash"]),
        title=str(row["title"]),
        author=str(row["author"]),
        page_count=int(row["page_count"]),
        toc=toc,
        parse_tier=int(row["parse_tier"]),
        file_size_bytes=int(row["file_size_bytes"]),
        file_mtime=float(row["file_mtime"]),
        indexed_at=str(row["indexed_at"]),
        updated_at=str(row["updated_at"]),
    )


def _row_to_page(row: sqlite3.Row) -> PageRecord:
    return PageRecord(
        doc_id=str(row["doc_id"]),
        page_number=int(row["page_number"]),
        raw_text=str(row["raw_text"]),
        char_count=int(row["char_count"]),
        has_embedded_text=bool(row["has_embedded_text"]),
        needs_deep_parse=bool(row["needs_deep_parse"]),
        parse_tier=int(row["parse_tier"]),
        section_path=str(row["section_path"]),
    )


def _row_to_chunk(row: sqlite3.Row) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=str(row["chunk_id"]),
        doc_id=str(row["doc_id"]),
        page_number=int(row["page_number"]),
        chunk_index=int(row["chunk_index"]),
        section_path=str(row["section_path"]),
        text=str(row["text"]),
        char_start=int(row["char_start"]),
        char_end=int(row["char_end"]),
        token_count=int(row["token_count"]),
        chunk_type=cast(ChunkType, str(row["chunk_type"])),
        parse_tier=int(row["parse_tier"]),
        content_hash=str(row["content_hash"]),
        chunk_rowid=int(row["chunk_rowid"]),
    )


def _row_to_claim(row: sqlite3.Row) -> LedgerClaim:
    conflicts = row["conflicts_with_claim_id"]
    verified = row["verified_at"]
    return LedgerClaim(
        claim_id=str(row["claim_id"]),
        claim_text=str(row["claim_text"]),
        doc_id=str(row["doc_id"]),
        page_number=int(row["page_number"]),
        chunk_id=str(row["chunk_id"]),
        verbatim_quote=str(row["verbatim_quote"]),
        status=cast(ClaimStatus, str(row["status"])),
        conflicts_with_claim_id=str(conflicts) if conflicts is not None else None,
        topic=str(row["topic"]),
        verification_note=str(row["verification_note"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
        verified_at=str(verified) if verified is not None else None,
    )


class FolioStorage:
    """SQLite persistence layer managing documents, pages, chunks, FTS5, vectors, and ledger."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        self._is_memory = str(db_path) == ":memory:"
        self.db_path = Path(db_path) if not self._is_memory else Path(":memory:")
        self.embedding_dim = embedding_dim
        self.embedding_model = embedding_model
        self._conn = self._open_connection()

    def _open_connection(self) -> sqlite3.Connection:
        if not self._is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
        except Exception as exc:
            conn.close()
            raise StorageExtensionError(
                f"Failed to load sqlite-vec extension on {sys.platform}: {exc}"
            ) from exc
        finally:
            with contextlib.suppress(sqlite3.Error):
                conn.enable_load_extension(False)

        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    @property
    def conn(self) -> sqlite3.Connection:
        return self._conn

    def __enter__(self) -> FolioStorage:
        self.initialize()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def initialize(self) -> None:
        """Initialize schema, apply pending migrations, and validate embedding dimension."""
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                applied_at TEXT NOT NULL
            )
            """
        )
        row = self._conn.execute(
            "SELECT COALESCE(MAX(version), 0) AS current_version FROM schema_migrations"
        ).fetchone()
        current_version = int(row["current_version"]) if row is not None else 0

        if current_version < 1:
            self._conn.executescript(_schema_v1_ddl(self.embedding_dim))
            now = utc_now_iso()
            with self._conn:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO schema_migrations(version, name, applied_at)
                    VALUES (?, ?, ?)
                    """,
                    (1, "initial_schema", now),
                )
                self._conn.execute(
                    "INSERT OR IGNORE INTO meta(key, value) VALUES (?, ?)",
                    ("schema_version", str(SCHEMA_VERSION)),
                )
                self._conn.execute(
                    "INSERT OR IGNORE INTO meta(key, value) VALUES (?, ?)",
                    ("embedding_dim", str(self.embedding_dim)),
                )
                self._conn.execute(
                    "INSERT OR IGNORE INTO meta(key, value) VALUES (?, ?)",
                    ("embedding_model", self.embedding_model),
                )
                self._conn.execute(
                    "INSERT OR IGNORE INTO meta(key, value) VALUES (?, ?)",
                    ("folio_version", __version__),
                )

        stored_dim = self.get_meta("embedding_dim")
        if stored_dim is not None and int(stored_dim) != self.embedding_dim:
            raise EmbeddingDimensionMismatchError(
                f"Database expects embedding_dim={stored_dim}, but configured "
                f"embedding_dim={self.embedding_dim}. Use the matching embedding model "
                f"or create a fresh database."
            )

    def get_meta(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row is not None else None

    def set_meta(self, key: str, value: str) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO meta(key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value),
            )

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        row = self._conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return _row_to_document(row) if row is not None else None

    def get_document_by_path(self, file_path: str) -> DocumentRecord | None:
        row = self._conn.execute(
            "SELECT * FROM documents WHERE file_path = ?", (file_path,)
        ).fetchone()
        return _row_to_document(row) if row is not None else None

    def get_document_by_hash(self, content_hash: str) -> DocumentRecord | None:
        row = self._conn.execute(
            "SELECT * FROM documents WHERE content_hash = ?", (content_hash,)
        ).fetchone()
        return _row_to_document(row) if row is not None else None

    def list_documents(self) -> list[DocumentRecord]:
        rows = self._conn.execute("SELECT * FROM documents ORDER BY doc_id ASC").fetchall()
        return [_row_to_document(r) for r in rows]

    def check_dedup(
        self, file_path: str, content_hash: str
    ) -> tuple[DedupAction, DocumentRecord | None]:
        """Classify an incoming PDF file per Spec 01 content-hash deduplication rules."""
        by_path = self.get_document_by_path(file_path)
        if by_path is not None:
            if by_path.content_hash == content_hash:
                return ("skipped_unchanged", by_path)
            by_hash = self.get_document_by_hash(content_hash)
            if by_hash is not None and by_hash.doc_id != by_path.doc_id:
                return ("skipped_duplicate", by_hash)
            return ("updated", by_path)

        by_hash = self.get_document_by_hash(content_hash)
        if by_hash is not None:
            return ("skipped_duplicate", by_hash)

        return ("added", None)

    def _delete_doc_vectors_in_tx(self, doc_id: str) -> None:
        rows = self._conn.execute(
            "SELECT chunk_rowid FROM chunks WHERE doc_id = ?", (doc_id,)
        ).fetchall()
        if not rows:
            return
        rowids = [(int(r["chunk_rowid"]),) for r in rows]
        self._conn.executemany("DELETE FROM chunks_vec WHERE chunk_rowid = ?", rowids)

    def upsert_document_bundle(
        self,
        doc: DocumentRecord,
        pages: Sequence[PageRecord],
        chunks: Sequence[ChunkRecord],
        embeddings: Sequence[Sequence[float]] | None = None,
    ) -> list[ChunkRecord]:
        """Atomically insert or replace a document, its pages, chunks, FTS5, and vectors."""
        if embeddings is not None and len(embeddings) != len(chunks):
            raise ValueError(
                f"embeddings length ({len(embeddings)}) must match chunks length ({len(chunks)})"
            )

        toc_json = json.dumps([entry.to_dict() for entry in doc.toc], ensure_ascii=False)
        persisted_chunks: list[ChunkRecord] = []

        with self._conn:
            existing = self._conn.execute(
                "SELECT indexed_at FROM documents WHERE doc_id = ?", (doc.doc_id,)
            ).fetchone()

            if existing is not None:
                self._delete_doc_vectors_in_tx(doc.doc_id)
                self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc.doc_id,))
                self._conn.execute("DELETE FROM pages WHERE doc_id = ?", (doc.doc_id,))
                self._conn.execute(
                    """
                    UPDATE documents
                    SET file_path = ?, content_hash = ?, title = ?, author = ?,
                        page_count = ?, toc_json = ?, parse_tier = ?,
                        file_size_bytes = ?, file_mtime = ?, updated_at = ?
                    WHERE doc_id = ?
                    """,
                    (
                        doc.file_path,
                        doc.content_hash,
                        doc.title,
                        doc.author,
                        doc.page_count,
                        toc_json,
                        doc.parse_tier,
                        doc.file_size_bytes,
                        doc.file_mtime,
                        doc.updated_at,
                        doc.doc_id,
                    ),
                )
            else:
                self._conn.execute(
                    """
                    INSERT INTO documents (
                        doc_id, file_path, content_hash, title, author,
                        page_count, toc_json, parse_tier, file_size_bytes,
                        file_mtime, indexed_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc.doc_id,
                        doc.file_path,
                        doc.content_hash,
                        doc.title,
                        doc.author,
                        doc.page_count,
                        toc_json,
                        doc.parse_tier,
                        doc.file_size_bytes,
                        doc.file_mtime,
                        doc.indexed_at,
                        doc.updated_at,
                    ),
                )

            self._conn.executemany(
                """
                INSERT INTO pages (
                    doc_id, page_number, raw_text, char_count,
                    has_embedded_text, needs_deep_parse, parse_tier, section_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        p.doc_id,
                        p.page_number,
                        p.raw_text,
                        p.char_count,
                        int(p.has_embedded_text),
                        int(p.needs_deep_parse),
                        p.parse_tier,
                        p.section_path,
                    )
                    for p in pages
                ],
            )

            for idx, chunk in enumerate(chunks):
                cur = self._conn.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id, doc_id, page_number, chunk_index, section_path,
                        text, char_start, char_end, token_count, chunk_type,
                        parse_tier, content_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id,
                        chunk.doc_id,
                        chunk.page_number,
                        chunk.chunk_index,
                        chunk.section_path,
                        chunk.text,
                        chunk.char_start,
                        chunk.char_end,
                        chunk.token_count,
                        chunk.chunk_type,
                        chunk.parse_tier,
                        chunk.content_hash,
                    ),
                )
                rowid = int(cur.lastrowid) if cur.lastrowid is not None else 0
                if embeddings is not None:
                    blob = serialize_vector(embeddings[idx], expected_dim=self.embedding_dim)
                    self._conn.execute(
                        "INSERT INTO chunks_vec(chunk_rowid, embedding) VALUES (?, ?)",
                        (rowid, blob),
                    )
                persisted_chunks.append(
                    ChunkRecord(
                        chunk_id=chunk.chunk_id,
                        doc_id=chunk.doc_id,
                        page_number=chunk.page_number,
                        chunk_index=chunk.chunk_index,
                        section_path=chunk.section_path,
                        text=chunk.text,
                        char_start=chunk.char_start,
                        char_end=chunk.char_end,
                        token_count=chunk.token_count,
                        chunk_type=chunk.chunk_type,
                        parse_tier=chunk.parse_tier,
                        content_hash=chunk.content_hash,
                        chunk_rowid=rowid,
                    )
                )

        return persisted_chunks

    def upsert_chunk_embeddings(self, items: Sequence[tuple[int, Sequence[float]]]) -> None:
        """Insert or replace dense embeddings for existing chunk_rowids."""
        if not items:
            return
        with self._conn:
            for rowid, vec in items:
                blob = serialize_vector(vec, expected_dim=self.embedding_dim)
                self._conn.execute("DELETE FROM chunks_vec WHERE chunk_rowid = ?", (rowid,))
                self._conn.execute(
                    "INSERT INTO chunks_vec(chunk_rowid, embedding) VALUES (?, ?)",
                    (rowid, blob),
                )

    def get_flagged_page_numbers(self, doc_id: str) -> list[int]:
        """Return sorted 1-based page numbers flagged ``needs_deep_parse = 1``."""
        rows = self._conn.execute(
            """
            SELECT page_number FROM pages
            WHERE doc_id = ? AND needs_deep_parse = 1
            ORDER BY page_number ASC
            """,
            (doc_id,),
        ).fetchall()
        return [int(r["page_number"]) for r in rows]

    def upgrade_pages_tier2(
        self,
        doc_id: str,
        pages: Sequence[PageRecord],
        chunks: Sequence[ChunkRecord],
        embeddings: Sequence[Sequence[float]] | None = None,
    ) -> list[ChunkRecord]:
        """Atomically replace specific pages/chunks with Tier 2 parsed content.

        Untouched pages and Evidence Ledger entries remain completely intact.
        """
        if embeddings is not None and len(embeddings) != len(chunks):
            raise ValueError(
                f"embeddings length ({len(embeddings)}) must match chunks length ({len(chunks)})"
            )
        if not pages:
            return []

        target_page_nums = sorted({p.page_number for p in pages})
        placeholders = ",".join("?" for _ in target_page_nums)
        persisted_chunks: list[ChunkRecord] = []

        with self._conn:
            existing = self._conn.execute(
                "SELECT 1 FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            if existing is None:
                raise DocumentNotFoundError(f"Document {doc_id!r} not found.")

            old_rows = self._conn.execute(
                f"""
                SELECT chunk_rowid FROM chunks
                WHERE doc_id = ? AND page_number IN ({placeholders})
                """,
                [doc_id, *target_page_nums],
            ).fetchall()
            if old_rows:
                self._conn.executemany(
                    "DELETE FROM chunks_vec WHERE chunk_rowid = ?",
                    [(int(r["chunk_rowid"]),) for r in old_rows],
                )
            self._conn.execute(
                f"DELETE FROM chunks WHERE doc_id = ? AND page_number IN ({placeholders})",
                [doc_id, *target_page_nums],
            )

            for page in pages:
                self._conn.execute(
                    """
                    INSERT INTO pages (
                        doc_id, page_number, raw_text, char_count,
                        has_embedded_text, needs_deep_parse, parse_tier, section_path
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(doc_id, page_number) DO UPDATE SET
                        raw_text = excluded.raw_text,
                        char_count = excluded.char_count,
                        has_embedded_text = excluded.has_embedded_text,
                        needs_deep_parse = excluded.needs_deep_parse,
                        parse_tier = excluded.parse_tier,
                        section_path = excluded.section_path
                    """,
                    (
                        doc_id,
                        page.page_number,
                        page.raw_text,
                        page.char_count,
                        int(page.has_embedded_text),
                        int(page.needs_deep_parse),
                        page.parse_tier,
                        page.section_path,
                    ),
                )

            for idx, chunk in enumerate(chunks):
                cur = self._conn.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id, doc_id, page_number, chunk_index, section_path,
                        text, char_start, char_end, token_count, chunk_type,
                        parse_tier, content_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id,
                        doc_id,
                        chunk.page_number,
                        chunk.chunk_index,
                        chunk.section_path,
                        chunk.text,
                        chunk.char_start,
                        chunk.char_end,
                        chunk.token_count,
                        chunk.chunk_type,
                        chunk.parse_tier,
                        chunk.content_hash,
                    ),
                )
                rowid = int(cur.lastrowid) if cur.lastrowid is not None else 0
                if embeddings is not None:
                    blob = serialize_vector(embeddings[idx], expected_dim=self.embedding_dim)
                    self._conn.execute(
                        "INSERT INTO chunks_vec(chunk_rowid, embedding) VALUES (?, ?)",
                        (rowid, blob),
                    )
                persisted_chunks.append(
                    ChunkRecord(
                        chunk_id=chunk.chunk_id,
                        doc_id=doc_id,
                        page_number=chunk.page_number,
                        chunk_index=chunk.chunk_index,
                        section_path=chunk.section_path,
                        text=chunk.text,
                        char_start=chunk.char_start,
                        char_end=chunk.char_end,
                        token_count=chunk.token_count,
                        chunk_type=chunk.chunk_type,
                        parse_tier=chunk.parse_tier,
                        content_hash=chunk.content_hash,
                        chunk_rowid=rowid,
                    )
                )

            self._conn.execute(
                "UPDATE documents SET parse_tier = 2, updated_at = ? WHERE doc_id = ?",
                (utc_now_iso(), doc_id),
            )

        return persisted_chunks

    def remove_document(self, doc_id: str) -> bool:
        """Atomically delete a document, pages, chunks, FTS5 entries, and vectors.

        Evidence Ledger rows are preserved intentionally so ``verify`` can detect stale claims.
        """
        with self._conn:
            existing = self._conn.execute(
                "SELECT 1 FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            if existing is None:
                return False
            self._delete_doc_vectors_in_tx(doc_id)
            self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            self._conn.execute("DELETE FROM pages WHERE doc_id = ?", (doc_id,))
            self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        return True

    def get_page(self, doc_id: str, page_number: int) -> PageRecord | None:
        row = self._conn.execute(
            "SELECT * FROM pages WHERE doc_id = ? AND page_number = ?",
            (doc_id, page_number),
        ).fetchone()
        return _row_to_page(row) if row is not None else None

    def get_pages(
        self,
        doc_id: str,
        *,
        page_start: int | None = None,
        page_end: int | None = None,
    ) -> list[PageRecord]:
        clauses = ["doc_id = ?"]
        params: list[Any] = [doc_id]
        if page_start is not None:
            clauses.append("page_number >= ?")
            params.append(page_start)
        if page_end is not None:
            clauses.append("page_number <= ?")
            params.append(page_end)
        sql = f"SELECT * FROM pages WHERE {' AND '.join(clauses)} ORDER BY page_number ASC"
        rows = self._conn.execute(sql, params).fetchall()
        return [_row_to_page(r) for r in rows]

    def get_chunk(self, chunk_id: str) -> ChunkRecord | None:
        row = self._conn.execute("SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)).fetchone()
        return _row_to_chunk(row) if row is not None else None

    def get_chunks_by_doc(
        self, doc_id: str, *, page_number: int | None = None
    ) -> list[ChunkRecord]:
        if page_number is not None:
            rows = self._conn.execute(
                """
                SELECT * FROM chunks
                WHERE doc_id = ? AND page_number = ?
                ORDER BY chunk_index ASC
                """,
                (doc_id, page_number),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM chunks
                WHERE doc_id = ?
                ORDER BY page_number ASC, chunk_index ASC
                """,
                (doc_id,),
            ).fetchall()
        return [_row_to_chunk(r) for r in rows]

    def get_chunk_neighbors(
        self, doc_id: str, page_number: int, chunk_index: int, neighbors: int
    ) -> list[ChunkRecord]:
        """Return chunks on the same page within ``[chunk_index - neighbors, +neighbors]``."""
        low = max(0, chunk_index - neighbors)
        high = chunk_index + neighbors
        rows = self._conn.execute(
            """
            SELECT * FROM chunks
            WHERE doc_id = ? AND page_number = ? AND chunk_index BETWEEN ? AND ?
            ORDER BY chunk_index ASC
            """,
            (doc_id, page_number, low, high),
        ).fetchall()
        return [_row_to_chunk(r) for r in rows]

    def get_chunks_by_rowids(self, rowids: Sequence[int]) -> dict[int, ChunkRecord]:
        if not rowids:
            return {}
        placeholders = ",".join("?" for _ in rowids)
        rows = self._conn.execute(
            f"SELECT * FROM chunks WHERE chunk_rowid IN ({placeholders})",
            list(rowids),
        ).fetchall()
        return {int(r["chunk_rowid"]): _row_to_chunk(r) for r in rows}

    def count_chunks(self, doc_id: str | None = None) -> int:
        if doc_id is not None:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM chunks WHERE doc_id = ?", (doc_id,)
            ).fetchone()
        else:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()
        return int(row["cnt"]) if row is not None else 0

    def count_vectors(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM chunks_vec").fetchone()
        return int(row["cnt"]) if row is not None else 0

    def search_fts(
        self,
        fts_query: str,
        *,
        limit: int = 20,
        doc_id: str | None = None,
        page: int | None = None,
        section: str | None = None,
    ) -> list[tuple[ChunkRecord, float]]:
        """Execute FTS5 BM25 keyword search with optional metadata filters."""
        if not fts_query.strip() or limit <= 0:
            return []

        clauses = ["chunks_fts MATCH ?"]
        params: list[Any] = [fts_query]
        if doc_id is not None:
            clauses.append("c.doc_id = ?")
            params.append(doc_id)
        if page is not None:
            clauses.append("c.page_number = ?")
            params.append(page)
        if section is not None:
            clauses.append("LOWER(c.section_path) LIKE ?")
            params.append(f"%{section.lower()}%")

        params.append(limit)
        sql = f"""
            SELECT c.*, bm25(chunks_fts, 1.0, 0.5) AS bm25_score
            FROM chunks_fts
            JOIN chunks AS c ON c.chunk_rowid = chunks_fts.rowid
            WHERE {" AND ".join(clauses)}
            ORDER BY bm25_score ASC, c.doc_id ASC, c.page_number ASC, c.chunk_index ASC
            LIMIT ?
        """
        rows = self._conn.execute(sql, params).fetchall()
        return [(_row_to_chunk(r), float(r["bm25_score"])) for r in rows]

    def search_vec(
        self,
        query_embedding: Sequence[float],
        *,
        limit: int = 20,
        doc_id: str | None = None,
        page: int | None = None,
        section: str | None = None,
    ) -> list[tuple[ChunkRecord, float]]:
        """Execute sqlite-vec cosine KNN search with optional metadata filtering."""
        if limit <= 0:
            return []
        total_vecs = self.count_vectors()
        if total_vecs == 0:
            return []

        has_filter = any(v is not None for v in (doc_id, page, section))
        fetch_k = min(total_vecs, max(limit * 20, 500)) if has_filter else min(total_vecs, limit)
        blob = serialize_vector(query_embedding, expected_dim=self.embedding_dim)

        vec_rows = self._conn.execute(
            """
            SELECT chunk_rowid, distance
            FROM chunks_vec
            WHERE embedding MATCH ? AND k = ?
            ORDER BY distance ASC
            """,
            (blob, fetch_k),
        ).fetchall()
        if not vec_rows:
            return []

        rowids = [int(r["chunk_rowid"]) for r in vec_rows]
        chunks_by_rowid = self.get_chunks_by_rowids(rowids)
        section_needle = section.lower() if section is not None else None

        results: list[tuple[ChunkRecord, float]] = []
        for vr in vec_rows:
            chunk = chunks_by_rowid.get(int(vr["chunk_rowid"]))
            if chunk is None:
                continue
            if doc_id is not None and chunk.doc_id != doc_id:
                continue
            if page is not None and chunk.page_number != page:
                continue
            if section_needle is not None and section_needle not in chunk.section_path.lower():
                continue
            results.append((chunk, float(vr["distance"])))
            if len(results) >= limit:
                break
        return results

    def insert_claim(self, claim: LedgerClaim) -> None:
        """Persist a new Evidence Ledger claim row."""
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO evidence_ledger (
                    claim_id, claim_text, doc_id, page_number, chunk_id,
                    verbatim_quote, status, conflicts_with_claim_id, topic,
                    verification_note, created_at, updated_at, verified_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    claim.claim_id,
                    claim.claim_text,
                    claim.doc_id,
                    claim.page_number,
                    claim.chunk_id,
                    claim.verbatim_quote,
                    claim.status,
                    claim.conflicts_with_claim_id,
                    claim.topic,
                    claim.verification_note,
                    claim.created_at,
                    claim.updated_at,
                    claim.verified_at,
                ),
            )

    def get_claim(self, claim_id: str) -> LedgerClaim | None:
        row = self._conn.execute(
            "SELECT * FROM evidence_ledger WHERE claim_id = ?", (claim_id,)
        ).fetchone()
        return _row_to_claim(row) if row is not None else None

    def list_claims(
        self,
        *,
        doc_id: str | None = None,
        status: ClaimStatus | None = None,
        topic: str | None = None,
        only_conflicts: bool = False,
        limit: int = 50,
    ) -> list[LedgerClaim]:
        clauses: list[str] = []
        params: list[Any] = []
        if doc_id is not None:
            clauses.append("doc_id = ?")
            params.append(doc_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if topic is not None:
            clauses.append("LOWER(topic) = ?")
            params.append(topic.lower())
        if only_conflicts:
            clauses.append("(status = 'conflicting' OR conflicts_with_claim_id IS NOT NULL)")

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, limit))
        sql = f"""
            SELECT * FROM evidence_ledger
            {where}
            ORDER BY created_at ASC, claim_id ASC
            LIMIT ?
        """
        rows = self._conn.execute(sql, params).fetchall()
        return [_row_to_claim(r) for r in rows]

    def update_claim_status(
        self,
        claim_id: str,
        *,
        status: ClaimStatus,
        verification_note: str,
        verified_at: str | None,
        updated_at: str,
        conflicts_with_claim_id: str | None = None,
        update_conflict_link: bool = False,
    ) -> None:
        with self._conn:
            if update_conflict_link:
                self._conn.execute(
                    """
                    UPDATE evidence_ledger
                    SET status = ?, verification_note = ?, verified_at = ?,
                        updated_at = ?, conflicts_with_claim_id = ?
                    WHERE claim_id = ?
                    """,
                    (
                        status,
                        verification_note,
                        verified_at,
                        updated_at,
                        conflicts_with_claim_id,
                        claim_id,
                    ),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE evidence_ledger
                    SET status = ?, verification_note = ?, verified_at = ?, updated_at = ?
                    WHERE claim_id = ?
                    """,
                    (status, verification_note, verified_at, updated_at, claim_id),
                )

    def get_stats(self) -> dict[str, Any]:
        """Return compact database statistics for status diagnostics."""
        doc_count = int(self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
        page_count = int(self._conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0])
        chunk_count = int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        vec_count = self.count_vectors()
        claim_count = int(self._conn.execute("SELECT COUNT(*) FROM evidence_ledger").fetchone()[0])
        deep_pages = int(
            self._conn.execute("SELECT COUNT(*) FROM pages WHERE needs_deep_parse = 1").fetchone()[
                0
            ]
        )
        db_size = (
            self.db_path.stat().st_size if (not self._is_memory and self.db_path.is_file()) else 0
        )
        return {
            "db_path": ":memory:" if self._is_memory else canonical_path_str(self.db_path),
            "db_size_bytes": db_size,
            "schema_version": int(self.get_meta("schema_version") or SCHEMA_VERSION),
            "embedding_model": self.get_meta("embedding_model") or self.embedding_model,
            "embedding_dim": int(self.get_meta("embedding_dim") or self.embedding_dim),
            "documents": doc_count,
            "pages": page_count,
            "chunks": chunk_count,
            "vectors": vec_count,
            "deep_parse_flagged_pages": deep_pages,
            "ledger_claims": claim_count,
        }
