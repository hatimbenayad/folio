"""Shared typed data models and domain exceptions for Folio."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

ClaimStatus = Literal["verified", "uncertain", "conflicting"]
ChunkType = Literal["text", "table", "equation", "heading"]
IngestFileStatus = Literal[
    "added",
    "updated",
    "skipped_unchanged",
    "skipped_duplicate",
    "error",
]
DeepDocStatus = Literal[
    "upgraded",
    "skipped_no_flagged_pages",
    "unavailable",
    "error",
]


class FolioError(Exception):
    """Base exception for all Folio domain errors."""


class StorageExtensionError(FolioError):
    """Raised when a required SQLite extension (e.g., sqlite-vec) fails to load."""


class EmbeddingDimensionMismatchError(FolioError):
    """Raised when the configured embedding dimension differs from the database schema."""


class DocumentNotFoundError(FolioError):
    """Raised when a referenced document or chunk cannot be found."""


class LedgerValidationError(FolioError):
    """Raised when a ledger write request fails schema or argument validation."""


class LedgerVerificationError(FolioError):
    """Raised when a verbatim quote fails verification against stored source passages."""


@dataclass(frozen=True, slots=True)
class TocEntry:
    """Single table-of-contents outline entry."""

    level: int
    title: str
    page: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    """Indexed PDF document metadata."""

    doc_id: str
    file_path: str
    content_hash: str
    title: str
    author: str
    page_count: int
    toc: tuple[TocEntry, ...]
    parse_tier: int
    file_size_bytes: int
    file_mtime: float
    indexed_at: str
    updated_at: str

    def to_map_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "author": self.author,
            "file_path": self.file_path,
            "page_count": self.page_count,
            "parse_tier": self.parse_tier,
            "content_hash": self.content_hash[:12],
            "toc": [entry.to_dict() for entry in self.toc],
        }


@dataclass(frozen=True, slots=True)
class PageRecord:
    """Immutable raw text extracted for a single 1-based PDF page."""

    doc_id: str
    page_number: int
    raw_text: str
    char_count: int
    has_embedded_text: bool
    needs_deep_parse: bool
    parse_tier: int
    section_path: str


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    """Deterministic page-anchored text chunk."""

    chunk_id: str
    doc_id: str
    page_number: int
    chunk_index: int
    section_path: str
    text: str
    char_start: int
    char_end: int
    token_count: int
    chunk_type: ChunkType
    parse_tier: int
    content_hash: str
    chunk_rowid: int | None = None


@dataclass(frozen=True, slots=True)
class SearchStub:
    """Compact bounded search result stub (<=120 tokens snippet)."""

    doc_id: str
    page: int
    section: str
    chunk_id: str
    snippet: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "page": self.page,
            "section": self.section,
            "chunk_id": self.chunk_id,
            "snippet": self.snippet,
            "score": round(self.score, 6),
        }


@dataclass(frozen=True, slots=True)
class SearchResponse:
    """Hybrid search result payload."""

    query: str
    total_candidates: int
    results: tuple[SearchStub, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "total_candidates": self.total_candidates,
            "results": [stub.to_dict() for stub in self.results],
        }


@dataclass(frozen=True, slots=True)
class PassageResponse:
    """Verbatim hydrated passage with strict max_tokens accounting."""

    doc_id: str
    page: int
    page_end: int
    section: str
    chunk_ids: tuple[str, ...]
    text: str
    returned_tokens: int
    total_tokens: int
    truncated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "page": self.page,
            "page_end": self.page_end,
            "section": self.section,
            "chunk_ids": list(self.chunk_ids),
            "text": self.text,
            "returned_tokens": self.returned_tokens,
            "total_tokens": self.total_tokens,
            "truncated": self.truncated,
        }


@dataclass(frozen=True, slots=True)
class LedgerClaim:
    """Persistent verifiable Evidence Ledger entry."""

    claim_id: str
    claim_text: str
    doc_id: str
    page_number: int
    chunk_id: str
    verbatim_quote: str
    status: ClaimStatus
    conflicts_with_claim_id: str | None
    topic: str
    verification_note: str
    created_at: str
    updated_at: str
    verified_at: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class LedgerVerificationReport:
    """Summary of re-verifying Evidence Ledger entries against stored chunks."""

    total_checked: int
    valid_quotes: int
    downgraded_count: int
    conflicting_count: int
    stale_claim_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_checked": self.total_checked,
            "valid_quotes": self.valid_quotes,
            "downgraded_count": self.downgraded_count,
            "conflicting_count": self.conflicting_count,
            "stale_claim_ids": list(self.stale_claim_ids),
        }


@dataclass(frozen=True, slots=True)
class IngestFileResult:
    """Outcome for a single PDF processed during ingestion."""

    file_path: str
    status: IngestFileStatus
    doc_id: str | None = None
    page_count: int = 0
    chunk_count: int = 0
    deep_parse_pages: int = 0
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class IngestReport:
    """Batch ingestion summary report."""

    added: int
    updated: int
    skipped_unchanged: int
    skipped_duplicate: int
    pruned: int
    errors: int
    deep_status: str
    files: tuple[IngestFileResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "added": self.added,
            "updated": self.updated,
            "skipped_unchanged": self.skipped_unchanged,
            "skipped_duplicate": self.skipped_duplicate,
            "pruned": self.pruned,
            "errors": self.errors,
            "deep_status": self.deep_status,
            "files": [item.to_dict() for item in self.files],
        }


@dataclass(frozen=True, slots=True)
class DeepBlock:
    """Single structured Markdown block extracted by Tier 2 deep parsing."""

    chunk_type: ChunkType
    text: str


@dataclass(frozen=True, slots=True)
class DeepPageResult:
    """Structured Tier 2 parse output anchored to a single 1-based PDF page."""

    page_number: int
    blocks: tuple[DeepBlock, ...]


@dataclass(frozen=True, slots=True)
class DeepUpgradeDocResult:
    """Tier 2 upgrade outcome for a single indexed document."""

    doc_id: str
    status: DeepDocStatus
    upgraded_pages: tuple[int, ...] = ()
    chunk_count: int = 0
    device: str = "cpu"
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "status": self.status,
            "upgraded_pages": list(self.upgraded_pages),
            "chunk_count": self.chunk_count,
            "device": self.device,
            "message": self.message,
        }


@dataclass(frozen=True, slots=True)
class DeepUpgradeReport:
    """Summary report for Tier 2 Docling deep upgrade operations."""

    upgraded_docs: int
    upgraded_pages: int
    total_chunks: int
    device: str
    status: str
    documents: tuple[DeepUpgradeDocResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "upgraded_docs": self.upgraded_docs,
            "upgraded_pages": self.upgraded_pages,
            "total_chunks": self.total_chunks,
            "device": self.device,
            "status": self.status,
            "documents": [doc.to_dict() for doc in self.documents],
        }
