"""High-level FolioEngine facade coordinating storage, ingestion, retrieval, and ledger."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import Future
from pathlib import Path
from typing import Any

from folio.config import (
    DEFAULT_READ_MAX_TOKENS,
    DEFAULT_TOP_K,
    resolve_db_path,
)
from folio.deep_ingest import (
    DeepParser,
    upgrade_documents_tier2,
    upgrade_documents_tier2_background,
)
from folio.embeddings import EmbeddingProvider, create_embedder
from folio.ingest import ingest_paths
from folio.ledger import list_claims, list_conflicts, record_claim, verify_ledger
from folio.models import (
    ClaimStatus,
    DeepUpgradeReport,
    DocumentNotFoundError,
    DocumentRecord,
    IngestReport,
    LedgerClaim,
    LedgerVerificationReport,
    PassageResponse,
    SearchResponse,
)
from folio.retrieval import hybrid_search, read_passage
from folio.storage import FolioStorage


class FolioEngine:
    """Unified entry point for Folio's local-first PDF memory engine."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        *,
        use_global: bool = False,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self.embedder = embedder or create_embedder()
        if str(db_path) == ":memory:":
            resolved: Path | str = ":memory:"
        else:
            resolved = resolve_db_path(db_path, use_global=use_global)
        self.storage = FolioStorage(
            resolved,
            embedding_dim=self.embedder.dimension,
            embedding_model=self.embedder.model_name,
        )
        self.storage.initialize()

    def __enter__(self) -> FolioEngine:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self.storage.close()

    def ingest(
        self,
        paths: Sequence[Path | str],
        *,
        deep: bool = False,
        force_deep: bool = False,
        deep_parser: DeepParser | None = None,
        deep_device: str | None = None,
        prune: bool = False,
    ) -> IngestReport:
        """Ingest PDF files or directories with Tier 1 extraction and optional Tier 2 upgrade."""
        return ingest_paths(
            self.storage,
            paths,
            embed_fn=self.embedder.embed_documents,
            deep=deep,
            force_deep=force_deep,
            deep_parser=deep_parser,
            deep_device=deep_device,
            prune=prune,
        )

    def upgrade_deep(
        self,
        doc_id: str | None = None,
        *,
        force: bool = False,
        device: str | None = None,
        parser: DeepParser | None = None,
    ) -> DeepUpgradeReport:
        """Run on-demand Tier 2 Docling upgrade on flagged pages (or full doc if ``force=True``)."""
        target_ids = [doc_id] if doc_id is not None else None
        return upgrade_documents_tier2(
            self.storage,
            doc_ids=target_ids,
            force_deep=force,
            embed_fn=self.embedder.embed_documents,
            parser=parser,
            device=device,
        )

    def upgrade_deep_background(
        self,
        doc_id: str | None = None,
        *,
        force: bool = False,
        device: str | None = None,
        parser: DeepParser | None = None,
    ) -> Future[DeepUpgradeReport]:
        """Run Tier 2 Docling upgrade in the background while Tier 1 remains queryable."""
        target_ids = [doc_id] if doc_id is not None else None
        return upgrade_documents_tier2_background(
            self.storage.db_path,
            embedding_dim=self.embedder.dimension,
            embedding_model=self.embedder.model_name,
            embed_fn=self.embedder.embed_documents,
            doc_ids=target_ids,
            force_deep=force,
            parser=parser,
            device=device,
        )

    def doc_map(self, doc_id: str | None = None) -> list[DocumentRecord]:
        """Return indexed documents and their hierarchical TOC metadata."""
        if doc_id is not None:
            doc = self.storage.get_document(doc_id)
            if doc is None:
                raise DocumentNotFoundError(f"Document {doc_id!r} not found.")
            return [doc]
        return self.storage.list_documents()

    def search(
        self,
        query: str,
        *,
        doc_id: str | None = None,
        page: int | None = None,
        section: str | None = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> SearchResponse:
        """Run hybrid FTS5 + sqlite-vec RRF search returning compact stubs only."""
        return hybrid_search(
            self.storage,
            self.embedder,
            query,
            doc_id=doc_id,
            page=page,
            section=section,
            top_k=top_k,
        )

    def read_passage(
        self,
        doc_id: str,
        *,
        chunk_id: str | None = None,
        page: int | None = None,
        page_end: int | None = None,
        max_tokens: int = DEFAULT_READ_MAX_TOKENS,
        neighbor_chunks: int = 0,
    ) -> PassageResponse:
        """Hydrate exact verbatim page/chunk text bounded by ``max_tokens``."""
        return read_passage(
            self.storage,
            doc_id,
            chunk_id=chunk_id,
            page=page,
            page_end=page_end,
            max_tokens=max_tokens,
            neighbor_chunks=neighbor_chunks,
        )

    def add_claim(
        self,
        *,
        doc_id: str,
        page_number: int,
        chunk_id: str,
        verbatim_quote: str,
        claim_text: str,
        status: ClaimStatus = "verified",
        conflicts_with_claim_id: str | None = None,
        topic: str = "",
        strict: bool = False,
    ) -> LedgerClaim:
        """Verify and persist a grounded claim in the Evidence Ledger."""
        return record_claim(
            self.storage,
            doc_id=doc_id,
            page_number=page_number,
            chunk_id=chunk_id,
            verbatim_quote=verbatim_quote,
            claim_text=claim_text,
            status=status,
            conflicts_with_claim_id=conflicts_with_claim_id,
            topic=topic,
            strict=strict,
        )

    def list_claims(
        self,
        *,
        doc_id: str | None = None,
        status: ClaimStatus | None = None,
        topic: str | None = None,
        limit: int = 50,
    ) -> list[LedgerClaim]:
        """List stored Evidence Ledger claims."""
        return list_claims(
            self.storage,
            doc_id=doc_id,
            status=status,
            topic=topic,
            limit=limit,
        )

    def list_conflicts(self, *, limit: int = 100) -> list[LedgerClaim]:
        """List all conflicting Evidence Ledger claims."""
        return list_conflicts(self.storage, limit=limit)

    def verify_ledger(self, *, doc_id: str | None = None) -> LedgerVerificationReport:
        """Re-verify stored Evidence Ledger claims against current chunks."""
        return verify_ledger(self.storage, doc_id=doc_id)

    def remove(self, doc_id: str) -> bool:
        """Remove an indexed document, its pages, chunks, FTS5 rows, and vectors."""
        return self.storage.remove_document(doc_id)

    def status(self) -> dict[str, Any]:
        """Return compact database statistics."""
        return self.storage.get_stats()
