"""Verifiable cross-session Evidence Ledger backed by SQLite."""

from __future__ import annotations

import re
from uuid import uuid4

from folio.models import (
    ClaimStatus,
    LedgerClaim,
    LedgerValidationError,
    LedgerVerificationError,
    LedgerVerificationReport,
)
from folio.storage import FolioStorage, utc_now_iso

_VALID_STATUSES: frozenset[str] = frozenset({"verified", "uncertain", "conflicting"})
_WS_RE = re.compile(r"\s+")


def normalize_quote(text: str) -> str:
    """Collapse internal whitespace and strip edges for verbatim quote comparison."""
    return _WS_RE.sub(" ", text).strip()


def quote_matches_text(quote: str, source_text: str) -> bool:
    """Return True iff ``quote`` appears verbatim (whitespace-normalized) in ``source_text``."""
    norm_quote = normalize_quote(quote)
    if not norm_quote:
        return False
    return norm_quote in normalize_quote(source_text)


def record_claim(
    storage: FolioStorage,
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
    mark_peer_conflicting: bool = True,
) -> LedgerClaim:
    """Verify a quote against its cited chunk and persist an Evidence Ledger claim.

    Never mutates raw extracted pages or chunks. Never stores ``status='verified'``
    unless ``verbatim_quote`` matches the cited chunk verbatim.
    """
    cleaned_claim = claim_text.strip()
    cleaned_quote = verbatim_quote.strip()
    if not cleaned_claim:
        raise LedgerValidationError("claim_text must not be empty.")
    if not cleaned_quote:
        raise LedgerValidationError("verbatim_quote must not be empty.")
    if page_number < 1:
        raise LedgerValidationError(f"page_number must be >= 1, got {page_number}.")
    if status not in _VALID_STATUSES:
        raise LedgerValidationError(
            f"Invalid status {status!r}; expected one of verified, uncertain, conflicting."
        )

    chunk = storage.get_chunk(chunk_id)
    if chunk is None:
        raise LedgerVerificationError(f"Referenced chunk_id {chunk_id!r} does not exist.")
    if chunk.doc_id != doc_id or chunk.page_number != page_number:
        raise LedgerVerificationError(
            f"Chunk {chunk_id!r} belongs to ({chunk.doc_id}, page {chunk.page_number}), "
            f"not ({doc_id}, page {page_number})."
        )

    quote_matches = quote_matches_text(cleaned_quote, chunk.text)
    now = utc_now_iso()

    peer_claim: LedgerClaim | None = None
    if conflicts_with_claim_id is not None:
        peer_claim = storage.get_claim(conflicts_with_claim_id)
        if peer_claim is None:
            raise LedgerValidationError(
                f"Referenced conflicts_with_claim_id {conflicts_with_claim_id!r} does not exist."
            )
        if strict and not quote_matches:
            raise LedgerVerificationError(
                f"Verbatim quote not found in cited chunk {chunk_id!r} (strict mode)."
            )
        persisted_status: ClaimStatus = "conflicting"
        verification_note = (
            "quote_verified_conflict" if quote_matches else "quote_unverified_conflict"
        )
        verified_at: str | None = now if quote_matches else None
    elif status == "verified":
        if quote_matches:
            persisted_status = "verified"
            verification_note = "exact_chunk_match"
            verified_at = now
        else:
            if strict:
                raise LedgerVerificationError(
                    f"Verbatim quote not found in cited chunk {chunk_id!r}."
                )
            persisted_status = "uncertain"
            verification_note = "downgraded_quote_not_found_in_chunk"
            verified_at = None
    elif status == "uncertain":
        persisted_status = "uncertain"
        verification_note = (
            "exact_chunk_match_marked_uncertain" if quote_matches else "quote_not_found_in_chunk"
        )
        verified_at = now if quote_matches else None
    else:
        if strict and not quote_matches:
            raise LedgerVerificationError(
                f"Verbatim quote not found in cited chunk {chunk_id!r} (strict mode)."
            )
        persisted_status = "conflicting"
        verification_note = (
            "quote_verified_conflict" if quote_matches else "quote_unverified_conflict"
        )
        verified_at = now if quote_matches else None

    claim = LedgerClaim(
        claim_id=f"clm_{uuid4().hex[:12]}",
        claim_text=cleaned_claim,
        doc_id=doc_id,
        page_number=page_number,
        chunk_id=chunk_id,
        verbatim_quote=cleaned_quote,
        status=persisted_status,
        conflicts_with_claim_id=conflicts_with_claim_id,
        topic=topic.strip(),
        verification_note=verification_note,
        created_at=now,
        updated_at=now,
        verified_at=verified_at,
    )
    storage.insert_claim(claim)

    if peer_claim is not None and mark_peer_conflicting:
        new_peer_link = peer_claim.conflicts_with_claim_id or claim.claim_id
        storage.update_claim_status(
            peer_claim.claim_id,
            status="conflicting",
            verification_note=peer_claim.verification_note,
            verified_at=peer_claim.verified_at,
            updated_at=now,
            conflicts_with_claim_id=new_peer_link,
            update_conflict_link=True,
        )

    return claim


def list_claims(
    storage: FolioStorage,
    *,
    doc_id: str | None = None,
    status: ClaimStatus | None = None,
    topic: str | None = None,
    limit: int = 50,
) -> list[LedgerClaim]:
    """Query persisted Evidence Ledger claims across sessions."""
    if status is not None and status not in _VALID_STATUSES:
        raise LedgerValidationError(
            f"Invalid status filter {status!r}; expected verified, uncertain, or conflicting."
        )
    clamped_limit = max(1, min(limit, 200))
    return storage.list_claims(doc_id=doc_id, status=status, topic=topic, limit=clamped_limit)


def list_conflicts(storage: FolioStorage, *, limit: int = 100) -> list[LedgerClaim]:
    """Return all conflicting claims with their contradiction links and source citations."""
    clamped_limit = max(1, min(limit, 200))
    return storage.list_claims(only_conflicts=True, limit=clamped_limit)


def verify_ledger(
    storage: FolioStorage,
    *,
    doc_id: str | None = None,
) -> LedgerVerificationReport:
    """Re-verify stored claims against current chunks and downgrade stale verified entries."""
    claims = storage.list_claims(doc_id=doc_id, limit=100_000)
    now = utc_now_iso()

    valid_quotes = 0
    downgraded_count = 0
    conflicting_count = 0
    stale_ids: list[str] = []

    for claim in claims:
        chunk = storage.get_chunk(claim.chunk_id)
        if chunk is None or chunk.doc_id != claim.doc_id or chunk.page_number != claim.page_number:
            stale_ids.append(claim.claim_id)
            if claim.status == "verified":
                storage.update_claim_status(
                    claim.claim_id,
                    status="uncertain",
                    verification_note="stale_chunk_missing",
                    verified_at=None,
                    updated_at=now,
                )
                downgraded_count += 1
            elif claim.status == "conflicting":
                conflicting_count += 1
            continue

        if not quote_matches_text(claim.verbatim_quote, chunk.text):
            stale_ids.append(claim.claim_id)
            if claim.status == "verified":
                storage.update_claim_status(
                    claim.claim_id,
                    status="uncertain",
                    verification_note="stale_quote_mismatch",
                    verified_at=None,
                    updated_at=now,
                )
                downgraded_count += 1
            elif claim.status == "conflicting":
                conflicting_count += 1
            continue

        valid_quotes += 1
        storage.update_claim_status(
            claim.claim_id,
            status=claim.status,
            verification_note=claim.verification_note,
            verified_at=now,
            updated_at=now,
        )
        if claim.status == "conflicting":
            conflicting_count += 1

    return LedgerVerificationReport(
        total_checked=len(claims),
        valid_quotes=valid_quotes,
        downgraded_count=downgraded_count,
        conflicting_count=conflicting_count,
        stale_claim_ids=tuple(stale_ids),
    )
