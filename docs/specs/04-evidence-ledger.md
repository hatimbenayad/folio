# Spec 04: Verifiable Evidence Ledger

- **Status:** Normative (v0.1.0 MVP)
- **Issue:** #1, #6
- **Last Updated:** 2026-12-31

## 1. Purpose & Cross-Session Durability

AI agents lose context across conversation compactions, restarts, and switching tools (e.g., Claude Code -> Cursor -> Codex). The **Evidence Ledger** provides a persistent, auditable memory table (`evidence_ledger`) inside `.folio/memory.db` where agents record structured claims grounded to exact source PDF locations.

### Non-Negotiable Safety Invariants
1. **Strict Grounding:** Every claim MUST link to `doc_id`, `page_number`, `chunk_id`, `verbatim_quote`, and `status` (`verified`, `uncertain`, `conflicting`), plus optional `conflicts_with_claim_id`.
2. **Source Immutability:** Ledger operations MUST NEVER mutate, annotate, or overwrite `pages.raw_text` or `chunks.text`.
3. **No Fabricated Verification:** A claim MUST NEVER be persisted with `status = 'verified'` unless `verbatim_quote` passes exact normalized substring verification against the referenced chunk's stored text.

---

## 2. Claim Schema

```json
{
  "claim_id": "clm_9f2a1c4b8e10",
  "claim_text": "Default RRF constant k is 60.",
  "doc_id": "folio-spec-4f9c2a",
  "page_number": 3,
  "chunk_id": "folio-spec-4f9c2a:p3:c1",
  "verbatim_quote": "Constants: k_rrf = 60, w_fts = 1.0, w_vec = 1.0.",
  "status": "verified",
  "conflicts_with_claim_id": null,
  "topic": "retrieval",
  "verification_note": "exact_chunk_match",
  "created_at": "2026-12-31T18:00:00+00:00",
  "updated_at": "2026-12-31T18:00:00+00:00",
  "verified_at": "2026-12-31T18:00:00+00:00"
}
```

---

## 3. Verbatim Verification Rules

Let `normalize(s) = re.sub(r"\s+", " ", s).strip()`.

When `record_claim(...)` is invoked:
1. Validate `claim_text.strip()` and `verbatim_quote.strip()` are non-empty; otherwise raise `LedgerValidationError`.
2. Validate `status in {"verified", "uncertain", "conflicting"}`; default `"verified"`.
3. Look up `chunk` by `chunk_id`:
   - If chunk does not exist -> raise `LedgerVerificationError("Referenced chunk_id does not exist")`.
   - If `chunk.doc_id != doc_id` or `chunk.page_number != page_number` -> raise `LedgerVerificationError("Chunk metadata mismatch for doc_id/page_number")`.
4. Check verbatim match:
   - `quote_matches = normalize(verbatim_quote) in normalize(chunk.text)`
   - (Fallback check: also verify against `pages.raw_text` for `(doc_id, page_number)` only for diagnostic reporting; exact `verified` requires matching the cited `chunk.text` so `chunk_id` citations stay airtight.)
5. Determine final persisted `status` and `verification_note`:
   - If `conflicts_with_claim_id` is provided:
     - Verify referenced peer claim exists (else raise `LedgerValidationError`).
     - Persist status as `"conflicting"`.
     - Set `verification_note = "quote_verified_conflict"` and `verified_at = now` if `quote_matches` else `verification_note = "quote_unverified_conflict"` and `verified_at = None`.
     - If `strict=True` and not `quote_matches`, raise `LedgerVerificationError`.
   - Else if `status == "verified"`:
     - If `quote_matches`: persist `"verified"`, `verification_note = "exact_chunk_match"`, `verified_at = now`.
     - If NOT `quote_matches`:
       - If `strict=True`: raise `LedgerVerificationError("Verbatim quote not found in cited chunk")`.
       - If `strict=False`: **auto-downgrade** to `status = "uncertain"`, `verification_note = "downgraded_quote_not_found_in_chunk"`, `verified_at = None`.
   - Else (`status == "uncertain"`):
     - Persist `"uncertain"`, `verification_note = "exact_chunk_match_marked_uncertain"` if `quote_matches` else `"quote_not_found_in_chunk"`, `verified_at = now if quote_matches else None`.

---

## 4. Contradiction Representation

PDF corpora frequently contain conflicting figures across versions, appendices, or authors.

- Recording claim B with `conflicts_with_claim_id = claim_A.claim_id`:
  1. Sets claim B's `status = "conflicting"` and `conflicts_with_claim_id = claim_A.claim_id`.
  2. When `mark_peer_conflicting=True` (default), updates claim A's `status = "conflicting"` and sets claim A's `conflicts_with_claim_id = claim_B.claim_id` if currently `NULL`, updating `updated_at`.
- `list_conflicts()` returns all rows where `status = 'conflicting'` or `conflicts_with_claim_id IS NOT NULL`, grouped/ordered so agents immediately see both sides of each contradiction with exact page citations and verbatim quotes.

---

## 5. Cross-Session Recall & Re-Verification (`verify_ledger`)

Because PDFs can be updated or removed between sessions, `verify_ledger(doc_id=None)` audits stored claims against current `chunks`:

1. Fetch all ledger rows (optionally filtered by `doc_id`).
2. For each row:
   - Look up `chunk_id` in `chunks`.
   - If missing (or `doc_id`/`page_number` mismatch):
     - Mark `stale = True`.
     - If `status == "verified"`, update row in DB to `status = "uncertain"`, `verification_note = "stale_chunk_missing"`, `verified_at = None`, `updated_at = now`.
   - Else check `normalize(verbatim_quote) in normalize(chunk.text)`:
     - If False:
       - Mark `stale = True`.
       - If `status == "verified"`, update row in DB to `status = "uncertain"`, `verification_note = "stale_quote_mismatch"`, `verified_at = None`, `updated_at = now`.
     - If True:
       - Refresh `verified_at = now`.
3. Return `LedgerVerificationReport`:
   - `total_checked`, `valid_quotes`, `downgraded_count`, `conflicting_count`, `stale_claim_ids`.
