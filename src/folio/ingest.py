"""Tier 1 PyMuPDF ingestion pipeline with page anchors, TOC mapping, and chunking."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import pymupdf

from folio.config import (
    MAX_CHUNK_TOKENS,
    MIN_EMBEDDED_CHARS,
    OVERLAP_CHUNK_TOKENS,
    TARGET_CHUNK_TOKENS,
    canonical_path_str,
)
from folio.deep_ingest import (
    DOCLING_INSTALL_HINT,
    DeepParser,
    is_docling_available,
    upgrade_documents_tier2,
)
from folio.models import (
    ChunkRecord,
    DocumentRecord,
    IngestFileResult,
    IngestReport,
    PageRecord,
    TocEntry,
)
from folio.storage import FolioStorage, make_chunk_id, make_doc_id, utc_now_iso
from folio.tokens import CHARS_PER_TOKEN, estimate_tokens

EmbedFn = Callable[[Sequence[str]], list[list[float]]]

_BLANK_LINE_RE = re.compile(r"\n[ \t]*\n+")
_NEWLINE_RE = re.compile(r"\n+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])[ \t]+")
_WHITESPACE_SPLIT_RE = re.compile(r"\s+")
_COLUMNAR_GAP_RE = re.compile(r"\S {3,}\S")


def compute_file_sha256(path: Path) -> str:
    """Stream-hash a file in 64 KiB chunks to compute its SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def discover_pdf_paths(paths: Sequence[Path | str]) -> tuple[list[Path], list[Path]]:
    """Expand files and directories into sorted unique PDF paths plus directory roots."""
    seen: set[str] = set()
    files: list[Path] = []
    dir_roots: list[Path] = []

    for raw in paths:
        p = Path(raw).expanduser()
        if p.is_dir():
            resolved_dir = p.resolve()
            dir_roots.append(resolved_dir)
            for child in resolved_dir.rglob("*"):
                if child.is_file() and child.suffix.lower() == ".pdf":
                    key = canonical_path_str(child)
                    if key not in seen:
                        seen.add(key)
                        files.append(child.resolve())
        else:
            resolved_file = p.resolve()
            key = canonical_path_str(resolved_file)
            if key not in seen:
                seen.add(key)
                files.append(resolved_file)

    files.sort(key=canonical_path_str)
    return (files, dir_roots)


def extract_toc(doc: Any) -> tuple[TocEntry, ...]:
    """Extract normalized 1-based TOC entries from a PyMuPDF document."""
    page_count = len(doc)
    raw_toc = doc.get_toc(simple=True) or []
    entries: list[TocEntry] = []
    for item in raw_toc:
        if len(item) < 3:
            continue
        level = max(1, int(item[0]))
        title = re.sub(r"\s+", " ", str(item[1])).strip()
        page_num = int(item[2])
        if not title or page_num < 1 or page_num > page_count:
            continue
        entries.append(TocEntry(level=level, title=title, page=page_num))
    return tuple(entries)


def build_page_sections(page_count: int, toc: Sequence[TocEntry]) -> dict[int, str]:
    """Map every 1-based page number to its active hierarchical TOC section breadcrumb."""
    by_page: dict[int, list[TocEntry]] = {}
    for entry in toc:
        by_page.setdefault(entry.page, []).append(entry)

    stack: list[tuple[int, str]] = []
    sections: dict[int, str] = {}
    for page_num in range(1, page_count + 1):
        for entry in by_page.get(page_num, ()):
            while stack and stack[-1][0] >= entry.level:
                stack.pop()
            stack.append((entry.level, entry.title))
        sections[page_num] = " > ".join(title for _, title in stack)
    return sections


def _detect_page_flags(page: Any, raw_text: str) -> tuple[bool, bool]:
    """Return ``(has_embedded_text, needs_deep_parse)`` without running OCR."""
    non_ws_chars = len("".join(raw_text.split()))
    has_embedded_text = non_ws_chars >= MIN_EMBEDDED_CHARS

    if not has_embedded_text:
        return (False, True)

    # Large-image + sparse-text heuristic (possible scanned figure/table page).
    page_rect = page.rect
    page_area = float(page_rect.width * page_rect.height)
    if page_area > 0 and non_ws_chars < 150:
        for img in page.get_image_info(xrefs=False) or []:
            bbox = img.get("bbox")
            if bbox and len(bbox) == 4:
                img_area = abs(float(bbox[2]) - float(bbox[0])) * abs(
                    float(bbox[3]) - float(bbox[1])
                )
                if img_area / page_area > 0.40:
                    return (True, True)

    # Dense columnar/tabular heuristic.
    non_empty_lines = [ln for ln in raw_text.splitlines() if ln.strip()]
    if len(non_empty_lines) >= 12:
        columnar_lines = sum(1 for ln in non_empty_lines if _COLUMNAR_GAP_RE.search(ln))
        if columnar_lines / len(non_empty_lines) >= 0.60:
            return (True, True)

    return (True, False)


def _trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def _split_span_by_regex(
    text: str, start: int, end: int, pattern: re.Pattern[str]
) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    cursor = start
    for match in pattern.finditer(text, start, end):
        trimmed = _trim_span(text, cursor, match.start())
        if trimmed is not None:
            spans.append(trimmed)
        cursor = match.end()
    trimmed_tail = _trim_span(text, cursor, end)
    if trimmed_tail is not None:
        spans.append(trimmed_tail)
    return spans


def _split_oversized_span(
    text: str,
    start: int,
    end: int,
    max_tokens: int,
    splitters: Sequence[re.Pattern[str]],
) -> list[tuple[int, int]]:
    if estimate_tokens(text[start:end]) <= max_tokens:
        return [(start, end)]

    if splitters:
        parts = _split_span_by_regex(text, start, end, splitters[0])
        if len(parts) > 1:
            refined: list[tuple[int, int]] = []
            for p_start, p_end in parts:
                refined.extend(
                    _split_oversized_span(text, p_start, p_end, max_tokens, splitters[1:])
                )
            return refined
        return _split_oversized_span(text, start, end, max_tokens, splitters[1:])

    # Hard character fallback for single unbroken strings (e.g., long base64/URLs).
    max_chars = max(1, max_tokens * CHARS_PER_TOKEN)
    pieces: list[tuple[int, int]] = []
    pos = start
    while pos < end:
        nxt = min(end, pos + max_chars)
        trimmed = _trim_span(text, pos, nxt)
        if trimmed is not None:
            pieces.append(trimmed)
        pos = nxt
    return pieces


def chunk_page_text(
    *,
    doc_id: str,
    page_number: int,
    raw_text: str,
    section_path: str,
    target_tokens: int = TARGET_CHUNK_TOKENS,
    max_tokens: int = MAX_CHUNK_TOKENS,
    overlap_tokens: int = OVERLAP_CHUNK_TOKENS,
) -> list[ChunkRecord]:
    """Deterministically split a single page into page-anchored chunks with exact offsets.

    Invariant: ``raw_text[chunk.char_start:chunk.char_end] == chunk.text`` for every chunk.
    """
    if not raw_text.strip():
        return []

    paragraphs = _split_span_by_regex(raw_text, 0, len(raw_text), _BLANK_LINE_RE)
    splitters = (_NEWLINE_RE, _SENTENCE_SPLIT_RE, _WHITESPACE_SPLIT_RE)
    spans: list[tuple[int, int]] = []
    for p_start, p_end in paragraphs:
        spans.extend(_split_oversized_span(raw_text, p_start, p_end, max_tokens, splitters))

    if not spans:
        return []

    chunks: list[ChunkRecord] = []
    n_spans = len(spans)
    idx = 0
    chunk_index = 0

    while idx < n_spans:
        chunk_start = spans[idx][0]
        chunk_end = spans[idx][1]
        end_idx = idx + 1

        while end_idx < n_spans:
            cand_end = spans[end_idx][1]
            cand_tokens = estimate_tokens(raw_text[chunk_start:cand_end])
            if cand_tokens <= target_tokens or (cand_tokens <= max_tokens and end_idx == idx + 1):
                chunk_end = cand_end
                end_idx += 1
            else:
                break

        trimmed = _trim_span(raw_text, chunk_start, chunk_end)
        if trimmed is not None:
            s, e = trimmed
            chunk_text = raw_text[s:e]
            chunks.append(
                ChunkRecord(
                    chunk_id=make_chunk_id(doc_id, page_number, chunk_index),
                    doc_id=doc_id,
                    page_number=page_number,
                    chunk_index=chunk_index,
                    section_path=section_path,
                    text=chunk_text,
                    char_start=s,
                    char_end=e,
                    token_count=estimate_tokens(chunk_text),
                    chunk_type="text",
                    parse_tier=1,
                    content_hash=hashlib.sha256(chunk_text.encode("utf-8")).hexdigest(),
                )
            )
            chunk_index += 1

        if end_idx >= n_spans:
            break

        # Compute span-aligned overlap while guaranteeing strictly forward progress.
        next_idx = end_idx
        if overlap_tokens > 0:
            back = end_idx - 1
            while back > idx:
                overlap_slice = raw_text[spans[back][0] : chunk_end]
                if estimate_tokens(overlap_slice) <= overlap_tokens:
                    next_idx = back
                    back -= 1
                else:
                    break
        idx = max(idx + 1, next_idx)

    return chunks


def extract_pdf_tier1(
    pdf_path: Path | str,
    *,
    doc_id: str | None = None,
    content_hash: str | None = None,
) -> tuple[DocumentRecord, list[PageRecord], list[ChunkRecord]]:
    """Extract Tier 1 text, 1-based page anchors, TOC, and chunks from a PDF via PyMuPDF."""
    resolved = Path(pdf_path).expanduser().resolve()
    canonical = canonical_path_str(resolved)
    resolved_doc_id = doc_id or make_doc_id(resolved)
    resolved_hash = content_hash or compute_file_sha256(resolved)
    stat = resolved.stat()
    now = utc_now_iso()

    with cast(Any, pymupdf).open(resolved) as doc:
        meta = doc.metadata or {}
        title = str(meta.get("title") or "").strip() or resolved.stem
        author = str(meta.get("author") or "").strip()
        page_count = len(doc)
        toc = extract_toc(doc)
        page_sections = build_page_sections(page_count, toc)

        pages: list[PageRecord] = []
        chunks: list[ChunkRecord] = []

        for zero_idx in range(page_count):
            page_num = zero_idx + 1
            page = doc[zero_idx]
            raw_text = str(page.get_text("text", sort=True) or "")
            raw_text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

            has_embedded, needs_deep = _detect_page_flags(page, raw_text)
            section = page_sections.get(page_num, "")

            pages.append(
                PageRecord(
                    doc_id=resolved_doc_id,
                    page_number=page_num,
                    raw_text=raw_text,
                    char_count=len(raw_text),
                    has_embedded_text=has_embedded,
                    needs_deep_parse=needs_deep,
                    parse_tier=1,
                    section_path=section,
                )
            )

            if has_embedded:
                page_chunks = chunk_page_text(
                    doc_id=resolved_doc_id,
                    page_number=page_num,
                    raw_text=raw_text,
                    section_path=section,
                )
                chunks.extend(page_chunks)

    record = DocumentRecord(
        doc_id=resolved_doc_id,
        file_path=canonical,
        content_hash=resolved_hash,
        title=title,
        author=author,
        page_count=page_count,
        toc=toc,
        parse_tier=1,
        file_size_bytes=int(stat.st_size),
        file_mtime=float(stat.st_mtime),
        indexed_at=now,
        updated_at=now,
    )
    return (record, pages, chunks)


def _check_deep_status(deep: bool, *, has_custom_parser: bool = False) -> str:
    if not deep:
        return "not_requested"
    if not has_custom_parser and not is_docling_available():
        return DOCLING_INSTALL_HINT
    return "ready"


def ingest_paths(
    storage: FolioStorage,
    paths: Sequence[Path | str],
    *,
    embed_fn: EmbedFn | None = None,
    deep: bool = False,
    force_deep: bool = False,
    deep_parser: DeepParser | None = None,
    deep_device: str | None = None,
    prune: bool = False,
) -> IngestReport:
    """Ingest PDF files or directories into FolioStorage with deduplication and optional pruning."""
    pdf_files, dir_roots = discover_pdf_paths(paths)
    deep_status = _check_deep_status(deep, has_custom_parser=deep_parser is not None)

    added = 0
    updated = 0
    skipped_unchanged = 0
    skipped_duplicate = 0
    errors = 0
    pruned = 0
    results: list[IngestFileResult] = []
    candidate_deep_doc_ids: list[str] = []

    for pdf_file in pdf_files:
        canonical = canonical_path_str(pdf_file)
        if not pdf_file.is_file():
            errors += 1
            results.append(
                IngestFileResult(
                    file_path=canonical,
                    status="error",
                    message="File not found",
                )
            )
            continue

        try:
            content_hash = compute_file_sha256(pdf_file)
            action, existing = storage.check_dedup(canonical, content_hash)

            if action == "skipped_unchanged":
                skipped_unchanged += 1
                if existing is not None:
                    candidate_deep_doc_ids.append(existing.doc_id)
                results.append(
                    IngestFileResult(
                        file_path=canonical,
                        status="skipped_unchanged",
                        doc_id=existing.doc_id if existing else None,
                        page_count=existing.page_count if existing else 0,
                        message="Content hash unchanged",
                    )
                )
                continue

            if action == "skipped_duplicate":
                skipped_duplicate += 1
                dup_id = existing.doc_id if existing else None
                results.append(
                    IngestFileResult(
                        file_path=canonical,
                        status="skipped_duplicate",
                        doc_id=dup_id,
                        page_count=existing.page_count if existing else 0,
                        message=f"Duplicate content of {dup_id}",
                    )
                )
                continue

            target_doc_id = existing.doc_id if (action == "updated" and existing) else None
            doc_rec, pages, chunks = extract_pdf_tier1(
                pdf_file,
                doc_id=target_doc_id,
                content_hash=content_hash,
            )

            embeddings: list[list[float]] | None = None
            if embed_fn is not None and chunks:
                embeddings = embed_fn([c.text for c in chunks])

            storage.upsert_document_bundle(doc_rec, pages, chunks, embeddings)
            deep_pages = sum(1 for p in pages if p.needs_deep_parse)
            candidate_deep_doc_ids.append(doc_rec.doc_id)

            if action == "updated":
                updated += 1
            else:
                added += 1

            results.append(
                IngestFileResult(
                    file_path=canonical,
                    status=action,
                    doc_id=doc_rec.doc_id,
                    page_count=doc_rec.page_count,
                    chunk_count=len(chunks),
                    deep_parse_pages=deep_pages,
                )
            )
        except Exception as exc:
            errors += 1
            results.append(
                IngestFileResult(
                    file_path=canonical,
                    status="error",
                    message=str(exc),
                )
            )

    if prune and dir_roots:
        root_prefixes = [canonical_path_str(root).rstrip("/") + "/" for root in dir_roots]
        for stored_doc in storage.list_documents():
            under_root = any(stored_doc.file_path.startswith(prefix) for prefix in root_prefixes)
            if (
                under_root
                and not Path(stored_doc.file_path).is_file()
                and storage.remove_document(stored_doc.doc_id)
            ):
                pruned += 1

    if deep and deep_status == "ready" and candidate_deep_doc_ids:
        unique_ids = list(dict.fromkeys(candidate_deep_doc_ids))
        deep_report = upgrade_documents_tier2(
            storage,
            doc_ids=unique_ids,
            force_deep=force_deep,
            embed_fn=embed_fn,
            parser=deep_parser,
            device=deep_device,
        )
        deep_status = deep_report.status

    return IngestReport(
        added=added,
        updated=updated,
        skipped_unchanged=skipped_unchanged,
        skipped_duplicate=skipped_duplicate,
        pruned=pruned,
        errors=errors,
        deep_status=deep_status,
        files=tuple(results),
    )
