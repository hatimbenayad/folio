"""Tier 2 Deep Ingestion powered by optional Docling for tables, equations, and OCR pages."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal, Protocol

from folio.config import MAX_CHUNK_TOKENS, OVERLAP_CHUNK_TOKENS, TARGET_CHUNK_TOKENS
from folio.models import (
    ChunkRecord,
    ChunkType,
    DeepBlock,
    DeepPageResult,
    DeepUpgradeDocResult,
    DeepUpgradeReport,
    DocumentNotFoundError,
    PageRecord,
)
from folio.storage import FolioStorage, make_chunk_id
from folio.tokens import estimate_tokens

Accelerator = Literal["cuda", "mps", "cpu"]
EmbedFn = Callable[[Sequence[str]], list[list[float]]]

DOCLING_INSTALL_HINT = "unavailable (install optional extra: pip install 'folio-pdf[deep]')"
HARD_STRUCTURED_BLOCK_TOKENS = 1200

_BG_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="folio-tier2")


class DeepParser(Protocol):
    """Protocol implemented by Tier 2 deep PDF parsers (e.g. Docling)."""

    def parse_pages(
        self,
        pdf_path: Path,
        page_numbers: Sequence[int] | None = None,
        *,
        device: Accelerator = "cpu",
        enable_ocr: bool = True,
    ) -> dict[int, DeepPageResult]: ...


def is_docling_available() -> bool:
    """Return True if optional ``docling`` package is installed."""
    return importlib.util.find_spec("docling") is not None


def detect_accelerator(preferred: str | None = None) -> Accelerator:
    """Detect GPU acceleration (CUDA -> MPS) with automatic CPU fallback."""
    choice = (preferred or os.environ.get("FOLIO_DEVICE") or "auto").strip().lower()
    if choice in ("cuda", "mps", "cpu"):
        return choice  # type: ignore[return-value]

    try:
        torch = importlib.import_module("torch")
    except Exception:
        return "cpu"

    try:
        cuda = getattr(torch, "cuda", None)
        if cuda is not None and bool(cuda.is_available()):
            return "cuda"
        backends = getattr(torch, "backends", None)
        mps = getattr(backends, "mps", None) if backends is not None else None
        if mps is not None and bool(mps.is_available()):
            return "mps"
    except Exception:
        return "cpu"

    return "cpu"


def _classify_docling_item(item: Any, doc: Any) -> tuple[ChunkType, str] | None:
    """Extract ``(chunk_type, markdown_text)`` from a Docling document item."""
    cls_name = type(item).__name__.lower()
    label = str(getattr(item, "label", "")).lower()

    if "table" in cls_name or label == "table":
        export_md = getattr(item, "export_to_markdown", None)
        if callable(export_md):
            try:
                text = str(export_md(doc=doc)).strip()
            except TypeError:
                text = str(export_md()).strip()
        else:
            text = str(getattr(item, "text", "")).strip()
        return ("table", text) if text else None

    if "formula" in cls_name or "equation" in label or "formula" in label:
        raw = str(getattr(item, "text", "")).strip()
        if not raw:
            return None
        formatted = raw if (raw.startswith("$$") or raw.startswith("$")) else f"$$\n{raw}\n$$"
        return ("equation", formatted)

    if "section" in cls_name or "title" in cls_name or "header" in label or label == "title":
        raw = str(getattr(item, "text", "")).strip()
        if not raw:
            return None
        level = int(getattr(item, "level", 1) or 1)
        hashes = "#" * max(1, min(level, 6))
        formatted = raw if raw.startswith("#") else f"{hashes} {raw}"
        return ("heading", formatted)

    raw = str(getattr(item, "text", "")).strip()
    return ("text", raw) if raw else None


def extract_blocks_from_docling_document(
    doc: Any,
    page_numbers: Sequence[int] | None = None,
) -> dict[int, DeepPageResult]:
    """Convert a Docling document into 1-based page-anchored ``DeepPageResult`` entries."""
    allowed = set(page_numbers) if page_numbers is not None else None
    per_page: dict[int, list[DeepBlock]] = {}

    iterate_items = getattr(doc, "iterate_items", None)
    if callable(iterate_items):
        for entry in iterate_items():
            item = entry[0] if isinstance(entry, tuple) else entry
            prov_list = getattr(item, "prov", None) or ()
            if not prov_list:
                continue
            page_no = int(getattr(prov_list[0], "page_no", 0) or 0)
            if page_no < 1 or (allowed is not None and page_no not in allowed):
                continue
            classified = _classify_docling_item(item, doc)
            if classified is not None:
                chunk_type, text = classified
                per_page.setdefault(page_no, []).append(DeepBlock(chunk_type=chunk_type, text=text))

    # Fallback to page-level Markdown export for any requested page without granular items.
    export_md = getattr(doc, "export_to_markdown", None)
    if callable(export_md) and allowed is not None:
        for page_no in sorted(allowed):
            if page_no in per_page:
                continue
            try:
                md = str(export_md(page_no=page_no)).strip()
            except TypeError:
                md = ""
            if md:
                per_page[page_no] = [DeepBlock(chunk_type="text", text=md)]

    return {
        pno: DeepPageResult(page_number=pno, blocks=tuple(blocks))
        for pno, blocks in sorted(per_page.items())
        if blocks
    }


class DoclingParser:
    """Lazy-loading Docling adapter supporting CUDA/MPS acceleration and CPU fallback."""

    def parse_pages(
        self,
        pdf_path: Path,
        page_numbers: Sequence[int] | None = None,
        *,
        device: Accelerator = "cpu",
        enable_ocr: bool = True,
    ) -> dict[int, DeepPageResult]:
        if not is_docling_available():
            raise RuntimeError(DOCLING_INSTALL_HINT)

        datamodel_base = importlib.import_module("docling.datamodel.base_models")
        pipeline_opts_mod = importlib.import_module("docling.datamodel.pipeline_options")
        converter_mod = importlib.import_module("docling.document_converter")

        accel_device_enum = getattr(pipeline_opts_mod, "AcceleratorDevice", None)
        accel_options_cls = getattr(pipeline_opts_mod, "AcceleratorOptions", None)
        pipeline_options = pipeline_opts_mod.PdfPipelineOptions(
            do_ocr=enable_ocr,
            do_table_structure=True,
        )
        if accel_device_enum is not None and accel_options_cls is not None:
            dev_map = {
                "cuda": getattr(accel_device_enum, "CUDA", accel_device_enum.CPU),
                "mps": getattr(accel_device_enum, "MPS", accel_device_enum.CPU),
                "cpu": accel_device_enum.CPU,
            }
            pipeline_options.accelerator_options = accel_options_cls(
                device=dev_map.get(device, accel_device_enum.CPU)
            )

        converter = converter_mod.DocumentConverter(
            format_options={
                datamodel_base.InputFormat.PDF: converter_mod.PdfFormatOption(
                    pipeline_options=pipeline_options
                )
            }
        )

        convert_kwargs: dict[str, Any] = {}
        if page_numbers:
            convert_kwargs["page_range"] = (min(page_numbers), max(page_numbers))

        try:
            result = converter.convert(str(pdf_path), **convert_kwargs)
        except TypeError:
            result = converter.convert(str(pdf_path))

        return extract_blocks_from_docling_document(result.document, page_numbers=page_numbers)


def _split_long_block_by_lines(text: str, max_tokens: int) -> list[tuple[int, int]]:
    """Split an oversized structured block (e.g. giant table) on line boundaries."""
    if estimate_tokens(text) <= max_tokens:
        return [(0, len(text))]

    spans: list[tuple[int, int]] = []
    start = 0
    cursor = 0
    lines = text.splitlines(keepends=True)
    for line in lines:
        nxt = cursor + len(line)
        if cursor > start and estimate_tokens(text[start:nxt]) > max_tokens:
            seg_end = cursor
            while seg_end > start and text[seg_end - 1].isspace():
                seg_end -= 1
            if seg_end > start:
                spans.append((start, seg_end))
            start = cursor
            while start < len(text) and text[start].isspace():
                start += 1
        cursor = nxt

    tail_end = len(text)
    while tail_end > start and text[tail_end - 1].isspace():
        tail_end -= 1
    if tail_end > start:
        spans.append((start, tail_end))
    return spans or [(0, len(text))]


def chunk_deep_page(
    *,
    doc_id: str,
    page_number: int,
    page_result: DeepPageResult,
    section_path: str,
    has_embedded_text: bool = True,
) -> tuple[PageRecord, list[ChunkRecord]]:
    """Build a Tier 2 ``PageRecord`` and coherent page-anchored ``ChunkRecord``s.

    Invariant: ``page_record.raw_text[c.char_start:c.char_end] == c.text`` for every chunk.
    """
    from folio.ingest import chunk_page_text

    cleaned_blocks: list[DeepBlock] = []
    for block in page_result.blocks:
        cleaned = block.text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if cleaned:
            cleaned_blocks.append(DeepBlock(chunk_type=block.chunk_type, text=cleaned))

    if not cleaned_blocks:
        empty_page = PageRecord(
            doc_id=doc_id,
            page_number=page_number,
            raw_text="",
            char_count=0,
            has_embedded_text=has_embedded_text,
            needs_deep_parse=False,
            parse_tier=2,
            section_path=section_path,
        )
        return (empty_page, [])

    # Assemble canonical page raw_text while tracking exact start offset per block.
    pieces: list[str] = []
    offsets: list[tuple[DeepBlock, int, int]] = []
    cursor = 0
    for idx, block in enumerate(cleaned_blocks):
        if idx > 0:
            pieces.append("\n\n")
            cursor += 2
        start = cursor
        pieces.append(block.text)
        cursor += len(block.text)
        offsets.append((block, start, cursor))

    raw_text = "".join(pieces)
    chunks: list[ChunkRecord] = []
    chunk_index = 0

    for block, b_start, b_end in offsets:
        if block.chunk_type in ("table", "equation"):
            for rel_s, rel_e in _split_long_block_by_lines(
                block.text, HARD_STRUCTURED_BLOCK_TOKENS
            ):
                abs_s = b_start + rel_s
                abs_e = b_start + rel_e
                slice_text = raw_text[abs_s:abs_e]
                chunks.append(
                    ChunkRecord(
                        chunk_id=make_chunk_id(doc_id, page_number, chunk_index),
                        doc_id=doc_id,
                        page_number=page_number,
                        chunk_index=chunk_index,
                        section_path=section_path,
                        text=slice_text,
                        char_start=abs_s,
                        char_end=abs_e,
                        token_count=estimate_tokens(slice_text),
                        chunk_type=block.chunk_type,
                        parse_tier=2,
                        content_hash=hashlib.sha256(slice_text.encode("utf-8")).hexdigest(),
                    )
                )
                chunk_index += 1
        elif block.chunk_type == "heading":
            slice_text = raw_text[b_start:b_end]
            chunks.append(
                ChunkRecord(
                    chunk_id=make_chunk_id(doc_id, page_number, chunk_index),
                    doc_id=doc_id,
                    page_number=page_number,
                    chunk_index=chunk_index,
                    section_path=section_path,
                    text=slice_text,
                    char_start=b_start,
                    char_end=b_end,
                    token_count=estimate_tokens(slice_text),
                    chunk_type="heading",
                    parse_tier=2,
                    content_hash=hashlib.sha256(slice_text.encode("utf-8")).hexdigest(),
                )
            )
            chunk_index += 1
        else:
            prose_chunks = chunk_page_text(
                doc_id=doc_id,
                page_number=page_number,
                raw_text=block.text,
                section_path=section_path,
                target_tokens=TARGET_CHUNK_TOKENS,
                max_tokens=MAX_CHUNK_TOKENS,
                overlap_tokens=OVERLAP_CHUNK_TOKENS,
            )
            for pc in prose_chunks:
                abs_s = b_start + pc.char_start
                abs_e = b_start + pc.char_end
                slice_text = raw_text[abs_s:abs_e]
                chunks.append(
                    ChunkRecord(
                        chunk_id=make_chunk_id(doc_id, page_number, chunk_index),
                        doc_id=doc_id,
                        page_number=page_number,
                        chunk_index=chunk_index,
                        section_path=section_path,
                        text=slice_text,
                        char_start=abs_s,
                        char_end=abs_e,
                        token_count=estimate_tokens(slice_text),
                        chunk_type="text",
                        parse_tier=2,
                        content_hash=hashlib.sha256(slice_text.encode("utf-8")).hexdigest(),
                    )
                )
                chunk_index += 1

    page_record = PageRecord(
        doc_id=doc_id,
        page_number=page_number,
        raw_text=raw_text,
        char_count=len(raw_text),
        has_embedded_text=has_embedded_text,
        needs_deep_parse=False,
        parse_tier=2,
        section_path=section_path,
    )
    return (page_record, chunks)


def upgrade_documents_tier2(
    storage: FolioStorage,
    *,
    doc_ids: Sequence[str] | None = None,
    force_deep: bool = False,
    embed_fn: EmbedFn | None = None,
    parser: DeepParser | None = None,
    device: str | None = None,
) -> DeepUpgradeReport:
    """Upgrade flagged pages (or full documents when ``force_deep=True``) to Tier 2."""
    resolved_device = detect_accelerator(device)
    if parser is None and not is_docling_available():
        return DeepUpgradeReport(
            upgraded_docs=0,
            upgraded_pages=0,
            total_chunks=0,
            device=resolved_device,
            status=DOCLING_INSTALL_HINT,
            documents=(),
        )

    active_parser: DeepParser = parser or DoclingParser()
    if doc_ids is not None:
        docs = []
        for did in doc_ids:
            rec = storage.get_document(did)
            if rec is None:
                raise DocumentNotFoundError(f"Document {did!r} not found.")
            docs.append(rec)
    else:
        docs = storage.list_documents()

    doc_results: list[DeepUpgradeDocResult] = []
    upgraded_docs = 0
    total_pages = 0
    total_chunks = 0

    for doc in docs:
        if force_deep:
            target_pages = list(range(1, doc.page_count + 1))
        else:
            target_pages = storage.get_flagged_page_numbers(doc.doc_id)

        if not target_pages:
            doc_results.append(
                DeepUpgradeDocResult(
                    doc_id=doc.doc_id,
                    status="skipped_no_flagged_pages",
                    device=resolved_device,
                    message="No pages flagged for Tier 2 deep parse.",
                )
            )
            continue

        pdf_path = Path(doc.file_path)
        if not pdf_path.is_file():
            doc_results.append(
                DeepUpgradeDocResult(
                    doc_id=doc.doc_id,
                    status="error",
                    device=resolved_device,
                    message=f"Source PDF no longer found at {doc.file_path}",
                )
            )
            continue

        existing_pages = {p.page_number: p for p in storage.get_pages(doc.doc_id)}
        needs_ocr = any(
            (pno in existing_pages and not existing_pages[pno].has_embedded_text)
            for pno in target_pages
        )

        try:
            parsed_map = active_parser.parse_pages(
                pdf_path,
                page_numbers=target_pages,
                device=resolved_device,
                enable_ocr=needs_ocr or force_deep,
            )

            upgraded_page_records: list[PageRecord] = []
            upgraded_chunks: list[ChunkRecord] = []
            for pno in target_pages:
                prev = existing_pages.get(pno)
                section = prev.section_path if prev is not None else ""
                has_embedded = prev.has_embedded_text if prev is not None else False
                parsed = parsed_map.get(pno)
                if parsed is None:
                    # Keep previous text if deep parser produced nothing, but clear flag.
                    upgraded_page_records.append(
                        PageRecord(
                            doc_id=doc.doc_id,
                            page_number=pno,
                            raw_text=prev.raw_text if prev is not None else "",
                            char_count=prev.char_count if prev is not None else 0,
                            has_embedded_text=has_embedded,
                            needs_deep_parse=False,
                            parse_tier=2,
                            section_path=section,
                        )
                    )
                    continue

                p_rec, p_chunks = chunk_deep_page(
                    doc_id=doc.doc_id,
                    page_number=pno,
                    page_result=parsed,
                    section_path=section,
                    has_embedded_text=has_embedded,
                )
                upgraded_page_records.append(p_rec)
                upgraded_chunks.extend(p_chunks)

            embeddings: list[list[float]] | None = None
            if embed_fn is not None and upgraded_chunks:
                embeddings = embed_fn([c.text for c in upgraded_chunks])

            storage.upgrade_pages_tier2(
                doc.doc_id,
                upgraded_page_records,
                upgraded_chunks,
                embeddings,
            )
            upgraded_docs += 1
            total_pages += len(upgraded_page_records)
            total_chunks += len(upgraded_chunks)
            doc_results.append(
                DeepUpgradeDocResult(
                    doc_id=doc.doc_id,
                    status="upgraded",
                    upgraded_pages=tuple(target_pages),
                    chunk_count=len(upgraded_chunks),
                    device=resolved_device,
                )
            )
        except Exception as exc:
            doc_results.append(
                DeepUpgradeDocResult(
                    doc_id=doc.doc_id,
                    status="error",
                    device=resolved_device,
                    message=str(exc),
                )
            )

    summary_status = (
        f"upgraded ({total_pages} pages on {resolved_device})"
        if total_pages > 0
        else "no_flagged_pages"
    )
    return DeepUpgradeReport(
        upgraded_docs=upgraded_docs,
        upgraded_pages=total_pages,
        total_chunks=total_chunks,
        device=resolved_device,
        status=summary_status,
        documents=tuple(doc_results),
    )


def upgrade_documents_tier2_background(
    db_path: Path | str,
    *,
    embedding_dim: int,
    embedding_model: str,
    embed_fn: EmbedFn | None = None,
    doc_ids: Sequence[str] | None = None,
    force_deep: bool = False,
    parser: DeepParser | None = None,
    device: str | None = None,
) -> Future[DeepUpgradeReport]:
    """Run Tier 2 upgrade asynchronously on a separate SQLite WAL connection."""
    if str(db_path) == ":memory:":
        raise ValueError("Background Tier 2 upgrade requires a file-backed SQLite database.")

    def _worker() -> DeepUpgradeReport:
        with FolioStorage(
            db_path,
            embedding_dim=embedding_dim,
            embedding_model=embedding_model,
        ) as bg_storage:
            return upgrade_documents_tier2(
                bg_storage,
                doc_ids=doc_ids,
                force_deep=force_deep,
                embed_fn=embed_fn,
                parser=parser,
                device=device,
            )

    return _BG_EXECUTOR.submit(_worker)
