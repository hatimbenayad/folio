"""Shared offline pytest fixtures including programmatic PyMuPDF PDF builders."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import pymupdf
import pytest

PdfPageSpec = str
TocSpec = Sequence[tuple[int, str, int]]
PdfFactory = Callable[..., Path]


@pytest.fixture
def make_pdf(tmp_path: Path) -> PdfFactory:
    """Return a helper that generates deterministic multi-page PDFs via PyMuPDF."""

    def _create(
        filename: str,
        pages: Sequence[PdfPageSpec],
        *,
        title: str = "",
        author: str = "",
        toc: TocSpec | None = None,
        subdir: str | None = None,
    ) -> Path:
        target_dir = tmp_path / subdir if subdir else tmp_path
        target_dir.mkdir(parents=True, exist_ok=True)
        out_path = target_dir / filename

        doc = pymupdf.open()
        for page_text in pages:
            page = doc.new_page(width=595, height=842)
            if page_text:
                rect = pymupdf.Rect(36, 36, 559, 806)
                for fontsize in (11, 9, 7, 5):
                    rc = page.insert_textbox(rect, page_text, fontsize=fontsize, fontname="helv")
                    if rc >= 0:
                        break

        if title or author:
            doc.set_metadata({"title": title, "author": author})
        if toc:
            doc.set_toc([[level, heading, page_num] for level, heading, page_num in toc])

        doc.save(out_path)
        doc.close()
        return out_path

    return _create
