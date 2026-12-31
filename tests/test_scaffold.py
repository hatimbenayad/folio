"""Smoke tests verifying package scaffolding, path resolution, tokens, and PDF fixtures."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from typer.testing import CliRunner

from folio import __version__
from folio.cli import app
from folio.config import resolve_db_path
from folio.tokens import estimate_tokens, truncate_to_tokens


def test_version_and_cli_smoke() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_resolve_db_path_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FOLIO_DB", raising=False)

    # Default under cwd when no parent .folio/memory.db exists.
    project = tmp_path / "repo"
    nested = project / "src" / "pkg"
    nested.mkdir(parents=True)
    assert resolve_db_path(cwd=nested) == nested / ".folio" / "memory.db"

    # Ancestor discovery picks up existing project DB.
    parent_db = project / ".folio" / "memory.db"
    parent_db.parent.mkdir(parents=True)
    parent_db.write_bytes(b"")
    assert resolve_db_path(cwd=nested) == parent_db.resolve()

    # Environment variable overrides ancestor discovery.
    env_db = tmp_path / "env_memory.db"
    monkeypatch.setenv("FOLIO_DB", str(env_db))
    assert resolve_db_path(cwd=nested) == env_db.resolve()

    # Explicit db_path beats everything.
    explicit_db = tmp_path / "explicit.db"
    assert resolve_db_path(db_path=explicit_db, cwd=nested) == explicit_db.resolve()

    # Global flag points to ~/.folio/memory.db.
    assert (
        resolve_db_path(use_global=True, cwd=nested)
        == (Path.home() / ".folio" / "memory.db").resolve()
    )


def test_token_estimation_and_truncation() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2

    long_text = " ".join(f"word{i}" for i in range(100))
    truncated, was_truncated = truncate_to_tokens(long_text, max_tokens=20)
    assert was_truncated is True
    assert truncated.endswith("...")
    assert estimate_tokens(truncated) <= 20

    short_text = "exact short phrase"
    unchanged, was_truncated = truncate_to_tokens(short_text, max_tokens=50)
    assert was_truncated is False
    assert unchanged == short_text


def test_make_pdf_fixture(make_pdf: object) -> None:
    assert callable(make_pdf)
    pdf_path = make_pdf(
        "sample.pdf",
        ["Page one content for Folio.", "Page two content with TOC."],
        title="Sample Spec",
        author="Folio Test",
        toc=[(1, "Introduction", 1), (1, "Details", 2)],
    )
    assert isinstance(pdf_path, Path)
    assert pdf_path.is_file()
    with pymupdf.open(pdf_path) as doc:
        assert len(doc) == 2
        assert doc.get_toc(simple=True) == [[1, "Introduction", 1], [1, "Details", 2]]
        assert "Page one content" in doc[0].get_text("text")
