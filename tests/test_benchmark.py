"""Tests for Folio's reproducible benchmark suite (Issue #10)."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from folio.benchmark import run_benchmark
from folio.cli import app


def test_benchmark_folio_beats_raw_and_naive_on_tokens_and_citations(tmp_path: Path) -> None:
    report = run_benchmark(
        scale="small",
        embedder_kind="hash",
        top_k=5,
        context_budget_tokens=6000,
        work_dir=tmp_path / "bench_run",
    )
    assert report.doc_count == 4
    assert report.page_count == 16
    assert report.query_count >= 7
    assert len(report.methods) == 3

    by_name = {m.method: m for m in report.methods}
    raw = by_name["raw_pdf"]
    naive = by_name["naive_markdown"]
    folio = by_name["folio"]

    # Folio must slash token burn dramatically vs Raw PDF and stay leaner than Naive Markdown.
    assert folio.mean_tokens_per_query < naive.mean_tokens_per_query
    assert folio.mean_tokens_per_query < raw.mean_tokens_per_query
    assert folio.token_reduction_vs_raw_pct > 70.0

    # Folio must achieve high recall and exact 1-based page citation accuracy.
    assert folio.recall_at_k >= 0.90
    assert folio.page_citation_accuracy >= 0.85
    assert folio.page_citation_accuracy > raw.page_citation_accuracy
    assert folio.page_citation_accuracy > naive.page_citation_accuracy

    md = report.to_markdown()
    assert "| **folio** |" in md
    assert "| **raw_pdf** |" in md
    assert "| **naive_markdown** |" in md


def test_cli_bench_exports_json_and_markdown(tmp_path: Path) -> None:
    md_out = tmp_path / "reports" / "bench.md"
    json_out = tmp_path / "reports" / "bench.json"

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "bench",
            "--scale",
            "small",
            "--embedder",
            "hash",
            "--markdown-out",
            str(md_out),
            "--json-out",
            str(json_out),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.stdout
    payload = json.loads(res.stdout)
    assert payload["scale"] == "small"
    assert len(payload["methods"]) == 3

    assert md_out.is_file()
    assert json_out.is_file()
    assert json.loads(json_out.read_text(encoding="utf-8"))["doc_count"] == 4
    assert "Folio Benchmark Report" in md_out.read_text(encoding="utf-8")
