"""Folio CLI entry point (typer + rich) with compact --json agent mode."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from folio import __version__
from folio.benchmark import BenchmarkScale, run_benchmark
from folio.config import DEFAULT_READ_MAX_TOKENS, DEFAULT_TOP_K
from folio.engine import FolioEngine
from folio.mcp_server import run_mcp_server
from folio.models import ClaimStatus, FolioError
from folio.skill import get_skill_markdown

app = typer.Typer(
    name="folio",
    help="Local-first, verifiable PDF memory and retrieval engine for AI agents.",
    no_args_is_help=True,
)
ledger_app = typer.Typer(
    name="ledger",
    help="Manage verifiable cross-session Evidence Ledger claims and conflicts.",
    no_args_is_help=True,
)
app.add_typer(ledger_app, name="ledger")

_console = Console()
_err_console = Console(stderr=True)


@dataclass
class _CliState:
    db_path: Path | None = None
    use_global: bool = False


def _resolve_opts(
    ctx: typer.Context,
    db: Path | None,
    use_global: bool,
) -> tuple[Path | None, bool]:
    state = ctx.obj if isinstance(ctx.obj, _CliState) else _CliState()
    return (db if db is not None else state.db_path, use_global or state.use_global)


def _emit_json(payload: Any) -> None:
    typer.echo(json.dumps(payload, ensure_ascii=False))


def _fail(message: str, *, as_json: bool) -> None:
    if as_json:
        typer.echo(json.dumps({"error": message}, ensure_ascii=False))
    else:
        _err_console.print(f"[red]Error:[/red] {message}")
    raise typer.Exit(code=1)


DbOption = Annotated[
    Path | None,
    typer.Option("--db", help="Explicit path to SQLite database file."),
]
GlobalOption = Annotated[
    bool,
    typer.Option("--global", "-g", help="Use global database (~/.folio/memory.db)."),
]
JsonOption = Annotated[
    bool,
    typer.Option("--json", help="Emit compact machine-readable JSON."),
]


@app.callback()
def main(
    ctx: typer.Context,
    db: DbOption = None,
    use_global: GlobalOption = False,
) -> None:
    """Folio: local-first, verifiable PDF memory for AI agents."""
    ctx.obj = _CliState(db_path=db, use_global=use_global)


@app.command("version")
def version_cmd() -> None:
    """Print the installed Folio version."""
    typer.echo(f"folio {__version__}")


@app.command("init")
def init_cmd(
    ctx: typer.Context,
    db: DbOption = None,
    use_global: GlobalOption = False,
    as_json: JsonOption = False,
) -> None:
    """Initialize a Folio SQLite database (.folio/memory.db)."""
    db_path, is_global = _resolve_opts(ctx, db, use_global)
    try:
        with FolioEngine(db_path=db_path, use_global=is_global) as engine:
            stats = engine.status()
    except (FolioError, ValueError) as exc:
        _fail(str(exc), as_json=as_json)

    if as_json:
        _emit_json(stats)
        return
    _console.print(f"[green]Initialized Folio DB:[/green] {stats['db_path']}")


@app.command("ingest")
def ingest_cmd(
    ctx: typer.Context,
    paths: Annotated[list[Path], typer.Argument(help="PDF files or folders to ingest.")],
    deep: Annotated[
        bool,
        typer.Option("--deep", help="Run optional Tier 2 Docling deep parse on flagged pages."),
    ] = False,
    force_deep: Annotated[
        bool,
        typer.Option("--force-deep", help="Upgrade all pages (not just flagged) with --deep."),
    ] = False,
    prune: Annotated[
        bool,
        typer.Option("--prune", help="Remove deleted PDFs under ingested folders."),
    ] = False,
    db: DbOption = None,
    use_global: GlobalOption = False,
    as_json: JsonOption = False,
) -> None:
    """Ingest PDF files or folders into local SQLite memory."""
    db_path, is_global = _resolve_opts(ctx, db, use_global)
    try:
        with FolioEngine(db_path=db_path, use_global=is_global) as engine:
            report = engine.ingest(paths, deep=deep, force_deep=force_deep, prune=prune)
    except (FolioError, ValueError) as exc:
        _fail(str(exc), as_json=as_json)

    if as_json:
        _emit_json(report.to_dict())
        return

    table = Table(title="Folio Ingestion Report")
    table.add_column("Status")
    table.add_column("Doc ID")
    table.add_column("Pages", justify="right")
    table.add_column("Chunks", justify="right")
    table.add_column("File")
    for item in report.files:
        table.add_row(
            item.status,
            item.doc_id or "-",
            str(item.page_count),
            str(item.chunk_count),
            item.file_path,
        )
    _console.print(table)
    _console.print(
        f"added={report.added} updated={report.updated} unchanged={report.skipped_unchanged} "
        f"duplicate={report.skipped_duplicate} pruned={report.pruned} errors={report.errors}"
    )


@app.command("upgrade")
def upgrade_cmd(
    ctx: typer.Context,
    doc_id: Annotated[str | None, typer.Argument(help="Optional doc_id to upgrade.")] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Upgrade all pages instead of only flagged pages."),
    ] = False,
    device: Annotated[
        str | None,
        typer.Option("--device", help="Accelerator override: auto | cuda | mps | cpu."),
    ] = None,
    db: DbOption = None,
    use_global: GlobalOption = False,
    as_json: JsonOption = False,
) -> None:
    """Upgrade flagged or complex pages using Tier 2 Docling deep parsing."""
    db_path, is_global = _resolve_opts(ctx, db, use_global)
    try:
        with FolioEngine(db_path=db_path, use_global=is_global) as engine:
            report = engine.upgrade_deep(doc_id=doc_id, force=force, device=device)
    except (FolioError, ValueError) as exc:
        _fail(str(exc), as_json=as_json)

    if as_json:
        _emit_json(report.to_dict())
        return

    _console.print(
        f"status={report.status} upgraded_docs={report.upgraded_docs} "
        f"upgraded_pages={report.upgraded_pages} chunks={report.total_chunks} "
        f"device={report.device}"
    )


@app.command("map")
def map_cmd(
    ctx: typer.Context,
    doc_id: Annotated[str | None, typer.Argument(help="Optional doc_id filter.")] = None,
    db: DbOption = None,
    use_global: GlobalOption = False,
    as_json: JsonOption = False,
) -> None:
    """List indexed PDF documents, metadata, and hierarchical TOC outlines."""
    db_path, is_global = _resolve_opts(ctx, db, use_global)
    try:
        with FolioEngine(db_path=db_path, use_global=is_global) as engine:
            docs = engine.doc_map(doc_id=doc_id)
    except (FolioError, ValueError) as exc:
        _fail(str(exc), as_json=as_json)

    if as_json:
        _emit_json({"documents": [d.to_map_dict() for d in docs]})
        return

    if not docs:
        _console.print("No documents indexed. Run `folio ingest <path>` first.")
        return

    for doc in docs:
        toc_lines = (
            "\n".join(
                f"{'  ' * (entry.level - 1)}- {entry.title} (p.{entry.page})" for entry in doc.toc
            )
            if doc.toc
            else "(no embedded TOC)"
        )
        _console.print(
            Panel(
                f"Title: {doc.title}\nPages: {doc.page_count} | Tier: {doc.parse_tier}\n"
                f"Path: {doc.file_path}\nTOC:\n{toc_lines}",
                title=doc.doc_id,
            )
        )


@app.command("search")
def search_cmd(
    ctx: typer.Context,
    query: Annotated[str, typer.Argument(help="Search query text.")],
    doc_id: Annotated[str | None, typer.Option("--doc", help="Filter by doc_id.")] = None,
    page: Annotated[int | None, typer.Option("--page", help="Filter by 1-based page.")] = None,
    section: Annotated[
        str | None, typer.Option("--section", help="Filter by section substring.")
    ] = None,
    top_k: Annotated[
        int, typer.Option("--top-k", "-k", help="Maximum compact stubs to return (1..20).")
    ] = DEFAULT_TOP_K,
    db: DbOption = None,
    use_global: GlobalOption = False,
    as_json: JsonOption = False,
) -> None:
    """Hybrid FTS5 + sqlite-vec RRF search returning compact stubs only."""
    db_path, is_global = _resolve_opts(ctx, db, use_global)
    try:
        with FolioEngine(db_path=db_path, use_global=is_global) as engine:
            res = engine.search(query, doc_id=doc_id, page=page, section=section, top_k=top_k)
    except (FolioError, ValueError) as exc:
        _fail(str(exc), as_json=as_json)

    if as_json:
        _emit_json(res.to_dict())
        return

    table = Table(title=f"Search: {res.query} ({res.total_candidates} candidates)")
    table.add_column("Chunk ID")
    table.add_column("Page", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Snippet")
    for stub in res.results:
        table.add_row(stub.chunk_id, str(stub.page), f"{stub.score:.5f}", stub.snippet)
    _console.print(table)


@app.command("read")
def read_cmd(
    ctx: typer.Context,
    doc_id: Annotated[str, typer.Argument(help="Document ID.")],
    chunk_id: Annotated[str | None, typer.Option("--chunk", help="Exact chunk_id.")] = None,
    page: Annotated[int | None, typer.Option("--page", help="Start 1-based page number.")] = None,
    page_end: Annotated[
        int | None, typer.Option("--page-end", help="Inclusive end page number.")
    ] = None,
    max_tokens: Annotated[
        int,
        typer.Option("--max-tokens", help="Hard token cap (1..4000)."),
    ] = DEFAULT_READ_MAX_TOKENS,
    neighbors: Annotated[
        int,
        typer.Option("--neighbors", help="Adjacent chunks on same page (0..2)."),
    ] = 0,
    db: DbOption = None,
    use_global: GlobalOption = False,
    as_json: JsonOption = False,
) -> None:
    """Hydrate exact verbatim page or chunk text with a hard max_tokens cap."""
    db_path, is_global = _resolve_opts(ctx, db, use_global)
    try:
        with FolioEngine(db_path=db_path, use_global=is_global) as engine:
            passage = engine.read_passage(
                doc_id,
                chunk_id=chunk_id,
                page=page,
                page_end=page_end,
                max_tokens=max_tokens,
                neighbor_chunks=neighbors,
            )
    except (FolioError, ValueError) as exc:
        _fail(str(exc), as_json=as_json)

    if as_json:
        _emit_json(passage.to_dict())
        return

    header = (
        f"{passage.doc_id} | p.{passage.page}"
        + (f"-{passage.page_end}" if passage.page_end != passage.page else "")
        + f" | {passage.returned_tokens}/{passage.total_tokens} tok"
        + (" [TRUNCATED]" if passage.truncated else "")
    )
    _console.print(Panel(passage.text, title=header))


@ledger_app.command("add")
def ledger_add_cmd(
    ctx: typer.Context,
    doc_id: Annotated[str, typer.Option("--doc", help="Source doc_id.")],
    page: Annotated[int, typer.Option("--page", help="1-based source page number.")],
    chunk_id: Annotated[str, typer.Option("--chunk", help="Exact source chunk_id.")],
    quote: Annotated[str, typer.Option("--quote", help="Exact verbatim quote from source chunk.")],
    claim: Annotated[str, typer.Option("--claim", help="Concise claim statement.")],
    status: Annotated[
        ClaimStatus,
        typer.Option("--status", help="verified | uncertain | conflicting."),
    ] = "verified",
    conflicts_with: Annotated[
        str | None,
        typer.Option("--conflicts-with", help="Existing claim_id this claim contradicts."),
    ] = None,
    topic: Annotated[str, typer.Option("--topic", help="Optional topic tag.")] = "",
    strict: Annotated[
        bool,
        typer.Option("--strict", help="Fail instead of auto-downgrading mismatched quotes."),
    ] = False,
    db: DbOption = None,
    use_global: GlobalOption = False,
    as_json: JsonOption = False,
) -> None:
    """Verify a quote against its source chunk and record a claim in the Evidence Ledger."""
    db_path, is_global = _resolve_opts(ctx, db, use_global)
    try:
        with FolioEngine(db_path=db_path, use_global=is_global) as engine:
            entry = engine.add_claim(
                doc_id=doc_id,
                page_number=page,
                chunk_id=chunk_id,
                verbatim_quote=quote,
                claim_text=claim,
                status=status,
                conflicts_with_claim_id=conflicts_with,
                topic=topic,
                strict=strict,
            )
    except (FolioError, ValueError) as exc:
        _fail(str(exc), as_json=as_json)

    if as_json:
        _emit_json(entry.to_dict())
        return
    _console.print(
        f"[green]Recorded[/green] {entry.claim_id} "
        f"(status={entry.status}, note={entry.verification_note})"
    )


@ledger_app.command("list")
def ledger_list_cmd(
    ctx: typer.Context,
    doc_id: Annotated[str | None, typer.Option("--doc", help="Filter by doc_id.")] = None,
    status: Annotated[
        ClaimStatus | None,
        typer.Option("--status", help="Filter by status (verified|uncertain|conflicting)."),
    ] = None,
    topic: Annotated[str | None, typer.Option("--topic", help="Filter by topic.")] = None,
    limit: Annotated[int, typer.Option("--limit", help="Maximum rows (1..200).")] = 50,
    db: DbOption = None,
    use_global: GlobalOption = False,
    as_json: JsonOption = False,
) -> None:
    """List persisted Evidence Ledger claims across sessions."""
    db_path, is_global = _resolve_opts(ctx, db, use_global)
    try:
        with FolioEngine(db_path=db_path, use_global=is_global) as engine:
            claims = engine.list_claims(doc_id=doc_id, status=status, topic=topic, limit=limit)
    except (FolioError, ValueError) as exc:
        _fail(str(exc), as_json=as_json)

    if as_json:
        _emit_json({"claims": [c.to_dict() for c in claims]})
        return

    table = Table(title=f"Evidence Ledger ({len(claims)} claims)")
    table.add_column("Claim ID")
    table.add_column("Status")
    table.add_column("Source")
    table.add_column("Claim")
    for item in claims:
        table.add_row(
            item.claim_id,
            item.status,
            f"{item.doc_id} p.{item.page_number}",
            item.claim_text,
        )
    _console.print(table)


@ledger_app.command("verify")
def ledger_verify_cmd(
    ctx: typer.Context,
    doc_id: Annotated[str | None, typer.Option("--doc", help="Optional doc_id filter.")] = None,
    db: DbOption = None,
    use_global: GlobalOption = False,
    as_json: JsonOption = False,
) -> None:
    """Re-verify stored Evidence Ledger claims against current chunks."""
    db_path, is_global = _resolve_opts(ctx, db, use_global)
    try:
        with FolioEngine(db_path=db_path, use_global=is_global) as engine:
            report = engine.verify_ledger(doc_id=doc_id)
    except (FolioError, ValueError) as exc:
        _fail(str(exc), as_json=as_json)

    if as_json:
        _emit_json(report.to_dict())
        return
    _console.print(
        f"checked={report.total_checked} valid={report.valid_quotes} "
        f"downgraded={report.downgraded_count} conflicting={report.conflicting_count}"
    )


@ledger_app.command("conflicts")
def ledger_conflicts_cmd(
    ctx: typer.Context,
    limit: Annotated[int, typer.Option("--limit", help="Maximum rows (1..200).")] = 100,
    db: DbOption = None,
    use_global: GlobalOption = False,
    as_json: JsonOption = False,
) -> None:
    """List all active conflicting Evidence Ledger claims."""
    db_path, is_global = _resolve_opts(ctx, db, use_global)
    try:
        with FolioEngine(db_path=db_path, use_global=is_global) as engine:
            conflicts = engine.list_conflicts(limit=limit)
    except (FolioError, ValueError) as exc:
        _fail(str(exc), as_json=as_json)

    if as_json:
        _emit_json({"conflicts": [c.to_dict() for c in conflicts]})
        return

    table = Table(title=f"Ledger Conflicts ({len(conflicts)} entries)")
    table.add_column("Claim ID")
    table.add_column("Conflicts With")
    table.add_column("Source")
    table.add_column("Claim")
    for item in conflicts:
        table.add_row(
            item.claim_id,
            item.conflicts_with_claim_id or "-",
            f"{item.doc_id} p.{item.page_number}",
            item.claim_text,
        )
    _console.print(table)


@app.command("remove")
def remove_cmd(
    ctx: typer.Context,
    doc_id: Annotated[str, typer.Argument(help="Document ID to remove.")],
    db: DbOption = None,
    use_global: GlobalOption = False,
    as_json: JsonOption = False,
) -> None:
    """Remove an indexed PDF document, its pages, chunks, and vectors."""
    db_path, is_global = _resolve_opts(ctx, db, use_global)
    try:
        with FolioEngine(db_path=db_path, use_global=is_global) as engine:
            removed = engine.remove(doc_id)
    except (FolioError, ValueError) as exc:
        _fail(str(exc), as_json=as_json)

    if as_json:
        _emit_json({"doc_id": doc_id, "removed": removed})
        return
    if removed:
        _console.print(f"[green]Removed[/green] {doc_id}")
    else:
        _console.print(f"[yellow]Not found:[/yellow] {doc_id}")


@app.command("status")
def status_cmd(
    ctx: typer.Context,
    db: DbOption = None,
    use_global: GlobalOption = False,
    as_json: JsonOption = False,
) -> None:
    """Show Folio database location, counts, and embedding model."""
    db_path, is_global = _resolve_opts(ctx, db, use_global)
    try:
        with FolioEngine(db_path=db_path, use_global=is_global) as engine:
            stats = engine.status()
    except (FolioError, ValueError) as exc:
        _fail(str(exc), as_json=as_json)

    if as_json:
        _emit_json(stats)
        return

    table = Table(title="Folio Status")
    table.add_column("Metric")
    table.add_column("Value")
    for key, val in stats.items():
        table.add_row(key, str(val))
    _console.print(table)


@app.command("skill")
def skill_cmd(
    write: Annotated[
        Path | None,
        typer.Option("--write", help="Write SKILL.md to target path instead of stdout."),
    ] = None,
) -> None:
    """Print or export Folio's <200-token universal agent SKILL.md."""
    content = get_skill_markdown()
    if write is not None:
        write.parent.mkdir(parents=True, exist_ok=True)
        write.write_text(content, encoding="utf-8")
        _console.print(f"[green]Wrote SKILL.md to[/green] {write}")
        return
    typer.echo(content, nl=False)


@app.command("bench")
def bench_cmd(
    scale: Annotated[
        BenchmarkScale,
        typer.Option("--scale", help="Corpus size: small (4 PDFs) or medium (6 PDFs, 36 pages)."),
    ] = "medium",
    embedder: Annotated[
        str,
        typer.Option("--embedder", help="Embedder backend: fastembed | hash."),
    ] = "hash",
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", help="Top-k retrieval depth (1..20)."),
    ] = DEFAULT_TOP_K,
    markdown_out: Annotated[
        Path | None,
        typer.Option("--markdown-out", help="Optional path to write Markdown report."),
    ] = None,
    json_out: Annotated[
        Path | None,
        typer.Option("--json-out", help="Optional path to write JSON report."),
    ] = None,
    as_json: JsonOption = False,
) -> None:
    """Run reproducible Raw PDF vs. Naive Markdown vs. Folio benchmark suite."""
    try:
        report = run_benchmark(scale=scale, embedder_kind=embedder, top_k=top_k)
    except (FolioError, ValueError) as exc:
        _fail(str(exc), as_json=as_json)

    if markdown_out is not None:
        markdown_out.parent.mkdir(parents=True, exist_ok=True)
        markdown_out.write_text(report.to_markdown(), encoding="utf-8")
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    if as_json:
        _emit_json(report.to_dict())
        return
    typer.echo(report.to_markdown())


@app.command("mcp")
def mcp_cmd(
    ctx: typer.Context,
    db: DbOption = None,
    use_global: GlobalOption = False,
) -> None:
    """Run Folio's lean 5-tool MCP server over stdio."""
    db_path, is_global = _resolve_opts(ctx, db, use_global)
    run_mcp_server(db_path=db_path, use_global=is_global)
