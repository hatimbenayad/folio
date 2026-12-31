"""Lean 5-tool MCP stdio server for Folio (~<=800 tokens total tool schema budget)."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any, Literal

from folio.config import DEFAULT_READ_MAX_TOKENS, DEFAULT_TOP_K
from folio.embeddings import EmbeddingProvider, create_embedder
from folio.engine import FolioEngine
from folio.models import ClaimStatus, FolioError


def _compact_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _create_mcp_instance(name: str, instructions: str) -> Any:
    """Support official mcp 2.x (MCPServer) with graceful fallback to mcp 1.x (FastMCP)."""
    try:
        mod = importlib.import_module("mcp.server.mcpserver")
        return mod.MCPServer(name=name, instructions=instructions)
    except (ImportError, AttributeError):
        legacy = importlib.import_module("mcp.server.fastmcp")
        return legacy.FastMCP(name=name, instructions=instructions)


def create_mcp_server(
    *,
    db_path: Path | str | None = None,
    use_global: bool = False,
    embedder: EmbeddingProvider | None = None,
) -> Any:
    """Create Folio's lean 5-tool MCP server adhering to Spec 05."""
    shared_embedder = embedder or create_embedder()
    server = _create_mcp_instance(
        name="folio",
        instructions="Local PDF memory: doc_map -> search (stubs) -> read_passage -> ledger.",
    )

    def _open_engine() -> FolioEngine:
        return FolioEngine(
            db_path=db_path,
            use_global=use_global,
            embedder=shared_embedder,
        )

    def ingest_tool(
        paths: list[str],
        deep: bool = False,
        prune: bool = False,
    ) -> str:
        try:
            with _open_engine() as engine:
                report = engine.ingest(paths, deep=deep, prune=prune)
            return _compact_json(report.to_dict())
        except (FolioError, ValueError) as exc:
            return _compact_json({"error": str(exc)})

    def doc_map_tool(doc_id: str | None = None) -> str:
        try:
            with _open_engine() as engine:
                docs = engine.doc_map(doc_id=doc_id)
            return _compact_json({"documents": [d.to_map_dict() for d in docs]})
        except (FolioError, ValueError) as exc:
            return _compact_json({"error": str(exc)})

    def search_tool(
        query: str,
        doc_id: str | None = None,
        page: int | None = None,
        section: str | None = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> str:
        try:
            with _open_engine() as engine:
                res = engine.search(
                    query,
                    doc_id=doc_id,
                    page=page,
                    section=section,
                    top_k=top_k,
                )
            return _compact_json(res.to_dict())
        except (FolioError, ValueError) as exc:
            return _compact_json({"error": str(exc)})

    def read_passage_tool(
        doc_id: str,
        chunk_id: str | None = None,
        page: int | None = None,
        page_end: int | None = None,
        max_tokens: int = DEFAULT_READ_MAX_TOKENS,
    ) -> str:
        try:
            with _open_engine() as engine:
                passage = engine.read_passage(
                    doc_id,
                    chunk_id=chunk_id,
                    page=page,
                    page_end=page_end,
                    max_tokens=max_tokens,
                )
            return _compact_json(passage.to_dict())
        except (FolioError, ValueError) as exc:
            return _compact_json({"error": str(exc)})

    def ledger_tool(
        action: Literal["list", "add", "verify", "conflicts"] = "list",
        doc_id: str | None = None,
        page_number: int | None = None,
        chunk_id: str | None = None,
        verbatim_quote: str | None = None,
        claim_text: str | None = None,
        status: ClaimStatus | None = None,
        conflicts_with_claim_id: str | None = None,
        topic: str | None = None,
        limit: int = 50,
    ) -> str:
        try:
            with _open_engine() as engine:
                if action == "list":
                    claims = engine.list_claims(
                        doc_id=doc_id,
                        status=status,
                        topic=topic,
                        limit=limit,
                    )
                    return _compact_json({"claims": [c.to_dict() for c in claims]})

                if action == "conflicts":
                    conflicts = engine.list_conflicts(limit=limit)
                    return _compact_json({"conflicts": [c.to_dict() for c in conflicts]})

                if action == "verify":
                    report = engine.verify_ledger(doc_id=doc_id)
                    return _compact_json(report.to_dict())

                if action == "add":
                    if (
                        doc_id is None
                        or page_number is None
                        or chunk_id is None
                        or verbatim_quote is None
                        or claim_text is None
                    ):
                        return _compact_json(
                            {
                                "error": (
                                    "action='add' requires doc_id, page_number, chunk_id, "
                                    "verbatim_quote, and claim_text."
                                )
                            }
                        )
                    claim = engine.add_claim(
                        doc_id=doc_id,
                        page_number=page_number,
                        chunk_id=chunk_id,
                        verbatim_quote=verbatim_quote,
                        claim_text=claim_text,
                        status=status or "verified",
                        conflicts_with_claim_id=conflicts_with_claim_id,
                        topic=topic or "",
                    )
                    return _compact_json(claim.to_dict())

                return _compact_json({"error": f"Unknown ledger action {action!r}."})
        except (FolioError, ValueError) as exc:
            return _compact_json({"error": str(exc)})

    server.add_tool(
        ingest_tool,
        name="ingest",
        description="Ingest PDFs/folders (Tier 1 instant; optional deep parse).",
        structured_output=False,
    )
    server.add_tool(
        doc_map_tool,
        name="doc_map",
        description="List indexed PDFs, metadata, and TOC outlines.",
        structured_output=False,
    )
    server.add_tool(
        search_tool,
        name="search",
        description="Hybrid FTS5+vector search returning compact stubs (<=120 tok).",
        structured_output=False,
    )
    server.add_tool(
        read_passage_tool,
        name="read_passage",
        description="Read exact verbatim chunk/page text capped by max_tokens.",
        structured_output=False,
    )
    server.add_tool(
        ledger_tool,
        name="ledger",
        description="List, add, verify, or list conflicts in Evidence Ledger.",
        structured_output=False,
    )

    return server


def run_mcp_server(
    *,
    db_path: Path | str | None = None,
    use_global: bool = False,
) -> None:
    """Start the Folio MCP server over stdio transport."""
    server = create_mcp_server(db_path=db_path, use_global=use_global)
    server.run(transport="stdio")
