"""Tests for Folio CLI, universal SKILL.md (<200 tokens), and lean 5-tool MCP server (Issue #7)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner

from folio.cli import app
from folio.embeddings import HashEmbedder
from folio.mcp_server import create_mcp_server
from folio.skill import get_skill_markdown
from folio.tokens import estimate_tokens

PdfFactory = Callable[..., Path]


def test_skill_md_token_budget_and_parity() -> None:
    packaged = get_skill_markdown()
    repo_skill = Path(__file__).resolve().parents[1] / "SKILL.md"
    assert repo_skill.is_file()
    assert repo_skill.read_text(encoding="utf-8") == packaged
    # Strict <200 token budget under conservative chars/4 estimator.
    assert estimate_tokens(packaged) < 200
    assert len(packaged.split()) < 150


def test_cli_full_json_workflow(
    tmp_path: Path, make_pdf: PdfFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FOLIO_EMBEDDER", "hash")
    pdf = make_pdf(
        "manual.pdf",
        [
            "Section 1 Intro: Folio stores local PDF memory inside a single SQLite file.",
            "Section 2 Limits: Hard token cap for read_passage is 4000 tokens maximum.",
        ],
        title="Folio Manual",
        toc=[(1, "Intro", 1), (1, "Limits", 2)],
    )
    db_path = tmp_path / ".folio" / "memory.db"
    runner = CliRunner()

    # init
    r_init = runner.invoke(app, ["init", "--db", str(db_path), "--json"])
    assert r_init.exit_code == 0, r_init.stdout
    assert json.loads(r_init.stdout)["documents"] == 0

    # ingest
    r_ing = runner.invoke(app, ["ingest", str(pdf), "--db", str(db_path), "--json"])
    assert r_ing.exit_code == 0, r_ing.stdout
    ing_data = json.loads(r_ing.stdout)
    assert ing_data["added"] == 1
    doc_id = ing_data["files"][0]["doc_id"]

    # map
    r_map = runner.invoke(app, ["map", "--db", str(db_path), "--json"])
    assert r_map.exit_code == 0
    map_data = json.loads(r_map.stdout)
    assert len(map_data["documents"]) == 1
    assert map_data["documents"][0]["doc_id"] == doc_id
    assert len(map_data["documents"][0]["toc"]) == 2

    # search (compact stubs)
    r_search = runner.invoke(
        app, ["search", "read_passage 4000 tokens", "--db", str(db_path), "--json"]
    )
    assert r_search.exit_code == 0
    search_data = json.loads(r_search.stdout)
    assert len(search_data["results"]) >= 1
    top = search_data["results"][0]
    assert top["doc_id"] == doc_id
    assert top["page"] == 2
    assert estimate_tokens(top["snippet"]) <= 120

    # read (verbatim bounded)
    r_read = runner.invoke(
        app,
        [
            "read",
            doc_id,
            "--chunk",
            top["chunk_id"],
            "--max-tokens",
            "200",
            "--db",
            str(db_path),
            "--json",
        ],
    )
    assert r_read.exit_code == 0
    read_data = json.loads(r_read.stdout)
    assert "4000 tokens maximum" in read_data["text"]
    assert read_data["truncated"] is False

    # ledger add -> list -> verify
    r_add = runner.invoke(
        app,
        [
            "ledger",
            "add",
            "--doc",
            doc_id,
            "--page",
            "2",
            "--chunk",
            top["chunk_id"],
            "--quote",
            "Hard token cap for read_passage is 4000 tokens maximum.",
            "--claim",
            "Maximum read_passage cap is 4000 tokens.",
            "--topic",
            "limits",
            "--db",
            str(db_path),
            "--json",
        ],
    )
    assert r_add.exit_code == 0, r_add.stdout
    added_claim = json.loads(r_add.stdout)
    assert added_claim["status"] == "verified"

    r_list = runner.invoke(
        app, ["ledger", "list", "--topic", "limits", "--db", str(db_path), "--json"]
    )
    assert r_list.exit_code == 0
    assert len(json.loads(r_list.stdout)["claims"]) == 1

    r_verify = runner.invoke(app, ["ledger", "verify", "--db", str(db_path), "--json"])
    assert r_verify.exit_code == 0
    assert json.loads(r_verify.stdout)["valid_quotes"] == 1

    # status & skill export
    r_status = runner.invoke(app, ["status", "--db", str(db_path), "--json"])
    assert r_status.exit_code == 0
    assert json.loads(r_status.stdout)["ledger_claims"] == 1

    skill_out = tmp_path / "exported" / "SKILL.md"
    r_skill = runner.invoke(app, ["skill", "--write", str(skill_out)])
    assert r_skill.exit_code == 0
    assert skill_out.read_text(encoding="utf-8") == get_skill_markdown()

    # remove
    r_rm = runner.invoke(app, ["remove", doc_id, "--db", str(db_path), "--json"])
    assert r_rm.exit_code == 0
    assert json.loads(r_rm.stdout)["removed"] is True


def test_mcp_server_tool_count_schema_budget_and_roundtrip(
    tmp_path: Path, make_pdf: PdfFactory
) -> None:
    pdf = make_pdf(
        "guide.pdf",
        ["Folio exposes exactly five lean MCP tools to avoid prompt schema tax."],
        title="MCP Guide",
        toc=[(1, "MCP Tools", 1)],
    )
    db_path = tmp_path / ".folio" / "memory.db"
    server = create_mcp_server(db_path=db_path, embedder=HashEmbedder(dimension=384))

    async def _run() -> None:
        tools = await server.list_tools()
        tool_names = [t.name for t in tools]
        assert len(tools) == 5
        assert tool_names == ["ingest", "doc_map", "search", "read_passage", "ledger"]

        # Verify total JSON schema footprint stays lean (~<=850 tokens across all 5 tools).
        schema_dump = json.dumps(
            [t.model_dump(by_alias=True, exclude_none=True) for t in tools],
            separators=(",", ":"),
        )
        assert estimate_tokens(schema_dump) <= 850, (
            f"MCP tool schema budget exceeded: {estimate_tokens(schema_dump)} tokens"
        )

        def _payload(res: object) -> dict[str, object]:
            content = getattr(res, "content", None)
            assert content is not None and len(content) >= 1
            text = getattr(content[0], "text", "")
            return dict(json.loads(text))

        # 1. ingest
        ing = _payload(await server.call_tool("ingest", {"paths": [str(pdf)]}))
        assert ing["added"] == 1
        files_list = ing["files"]
        assert isinstance(files_list, list)
        doc_id = str(files_list[0]["doc_id"])

        # 2. doc_map
        dmap = _payload(await server.call_tool("doc_map", {"doc_id": doc_id}))
        docs_list = dmap["documents"]
        assert isinstance(docs_list, list) and len(docs_list) == 1

        # 3. search
        sres = _payload(await server.call_tool("search", {"query": "five lean MCP tools"}))
        stubs = sres["results"]
        assert isinstance(stubs, list) and len(stubs) == 1
        chunk_id = str(stubs[0]["chunk_id"])

        # 4. read_passage
        pres = _payload(
            await server.call_tool(
                "read_passage",
                {"doc_id": doc_id, "chunk_id": chunk_id, "max_tokens": 200},
            )
        )
        assert "five lean MCP tools" in str(pres["text"])

        # 5. ledger (add + list + verify)
        ladd = _payload(
            await server.call_tool(
                "ledger",
                {
                    "action": "add",
                    "doc_id": doc_id,
                    "page_number": 1,
                    "chunk_id": chunk_id,
                    "verbatim_quote": "exposes exactly five lean MCP tools",
                    "claim_text": "Folio exposes exactly 5 MCP tools.",
                    "topic": "mcp",
                },
            )
        )
        assert ladd["status"] == "verified"

        llist = _payload(await server.call_tool("ledger", {"action": "list", "topic": "mcp"}))
        claims = llist["claims"]
        assert isinstance(claims, list) and len(claims) == 1

        lver = _payload(await server.call_tool("ledger", {"action": "verify"}))
        assert lver["valid_quotes"] == 1

    asyncio.run(_run())
