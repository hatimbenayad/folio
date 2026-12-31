"""Packaged universal agent SKILL.md (<200 tokens) for zero-tax CLI workflows."""

from __future__ import annotations

SKILL_MD = """---
name: folio-pdf-memory
description: Local offline PDF memory & verifiable citations via folio CLI.
---

# Folio PDF Memory

Use `folio` CLI (`--json`) for offline PDF retrieval and cross-session verified claims:

1. `folio ingest <pdf-or-dir> --json` — index PDFs
2. `folio map [doc_id] --json` — list docs & TOC
3. `folio search "<query>" [--doc ID] [--top-k 5] --json` — compact stubs
4. `folio read <doc_id> --chunk <id> --max-tokens 800 --json` — exact text (or `--page N`)
5. `folio ledger list|verify|conflicts --json` — recall/audit claims
6. `folio ledger add --doc ID --page N --chunk CID --quote Q --claim C [--conflicts-with ID] --json`

Always cite `doc_id`, `page`, `chunk_id`. Copy quotes verbatim from `folio read`.
"""


def get_skill_markdown() -> str:
    """Return the canonical <200-token universal agent SKILL.md content."""
    return SKILL_MD
