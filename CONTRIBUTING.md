# Contributing to Folio

Thank you for contributing to **Folio**! This project follows **AI-DLC (AI-Driven Development Lifecycle)**, **SDD (Specification-Driven Development)**, and strict **GitFlow**.

---

## 1. Development Workflow (SDD + GitFlow)

1. **Specifications First:** Before changing schemas, retrieval math, ledger verification semantics, or CLI/MCP contracts, update the relevant normative spec in [`docs/specs/`](docs/specs/).
2. **Branch from `develop`:**
   - Default branch is `develop`; `main` is reserved exclusively for tagged releases.
   - Use descriptive branch names tied to an issue:
     - `feat/<issue>-<short-slug>`
     - `fix/<issue>-<short-slug>`
     - `test/<issue>-<short-slug>`
     - `docs/<issue>-<short-slug>`
     - `chore/<issue>-<short-slug>`
3. **Conventional Commits:** Prefix commit messages (`feat(storage): ...`, `fix(retrieval): ...`, `test(e2e): ...`, `docs(readme): ...`).
4. **Pull Requests:** Target `develop`, reference `Closes #<issue>` in the PR body, and ensure the `quality` CI workflow passes before merging.

---

## 2. Local Setup & Quality Gates

Folio uses [`uv`](https://docs.astral.sh/uv/) for fast, reproducible Python 3.11+ environments.

```bash
git clone https://github.com/hatimbenayad/folio.git
cd folio
uv sync --group dev
```

Run all four quality gates locally before pushing:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src/
uv run pytest -v
```

> All tests generate programmatic multi-page PDFs in memory/temp directories via `PyMuPDF` and run offline without external APIs or paid services. Set `FOLIO_EMBEDDER=hash` for sub-second offline runs without ONNX weight downloads.

---

## 3. Non-Negotiable Engineering Guardrails

- **100% Local-First:** Never introduce paid APIs, cloud vector databases, or Docker requirements.
- **No Unbounded Outputs:** `search` must return compact stubs (`<=120` tokens/snippet) and `read_passage` must enforce `max_tokens <= 4000`.
- **Immutable Source Truth:** Evidence Ledger writes must never mutate `pages.raw_text` or `chunks.text`.
- **Lean Interfaces:** Keep `SKILL.md` strictly `<200` tokens and the MCP server at **<=5 tools**.
