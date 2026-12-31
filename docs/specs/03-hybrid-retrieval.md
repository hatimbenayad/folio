# Spec 03: Local Embeddings & Hybrid Retrieval Engine

- **Status:** Normative (v0.1.0 MVP)
- **Issue:** #1, #5
- **Last Updated:** 2026-12-31

## 1. Token Estimation & Hard Budget Enforcement

Folio enforces strict token budgets offline without requiring remote tokenizer downloads.

### Deterministic Token Estimator (`folio/tokens.py`)
- `estimate_tokens(text: str) -> int`:
  - Returns `0` if `not text`.
  - Otherwise returns `max(1, math.ceil(len(text) / 4))`.
- `truncate_to_tokens(text: str, max_tokens: int, ellipsis: str = "...") -> tuple[str, bool]`:
  - Converts `max_tokens` to character budget `max_chars = max_tokens * 4`.
  - If `len(text) <= max_chars`, returns `(text, False)`.
  - Otherwise slices within `max_chars - len(ellipsis)`, backs up to the nearest whitespace/newline boundary (if one exists after 60% of the budget), trims trailing whitespace, appends `ellipsis`, and returns `(truncated_text, True)`.

### Hard Retrieval Caps
| Parameter | Default | Hard Ceiling | Enforced On |
| --- | --- | --- | --- |
| `search.top_k` | `5` | `20` | CLI & MCP `search` |
| `search.snippet_tokens` | `120` | `120` | Every `SearchStub.snippet` |
| `read_passage.max_tokens` | `800` | `4000` | CLI & MCP `read_passage` |
| `read_passage.neighbor_chunks` | `0` | `2` | Context expansion around a chunk |

Requests passing values above the hard ceiling are clamped (never silently returning unbounded text).

---

## 2. Local Offline Embedding Providers

All embeddings are computed locally with zero paid APIs and zero PyTorch runtime requirements in the MVP.

### `EmbeddingProvider` Protocol
```python
class EmbeddingProvider(Protocol):
    @property
    def model_name(self) -> str: ...
    @property
    def dimension(self) -> int: ...
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, query: str) -> list[float]: ...
```
All returned vectors MUST be L2-normalized `float` lists of length `dimension`.

### Providers
1. **`FastEmbedProvider` (Default Production Provider):**
   - Model: `BAAI/bge-small-en-v1.5` (`dimension = 384`, ONNX Runtime via `fastembed`).
   - Runs fast on CPU across Windows, macOS, and Linux.
   - Respects `FOLIO_EMBEDDING_MODEL` and `FOLIO_EMBEDDING_CACHE` (or `FASTEMBED_CACHE_PATH`).
   - Uses query prefix `"Represent this sentence for searching relevant passages: "` (standard BGE retrieval convention) for `embed_query` when using BGE models.
2. **`HashEmbedder` (Deterministic Zero-Download Local Provider):**
   - Selected via `FOLIO_EMBEDDER=hash` or programmatically in unit/CI tests.
   - Computes deterministic 384-dimensional L2-normalized sparse-projection vectors from lowercased word unigrams + character 3-5-grams hashed with `blake2b`.
   - Guarantees zero network access, sub-millisecond speed, and reproducible semantic similarity for lexical overlap in offline test suites.

---

## 3. Hybrid Retrieval & Reciprocal Rank Fusion (RRF)

### Candidate Generation
Given `query`, `top_k` (clamped `1..20`), and optional metadata filters (`doc_id`, `page`, `section`):
- `candidate_k = max(top_k * 4, 20)`

#### Branch A: Lexical Search (SQLite FTS5 BM25)
1. Sanitize user query for FTS5:
   - Extract alphanumeric/hyphen/underscore terms via regex; discard empty tokens.
   - Build safe quoted token query: first attempt implicit `AND` (`"term1" "term2"`). If 0 hits and `len(terms) > 1`, retry with `OR` (`"term1" OR "term2"`).
   - Never pass unsanitized punctuation (`:`, `*`, `"`, `(`, `)`) directly into FTS5 `MATCH` to prevent syntax exceptions.
2. Query `chunks_fts JOIN chunks ON chunks.chunk_rowid = chunks_fts.rowid` applying metadata filters (`doc_id = ?`, `page_number = ?`, `LOWER(section_path) LIKE ?`), ordered by `bm25(chunks_fts, 1.0, 0.5)` ascending (lower BM25 is better in SQLite FTS5).
3. Assign 1-based lexical rank `r_fts(chunk_id) = 1, 2, ..., m`.

#### Branch B: Dense Vector Search (`sqlite-vec`)
1. Embed `query` via active `EmbeddingProvider` -> `q_vec` (`float32[dim]`).
2. Query `chunks_vec` with cosine KNN (`WHERE embedding MATCH ? AND k = ?`). When metadata filters are active, over-fetch (`k = min(total_chunks, max(candidate_k * 5, 100))`) and join `chunks` to apply metadata filters (`doc_id`, `page`, `section`), taking the top `candidate_k` ordered by ascending `distance`.
3. Assign 1-based semantic rank `r_vec(chunk_id) = 1, 2, ..., n`.

### Reciprocal Rank Fusion (RRF)
For every candidate chunk $c$ appearing in either branch:

$$\text{RRF}(c) = \frac{w_{\text{fts}}}{k_{\text{rrf}} + r_{\text{fts}}(c)} + \frac{w_{\text{vec}}}{k_{\text{rrf}} + r_{\text{vec}}(c)}$$

- Constants: $k_{\text{rrf}} = 60$, $w_{\text{fts}} = 1.0$, $w_{\text{vec}} = 1.0$.
- If $c$ is absent from a branch, that branch contributes `0.0`.
- Sort candidates by:
  1. `score` descending (rounded to 6 decimals for display)
  2. `r_fts` ascending (if present, else `inf`)
  3. `(doc_id, page_number, chunk_index)` ascending (100% deterministic tie-break).
- Return top `top_k` formatted as compact stubs.

---

## 4. Compact Stub Schema (`search` Output)

`search` MUST NEVER return full chunks or pages. It returns **compact stubs only**:

```json
{
  "query": "reciprocal rank fusion k parameter",
  "total_candidates": 14,
  "results": [
    {
      "doc_id": "folio-spec-4f9c2a",
      "page": 3,
      "section": "3 Hybrid Retrieval",
      "chunk_id": "folio-spec-4f9c2a:p3:c1",
      "snippet": "...Reciprocal Rank Fusion combines FTS5 and vector ranks with k_rrf = 60...",
      "score": 0.032787
    }
  ]
}
```

### Snippet Centering Rule
- Find the earliest case-insensitive match of any query term inside `chunk.text`.
- Center a window of at most `480` characters (`120` tokens) around that match, snapped to word boundaries, prefixing/suffixing `...` when trimmed.
- Guarantee `estimate_tokens(snippet) <= 120`.

---

## 5. Verbatim Passage Hydration (`read_passage`)

`read_passage(doc_id, chunk_id=None, page=None, page_end=None, max_tokens=800, neighbor_chunks=0)`:

- **Resolution Rules:**
  1. If `chunk_id` is provided: load the exact chunk (verifying it belongs to `doc_id`, or resolving `doc_id` if omitted by CLI). If `neighbor_chunks > 0` (clamped `0..2`), include up to `neighbor_chunks` preceding/following chunks on the same page.
  2. Else if `page` is provided: load `pages.raw_text` for `[page .. (page_end or page)]` in ascending page order (with explicit `[Page N]` separator markers only when multiple pages are requested).
  3. Else: raise `ValueError("Either chunk_id or page must be specified")`.
- **Budget Enforcement:**
  - Clamp `max_tokens` to `[1, 4000]`.
  - Compute `total_tokens = estimate_tokens(full_text)`.
  - Apply `truncate_to_tokens(full_text, max_tokens)` -> `(text, truncated)`.
- **Output Schema:**
  ```json
  {
    "doc_id": "folio-spec-4f9c2a",
    "page": 3,
    "page_end": 3,
    "section": "3 Hybrid Retrieval",
    "chunk_ids": ["folio-spec-4f9c2a:p3:c1"],
    "text": "<exact verbatim extracted text within max_tokens>",
    "returned_tokens": 214,
    "total_tokens": 214,
    "truncated": false
  }
  ```
