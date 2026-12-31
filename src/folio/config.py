"""Configuration constants and cross-platform database path resolution."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_DIR_NAME = ".folio"
DEFAULT_DB_FILENAME = "memory.db"

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_EMBEDDING_DIM = 384

DEFAULT_TOP_K = 5
MAX_TOP_K = 20
MAX_SNIPPET_TOKENS = 120

DEFAULT_READ_MAX_TOKENS = 800
HARD_READ_MAX_TOKENS = 4000
MAX_NEIGHBOR_CHUNKS = 2

TARGET_CHUNK_TOKENS = 350
MAX_CHUNK_TOKENS = 450
OVERLAP_CHUNK_TOKENS = 40
MIN_EMBEDDED_CHARS = 20

RRF_K = 60
RRF_WEIGHT_FTS = 1.0
RRF_WEIGHT_VEC = 1.0


def canonical_path_str(path: Path | str) -> str:
    """Return a canonical, resolved POSIX-style string path across platforms."""
    return Path(path).expanduser().resolve().as_posix()


def resolve_db_path(
    db_path: Path | str | None = None,
    *,
    use_global: bool = False,
    cwd: Path | None = None,
) -> Path:
    """Resolve the active Folio SQLite database path per Spec 00.

    Precedence:
    1. Explicit ``db_path`` argument.
    2. ``FOLIO_DB`` environment variable (unless ``use_global`` is explicitly requested).
    3. ``use_global=True`` -> ``~/.folio/memory.db``.
    4. Nearest ancestor directory containing ``.folio/memory.db``.
    5. Default ``<cwd>/.folio/memory.db``.
    """
    if db_path is not None:
        return Path(db_path).expanduser().resolve()

    if use_global:
        return (Path.home() / DEFAULT_DIR_NAME / DEFAULT_DB_FILENAME).resolve()

    env_db = os.environ.get("FOLIO_DB", "").strip()
    if env_db:
        return Path(env_db).expanduser().resolve()

    start = (cwd or Path.cwd()).expanduser().resolve()
    for candidate_dir in (start, *start.parents):
        candidate = candidate_dir / DEFAULT_DIR_NAME / DEFAULT_DB_FILENAME
        if candidate.is_file():
            return candidate

    return start / DEFAULT_DIR_NAME / DEFAULT_DB_FILENAME
