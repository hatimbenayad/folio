"""Deterministic offline token estimation and hard budget truncation."""

from __future__ import annotations

import math

CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """Estimate token count conservatively without downloading external tokenizers."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN))


def truncate_to_tokens(
    text: str,
    max_tokens: int,
    *,
    ellipsis: str = "...",
) -> tuple[str, bool]:
    """Truncate text so ``estimate_tokens(result) <= max_tokens``.

    Returns ``(text, was_truncated)``.
    """
    if max_tokens <= 0:
        return ("", bool(text))
    max_chars = max_tokens * CHARS_PER_TOKEN
    if len(text) <= max_chars:
        return (text, False)

    if max_chars <= len(ellipsis):
        return (text[:max_chars], True)

    cut = max_chars - len(ellipsis)
    candidate = text[:cut]

    # Snap back to the nearest whitespace boundary when it preserves >=60% of budget.
    boundary = max(candidate.rfind(" "), candidate.rfind("\n"), candidate.rfind("\t"))
    if boundary >= int(cut * 0.6):
        candidate = candidate[:boundary]

    trimmed = candidate.rstrip()
    return (f"{trimmed}{ellipsis}", True)
