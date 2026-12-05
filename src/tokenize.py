"""Token counting.

The project needs a *stable* tokenizer for chunking, budgets and the
``input_tokens`` / ``retrieved_tokens`` columns of ``logs/calls.jsonl``.
We use ``tiktoken`` (the cl100k_base vocabulary) which is fast, offline and
deterministic.  For the chat calls we additionally record the token counts
that the model itself reports (``prompt_eval_count`` / ``eval_count`` from
Ollama), which is the model's own tokenizer; see :mod:`src.llm`.
"""
from __future__ import annotations

import functools

try:  # pragma: no cover - import guard
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")
    TOKENIZER_NAME = "tiktoken/cl100k_base"
except Exception:  # pragma: no cover
    _ENC = None
    TOKENIZER_NAME = "whitespace-approx"


def count_tokens(text: str) -> int:
    """Return the number of tokens in ``text``."""
    if not text:
        return 0
    if _ENC is not None:
        return len(_ENC.encode(text))
    # Fallback: ~1.3 tokens per whitespace-separated word.
    return max(1, int(len(text.split()) * 1.3))


@functools.lru_cache(maxsize=4096)
def _cached(text: str) -> int:
    return count_tokens(text)


def count_messages(messages) -> int:
    """Count tokens of a chat message list (small per-message overhead)."""
    total = 0
    for m in messages:
        total += count_tokens(m.get("content", "")) + 4
    return total + 2


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate ``text`` so it fits in ``max_tokens`` tokens."""
    if max_tokens <= 0:
        return ""
    if _ENC is None:
        words = text.split()
        return " ".join(words[:max_tokens])
    toks = _ENC.encode(text)
    if len(toks) <= max_tokens:
        return text
    return _ENC.decode(toks[:max_tokens])
