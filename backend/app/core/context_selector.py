"""Context selection within configurable chunk, token, and character budgets."""

from typing import List, Tuple

from app.core.chunker import estimate_token_count
from app.schemas.retrieval import RetrievedChunk


def select_context_chunks(
    chunks: List[RetrievedChunk],
    max_chunks: int = 5,
    max_tokens: int = 1500,
    max_chars: int = 6000,
    preserve_document_order: bool = False,
) -> Tuple[List[RetrievedChunk], int]:
    """Select highest-ranked chunks that fit within token, char, and count budgets.

    Returns (selected_chunks, total_tokens).
    """
    if not chunks or max_chunks <= 0 or max_tokens <= 0 or max_chars <= 0:
        return [], 0

    selected: List[RetrievedChunk] = []
    used_tokens = 0
    used_chars = 0

    for chunk in chunks:
        if len(selected) >= max_chunks:
            break

        chunk_tokens = estimate_token_count(chunk.content)
        chunk_chars = len(chunk.content)

        if used_tokens + chunk_tokens > max_tokens:
            continue
        if used_chars + chunk_chars > max_chars:
            continue

        selected.append(chunk)
        used_tokens += chunk_tokens
        used_chars += chunk_chars

    if preserve_document_order and len(selected) > 1:
        selected.sort(key=lambda c: (c.document_id, c.chunk_index))

    return selected, used_tokens
