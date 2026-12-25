"""Context selection within configurable chunk, token, and character budgets."""

from collections import defaultdict
from typing import Dict, List, Tuple

from app.core.chunker import estimate_token_count
from app.schemas.retrieval import RetrievedChunk


def order_adjacent_chunks(chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
    """Restore ascending chunk_index order for contiguous chunks from the same document.

    Preserves relevance ordering across non-adjacent chunks and across distinct documents.
    """
    if len(chunks) <= 1:
        return list(chunks)

    by_doc: Dict[str, List[RetrievedChunk]] = defaultdict(list)
    for chunk in chunks:
        by_doc[chunk.document_id].append(chunk)

    # Map (document_id, chunk_id) -> sorted contiguous run it belongs to
    run_for_chunk: Dict[Tuple[str, str], List[RetrievedChunk]] = {}
    for doc_id, doc_chunks in by_doc.items():
        if len(doc_chunks) <= 1:
            continue
        sorted_doc = sorted(doc_chunks, key=lambda c: c.chunk_index)
        current_run: List[RetrievedChunk] = [sorted_doc[0]]
        for ch in sorted_doc[1:]:
            if ch.chunk_index <= current_run[-1].chunk_index + 1:
                current_run.append(ch)
            else:
                if len(current_run) > 1:
                    for item in current_run:
                        run_for_chunk[(doc_id, item.chunk_id)] = current_run
                current_run = [ch]
        if len(current_run) > 1:
            for item in current_run:
                run_for_chunk[(doc_id, item.chunk_id)] = current_run

    ordered: List[RetrievedChunk] = []
    emitted_ids: set[Tuple[str, str]] = set()
    for chunk in chunks:
        chunk_key = (chunk.document_id, chunk.chunk_id)
        if chunk_key in emitted_ids:
            continue
        run = run_for_chunk.get(chunk_key)
        if run is not None:
            for item in run:
                item_key = (item.document_id, item.chunk_id)
                if item_key not in emitted_ids:
                    ordered.append(item)
                    emitted_ids.add(item_key)
        else:
            ordered.append(chunk)
            emitted_ids.add(chunk_key)
    return ordered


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
    elif len(selected) > 1:
        selected = order_adjacent_chunks(selected)

    return selected, used_tokens
