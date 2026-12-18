"""Duplicate and near-duplicate chunk filtering for retrieval results."""

import hashlib
import re
from typing import Dict, List, Set, Tuple

from app.core.keyword_search import tokenize_keywords
from app.schemas.retrieval import RetrievedChunk

_WS_RE = re.compile(r"\s+")


def normalize_content(text: str) -> str:
    """Normalize whitespace and casing for duplicate detection."""
    return _WS_RE.sub(" ", (text or "").strip().lower())


def compute_content_hash(text: str) -> str:
    """Return SHA-256 hex digest of normalized chunk content."""
    return hashlib.sha256(normalize_content(text).encode("utf-8")).hexdigest()


def jaccard_similarity(tokens_a: Set[str], tokens_b: Set[str]) -> float:
    """Compute Jaccard similarity between two token sets."""
    if not tokens_a and not tokens_b:
        return 1.0
    if not tokens_a or not tokens_b:
        return 0.0
    union = tokens_a | tokens_b
    return len(tokens_a & tokens_b) / len(union)


def deduplicate_chunks(
    chunks: List[RetrievedChunk],
    near_duplicate_threshold: float = 0.85,
    preserve_cross_document: bool = True,
) -> Tuple[List[RetrievedChunk], int]:
    """Remove exact and near-duplicate chunks while preserving distinct context.

    When preserve_cross_document is True, identical text appearing in different
    documents is retained because its document context differs.
    Returns (deduplicated_chunks, removed_count).
    """
    if not chunks:
        return [], 0

    kept: List[RetrievedChunk] = []
    seen_chunk_ids: Set[str] = set()
    seen_hashes: Set[Tuple[str, str]] = set()
    kept_tokens_by_scope: Dict[str, List[Set[str]]] = {}
    removed = 0

    for chunk in chunks:
        if chunk.chunk_id in seen_chunk_ids:
            removed += 1
            continue

        scope = chunk.document_id if preserve_cross_document else "__global__"
        c_hash = compute_content_hash(chunk.content)
        if (scope, c_hash) in seen_hashes:
            removed += 1
            continue

        tokens = set(tokenize_keywords(chunk.content, remove_stopwords=False))
        is_near_dup = False
        if near_duplicate_threshold < 1.0:
            for existing_tokens in kept_tokens_by_scope.get(scope, []):
                if jaccard_similarity(tokens, existing_tokens) >= near_duplicate_threshold:
                    is_near_dup = True
                    break

        if is_near_dup:
            removed += 1
            continue

        seen_chunk_ids.add(chunk.chunk_id)
        seen_hashes.add((scope, c_hash))
        kept_tokens_by_scope.setdefault(scope, []).append(tokens)
        kept.append(chunk)

    return kept, removed
