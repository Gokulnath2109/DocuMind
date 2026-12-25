"""Lightweight BM25 keyword scoring and Reciprocal Rank Fusion (RRF)."""

import math
import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

from app.schemas.retrieval import RetrievedChunk

_WORD_RE = re.compile(r"\d+(?:\.\d+)+(?:[a-zA-Z](?![A-Za-z0-9]))?|\w+")
_UNSUFFIXED_DOTTED_RE = re.compile(r"^\d+(?:\.\d+)+$")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "he",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
    }
)


def extract_query_terms(text: str, remove_stopwords: bool = True) -> List[str]:
    """Extract query terms preserving original casing (for case-sensitive pre-filters)."""
    tokens = _WORD_RE.findall(text or "")
    if not remove_stopwords or not tokens:
        return tokens
    filtered = [t for t in tokens if t.lower() not in _STOPWORDS]
    return filtered if filtered else tokens


def tokenize_keywords(text: str, remove_stopwords: bool = True) -> List[str]:
    """Tokenize text into normalized lowercase keyword terms."""
    tokens = _WORD_RE.findall((text or "").lower())
    if not remove_stopwords or not tokens:
        return tokens
    filtered = [t for t in tokens if t not in _STOPWORDS]
    return filtered if filtered else tokens


def _term_tf(counts: Counter[str], term: str) -> int:
    """Return term frequency, allowing unsuffixed dotted IDs (10.16) to match suffixed forms (10.16a)."""
    tf = counts.get(term, 0)
    if _UNSUFFIXED_DOTTED_RE.match(term):
        prefix_len = len(term) + 1
        tf += sum(
            v
            for k, v in counts.items()
            if len(k) == prefix_len and k.startswith(term) and k[-1].isalpha()
        )
    return tf


def score_bm25(
    query_tokens: Sequence[str],
    documents: Sequence[Tuple[str, str]],
    k1: float = 1.5,
    b: float = 0.75,
) -> Dict[str, float]:
    """Compute BM25 relevance scores for (chunk_id, content) pairs."""
    if not query_tokens or not documents:
        return {}

    unique_query_terms = list(dict.fromkeys(query_tokens))
    doc_tokens: List[Tuple[str, Counter[str], int]] = []
    df: Counter[str] = Counter()

    for chunk_id, content in documents:
        tokens = tokenize_keywords(content, remove_stopwords=False)
        counts = Counter(tokens)
        doc_tokens.append((chunk_id, counts, len(tokens)))
        for term in unique_query_terms:
            if _term_tf(counts, term) > 0:
                df[term] += 1

    num_docs = len(doc_tokens)
    total_len = sum(length for _, _, length in doc_tokens)
    avgdl = total_len / num_docs if num_docs > 0 else 1.0
    if avgdl == 0:
        avgdl = 1.0

    scores: Dict[str, float] = {}
    for chunk_id, counts, doc_len in doc_tokens:
        score = 0.0
        for term in unique_query_terms:
            tf = _term_tf(counts, term)
            if tf == 0:
                continue
            term_df = df.get(term, 0)
            idf = math.log((num_docs - term_df + 0.5) / (term_df + 0.5) + 1.0)
            denom = tf + k1 * (1.0 - b + b * (doc_len / avgdl))
            score += idf * ((tf * (k1 + 1.0)) / denom)
        if score > 0.0:
            scores[chunk_id] = score

    return scores


def reciprocal_rank_fusion(
    semantic_results: Sequence[RetrievedChunk],
    keyword_results: Sequence[RetrievedChunk],
    top_k: int,
    rrf_k: int = 60,
    semantic_weight: float = 1.0,
    keyword_weight: float = 1.0,
) -> List[RetrievedChunk]:
    """Fuse semantic and keyword rankings using Reciprocal Rank Fusion (RRF).

    Deduplicates candidates by chunk_id while preserving original semantic
    similarity_score, keyword_score, and source attribution.
    """
    merged: Dict[str, Dict[str, object]] = {}

    for rank, chunk in enumerate(semantic_results, start=1):
        rrf_contrib = semantic_weight / (rrf_k + rank)
        merged[chunk.chunk_id] = {
            "chunk": chunk,
            "semantic_score": chunk.similarity_score,
            "keyword_score": None,
            "rrf_score": rrf_contrib,
            "sources": ["semantic"],
        }

    for rank, chunk in enumerate(keyword_results, start=1):
        rrf_contrib = keyword_weight / (rrf_k + rank)
        entry = merged.get(chunk.chunk_id)
        if entry is None:
            merged[chunk.chunk_id] = {
                "chunk": chunk,
                "semantic_score": 0.0,
                "keyword_score": chunk.keyword_score,
                "rrf_score": rrf_contrib,
                "sources": ["keyword"],
            }
        else:
            entry["keyword_score"] = chunk.keyword_score
            entry["rrf_score"] = float(entry["rrf_score"]) + rrf_contrib
            sources: List[str] = list(entry["sources"])  # type: ignore[arg-type]
            if "keyword" not in sources:
                sources.append("keyword")
            entry["sources"] = sources

    fused: List[RetrievedChunk] = []
    for entry in merged.values():
        base: RetrievedChunk = entry["chunk"]  # type: ignore[assignment]
        fused.append(
            base.model_copy(
                update={
                    "similarity_score": float(entry["semantic_score"]),  # type: ignore[arg-type]
                    "keyword_score": entry["keyword_score"],  # type: ignore[arg-type]
                    "rrf_score": round(float(entry["rrf_score"]), 8),  # type: ignore[arg-type]
                    "retrieval_sources": entry["sources"],  # type: ignore[arg-type]
                }
            )
        )

    fused.sort(
        key=lambda r: (
            r.rrf_score or 0.0,
            r.similarity_score,
            r.keyword_score or 0.0,
        ),
        reverse=True,
    )
    return fused[:top_k]
