"""Deterministic citation correctness, coverage, and insufficient-context evaluator."""

import re
from typing import List, Optional, Sequence

from app.evaluation.schemas import CitationEvalResult

_CITE_RE = re.compile(r"\[Source\s+(\d+)\]", re.IGNORECASE)
_INSUFFICIENT_RE = re.compile(
    r"\b(?:do\s+not\s+contain|insufficient\s+context|not\s+found\s+in|cannot\s+be\s+determined|no\s+matching)\b",
    re.IGNORECASE,
)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE = re.compile(r"\d+(?:\.\d+)+(?:[a-zA-Z](?![A-Za-z0-9]))?|[A-Za-z0-9_]+")
_GENERIC_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "about",
        "which", "their", "there", "these", "those", "where", "when", "what",
        "does", "have", "been", "were", "will", "would", "could", "should",
        "also", "such", "than", "then", "they", "them", "only", "some", "more",
        "most", "very", "used", "using", "based", "data", "model", "value",
    }
)


def _content_tokens(text: str) -> set[str]:
    return {
        tok.lower()
        for tok in _TOKEN_RE.findall(text or "")
        if len(tok) >= 3 and tok.lower() not in _GENERIC_STOPWORDS
    }


def evaluate_citations_and_refusal(
    *,
    answer: str,
    contexts: Sequence[str],
    expect_insufficient_context: bool = False,
) -> CitationEvalResult:
    """Evaluate [Source N] validity, lexical evidence overlap, and insufficient-context abstention.

    Limitation: lexical token overlap cannot prove semantic entailment or detect subtle
    logical contradictions when the same keywords appear in both claim and context.
    """
    cleaned = (answer or "").strip()
    is_refusal = bool(_INSUFFICIENT_RE.search(cleaned))

    if expect_insufficient_context:
        return CitationEvalResult(
            citation_correctness=1.0 if is_refusal else 0.0,
            citation_coverage=1.0 if is_refusal else 0.0,
            cited_source_numbers=[],
            invalid_citations=[],
            insufficient_context_correct=is_refusal,
            hallucination_resistant=is_refusal,
        )

    all_cites = [int(m.group(1)) for m in _CITE_RE.finditer(cleaned)]
    unique_cites = list(dict.fromkeys(all_cites))
    invalid = [n for n in unique_cites if n < 1 or n > len(contexts)]

    sentences = [s.strip() for s in _SENTENCE_RE.split(cleaned) if len(s.strip()) >= 12]
    if not sentences:
        sentences = [cleaned] if cleaned else []

    cited_sentences = 0
    supported_cites = 0
    total_valid_cite_checks = 0

    for sent in sentences:
        cites_in_sent = [int(m.group(1)) for m in _CITE_RE.finditer(sent)]
        if cites_in_sent:
            cited_sentences += 1
        sent_tokens = _content_tokens(_CITE_RE.sub("", sent))
        for num in cites_in_sent:
            if 1 <= num <= len(contexts):
                total_valid_cite_checks += 1
                ctx_tokens = _content_tokens(contexts[num - 1])
                if not sent_tokens:
                    continue
                overlap = len(sent_tokens & ctx_tokens)
                min_required = min(2, len(sent_tokens))
                if overlap >= min_required and (overlap / len(sent_tokens)) >= 0.25:
                    supported_cites += 1

    coverage = round(cited_sentences / len(sentences), 6) if sentences else 0.0
    if not unique_cites:
        correctness = 0.0
    elif invalid:
        correctness = round(supported_cites / (total_valid_cite_checks + len(invalid)), 6)
    else:
        correctness = round(supported_cites / total_valid_cite_checks, 6) if total_valid_cite_checks > 0 else 0.0

    return CitationEvalResult(
        citation_correctness=correctness,
        citation_coverage=coverage,
        cited_source_numbers=unique_cites,
        invalid_citations=invalid,
        insufficient_context_correct=None,
        hallucination_resistant=not is_refusal,
    )
