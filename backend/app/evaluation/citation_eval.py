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


def evaluate_citations_and_refusal(
    *,
    answer: str,
    contexts: Sequence[str],
    expect_insufficient_context: bool = False,
) -> CitationEvalResult:
    """Evaluate [Source N] validity, sentence citation coverage, and insufficient-context abstention."""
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
        sent_tokens = {
            t.strip(",()[]:;\"'").lower()
            for t in _CITE_RE.sub("", sent).split()
            if len(t.strip(",()[]:;\"'")) >= 4
        }
        for num in cites_in_sent:
            if 1 <= num <= len(contexts):
                total_valid_cite_checks += 1
                ctx_low = contexts[num - 1].lower()
                if not sent_tokens or any(tok in ctx_low for tok in sent_tokens):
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
