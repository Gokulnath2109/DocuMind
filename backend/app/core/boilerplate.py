"""Domain-independent detection of structural boilerplate chunks (TOC, index, title/copyright, generic preface)."""

import re
from typing import Any, Dict, Optional

_DOT_LEADER_RE = re.compile(r"(?:\.\s*){4,}")
_INDEX_LINE_RE = re.compile(r"^[^.\n]{1,60},\s*\d+(?:\s*,\s*\d+)+\s*$")
_TOC_LINE_RE = re.compile(r"^(?:\d+(?:\.\d+)*|[A-Z]\.?\d*)\s+.{2,80}\s+\d{1,4}\s*$")
_FRONT_MATTER_RE = re.compile(
    r"\b(?:table\s+of\s+contents|all\s+rights\s+reserved|isbn\b|copyright\s*[©(c)]|"
    r"not\s+for\s+re-?distribution|printed\s+in|(?:\d+(?:st|nd|rd|th)|first|second|third)\s+edition|"
    r"permission\s+is\s+granted\s+to\s+copy|creative\s+commons|version\s+\d+\.\d+\.\d+)\b",
    re.IGNORECASE,
)
_PREFACE_HEADING_RE = re.compile(
    r"^\s*(?:preface|foreword|acknowledg(?:e)?ments?|dedication|about\s+the\s+author|contributors?)\b",
    re.IGNORECASE | re.MULTILINE,
)
_PREFACE_PHRASES_RE = re.compile(
    r"\b(?:how\s+this\s+book\s+came\s+to\s+be|thank\s+you\s+to|helpful\s+suggestions|"
    r"i\s+would\s+like\s+to\s+thank|special\s+thanks|worked\s+on\s+this\s+edition|"
    r"corrections\s+and\s+suggestions|dedicated\s+to|i\s+decided\s+to\s+write\s+my\s+own\s+book|"
    r"my\s+goals\s+were|first\s+day\s+of\s+classes|taught\s+this\s+class)\b",
    re.IGNORECASE,
)
_TECHNICAL_SIGNAL_RE = re.compile(
    r"(?:>>>|\bdef\s+\w+\s*\(|\bclass\s+\w+\s*[:(]|\bimport\s+\w+\b|\bassignment\s+statement\b|"
    r"\bvariable\s+is\b|\bexpression\s+is\b|\bfunction\s+is\b)",
    re.IGNORECASE,
)
_BOILERPLATE_QUERY_RE = re.compile(
    r"\b(?:table\s+of\s+contents|contents\s+page|preface|foreword|acknowledg(?:e)?ments?|"
    r"copyright|isbn|author|edition|title\s+page|front\s+matter|colophon|index\s+page|"
    r"syllabus|chapters?\s+list)\b",
    re.IGNORECASE,
)


def query_targets_boilerplate(query: str) -> bool:
    """Return True when the user explicitly asks about document front-matter/TOC/preface/metadata."""
    return bool(_BOILERPLATE_QUERY_RE.search(query or ""))


def is_boilerplate_chunk(
    content: str,
    source_metadata: Optional[Dict[str, Any]] = None,
) -> bool:
    """Identify TOC, back-of-book index, title/copyright, or generic preface boilerplate chunks."""
    if not content:
        return False

    dot_leaders = len(_DOT_LEADER_RE.findall(content))
    if dot_leaders >= 2:
        return True

    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    if not lines:
        return False

    if dot_leaders >= 1 and all(
        _DOT_LEADER_RE.search(ln) or _TOC_LINE_RE.match(ln) for ln in lines[:3]
    ):
        return True

    # Back-of-book index: many lines like "operator, 205, 210" or comma-separated page numbers
    index_like = sum(
        1
        for ln in lines
        if _INDEX_LINE_RE.match(ln) or (len(re.findall(r"\b\d{1,4}\b", ln)) >= 3 and "," in ln)
    )
    if len(lines) >= 4 and (index_like / len(lines)) >= 0.4:
        return True

    # Table of Contents without dot leaders (e.g. "2.3 Expressions and statements 13")
    toc_like = sum(
        1
        for ln in lines
        if _TOC_LINE_RE.match(ln) or (len(ln) <= 45 and ln[-1:].isdigit())
    )
    if len(lines) >= 5 and (toc_like / len(lines)) >= 0.5:
        return True

    has_technical = bool(_TECHNICAL_SIGNAL_RE.search(content))

    # Generic prefaces, forewords, acknowledgements, dedications (unless technical explanations dominate)
    if not has_technical and (
        _PREFACE_HEADING_RE.search(content) or len(_PREFACE_PHRASES_RE.findall(content)) >= 1
    ):
        return True

    # Front-matter title / copyright / colophon pages
    front_matches = _FRONT_MATTER_RE.findall(content)
    if front_matches and not has_technical:
        page_num = (source_metadata or {}).get("page_number")
        sentence_endings = len(re.findall(r"[.!?]\s+", content))
        if len(front_matches) >= 2 or (page_num is not None and page_num <= 5) or sentence_endings <= 6:
            return True

    return False
