"""Content-type classification independent of structural block type."""

import re
from typing import Optional, Tuple

from app.core.boilerplate import is_boilerplate_chunk
from app.schemas.document_intelligence import ContentType, StructureType

_DEFINITION_CONCEPT_RE = re.compile(
    r"^(?:(?:a|an|the)\s+)?[A-Za-z][A-Za-z0-9_\-\s]{1,32}\s+"
    r"(?:is\s+(?:a|an|the)\s+(?!cool\s+part\b|only\b|same\b)|refers\s+to\s+|means\s+(?:that\s+)?|is\s+defined\s+as\s+)",
    re.IGNORECASE,
)
_NON_DEF_OPENER_RE = re.compile(
    r"^(?:what\s+happened|the\s+reason|this\s+reason|the\s+problem|one\s+of\s+the\s+problems|"
    r"here\s+is|there\s+is|it\s+is|this\s+is\s+(?:why|because|how|what)|that\s+is\s+why)\b",
    re.IGNORECASE,
)
_GLOSSARY_RE = re.compile(
    r"^[a-z][a-z0-9_\-\s]{1,35}:\s+[A-Z0-9].{8,}",
)
_EXERCISE_RE = re.compile(
    r"^(?:exercise\s+\d+(?:\.\d+)*|practice\s+\d+|problem\s+\d+|question\s+\d+|quiz\b)",
    re.IGNORECASE,
)
_EXAMPLE_RE = re.compile(
    r"^(?:for\s+example\b|example\s+\d*(?:\.\d+)*[:.]|consider\s+the\s+following\s+example|e\.g\.,)",
    re.IGNORECASE,
)
_CONCLUSION_RE = re.compile(
    r"\b(?:in\s+conclusion|to\s+summarize|in\s+summary|to\s+conclude|overall,\s+we\s+have)\b",
    re.IGNORECASE,
)
_FRONT_MATTER_TEXT_RE = re.compile(
    r"\b(?:preface|foreword|acknowledg(?:e)?ments?|dedication|copyright|all\s+rights\s+reserved|"
    r"isbn|cambridge\s+university\s+press|not\s+for\s+re-?distribution|creative\s+commons)\b",
    re.IGNORECASE,
)
_TOC_NAV_RE = re.compile(
    r"(?:\btable\s+of\s+contents\b|(?=[A-Za-z0-9]).*(?:\.\s*){3,}\s*\d*\s*$|^\d+(?:\.\d+)*\s+.{3,80}\s+\d{1,4}\s*$)",
    re.IGNORECASE | re.MULTILINE,
)
_CODE_ERROR_RE = re.compile(
    r"^(?:SyntaxError|TypeError|ValueError|NameError|KeyError|IndexError|AttributeError|"
    r"RuntimeError|ZeroDivisionError|Traceback\s+\(most\s+recent\s+call\s+last\)):",
)


def classify_block_content(
    text: str,
    structure_type: StructureType,
    page_number: Optional[int] = None,
    chapter: Optional[str] = None,
    section: Optional[str] = None,
    heading: Optional[str] = None,
) -> Tuple[ContentType, float]:
    """Classify a document block's pedagogical/functional content type."""
    cleaned = (text or "").strip()
    if not cleaned:
        return "unknown", 0.0

    if structure_type == "table":
        return "table", 0.95

    if structure_type == "code_block" or _CODE_ERROR_RE.match(cleaned):
        return "code_example", 0.90

    if structure_type == "document_title":
        return "front_matter", 0.92

    # TOC entries must always classify as navigation even when heading is None.
    if _TOC_NAV_RE.search(cleaned):
        return "navigation", 0.90

    ctx_lower = f"{chapter or ''} {section or ''} {heading or ''}".lower()

    if is_boilerplate_chunk(cleaned, {"page_number": page_number}):
        if "contents" in ctx_lower or "index" in ctx_lower:
            return "navigation", 0.88
        if _FRONT_MATTER_TEXT_RE.search(cleaned):
            return "front_matter", 0.86
        return "front_matter", 0.78

    if (
        chapter is None
        and (
            "preface" in ctx_lower
            or "foreword" in ctx_lower
            or "acknowledg" in ctx_lower
            or "strange history of this book" in ctx_lower
        )
    ):
        return "front_matter", 0.84

    if "glossary" in ctx_lower or _GLOSSARY_RE.match(cleaned):
        return "reference", 0.88

    if "exercise" in ctx_lower or _EXERCISE_RE.match(cleaned):
        return "exercise", 0.88

    if "conclusion" in ctx_lower or "summary" in ctx_lower or _CONCLUSION_RE.search(cleaned):
        return "conclusion", 0.82

    if not _NON_DEF_OPENER_RE.match(cleaned) and _DEFINITION_CONCEPT_RE.match(cleaned):
        # Avoid classifying "is that ..." clauses as definitions
        if not re.search(r"\bis\s+that\b", cleaned[:120], re.IGNORECASE):
            return "definition", 0.84

    if _EXAMPLE_RE.search(cleaned) or ">>>" in cleaned:
        return "example", 0.82

    if structure_type in {"chapter", "section", "subsection", "heading", "subheading"}:
        return "navigation", 0.70

    word_count = len(cleaned.split())
    if structure_type in {"paragraph", "list"} and word_count >= 8:
        return "explanation", 0.74

    return "unknown", 0.35
