"""Text cleaning and normalization utilities preserving semantic meaning."""

import re
import unicodedata

# Remove ASCII control characters except \n (0x0A) and \t (0x09).
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Zero-width / invisible formatting artifacts (BOM, ZWSP, ZWNJ, ZWJ, word joiner).
_INVISIBLE_CHARS_RE = re.compile(r"[\ufeff\u200b-\u200d\u2060]")
# Collapse multiple horizontal spaces/tabs on a line into a single space.
_HORIZONTAL_SPACE_RE = re.compile(r"[ \t\u00a0]+")
# Collapse 3 or more consecutive newlines into a standard paragraph break (\n\n).
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")
# Collapse TOC dot-leader sequences (e.g. ". . . . ." or ".....") cleanly.
_DOT_LEADERS_RE = re.compile(r"(?:\.\s*){4,}")


def clean_text(text: str) -> str:
    """Clean and normalize extracted text without altering meaning or structure.

    Preserves Unicode characters, mathematical symbols, numbers, URLs,
    identifiers, meaningful punctuation, and Markdown-like headings/lists.
    """
    if not text:
        return ""

    # 1. Canonicalize Unicode without altering math symbols or superscripts.
    normalized = unicodedata.normalize("NFC", text)

    # 2. Normalize CRLF / CR line endings to LF.
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")

    # 3. Strip control characters and invisible zero-width artifacts.
    normalized = _CONTROL_CHARS_RE.sub("", normalized)
    normalized = _INVISIBLE_CHARS_RE.sub("", normalized)

    # 4. Collapse excessive TOC dot-leader sequences before line normalization.
    normalized = _DOT_LEADERS_RE.sub(" ... ", normalized)

    # 5. Normalize horizontal whitespace per line while preserving line breaks.
    lines = [
        _HORIZONTAL_SPACE_RE.sub(" ", line).strip()
        for line in normalized.split("\n")
    ]
    normalized = "\n".join(lines)

    # 5. Collapse excessive blank lines (3+ newlines -> 2 newlines).
    normalized = _EXCESS_NEWLINES_RE.sub("\n\n", normalized)

    return normalized.strip()
