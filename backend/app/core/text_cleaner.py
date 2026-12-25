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
# TeX \hat accent extracted as ASCII 'b' immediately before a Mathematical Alphanumeric Symbol.
_TEX_HAT_GLYPH_RE = re.compile(r"(?<![A-Za-z])b([\U0001D400-\U0001D7FF])")
# TeX inline \sum glyph extracted as 'Í' (U+00CD) before a math variable/subscript.
_TEX_INLINE_SUM_RE = re.compile(r"Í(?=[\s\n]*(?:[\U0001D400-\U0001D7FF]|[inmkMN]\s*=))")


def normalize_math_glyphs(text: str) -> str:
    """Normalize known PDF TeX mathematical glyph extraction artifacts safely."""
    if not text:
        return ""
    # Strip vertical presentation variation selector on N-ary summation
    out = text.replace("\u2211\ufe01", "\u2211")
    # Convert 'b' + math alphanumeric symbol (e.g. b𝚺, b𝝁, b𝜋, b𝜽) to combining hat form
    out = _TEX_HAT_GLYPH_RE.sub("\\1\u0302", out)
    # Convert inline TeX \sum artifact 'Í' before math subscript/variable to '∑'
    out = _TEX_INLINE_SUM_RE.sub("\u2211", out)
    return out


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
    normalized = normalize_math_glyphs(normalized)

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
