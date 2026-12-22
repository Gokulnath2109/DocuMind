"""Format-aware document structure detection (PDF layout, DOCX styles, PPTX slides, prose/code/lists/tables)."""

import re
import statistics
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from app.schemas.document_intelligence import StructureType
from app.schemas.extraction import ExtractedSection, ExtractionResult

_CHAPTER_ONLY_RE = re.compile(
    r"^(?:chapter|part|unit|module)\s+(?:\d+|[ivxlcdm]+)\.?$", re.IGNORECASE
)
_CHAPTER_HEADING_RE = re.compile(
    r"^(?:chapter|part|unit|module)\s+(?:\d+|[ivxlcdm]+)(?:\s*[:.\-]\s*.+|\s+[A-Z].*)?$",
    re.IGNORECASE,
)
_PROSE_CONTINUATION_RE = re.compile(
    r"^(?:chapter|part|unit|module)\s+(?:\d+|[ivxlcdm]+)\s*(?:,|and\b|or\b|is\b|was\b|will\b|discusses\b|introduces\b|covers\b|presents\b|\()",
    re.IGNORECASE,
)
_SUBSECTION_NUM_RE = re.compile(r"^\d+\.\d+\.\d+\s+[A-Za-z][^\n]{1,100}$")
_SECTION_NUM_RE = re.compile(r"^\d+\.\d+\s+[A-Za-z][^\n]{1,100}$")
_NUMBER_ONLY_RE = re.compile(r"^\d+(?:\.\d+)*\.?$")
_TOP_NUM_HEADING_RE = re.compile(r"^\d+\.?\s+[A-Z][^\n]{2,80}$")

_ADDRESS_OR_UNIT_RE = re.compile(
    r"\b(?:ave|avenue|st|street|rd|road|blvd|boulevard|dr|drive|ln|lane|way|suite|box|"
    r"km/h|mph|m/s|kg|mg|gb|mb|kb|ms|hz|ghz|mhz)\b",
    re.IGNORECASE,
)
_NUMERIC_ONLY_LIST_RE = re.compile(r"^[\d.\-+,\s/()%]+$")
_TOC_DOT_RE = re.compile(r"(?:\.\s*){4,}")
_TOC_TRAIL_PAGE_RE = re.compile(r"\s{2,}\d{1,4}\s*$|\.\s*\d{1,4}\s*$")
_TOC_ENTRY_LINE_RE = re.compile(
    r"^(?:[A-Za-z0-9][^\n]{1,100}(?:\.\s*){4,}(?:\d{1,4}|[ivxlcdm]+)?|"
    r"(?:\d+(?:\.\d+)*\s+[A-Za-z][^\n]{1,90})(?:\s{2,}|\s*\.\s*)\d{1,4})\s*$",
    re.IGNORECASE,
)
_CONTENTS_HEADING_RE = re.compile(r"^(?:table\s+of\s+contents|contents)$", re.IGNORECASE)
_FRONT_MATTER_HEADING_RE = re.compile(
    r"^(?:preface|foreword|acknowledg(?:e)?ments?|dedication|about\s+the\s+author|contributors?)$",
    re.IGNORECASE,
)

_BULLET_RE = re.compile(r"^(?:[•\-\*▪◦‣]|\d+[.)]|\([a-z0-9]+\)|[a-zA-Z][.)])\s+")
_CODE_LINE_RE = re.compile(
    r"^(?:>>>.*|\.\.\..*|def\s+\w+\s*\(.*|class\s+\w+\s*[:(].*|import\s+\w+.*|from\s+\w+\s+import.*|"
    r"return\b.*|for\s+\w+\s+in\b.*|while\s+.+:.*|if\s+.+:.*|elif\s+.+:.*|else:.*|try:.*|except\b.*|"
    r"[a-zA-Z_]\w*\s*=\s*[^=].*|print\s*\(.*|#.*|"
    r"(?:SyntaxError|TypeError|ValueError|NameError|KeyError|IndexError|AttributeError|RuntimeError|ZeroDivisionError):.*)$"
)
_PIPE_TABLE_RE = re.compile(r"^\|.+\|$")


@dataclass
class DetectedBlock:
    """Intermediate block emitted by StructureDetector before ContentClassifier."""

    source_section_index: int
    text: str
    structure_type: StructureType
    page_number: Optional[int] = None
    page_numbers: List[int] = field(default_factory=list)
    slide_number: Optional[int] = None
    sheet_name: Optional[str] = None
    chapter: Optional[str] = None
    section: Optional[str] = None
    subsection: Optional[str] = None
    heading: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


def _median_pdf_body_font(sections: List[ExtractedSection]) -> Optional[float]:
    sizes: List[float] = []
    for sec in sections:
        src = sec.source.model_dump()
        for ln in src.get("layout_lines") or []:
            fs = ln.get("font_size")
            txt = ln.get("text", "")
            if isinstance(fs, (int, float)) and fs > 0 and len(txt) >= 20:
                sizes.append(float(fs))
    if not sizes:
        return None
    return statistics.median(sizes)


def _is_code_block(text: str) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    if any(ln.startswith((">>>", "def ", "class ")) for ln in lines):
        code_hits = sum(1 for ln in lines if _CODE_LINE_RE.match(ln))
        return code_hits >= 1
    code_hits = sum(1 for ln in lines if _CODE_LINE_RE.match(ln))
    return len(lines) >= 2 and (code_hits / len(lines)) >= 0.6


def _is_list_block(text: str) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    bullet_hits = sum(1 for ln in lines if _BULLET_RE.match(ln))
    if len(lines) == 1:
        return bullet_hits == 1
    return (bullet_hits / len(lines)) >= 0.5


def _is_table_block(text: str) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return False
    pipe_hits = sum(1 for ln in lines if _PIPE_TABLE_RE.match(ln) or ln.count("|") >= 2)
    return (pipe_hits / len(lines)) >= 0.6


def _is_toc_page(content: str) -> bool:
    """Identify genuine Table of Contents pages using page-level structural evidence."""
    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    if not lines:
        return False
    if _CONTENTS_HEADING_RE.match(lines[0]):
        return True
    toc_entry_hits = sum(1 for ln in lines if _TOC_ENTRY_LINE_RE.match(ln))
    return toc_entry_hits >= 3


def _is_toc_or_noise_heading(clean: str) -> bool:
    if _TOC_DOT_RE.search(clean) or _TOC_TRAIL_PAGE_RE.search(clean):
        return True
    if _NUMERIC_ONLY_LIST_RE.match(clean):
        return True
    if _ADDRESS_OR_UNIT_RE.search(clean):
        return True
    return False


def _is_plausible_chapter_heading(
    clean: str,
    font_size: Optional[float] = None,
    body_font: Optional[float] = None,
    is_bold: bool = False,
    style_name: Optional[str] = None,
) -> bool:
    if not _CHAPTER_HEADING_RE.match(clean):
        return False
    if _PROSE_CONTINUATION_RE.match(clean):
        return False
    words = clean.split()
    if len(words) > 14:
        return False
    # Mid-sentence wrapped lines or trailing punctuation are not chapter headings
    if clean.endswith((",", ";", "-", ":")):
        return False
    # Sentence-like prose containing lowercase finite verbs (e.g. "Chapter 8. Categorical input variables can be handled...")
    if len(words) > 4 and re.search(
        r"\b(?:is|are|was|were|can|will|should|have|has|had|do|does|did|discusses|handled|assumed|depends)\b",
        clean,
        re.IGNORECASE,
    ):
        return False
    if style_name and "heading 1" in style_name.lower():
        return True
    if font_size and body_font and body_font > 0:
        ratio = font_size / body_font
        # Footnote / small-print chapter references (e.g. "Chapter 7." at 8.97pt vs 10.91pt body)
        if ratio < 0.95:
            return False
        # Must have heading formatting OR be a standalone "Chapter N" / short 2-5 word title without period
        is_short_standalone = len(words) <= 5 and not clean.endswith(".")
        if ratio < 1.08 and not is_bold and not _CHAPTER_ONLY_RE.match(clean) and not is_short_standalone:
            return False
    return True


def _is_plausible_section_heading(
    clean: str,
    pattern: re.Pattern[str],
    font_size: Optional[float] = None,
    body_font: Optional[float] = None,
    is_bold: bool = False,
    style_name: Optional[str] = None,
) -> bool:
    if not pattern.match(clean) or _is_toc_or_noise_heading(clean):
        return False
    words = clean.split()
    if len(words) > 14 or clean.endswith((".", "?", "!", ",", ";", "-")):
        return False
    # Reject figure/table caption prose (e.g. "2.7 A region partition, where each region cor-")
    if "," in clean and re.search(r",\s*(?:where|which|that|when|while)\b", clean, re.IGNORECASE):
        return False
    if len(words) > 5 and re.search(
        r"\b(?:is|are|was|were|can|will|should|have|has|had|corresponds)\b",
        clean,
        re.IGNORECASE,
    ):
        return False
    # Must contain at least one alphabetic word of >= 2 characters
    if not any(sum(ch.isalpha() for ch in w) >= 2 for w in words[1:]):
        return False
    if style_name and "heading" in style_name.lower():
        return True
    if font_size and body_font and body_font > 0:
        if (font_size / body_font) < 1.03 and not is_bold:
            # Allow unstyled numbered headings only if short title-cased phrases
            if len(words) > 7:
                return False
    return True


def _classify_heading_level(
    text: str,
    font_size: Optional[float] = None,
    body_font: Optional[float] = None,
    is_bold: bool = False,
    style_name: Optional[str] = None,
    is_first_page: bool = False,
    in_toc_page: bool = False,
) -> Optional[StructureType]:
    clean = " ".join(text.split())
    if not clean or len(clean) > 140:
        return None
    if _is_toc_or_noise_heading(clean):
        return None

    if style_name:
        s_low = style_name.lower()
        if "title" in s_low and "sub" not in s_low:
            return "document_title"
        if "subtitle" in s_low:
            return "subheading"
        if "heading 1" in s_low or s_low == "h1":
            return "chapter" if _is_plausible_chapter_heading(clean, style_name=style_name) else "heading"
        if "heading 2" in s_low or s_low == "h2":
            return "section"
        if "heading 3" in s_low or s_low == "h3":
            return "subsection"
        if "heading" in s_low:
            return "subheading"

    if in_toc_page and not _CONTENTS_HEADING_RE.match(clean):
        return None

    if _is_plausible_chapter_heading(clean, font_size=font_size, body_font=body_font, is_bold=is_bold):
        return "chapter"
    if _is_plausible_section_heading(clean, _SUBSECTION_NUM_RE, font_size=font_size, body_font=body_font, is_bold=is_bold):
        return "subsection"
    if _is_plausible_section_heading(clean, _SECTION_NUM_RE, font_size=font_size, body_font=body_font, is_bold=is_bold):
        return "section"

    if font_size and body_font and body_font > 0:
        ratio = font_size / body_font
        if ratio >= 1.6 and is_first_page and len(clean.split()) <= 14:
            return "document_title"
        # Large bold numbered top-level chapter headings without the word "Chapter" (e.g. "1 Introduction", "2 Supervised Learning: A First Approach")
        if (
            not is_first_page
            and _TOP_NUM_HEADING_RE.match(clean)
            and ratio >= 1.5
            and (is_bold or ratio >= 1.6)
            and len(clean.split()) <= 10
            and not clean.endswith((".", "?", "!", ","))
            and not _ADDRESS_OR_UNIT_RE.search(clean)
        ):
            return "chapter"
        if ratio >= 1.35 and len(clean.split()) <= 14 and not clean.endswith("."):
            return "heading"
        if (ratio >= 1.15 or is_bold) and len(clean.split()) <= 10 and not clean.endswith((".", "?", "!")):
            if not _NUMERIC_ONLY_LIST_RE.match(clean) and not _ADDRESS_OR_UNIT_RE.search(clean):
                return "subheading"

    if (
        _TOP_NUM_HEADING_RE.match(clean)
        and not clean.endswith(".")
        and not _ADDRESS_OR_UNIT_RE.search(clean)
        and len(clean.split()) <= 8
        and (font_size is None or body_font is None or (font_size / body_font) >= 1.08 or is_bold)
    ):
        return "section"

    return None


def _merge_split_pdf_heading_lines(
    layout_lines: List[Dict[str, Any]],
    body_font: Optional[float],
) -> List[Dict[str, Any]]:
    """Merge split PDF heading lines (e.g. '2.1' + 'Assignment statements', 'Chapter 2' + title)."""
    if not layout_lines:
        return []

    merged: List[Dict[str, Any]] = []
    i = 0
    n = len(layout_lines)

    while i < n:
        curr = dict(layout_lines[i])
        c_txt = (curr.get("text") or "").strip()
        if not c_txt:
            i += 1
            continue

        c_fs = float(curr.get("font_size") or 0.0)
        c_bold = bool(curr.get("is_bold"))
        c_y = curr.get("y0")

        # Case 1: Standalone '2.1' or 'Chapter 2' followed by title line
        if i + 1 < n and (
            _NUMBER_ONLY_RE.match(c_txt) or _CHAPTER_ONLY_RE.match(c_txt)
        ) and not (body_font and c_fs > 0 and c_fs < body_font * 0.95):
            nxt = layout_lines[i + 1]
            n_txt = (nxt.get("text") or "").strip()
            n_fs = float(nxt.get("font_size") or 0.0)
            n_bold = bool(nxt.get("is_bold"))
            n_y = nxt.get("y0")
            y_close = (
                not isinstance(c_y, (int, float))
                or not isinstance(n_y, (int, float))
                or (n_y - c_y) <= max(c_fs, n_fs, body_font or 11.0) * 2.2
            )
            plausible_title = (
                bool(n_txt)
                and len(n_txt) <= 95
                and len(n_txt.split()) <= 12
                and not n_txt.endswith((".", "?", "!", ",", ";"))
                and not re.match(r"^\d+[A-Za-z]", n_txt)
                and not _NUMERIC_ONLY_LIST_RE.match(n_txt)
                and (
                    body_font is None
                    or n_fs >= body_font * 1.05
                    or n_bold
                    or c_fs >= body_font * 1.05
                    or c_bold
                )
            )
            if y_close and plausible_title:
                combined_txt = f"{c_txt} {n_txt}"
                curr["text"] = combined_txt
                curr["font_size"] = max(c_fs, n_fs)
                curr["is_bold"] = c_bold or n_bold
                i += 2
                # Also merge a wrapped 2nd title line if same large heading font
                while i < n:
                    wrap = layout_lines[i]
                    w_txt = (wrap.get("text") or "").strip()
                    w_fs = float(wrap.get("font_size") or 0.0)
                    w_y = wrap.get("y0")
                    if (
                        w_txt
                        and len(w_txt.split()) <= 8
                        and not w_txt.endswith(".")
                        and body_font
                        and w_fs >= body_font * 1.2
                        and abs(w_fs - curr["font_size"]) <= 0.6
                        and (not isinstance(w_y, (int, float)) or not isinstance(n_y, (int, float)) or (w_y - n_y) <= w_fs * 1.6)
                    ):
                        curr["text"] = f"{curr['text']} {w_txt}"
                        n_y = w_y
                        i += 1
                    else:
                        break
                merged.append(curr)
                continue

        # Case 2: Wrapped multi-line heading sharing elevated heading font
        if (
            body_font
            and c_fs >= body_font * 1.25
            and len(c_txt.split()) <= 12
            and not c_txt.endswith(".")
        ):
            j = i + 1
            last_y = c_y
            while j < n:
                nxt = layout_lines[j]
                n_txt = (nxt.get("text") or "").strip()
                n_fs = float(nxt.get("font_size") or 0.0)
                n_y = nxt.get("y0")
                if (
                    n_txt
                    and abs(n_fs - c_fs) <= 0.6
                    and len(n_txt.split()) <= 10
                    and not _SECTION_NUM_RE.match(n_txt)
                    and not _CHAPTER_ONLY_RE.match(n_txt)
                    and (not isinstance(n_y, (int, float)) or not isinstance(last_y, (int, float)) or (n_y - last_y) <= c_fs * 1.6)
                ):
                    curr["text"] = f"{curr['text']} {n_txt}"
                    last_y = n_y
                    j += 1
                else:
                    break
            merged.append(curr)
            i = j
            continue

        merged.append(curr)
        i += 1

    return merged


def _split_pdf_page_into_units(
    sec: ExtractedSection,
    body_font: Optional[float],
    in_toc_page: bool = False,
) -> List[Tuple[str, Optional[float], bool]]:
    """Split a PDF page into coherent text blocks using layout_lines or paragraph breaks."""
    src = sec.source.model_dump()
    raw_layout: List[Dict[str, Any]] = src.get("layout_lines") or []
    if not raw_layout:
        return [(p.strip(), None, False) for p in sec.content.split("\n\n") if p.strip()]

    layout_lines = _merge_split_pdf_heading_lines(raw_layout, body_font)

    units: List[Tuple[str, Optional[float], bool]] = []
    buf: List[str] = []
    buf_font: Optional[float] = None
    buf_bold = False
    prev_y: Optional[float] = None

    def flush() -> None:
        nonlocal buf, buf_font, buf_bold
        if buf:
            units.append(("\n".join(buf).strip(), buf_font, buf_bold))
            buf = []
            buf_font = None
            buf_bold = False

    for ln in layout_lines:
        txt = (ln.get("text") or "").strip()
        if not txt:
            continue
        fs = float(ln.get("font_size") or 0.0) or None
        bold = bool(ln.get("is_bold"))
        y0 = ln.get("y0")

        is_heading_line = bool(
            _classify_heading_level(
                txt,
                font_size=fs,
                body_font=body_font,
                is_bold=bold,
                is_first_page=(src.get("page_number") == 1),
                in_toc_page=in_toc_page,
            )
        )
        y_gap = (
            isinstance(y0, (int, float))
            and isinstance(prev_y, (int, float))
            and (y0 - prev_y) > ((body_font or 11.0) * 1.65)
        )

        if is_heading_line:
            flush()
            units.append((txt, fs, bold))
            prev_y = y0
            continue

        is_code_ln = bool(_CODE_LINE_RE.match(txt))
        is_pipe_ln = bool(_PIPE_TABLE_RE.match(txt) or txt.count("|") >= 2)
        prev_was_code = bool(buf and _CODE_LINE_RE.match(buf[-1]))
        prev_was_pipe = bool(buf and (_PIPE_TABLE_RE.match(buf[-1]) or buf[-1].count("|") >= 2))

        if (
            (y_gap and buf)
            or (buf and is_code_ln != prev_was_code)
            or (buf and is_pipe_ln != prev_was_pipe)
        ):
            flush()

        buf.append(txt)
        if buf_font is None:
            buf_font = fs
        buf_bold = buf_bold or bold
        prev_y = y0

    flush()
    return [(t, f, b) for t, f, b in units if t]


def detect_document_structure(
    extraction: ExtractionResult,
) -> Tuple[Optional[str], List[DetectedBlock]]:
    """Detect hierarchical document structure across PDF, DOCX, PPTX, TXT, CSV, and Excel."""
    doc_meta = extraction.document_metadata or {}
    doc_title: Optional[str] = (
        str(doc_meta["title"]).strip()
        if isinstance(doc_meta.get("title"), str) and doc_meta["title"].strip()
        else None
    )

    body_font = (
        _median_pdf_body_font(extraction.sections)
        if extraction.file_type == "pdf"
        else None
    )

    blocks: List[DetectedBlock] = []
    current_chapter: Optional[str] = None
    current_section: Optional[str] = None
    current_subsection: Optional[str] = None
    current_heading: Optional[str] = None
    in_front_matter = False

    for sec in extraction.sections:
        src = sec.source.model_dump()
        src_type = src.get("type", extraction.file_type)
        page_num = src.get("page_number")
        slide_num = src.get("slide_number")
        sheet_name = src.get("sheet_name")

        # 1. Explicit tabular sources (DOCX table, CSV, Excel)
        if (src_type == "docx" and src.get("block_type") == "table") or src_type in {
            "csv",
            "excel",
        }:
            blocks.append(
                DetectedBlock(
                    source_section_index=sec.section_index,
                    text=sec.content,
                    structure_type="table",
                    page_number=page_num,
                    page_numbers=[page_num] if isinstance(page_num, int) else [],
                    slide_number=slide_num,
                    sheet_name=sheet_name,
                    chapter=current_chapter,
                    section=current_section,
                    subsection=current_subsection,
                    heading=current_heading,
                    extra={k: v for k, v in src.items() if k != "layout_lines"},
                )
            )
            continue

        # 2. PPTX slides
        if src_type == "pptx":
            slide_title = (src.get("slide_title") or "").strip()
            if slide_title:
                current_heading = slide_title
                if doc_title is None and slide_num == 1:
                    doc_title = slide_title
                blocks.append(
                    DetectedBlock(
                        source_section_index=sec.section_index,
                        text=slide_title,
                        structure_type="document_title" if slide_num == 1 else "heading",
                        slide_number=slide_num,
                        chapter=current_chapter,
                        section=current_section,
                        subsection=current_subsection,
                        heading=current_heading,
                        extra={k: v for k, v in src.items() if k != "layout_lines"},
                    )
                )
            for para in sec.content.split("\n\n"):
                p = para.strip()
                if not p or p == slide_title:
                    continue
                if _is_table_block(p):
                    st: StructureType = "table"
                elif _is_code_block(p):
                    st = "code_block"
                elif _is_list_block(p):
                    st = "list"
                else:
                    st = "paragraph"
                blocks.append(
                    DetectedBlock(
                        source_section_index=sec.section_index,
                        text=p,
                        structure_type=st,
                        slide_number=slide_num,
                        chapter=current_chapter,
                        section=current_section,
                        subsection=current_subsection,
                        heading=current_heading,
                        extra={k: v for k, v in src.items() if k != "layout_lines"},
                    )
                )
            continue

        # 3. DOCX paragraphs (reuse style_name)
        if src_type == "docx":
            style_name = src.get("style_name")
            heading_lvl = _classify_heading_level(sec.content, style_name=style_name)
            if heading_lvl is not None:
                if heading_lvl == "document_title" and doc_title is None:
                    doc_title = sec.content.strip()
                elif heading_lvl == "chapter":
                    current_chapter = sec.content.strip()
                    current_section = None
                    current_subsection = None
                elif heading_lvl == "section":
                    current_section = sec.content.strip()
                    current_subsection = None
                elif heading_lvl == "subsection":
                    current_subsection = sec.content.strip()
                current_heading = sec.content.strip()
                st = heading_lvl
            elif style_name and "list" in style_name.lower() or _is_list_block(sec.content):
                st = "list"
            elif _is_code_block(sec.content):
                st = "code_block"
            elif len(sec.content.strip()) >= 12:
                st = "paragraph"
            else:
                st = "unknown"

            blocks.append(
                DetectedBlock(
                    source_section_index=sec.section_index,
                    text=sec.content,
                    structure_type=st,
                    chapter=current_chapter,
                    section=current_section,
                    subsection=current_subsection,
                    heading=current_heading,
                    extra={k: v for k, v in src.items() if k != "layout_lines"},
                )
            )
            continue

        # 4. PDF & TXT prose units
        in_toc_page = _is_toc_page(sec.content)
        if src_type == "pdf":
            raw_units = _split_pdf_page_into_units(sec, body_font, in_toc_page=in_toc_page)
        else:
            raw_units = [
                (p.strip(), None, False)
                for p in sec.content.split("\n\n")
                if p.strip()
            ]

        for unit_text, unit_font, unit_bold in raw_units:
            clean_u = " ".join(unit_text.split())
            if _FRONT_MATTER_HEADING_RE.match(clean_u):
                in_front_matter = True
                current_heading = clean_u
                current_section = None
                current_subsection = None

            heading_lvl = _classify_heading_level(
                unit_text,
                font_size=unit_font,
                body_font=body_font,
                is_bold=unit_bold,
                is_first_page=(page_num == 1),
                in_toc_page=in_toc_page,
            )

            # Do not let unstyled running headers or front-matter prose overwrite chapter hierarchy.
            has_heading_style = bool(
                unit_bold or (unit_font and body_font and (unit_font / body_font) >= 1.12)
            )
            if heading_lvl == "chapter" and in_front_matter and not has_heading_style and len(clean_u.split()) > 3:
                heading_lvl = None

            if heading_lvl is not None:
                if heading_lvl == "document_title" and doc_title is None:
                    doc_title = clean_u
                elif heading_lvl == "chapter":
                    in_front_matter = False
                    # Avoid resetting section when running page header repeats the same chapter
                    if current_chapter is None or not clean_u.lower().startswith(current_chapter.lower()):
                        current_chapter = clean_u
                        current_section = None
                        current_subsection = None
                    else:
                        current_chapter = clean_u
                elif heading_lvl == "section" and not in_toc_page:
                    current_section = clean_u
                    current_subsection = None
                elif heading_lvl == "subsection" and not in_toc_page:
                    current_subsection = clean_u
                current_heading = clean_u
                st = heading_lvl
            elif _is_table_block(unit_text):
                st = "table"
            elif _is_code_block(unit_text):
                st = "code_block"
            elif _is_list_block(unit_text):
                st = "list"
            elif len(unit_text.strip()) >= 12:
                st = "paragraph"
            else:
                st = "unknown"

            blocks.append(
                DetectedBlock(
                    source_section_index=sec.section_index,
                    text=unit_text,
                    structure_type=st,
                    page_number=page_num,
                    page_numbers=[page_num] if isinstance(page_num, int) else [],
                    chapter=current_chapter,
                    section=current_section,
                    subsection=current_subsection,
                    heading=current_heading,
                    extra={k: v for k, v in src.items() if k != "layout_lines"},
                )
            )

    return doc_title, blocks
