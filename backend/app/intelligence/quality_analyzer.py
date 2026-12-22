"""Document extraction and structural quality analysis (non-destructive reporting)."""

import hashlib
import re
from collections import Counter
from typing import Dict, List, Sequence

from app.schemas.document_intelligence import (
    DocumentQualityReport,
    QualityIssue,
    StructuredBlock,
)
from app.schemas.extraction import ExtractionResult

_REPLACEMENT_CHAR_RE = re.compile(r"\ufffd")
_NUMERIC_OR_SYMBOL_ONLY_RE = re.compile(r"^[\d.\-+,\s/()%]+$")


def _is_allowed_math_or_punct(ch: str) -> bool:
    if ch.isalnum() or ch in ".,;:!?()'\"[]{}+-*/=<>_#@%&\\|~`^$•–—’‘“”":
        return True
    cp = ord(ch)
    # Greek & Coptic, General Punctuation, Arrows, Math Operators, Misc Math Symbols
    return (
        (0x0370 <= cp <= 0x03FF)
        or (0x2000 <= cp <= 0x206F)
        or (0x2190 <= cp <= 0x22FF)
        or (0x27C0 <= cp <= 0x27EF)
        or (0x1D400 <= cp <= 0x1D7FF)
    )


def _is_garbled(text: str) -> bool:
    if not text or len(text) < 10:
        return False
    if len(_REPLACEMENT_CHAR_RE.findall(text)) >= 2:
        return True
    non_space = [ch for ch in text if not ch.isspace()]
    if len(non_space) < 20:
        return False
    weird = sum(1 for ch in non_space if not _is_allowed_math_or_punct(ch))
    return (weird / len(non_space)) > 0.35


def analyze_document_quality(
    extraction: ExtractionResult,
    blocks: Sequence[StructuredBlock],
) -> DocumentQualityReport:
    """Analyze extraction & structure quality without deleting or altering content."""
    issues: List[QualityIssue] = []

    # 1. Empty pages (for PDFs with total_pages)
    empty_pages: List[int] = []
    if extraction.file_type == "pdf" and extraction.total_pages:
        present_pages = {
            sec.source.model_dump().get("page_number")
            for sec in extraction.sections
        }
        empty_pages = [
            p for p in range(1, extraction.total_pages + 1) if p not in present_pages
        ]
        if empty_pages:
            issues.append(
                QualityIssue(
                    severity="warning",
                    issue_type="empty_page",
                    message=f"Found {len(empty_pages)} page(s) with no extractable text.",
                    page_numbers=empty_pages[:25],
                )
            )

    # 2. Repeated headers / footers (line-level & recurring block-level page furniture)
    edge_line_pages: Dict[str, List[int]] = {}
    for sec in extraction.sections:
        pno = sec.source.model_dump().get("page_number")
        if not isinstance(pno, int):
            continue
        lines = [ln.strip() for ln in sec.content.splitlines() if ln.strip()]
        if not lines:
            continue
        for candidate in {lines[0], lines[-1]}:
            norm = re.sub(r"\d+", "#", candidate).strip()
            if 4 <= len(norm) <= 120:
                edge_line_pages.setdefault(norm, []).append(pno)

    repeated_hf = [
        line for line, pgs in edge_line_pages.items() if len(set(pgs)) >= 3
    ]
    hf_set = set(repeated_hf)

    # Also detect identical blocks (e.g., copyright footers) recurring across >= 3 distinct pages
    block_hash_pages: Dict[str, set[int]] = {}
    for blk in blocks:
        pno = blk.metadata.page_number
        norm_text = " ".join(blk.text.lower().split())
        if isinstance(pno, int) and len(norm_text) >= 20:
            h = hashlib.sha256(norm_text.encode("utf-8")).hexdigest()
            block_hash_pages.setdefault(h, set()).add(pno)

    recurring_furniture_hashes = {
        h
        for h, pgs in block_hash_pages.items()
        if len(pgs) >= 3
    }

    if repeated_hf or recurring_furniture_hashes:
        issues.append(
            QualityIssue(
                severity="warning",
                issue_type="repeated_header_footer",
                message=(
                    f"Detected {len(repeated_hf)} header/footer pattern(s) and "
                    f"{len(recurring_furniture_hashes)} recurring page-furniture block(s) across 3+ pages."
                ),
            )
        )

    # 3. Duplicate content blocks (excluding recurring page furniture), short blocks, garbled blocks
    seen_hashes: Dict[str, int] = {}
    duplicate_indices: List[int] = []
    short_indices: List[int] = []
    garbled_indices: List[int] = []
    garbled_pages: List[int] = []
    page_blocks: Dict[int, List[StructuredBlock]] = {}
    page_chars: Counter[int] = Counter()

    for blk in blocks:
        pno = blk.metadata.page_number
        if isinstance(pno, int):
            page_blocks.setdefault(pno, []).append(blk)
            page_chars[pno] += blk.char_count

        norm_text = " ".join(blk.text.lower().split())
        norm_line = re.sub(r"\d+", "#", blk.text.strip()).strip()
        if len(norm_text) >= 25:
            h = hashlib.sha256(norm_text.encode("utf-8")).hexdigest()
            if h not in recurring_furniture_hashes and norm_line not in hf_set:
                if h in seen_hashes:
                    duplicate_indices.append(blk.block_index)
                else:
                    seen_hashes[h] = blk.block_index

        if (
            blk.char_count < 25
            and blk.metadata.structure_type in {"paragraph", "unknown"}
            and blk.metadata.content_type in {"explanation", "unknown"}
            and not _NUMERIC_OR_SYMBOL_ONLY_RE.match(blk.text.strip())
            and norm_line not in hf_set
        ):
            short_indices.append(blk.block_index)

        if _is_garbled(blk.text):
            garbled_indices.append(blk.block_index)
            if isinstance(pno, int):
                garbled_pages.append(pno)

    if duplicate_indices:
        issues.append(
            QualityIssue(
                severity="warning",
                issue_type="duplicate_content",
                message=f"Detected {len(duplicate_indices)} duplicate content block(s).",
                block_indices=duplicate_indices[:25],
            )
        )

    if short_indices:
        issues.append(
            QualityIssue(
                severity="warning",
                issue_type="short_block",
                message=f"Detected {len(short_indices)} very short extracted prose fragment(s) (<25 chars).",
                block_indices=short_indices[:25],
            )
        )

    if garbled_indices:
        issues.append(
            QualityIssue(
                severity="error",
                issue_type="garbled_text",
                message=f"Detected {len(garbled_indices)} potentially garbled/corrupted text block(s).",
                page_numbers=sorted(set(garbled_pages))[:25],
                block_indices=garbled_indices[:25],
            )
        )

    # 4. Navigation-only pages: require >= 2 navigation blocks (or explicit TOC/index markers)
    # and zero substantive content blocks so chapter-opener pages are not flagged.
    substantive_types = {
        "definition",
        "explanation",
        "example",
        "code_example",
        "exercise",
        "table",
        "reference",
        "conclusion",
    }
    nav_pages: List[int] = []
    for pno, blks in sorted(page_blocks.items()):
        non_hf = [
            b
            for b in blks
            if re.sub(r"\d+", "#", b.text.strip()).strip() not in hf_set
        ]
        if not non_hf:
            continue
        has_substantive = any(b.metadata.content_type in substantive_types for b in non_hf)
        nav_count = sum(1 for b in non_hf if b.metadata.content_type == "navigation")
        has_toc_pattern = any("..." in b.text or ". ." in b.text for b in non_hf)
        if not has_substantive and (
            (nav_count >= 1 and has_toc_pattern) or nav_count >= 4
        ) and all(
            b.metadata.content_type in {"navigation", "front_matter", "unknown"} for b in non_hf
        ):
            nav_pages.append(pno)

    if nav_pages:
        issues.append(
            QualityIssue(
                severity="warning",
                issue_type="navigation_only_page",
                message=f"Detected {len(nav_pages)} navigation-only page(s) (TOC/index).",
                page_numbers=nav_pages[:25],
            )
        )

    # 5. Missing structure in multi-page documents
    has_structure = any(
        b.metadata.structure_type in {"document_title", "chapter", "section", "subsection", "heading", "subheading"}
        for b in blocks
    )
    if (extraction.total_pages or 0) >= 3 and not has_structure:
        issues.append(
            QualityIssue(
                severity="warning",
                issue_type="missing_structure",
                message="Multi-page document has no confidently detected chapters, sections, or headings.",
            )
        )

    # 6. Unusual page-content distribution
    if len(page_chars) >= 3:
        max_c = max(page_chars.values())
        sparse_pages = [
            p for p, c in sorted(page_chars.items()) if max_c >= 600 and c < 40
        ]
        if sparse_pages:
            issues.append(
                QualityIssue(
                    severity="warning",
                    issue_type="unusual_page_distribution",
                    message=f"Detected {len(sparse_pages)} unusually sparse page(s) (<40 chars) compared to dense pages.",
                    page_numbers=sparse_pages[:25],
                )
            )

    warning_count = sum(1 for i in issues if i.severity == "warning")
    error_count = sum(1 for i in issues if i.severity == "error")

    return DocumentQualityReport(
        total_pages=extraction.total_pages,
        total_blocks=len(blocks),
        empty_pages=empty_pages,
        navigation_pages=nav_pages,
        repeated_headers_footers=repeated_hf,
        duplicate_block_count=len(duplicate_indices),
        short_block_count=len(short_indices),
        garbled_block_count=len(garbled_indices),
        has_structure=has_structure,
        warning_count=warning_count,
        error_count=error_count,
        issues=issues,
    )
