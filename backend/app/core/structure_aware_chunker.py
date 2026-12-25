"""Module 2: Structure-Aware Chunking built on Module 1 Document Intelligence."""

import hashlib
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.core.chunker import estimate_token_count
from app.core.text_cleaner import clean_text
from app.schemas.chunk import (
    ChunkingConfig,
    ChunkingSummary,
    ChunkRecord,
    ChunkSourceReference,
)
from app.schemas.document_intelligence import StructuredBlock, StructuredDocument
from app.schemas.extraction import ExtractionResult

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CHAPTER_NUM_RE = re.compile(r"^(?:chapter|part|unit|module)?\s*(\d+|[ivxlcdm]+)\b", re.IGNORECASE)
_SECTION_NUM_RE = re.compile(r"^(\d+\.\d+)\b")
_SUBSECTION_NUM_RE = re.compile(r"^(\d+\.\d+\.\d+)\b")
_CODE_SPLIT_RE = re.compile(r"\n(?=(?:def |class |async def ))")

_HEADING_STRUCTURES = {
    "document_title",
    "chapter",
    "section",
    "subsection",
    "heading",
    "subheading",
}


def _extract_number(text: Optional[str], pattern: re.Pattern[str]) -> Optional[str]:
    if not text:
        return None
    m = pattern.match(text.strip())
    return m.group(1) if m else None


def _build_heading_path(
    chapter: Optional[str],
    section: Optional[str],
    subsection: Optional[str],
    heading: Optional[str] = None,
) -> Optional[str]:
    parts: List[str] = []
    for p in (chapter, section, subsection):
        if p and p.strip() and p.strip() not in parts:
            parts.append(p.strip())
    if not parts and heading and heading.strip():
        parts.append(heading.strip())
    return " > ".join(parts) if parts else None


def _clean_preserving_structure(text: str, structure_type: str) -> str:
    if structure_type in {"code_block", "table"}:
        lines = [ln.rstrip() for ln in text.replace("\r\n", "\n").splitlines()]
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        return "\n".join(lines)
    return clean_text(text)


@dataclass
class _PreparedBlock:
    block_id: str
    block_index: int
    source_section_index: int
    text: str
    tokens: int
    structure_type: str
    content_type: str
    page_number: Optional[int]
    page_numbers: List[int]
    slide_number: Optional[int]
    sheet_name: Optional[str]
    chapter: Optional[str]
    section: Optional[str]
    subsection: Optional[str]
    heading: Optional[str]
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def hierarchy_key(self) -> Tuple[str, Optional[str], Optional[str], Optional[str]]:
        if self.chapter is None and self.section is None and self.subsection is None:
            if not self.is_heading and self.content_type in {"front_matter", "navigation"}:
                return (self.content_type, None, None, None)
        return ("body", self.chapter, self.section, self.subsection)

    @property
    def is_heading(self) -> bool:
        return self.structure_type in _HEADING_STRUCTURES


@dataclass
class _SemanticUnit:
    blocks: List[_PreparedBlock]
    hierarchy_key: Tuple[str, Optional[str], Optional[str], Optional[str]]
    chapter: Optional[str]
    section: Optional[str]
    subsection: Optional[str]
    heading: Optional[str]
    semantic_label: str
    text: str
    tokens: int


def _prepare_blocks(structured_doc: StructuredDocument) -> List[_PreparedBlock]:
    """Stage 1: Clean and prepare Module 1 blocks while preserving code/table formatting."""
    prepared: List[_PreparedBlock] = []
    for blk in structured_doc.blocks:
        meta = blk.metadata
        cleaned = _clean_preserving_structure(blk.text, meta.structure_type)
        if not cleaned:
            continue
        tokens = estimate_token_count(cleaned)
        if tokens <= 0:
            continue
        pages = sorted(set(meta.page_numbers)) if meta.page_numbers else (
            [meta.page_number] if isinstance(meta.page_number, int) else []
        )
        prepared.append(
            _PreparedBlock(
                block_id=blk.block_id,
                block_index=blk.block_index,
                source_section_index=blk.source_section_index,
                text=cleaned,
                tokens=tokens,
                structure_type=meta.structure_type,
                content_type=meta.content_type,
                page_number=meta.page_number,
                page_numbers=pages,
                slide_number=meta.slide_number,
                sheet_name=meta.sheet_name,
                chapter=meta.chapter,
                section=meta.section,
                subsection=meta.subsection,
                heading=meta.heading,
                extra=dict(meta.extra),
            )
        )
    return prepared


def _norm_header_text(text: str) -> str:
    """Normalize punctuation/whitespace for running-header comparison."""
    return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))


def _strip_trailing_running_headers(groups: List[List[_PreparedBlock]]) -> List[List[_PreparedBlock]]:
    """Remove trailing page-top running-header/page-number blocks that belong to the next group's section."""
    if len(groups) < 2:
        return groups

    cleaned: List[List[_PreparedBlock]] = []
    for idx, g in enumerate(groups):
        if idx + 1 >= len(groups) or len(g) < 2:
            cleaned.append(g)
            continue

        next_g = groups[idx + 1]
        next_rep = next((b for b in next_g if not b.is_heading), next_g[0])
        next_labels = {
            _norm_header_text(lbl)
            for lbl in (next_rep.section, next_rep.subsection, next_rep.chapter)
            if lbl
        }
        if not next_labels:
            cleaned.append(g)
            continue

        # Identify trailing blocks on the final page of g when g started on an earlier page
        pages_in_g = [b.page_number for b in g if b.page_number is not None]
        if not pages_in_g or min(pages_in_g) >= max(pages_in_g):
            cleaned.append(g)
            continue
        last_page = max(pages_in_g)

        trim_idx = len(g)
        while trim_idx > 1:
            tail = g[trim_idx - 1]
            if tail.page_number != last_page or len(tail.text) > 140:
                break
            norm_tail = _norm_header_text(tail.text)
            is_page_num = tail.text.strip().isdigit() and len(tail.text.strip()) <= 4
            is_next_running_hdr = bool(norm_tail and norm_tail in next_labels)
            if is_page_num or is_next_running_hdr:
                trim_idx -= 1
            else:
                break

        # Only strip if we actually found a running-header match (don't strip standalone page numbers alone)
        removed = g[trim_idx:]
        has_header_match = any(
            _norm_header_text(b.text) in next_labels for b in removed
        )
        cleaned.append(g[:trim_idx] if has_header_match else g)

    return cleaned


def _group_by_hierarchy(blocks: List[_PreparedBlock]) -> List[List[_PreparedBlock]]:
    """Stage 2: Partition prepared blocks into contiguous hierarchy groups, carrying heading-only openers into their first child section."""
    if not blocks:
        return []
    groups: List[List[_PreparedBlock]] = []
    current: List[_PreparedBlock] = [blocks[0]]
    current_key = blocks[0].hierarchy_key

    for blk in blocks[1:]:
        if blk.hierarchy_key == current_key:
            current.append(blk)
        else:
            groups.append(current)
            current = [blk]
            current_key = blk.hierarchy_key
    if current:
        groups.append(current)

    groups = _strip_trailing_running_headers(groups)

    # Merge heading-only group into the following group when both share the same chapter
    merged_groups: List[List[_PreparedBlock]] = []
    i = 0
    while i < len(groups):
        g = groups[i]
        if (
            i + 1 < len(groups)
            and all(b.is_heading for b in g)
            and g[0].chapter is not None
            and groups[i + 1][0].chapter == g[0].chapter
        ):
            groups[i + 1] = g + groups[i + 1]
            i += 1
            continue
        merged_groups.append(g)
        i += 1
    return merged_groups


def _can_merge_semantically(prev_blk: _PreparedBlock, next_blk: _PreparedBlock) -> bool:
    """Conservative semantic affinity rules within the same hierarchy group."""
    if prev_blk.is_heading:
        return True
    p_ct, n_ct = prev_blk.content_type, next_blk.content_type
    p_st, n_st = prev_blk.structure_type, next_blk.structure_type

    # Keep atomic tables separate
    if p_st == "table" or n_st == "table":
        return False
    # Non-body (front_matter / navigation / pre-chapter unknown) can group together cleanly
    if (
        prev_blk.chapter is None
        and next_blk.chapter is None
        and p_ct in {"front_matter", "navigation", "unknown"}
        and n_ct in {"front_matter", "navigation", "unknown"}
    ):
        return True
    if p_ct == "definition" and n_ct in {"explanation", "example", "code_example", "unknown"}:
        return True
    if p_ct in {"explanation", "unknown"} and n_ct in {"example", "code_example", "explanation", "unknown"}:
        return True
    if p_ct == "example" and n_ct == "code_example":
        return True
    if p_ct == "exercise" and n_ct in {"exercise", "code_example"} and n_st == "list":
        return True
    if p_st in {"paragraph"} and n_st == "list":
        return True
    if p_ct == n_ct and p_ct in {"front_matter", "navigation", "reference", "conclusion"}:
        return True
    return False


def _build_semantic_units(
    hierarchy_group: List[_PreparedBlock],
    max_tokens: int,
) -> List[_SemanticUnit]:
    """Stage 3: Group blocks within a single hierarchy group into semantic units."""
    if not hierarchy_group:
        return []

    units: List[_SemanticUnit] = []
    buf: List[_PreparedBlock] = []
    buf_tokens = 0

    def flush_buf() -> None:
        nonlocal buf, buf_tokens
        if not buf:
            return
        text = "\n\n".join(b.text for b in buf)
        non_heading_cts = [b.content_type for b in buf if not b.is_heading]
        label = non_heading_cts[0] if non_heading_cts else buf[0].content_type
        rep = next((b for b in buf if not b.is_heading), buf[0])
        units.append(
            _SemanticUnit(
                blocks=list(buf),
                hierarchy_key=rep.hierarchy_key,
                chapter=rep.chapter,
                section=rep.section,
                subsection=rep.subsection,
                heading=rep.heading,
                semantic_label=label,
                text=text,
                tokens=estimate_token_count(text),
            )
        )
        buf = []
        buf_tokens = 0

    for blk in hierarchy_group:
        if not buf:
            buf.append(blk)
            buf_tokens = blk.tokens
            continue

        prev = buf[-1]
        should_merge = _can_merge_semantically(prev, blk)
        # Keep heading attached to next block even if tight, unless combined exceeds max_tokens * 1.15
        if prev.is_heading and (buf_tokens + blk.tokens <= max_tokens):
            should_merge = True
        elif should_merge and (buf_tokens + blk.tokens > max_tokens):
            should_merge = False

        if should_merge:
            buf.append(blk)
            buf_tokens += blk.tokens
        else:
            flush_buf()
            buf.append(blk)
            buf_tokens = blk.tokens

    flush_buf()
    return units


def _split_oversized_text(
    text: str,
    structure_type: str,
    max_tokens: int,
) -> List[str]:
    """Stage 5: Split a single oversized block safely (code -> table -> paragraphs -> sentences -> words)."""
    if estimate_token_count(text) <= max_tokens:
        return [text]

    # Table splitting with repeated markdown header if pipe-formatted
    lines = text.splitlines()
    if structure_type == "table" and len(lines) >= 3 and "|" in lines[0] and "---" in lines[1]:
        header = f"{lines[0]}\n{lines[1]}"
        header_tokens = estimate_token_count(header)
        chunks_out: List[str] = []
        cur_rows: List[str] = []
        cur_tokens = header_tokens
        for row in lines[2:]:
            rt = estimate_token_count(row)
            if cur_rows and cur_tokens + rt > max_tokens:
                chunks_out.append(header + "\n" + "\n".join(cur_rows))
                cur_rows = [row]
                cur_tokens = header_tokens + rt
            else:
                cur_rows.append(row)
                cur_tokens += rt
        if cur_rows:
            chunks_out.append(header + "\n" + "\n".join(cur_rows))
        return chunks_out

    # Code block splitting on function/class boundaries, then blank lines, then lines
    if structure_type == "code_block":
        parts = [p for p in _CODE_SPLIT_RE.split(text) if p.strip()]
        if len(parts) == 1:
            parts = [p for p in text.split("\n\n") if p.strip()]
        if len(parts) == 1:
            parts = [ln for ln in text.splitlines() if ln.strip()]
        out: List[str] = []
        cur: List[str] = []
        cur_t = 0
        for part in parts:
            pt = estimate_token_count(part)
            if pt > max_tokens:
                if cur:
                    out.append("\n".join(cur))
                    cur, cur_t = [], 0
                # Fall back to line-level split for extremely long single block
                for ln in part.splitlines():
                    lt = estimate_token_count(ln)
                    if cur and cur_t + lt > max_tokens:
                        out.append("\n".join(cur))
                        cur, cur_t = [ln], lt
                    else:
                        cur.append(ln)
                        cur_t += lt
            elif cur and cur_t + pt > max_tokens:
                out.append("\n".join(cur))
                cur, cur_t = [part], pt
            else:
                cur.append(part)
                cur_t += pt
        if cur:
            out.append("\n".join(cur))
        return [c for c in out if c.strip()]

    # Prose / list: paragraphs -> sentences -> words
    segments: List[str] = []
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if estimate_token_count(para) <= max_tokens:
            segments.append(para)
            continue
        for sent in _SENTENCE_SPLIT_RE.split(para):
            sent = sent.strip()
            if not sent:
                continue
            if estimate_token_count(sent) <= max_tokens:
                segments.append(sent)
                continue
            words = sent.split()
            w_buf: List[str] = []
            for w in words:
                cand = " ".join(w_buf + [w])
                if w_buf and estimate_token_count(cand) > max_tokens:
                    segments.append(" ".join(w_buf))
                    w_buf = [w]
                else:
                    w_buf.append(w)
            if w_buf:
                segments.append(" ".join(w_buf))

    out_prose: List[str] = []
    p_buf: List[str] = []
    p_tok = 0
    for seg in segments:
        st = estimate_token_count(seg)
        if p_buf and p_tok + st > max_tokens:
            out_prose.append("\n\n".join(p_buf))
            p_buf, p_tok = [seg], st
        else:
            p_buf.append(seg)
            p_tok += st
    if p_buf:
        out_prose.append("\n\n".join(p_buf))
    return out_prose


def _compute_record_content_type(blocks: Sequence[_PreparedBlock]) -> str:
    st_set = {b.structure_type for b in blocks}
    has_table = "table" in st_set
    has_text = bool(st_set - {"table"})
    if has_table and has_text:
        return "mixed"
    if has_table:
        return "table"
    return "text"


def _deterministic_chunk_id(document_id: str, chunk_index: int, content: str) -> str:
    digest = hashlib.sha1(content.encode("utf-8")).hexdigest()[:12]
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{document_id}:{chunk_index}:{digest}"))


def validate_and_summarize_chunks(
    chunks: List[ChunkRecord],
    strategy: str = "structure_aware",
    min_chunk_tokens: int = 80,
    max_chunk_tokens: int = 350,
) -> ChunkingSummary:
    """Stage 7: Validate chunk invariants and compute ChunkingSummary."""
    warnings: List[str] = []
    if not chunks:
        return ChunkingSummary(
            chunking_strategy=strategy,
            total_chunks=0,
            warnings=["No non-empty chunks generated."],
        )

    counts = [c.token_count for c in chunks]
    tiny = sum(1 for t in counts if t < min_chunk_tokens)
    oversized = sum(1 for t in counts if t > max_chunk_tokens)
    semantic_groups: Dict[str, int] = {}
    for c in chunks:
        sem_ct = str(c.source_metadata.get("content_type") or c.content_type)
        semantic_groups[sem_ct] = semantic_groups.get(sem_ct, 0) + 1

    if tiny > 0:
        warnings.append(f"{tiny} chunk(s) below {min_chunk_tokens} tokens.")
    if oversized > 0:
        warnings.append(f"{oversized} chunk(s) exceed {max_chunk_tokens} tokens.")

    return ChunkingSummary(
        chunking_strategy=strategy,
        total_chunks=len(chunks),
        avg_token_count=round(sum(counts) / len(counts), 2),
        min_token_count=min(counts),
        max_token_count=max(counts),
        tiny_chunk_count=tiny,
        oversized_chunk_count=oversized,
        semantic_groups=semantic_groups,
        warnings=warnings,
    )


class StructureAwareChunker:
    """Turns Module 1 StructuredDocument (+ optional ExtractionResult) into hierarchy-aware chunks."""

    def __init__(self, config: ChunkingConfig) -> None:
        self._config = config

    def chunk_structured_document(
        self,
        structured_doc: StructuredDocument,
        extraction: Optional[ExtractionResult] = None,
        owner_id: Optional[str] = None,
    ) -> List[ChunkRecord]:
        max_tokens = getattr(self._config, "max_chunk_tokens", None) or self._config.chunk_size
        min_tokens = max(1, min(self._config.min_chunk_tokens, max_tokens))
        overlap_target = max(0, min(self._config.chunk_overlap, max_tokens // 2))
        now = datetime.now(timezone.utc)

        sec_lookup: Dict[int, Dict[str, Any]] = {}
        if extraction is not None:
            for sec in extraction.sections:
                sec_lookup[sec.section_index] = sec.source.model_dump()

        prepared = _prepare_blocks(structured_doc)
        if not prepared:
            return []

        hierarchy_groups = _group_by_hierarchy(prepared)
        records: List[ChunkRecord] = []

        def emit_chunk(
            raw_text: str,
            blocks: Sequence[_PreparedBlock],
            parent_chunk_id: Optional[str] = None,
            overlap_tokens: int = 0,
        ) -> None:
            clean_raw = raw_text.strip()
            if not clean_raw:
                return

            rep = next((b for b in blocks if not b.is_heading), blocks[0])
            heading_path = _build_heading_path(
                rep.chapter, rep.section, rep.subsection, rep.heading
            )
            enriched_text = clean_raw
            is_heading_enriched = False
            if (
                self._config.include_heading_context
                and heading_path
                and rep.content_type not in {"front_matter", "navigation"}
            ):
                first_line = clean_raw.splitlines()[0].strip()
                last_heading = heading_path.split(" > ")[-1]
                if last_heading not in first_line and heading_path not in first_line:
                    candidate = f"[{heading_path}]\n{clean_raw}"
                    if estimate_token_count(candidate) <= max_tokens:
                        enriched_text = candidate
                        is_heading_enriched = True

            # Provenance & weighted page_number
            seen_secs: set[int] = set()
            refs: List[ChunkSourceReference] = []
            page_weights: Dict[int, int] = {}
            all_pages: set[int] = set()
            for b in blocks:
                for p in b.page_numbers:
                    all_pages.add(p)
                if isinstance(b.page_number, int):
                    all_pages.add(b.page_number)
                    page_weights[b.page_number] = page_weights.get(b.page_number, 0) + b.tokens
                if b.source_section_index not in seen_secs:
                    seen_secs.add(b.source_section_index)
                    src_dict = dict(
                        sec_lookup.get(
                            b.source_section_index,
                            {
                                "type": structured_doc.document_type,
                                "page_number": b.page_number,
                            },
                        )
                    )
                    src_dict.pop("layout_lines", None)
                    refs.append(
                        ChunkSourceReference(
                            section_index=b.source_section_index,
                            source=src_dict,
                        )
                    )

            sorted_pages = sorted(all_pages)
            dominant_page = (
                max(sorted_pages, key=lambda p: (page_weights.get(p, 0), -p))
                if sorted_pages
                else None
            )

            chunk_idx = len(records) + 1
            chunk_id = _deterministic_chunk_id(
                structured_doc.document_id, chunk_idx, enriched_text
            )
            non_heading_cts = [b.content_type for b in blocks if not b.is_heading]
            sem_ct = non_heading_cts[0] if non_heading_cts else blocks[0].content_type
            sem_st = (
                next((b.structure_type for b in blocks if not b.is_heading), blocks[0].structure_type)
            )

            source_meta: Dict[str, Any] = {
                "type": structured_doc.document_type,
                "section_indices": [r.section_index for r in refs],
                "chapter": rep.chapter,
                "chapter_number": _extract_number(rep.chapter, _CHAPTER_NUM_RE),
                "section": rep.section,
                "section_number": _extract_number(rep.section, _SECTION_NUM_RE),
                "subsection": rep.subsection,
                "subsection_number": _extract_number(rep.subsection, _SUBSECTION_NUM_RE),
                "heading_path": heading_path,
                "structure_type": sem_st,
                "content_type": sem_ct,
                "source_block_ids": [b.block_id for b in blocks],
                "chunking_strategy": "structure_aware",
                "parent_chunk_id": parent_chunk_id,
                "overlap_tokens": overlap_tokens,
                "is_heading_enriched": is_heading_enriched,
            }
            if sorted_pages:
                source_meta["page_numbers"] = sorted_pages
                source_meta["page_number"] = dominant_page
            if rep.slide_number is not None:
                source_meta["slide_number"] = rep.slide_number
            if rep.sheet_name is not None:
                source_meta["sheet_name"] = rep.sheet_name

            records.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    document_id=structured_doc.document_id,
                    owner_id=owner_id,
                    parent_chunk_id=parent_chunk_id,
                    chunk_index=chunk_idx,
                    content=enriched_text,
                    raw_content=clean_raw,
                    token_count=estimate_token_count(enriched_text),
                    content_type=_compute_record_content_type(blocks),
                    chunking_strategy="structure_aware",
                    source_metadata=source_meta,
                    contributing_sections=refs,
                    created_at=now,
                )
            )

        for h_group in hierarchy_groups:
            sem_units = _build_semantic_units(h_group, max_tokens=max_tokens)
            pending_units: List[_SemanticUnit] = []
            pending_tokens = 0

            def flush_pending() -> None:
                nonlocal pending_units, pending_tokens
                if not pending_units:
                    return
                merged_text = "\n\n".join(u.text for u in pending_units)
                merged_blocks = [b for u in pending_units for b in u.blocks]
                emit_chunk(merged_text, merged_blocks)
                pending_units = []
                pending_tokens = 0

            for unit in sem_units:
                if unit.tokens > max_tokens:
                    flush_pending()
                    parent_id = str(
                        uuid.uuid5(
                            uuid.NAMESPACE_DNS,
                            f"{structured_doc.document_id}:parent:{len(records) + 1}",
                        )
                    )
                    rep_st = next(
                        (b.structure_type for b in unit.blocks if not b.is_heading),
                        unit.blocks[0].structure_type,
                    )
                    pieces = _split_oversized_text(unit.text, rep_st, max_tokens)
                    for idx_p, piece in enumerate(pieces):
                        emit_chunk(
                            piece,
                            unit.blocks,
                            parent_chunk_id=parent_id,
                            overlap_tokens=0 if idx_p == 0 else min(overlap_target, estimate_token_count(piece)),
                        )
                    continue

                if pending_units and pending_tokens + unit.tokens > max_tokens:
                    flush_pending()
                    # Adaptive small-unit check: start new pending with unit
                    pending_units = [unit]
                    pending_tokens = unit.tokens
                else:
                    pending_units.append(unit)
                    pending_tokens += unit.tokens

            # Merge tiny trailing unit only if same hierarchy group and within hard max_tokens
            flush_pending()
            if (
                len(records) >= 2
                and records[-1].token_count < min_tokens
                and records[-1].source_metadata.get("chapter") == records[-2].source_metadata.get("chapter")
                and records[-1].source_metadata.get("section") == records[-2].source_metadata.get("section")
                and records[-1].source_metadata.get("subsection") == records[-2].source_metadata.get("subsection")
                and records[-1].content_type == records[-2].content_type == "text"
                and (
                    (
                        records[-1].source_metadata.get("content_type") not in {"front_matter", "navigation"}
                        and records[-2].source_metadata.get("content_type") not in {"front_matter", "navigation"}
                    )
                    or (
                        records[-1].source_metadata.get("content_type") == records[-2].source_metadata.get("content_type")
                    )
                )
            ):
                last = records[-1]
                prev = records[-2]
                combined_raw = f"{prev.raw_content or prev.content}\n\n{last.raw_content or last.content}"
                if estimate_token_count(combined_raw) <= max_tokens:
                    records.pop()
                    records.pop()
                    prev_blocks = [
                        b for b in prepared if b.block_id in set(prev.source_metadata.get("source_block_ids", []))
                    ]
                    last_blocks = [
                        b for b in prepared if b.block_id in set(last.source_metadata.get("source_block_ids", []))
                    ]
                    emit_chunk(combined_raw, prev_blocks + last_blocks)

        return records
