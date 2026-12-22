"""Meaningful, metadata-preserving document chunker."""

import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

from app.core.text_cleaner import clean_text
from app.schemas.chunk import (
    ChunkingConfig,
    ChunkRecord,
    ChunkSourceReference,
)
from app.schemas.extraction import ExtractedSection, ExtractionResult

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def estimate_token_count(text: str) -> int:
    """Deterministic, dependency-free token count approximation."""
    if not text or not text.strip():
        return 0
    return len(_TOKEN_RE.findall(text))


def _format_md_row(cells: List[str]) -> str:
    cleaned = [clean_text(str(c)).replace("|", "\\|") for c in cells]
    return "| " + " | ".join(cleaned) + " |"


def _build_md_header(headers: List[str]) -> Tuple[str, str]:
    header_line = _format_md_row(headers)
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"
    return header_line, sep_line


def _aggregate_source_metadata(
    refs: List[ChunkSourceReference],
    page_weights: Dict[int, int] | None = None,
) -> Dict[str, Any]:
    """Build a concise summary of source locations from contributing sections."""
    if not refs:
        return {}

    first_src = refs[0].source
    doc_type = first_src.get("type", "unknown")
    meta: Dict[str, Any] = {
        "type": doc_type,
        "section_indices": [r.section_index for r in refs],
    }

    if doc_type == "pdf":
        pages = sorted({r.source["page_number"] for r in refs if "page_number" in r.source})
        if pages:
            meta["page_numbers"] = pages
            if page_weights:
                dominant_page = max(
                    pages,
                    key=lambda p: (page_weights.get(p, 0), -p),
                )
                meta["page_number"] = dominant_page
            else:
                meta["page_number"] = pages[0]
    elif doc_type == "docx":
        para_indices = [
            r.source["paragraph_index"]
            for r in refs
            if r.source.get("block_type") == "paragraph" and "paragraph_index" in r.source
        ]
        table_indices = [
            r.source["table_index"]
            for r in refs
            if r.source.get("block_type") == "table" and "table_index" in r.source
        ]
        if para_indices:
            meta["paragraph_indices"] = para_indices
        if table_indices:
            meta["table_indices"] = table_indices
    elif doc_type == "pptx":
        slides = sorted({r.source["slide_number"] for r in refs if "slide_number" in r.source})
        titles = [r.source["slide_title"] for r in refs if r.source.get("slide_title")]
        if slides:
            meta["slide_numbers"] = slides
            meta["slide_number"] = slides[0]
        if titles:
            meta["slide_title"] = titles[0]
    elif doc_type == "txt":
        starts = [r.source["line_start"] for r in refs if "line_start" in r.source]
        ends = [r.source["line_end"] for r in refs if "line_end" in r.source]
        if starts and ends:
            meta["line_start"] = min(starts)
            meta["line_end"] = max(ends)
        if "encoding" in first_src:
            meta["encoding"] = first_src["encoding"]

    return meta


@dataclass
class _ProseUnit:
    text: str
    tokens: int
    ref: ChunkSourceReference


class DocumentChunker:
    """Transforms extracted document sections into clean, metadata-rich chunks."""

    def __init__(self, config: ChunkingConfig) -> None:
        self._config = config

    def chunk_extraction(self, extraction: ExtractionResult) -> List[ChunkRecord]:
        """Clean and chunk all sections of an ExtractionResult in order."""
        chunks: List[ChunkRecord] = []
        prose_buffer: List[_ProseUnit] = []
        now = datetime.now(timezone.utc)

        def flush_prose_buffer() -> None:
            nonlocal prose_buffer
            if not prose_buffer:
                return
            new_chunks = self._chunk_prose_units(
                units=prose_buffer,
                document_id=extraction.document_id,
                start_index=len(chunks) + 1,
                created_at=now,
            )
            chunks.extend(new_chunks)
            prose_buffer = []

        sections = extraction.sections
        idx = 0
        while idx < len(sections):
            section = sections[idx]
            src = section.source.model_dump()
            src_type = src.get("type", "")

            # 1. CSV / Excel: group consecutive rows (same sheet for Excel) into table chunks.
            if src_type in {"csv", "excel"} and "headers" in src and "row_data" in src:
                flush_prose_buffer()
                group: List[ExtractedSection] = [section]
                sheet_name = src.get("sheet_name")
                idx += 1
                while idx < len(sections):
                    nxt = sections[idx]
                    nxt_src = nxt.source.model_dump()
                    if (
                        nxt_src.get("type") == src_type
                        and nxt_src.get("sheet_name") == sheet_name
                        and "headers" in nxt_src
                        and "row_data" in nxt_src
                    ):
                        group.append(nxt)
                        idx += 1
                    else:
                        break

                chunks.extend(
                    self._chunk_tabular_group(
                        group=group,
                        document_id=extraction.document_id,
                        start_index=len(chunks) + 1,
                        created_at=now,
                    )
                )
                continue

            # 2. DOCX table
            if src_type == "docx" and src.get("block_type") == "table" and src.get("rows"):
                flush_prose_buffer()
                ref = ChunkSourceReference(section_index=section.section_index, source=src)
                chunks.extend(
                    self._chunk_structured_table(
                        rows=src["rows"],
                        document_id=extraction.document_id,
                        start_index=len(chunks) + 1,
                        created_at=now,
                        ref=ref,
                        extra_meta={
                            "type": "docx",
                            "block_type": "table",
                            "table_index": src.get("table_index"),
                            "section_indices": [section.section_index],
                        },
                    )
                )
                idx += 1
                continue

            # 3. PPTX slide with tables
            if src_type == "pptx" and src.get("has_tables") and src.get("tables"):
                flush_prose_buffer()
                ref = ChunkSourceReference(section_index=section.section_index, source=src)

                # Extract non-table text on the slide by removing raw formatted table blocks.
                non_table_text = section.content
                for tbl in src["tables"]:
                    raw_tbl_str = "\n".join(" | ".join(r) for r in tbl.get("rows", []))
                    if raw_tbl_str:
                        non_table_text = non_table_text.replace(raw_tbl_str, "")
                cleaned_slide_text = clean_text(non_table_text)
                if cleaned_slide_text:
                    slide_units = self._split_text_to_units(cleaned_slide_text, ref)
                    chunks.extend(
                        self._chunk_prose_units(
                            units=slide_units,
                            document_id=extraction.document_id,
                            start_index=len(chunks) + 1,
                            created_at=now,
                        )
                    )

                for tbl in src["tables"]:
                    tbl_meta: Dict[str, Any] = {
                        "type": "pptx",
                        "slide_number": src.get("slide_number"),
                        "table_index": tbl.get("table_index"),
                        "section_indices": [section.section_index],
                    }
                    if src.get("slide_title"):
                        tbl_meta["slide_title"] = src["slide_title"]

                    chunks.extend(
                        self._chunk_structured_table(
                            rows=tbl.get("rows", []),
                            document_id=extraction.document_id,
                            start_index=len(chunks) + 1,
                            created_at=now,
                            ref=ref,
                            extra_meta=tbl_meta,
                        )
                    )
                idx += 1
                continue

            # 4. Standard prose section (PDF, DOCX paragraph, PPTX text-only, TXT)
            cleaned = clean_text(section.content)
            if cleaned:
                ref = ChunkSourceReference(section_index=section.section_index, source=src)
                prose_buffer.extend(self._split_text_to_units(cleaned, ref))

            idx += 1

        flush_prose_buffer()
        return chunks

    def _split_text_to_units(
        self, text: str, ref: ChunkSourceReference
    ) -> List[_ProseUnit]:
        """Split cleaned text into paragraph/sentence/word units <= chunk_size."""
        max_tokens = self._config.chunk_size
        units: List[_ProseUnit] = []

        for para in text.split("\n\n"):
            para = para.strip()
            if not para:
                continue
            para_tokens = estimate_token_count(para)
            if para_tokens <= max_tokens:
                units.append(_ProseUnit(text=para, tokens=para_tokens, ref=ref))
                continue

            # Oversized paragraph: split by sentences.
            for sent in _SENTENCE_SPLIT_RE.split(para):
                sent = sent.strip()
                if not sent:
                    continue
                sent_tokens = estimate_token_count(sent)
                if sent_tokens <= max_tokens:
                    units.append(_ProseUnit(text=sent, tokens=sent_tokens, ref=ref))
                    continue

                # Oversized single sentence: split by words safely.
                words = sent.split()
                current_words: List[str] = []
                for word in words:
                    candidate = " ".join(current_words + [word])
                    if current_words and estimate_token_count(candidate) > max_tokens:
                        chunk_str = " ".join(current_words)
                        units.append(
                            _ProseUnit(
                                text=chunk_str,
                                tokens=estimate_token_count(chunk_str),
                                ref=ref,
                            )
                        )
                        current_words = [word]
                    else:
                        current_words.append(word)
                if current_words:
                    chunk_str = " ".join(current_words)
                    units.append(
                        _ProseUnit(
                            text=chunk_str,
                            tokens=estimate_token_count(chunk_str),
                            ref=ref,
                        )
                    )

        return units

    def _chunk_prose_units(
        self,
        units: List[_ProseUnit],
        document_id: str,
        start_index: int,
        created_at: datetime,
    ) -> List[ChunkRecord]:
        if not units:
            return []

        max_tokens = self._config.chunk_size
        overlap_target = self._config.chunk_overlap
        records: List[ChunkRecord] = []

        current: List[_ProseUnit] = []
        current_tokens = 0

        def emit(items: List[_ProseUnit]) -> None:
            content = "\n\n".join(u.text for u in items)
            seen_sections: set[int] = set()
            refs: List[ChunkSourceReference] = []
            page_weights: Dict[int, int] = {}
            for u in items:
                if u.ref.section_index not in seen_sections:
                    seen_sections.add(u.ref.section_index)
                    refs.append(u.ref)
                page_no = u.ref.source.get("page_number")
                if isinstance(page_no, int):
                    weight = u.tokens if u.tokens > 0 else len(u.text)
                    page_weights[page_no] = page_weights.get(page_no, 0) + weight

            records.append(
                ChunkRecord(
                    chunk_id=str(uuid.uuid4()),
                    document_id=document_id,
                    chunk_index=start_index + len(records),
                    content=content,
                    token_count=estimate_token_count(content),
                    content_type="text",
                    source_metadata=_aggregate_source_metadata(
                        refs, page_weights=page_weights
                    ),
                    contributing_sections=refs,
                    created_at=created_at,
                )
            )

        for unit in units:
            if current and current_tokens + unit.tokens > max_tokens:
                emit(current)

                # Build overlap tail from current units without exceeding max_tokens with next unit.
                overlap_items: List[_ProseUnit] = []
                overlap_tokens = 0
                if overlap_target > 0:
                    for prev in reversed(current):
                        if (
                            overlap_tokens + prev.tokens <= overlap_target
                            and overlap_tokens + prev.tokens + unit.tokens <= max_tokens
                        ):
                            overlap_items.insert(0, prev)
                            overlap_tokens += prev.tokens
                        else:
                            break

                current = overlap_items + [unit]
                current_tokens = overlap_tokens + unit.tokens
            else:
                current.append(unit)
                current_tokens += unit.tokens

        if current:
            emit(current)

        return records

    def _chunk_structured_table(
        self,
        rows: List[List[str]],
        document_id: str,
        start_index: int,
        created_at: datetime,
        ref: ChunkSourceReference,
        extra_meta: Dict[str, Any],
    ) -> List[ChunkRecord]:
        if not rows:
            return []

        max_tokens = self._config.chunk_size
        headers = rows[0]
        data_rows = rows[1:] if len(rows) > 1 else []
        header_line, sep_line = _build_md_header(headers)
        header_block = f"{header_line}\n{sep_line}"
        header_tokens = estimate_token_count(header_block)

        if not data_rows:
            return [
                ChunkRecord(
                    chunk_id=str(uuid.uuid4()),
                    document_id=document_id,
                    chunk_index=start_index,
                    content=header_line,
                    token_count=estimate_token_count(header_line),
                    content_type="table",
                    source_metadata={**extra_meta, "headers": headers, "row_start": 1, "row_end": 1},
                    contributing_sections=[ref],
                    created_at=created_at,
                )
            ]

        records: List[ChunkRecord] = []
        current_rows: List[Tuple[int, str]] = []
        current_tokens = header_tokens

        def emit_table_chunk(items: List[Tuple[int, str]]) -> None:
            body = "\n".join(line for _, line in items)
            content = f"{header_block}\n{body}"
            records.append(
                ChunkRecord(
                    chunk_id=str(uuid.uuid4()),
                    document_id=document_id,
                    chunk_index=start_index + len(records),
                    content=content,
                    token_count=estimate_token_count(content),
                    content_type="table",
                    source_metadata={
                        **extra_meta,
                        "headers": headers,
                        "row_start": items[0][0],
                        "row_end": items[-1][0],
                    },
                    contributing_sections=[ref],
                    created_at=created_at,
                )
            )

        for row_idx, row in enumerate(data_rows, start=2):
            row_line = _format_md_row(row)
            row_tokens = estimate_token_count(row_line)
            if current_rows and current_tokens + row_tokens > max_tokens:
                emit_table_chunk(current_rows)
                current_rows = [(row_idx, row_line)]
                current_tokens = header_tokens + row_tokens
            else:
                current_rows.append((row_idx, row_line))
                current_tokens += row_tokens

        if current_rows:
            emit_table_chunk(current_rows)

        return records

    def _chunk_tabular_group(
        self,
        group: List[ExtractedSection],
        document_id: str,
        start_index: int,
        created_at: datetime,
    ) -> List[ChunkRecord]:
        if not group:
            return []

        max_tokens = self._config.chunk_size
        first_src = group[0].source.model_dump()
        src_type = first_src.get("type", "csv")
        headers: List[str] = list(first_src.get("headers", []))
        header_line, sep_line = _build_md_header(headers)
        header_block = f"{header_line}\n{sep_line}"
        header_tokens = estimate_token_count(header_block)

        records: List[ChunkRecord] = []
        current_items: List[Tuple[ExtractedSection, Dict[str, Any], str]] = []
        current_tokens = header_tokens

        def emit_tabular_chunk(
            items: List[Tuple[ExtractedSection, Dict[str, Any], str]],
        ) -> None:
            body = "\n".join(line for _, _, line in items)
            content = f"{header_block}\n{body}"
            refs = [
                ChunkSourceReference(section_index=sec.section_index, source=src)
                for sec, src, _ in items
            ]
            row_nums = [src["row_number"] for _, src, _ in items if "row_number" in src]
            meta: Dict[str, Any] = {
                "type": src_type,
                "headers": headers,
                "section_indices": [sec.section_index for sec, _, _ in items],
            }
            if row_nums:
                meta["row_start"] = min(row_nums)
                meta["row_end"] = max(row_nums)
            if src_type == "excel":
                meta["sheet_name"] = first_src.get("sheet_name")
                meta["sheet_index"] = first_src.get("sheet_index")

            records.append(
                ChunkRecord(
                    chunk_id=str(uuid.uuid4()),
                    document_id=document_id,
                    chunk_index=start_index + len(records),
                    content=content,
                    token_count=estimate_token_count(content),
                    content_type="table",
                    source_metadata=meta,
                    contributing_sections=refs,
                    created_at=created_at,
                )
            )

        for sec in group:
            src = sec.source.model_dump()
            row_data = src.get("row_data", {})
            row_cells = [str(row_data.get(h, "")) for h in headers]
            row_line = _format_md_row(row_cells)
            row_tokens = estimate_token_count(row_line)

            if current_items and current_tokens + row_tokens > max_tokens:
                emit_tabular_chunk(current_items)
                current_items = [(sec, src, row_line)]
                current_tokens = header_tokens + row_tokens
            else:
                current_items.append((sec, src, row_line))
                current_tokens += row_tokens

        if current_items:
            emit_tabular_chunk(current_items)

        return records
