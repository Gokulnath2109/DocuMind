"""Chunk quality evaluation and baseline-vs-structure-aware comparison utilities."""

import hashlib
from typing import Any, Dict, List, Optional, Sequence

from app.core.chunker import DocumentChunker
from app.core.structure_aware_chunker import StructureAwareChunker, _prepare_blocks
from app.schemas.chunk import ChunkingConfig, ChunkRecord
from app.schemas.document_intelligence import StructuredDocument
from app.schemas.extraction import ExtractionResult


def evaluate_chunk_quality(
    chunks: Sequence[ChunkRecord],
    source_char_count: Optional[int] = None,
    min_tokens: int = 80,
    max_tokens: int = 350,
    structured_doc: Optional[StructuredDocument] = None,
) -> Dict[str, Any]:
    """Compute objective chunk-quality metrics over a list of ChunkRecord objects."""
    if not chunks:
        return {
            "total_chunks": 0,
            "avg_token_count": 0.0,
            "min_token_count": 0,
            "max_token_count": 0,
            "tiny_chunks": 0,
            "oversized_chunks": 0,
            "empty_chunks": 0,
            "duplicate_chunks": 0,
            "semantic_unit_integrity": 1.0,
            "heading_preservation_rate": 0.0,
            "boundary_violations": 0,
            "content_preservation_ratio": 0.0,
        }

    tokens = [c.token_count for c in chunks]
    empty_chunks = sum(1 for c in chunks if not (c.raw_content or c.content).strip())

    seen_hashes: set[str] = set()
    duplicate_chunks = 0
    for c in chunks:
        norm = " ".join((c.raw_content or c.content).lower().split())
        h = hashlib.sha1(norm.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            duplicate_chunks += 1
        else:
            seen_hashes.add(h)

    block_map = (
        {b.block_id: b for b in structured_doc.blocks}
        if structured_doc is not None
        else {}
    )
    boundary_violations = 0
    heading_eligible = 0
    heading_preserved = 0

    for c in chunks:
        meta = c.source_metadata or {}
        ct = str(meta.get("content_type") or c.content_type)
        if ct not in {"front_matter", "navigation"}:
            heading_eligible += 1
            if meta.get("heading_path") or meta.get("chapter") or meta.get("section"):
                heading_preserved += 1

        block_ids: List[str] = list(meta.get("source_block_ids") or [])
        if block_ids and block_map:
            hier_keys = {
                (
                    block_map[bid].metadata.chapter,
                    block_map[bid].metadata.section,
                    block_map[bid].metadata.subsection,
                )
                for bid in block_ids
                if bid in block_map and block_map[bid].metadata.content_type not in {"front_matter", "navigation"}
            }
            if len(hier_keys) > 1:
                boundary_violations += 1

    total = len(chunks)
    preserved_chars = sum(len("".join((c.raw_content or c.content).split())) for c in chunks)
    preservation_ratio = (
        round(min(1.0, preserved_chars / source_char_count), 4)
        if source_char_count and source_char_count > 0
        else 1.0
    )

    return {
        "total_chunks": total,
        "avg_token_count": round(sum(tokens) / total, 2),
        "min_token_count": min(tokens),
        "max_token_count": max(tokens),
        "tiny_chunks": sum(1 for t in tokens if t < min_tokens),
        "oversized_chunks": sum(1 for t in tokens if t > max_tokens),
        "empty_chunks": empty_chunks,
        "duplicate_chunks": duplicate_chunks,
        "semantic_unit_integrity": round(1.0 - (boundary_violations / total), 4),
        "heading_preservation_rate": round(
            heading_preserved / heading_eligible, 4
        )
        if heading_eligible > 0
        else 1.0,
        "boundary_violations": boundary_violations,
        "content_preservation_ratio": preservation_ratio,
    }


def compare_chunking_strategies(
    extraction: ExtractionResult,
    structured_doc: StructuredDocument,
    chunk_size: int = 350,
    chunk_overlap: int = 50,
    min_chunk_tokens: int = 80,
) -> Dict[str, Any]:
    """Compare baseline fixed chunking vs. Module 2 structure-aware chunking on identical input."""
    prepared_blocks = _prepare_blocks(structured_doc)
    source_chars = sum(
        len("".join(b.text.split()))
        for b in prepared_blocks
    )

    fixed_cfg = ChunkingConfig(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        strategy="fixed",
        min_chunk_tokens=min_chunk_tokens,
    )
    struct_cfg = ChunkingConfig(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        strategy="structure_aware",
        min_chunk_tokens=min_chunk_tokens,
        target_chunk_tokens=chunk_size,
        include_heading_context=True,
    )

    fixed_chunks = DocumentChunker(fixed_cfg).chunk_extraction(extraction)
    struct_chunks = StructureAwareChunker(struct_cfg).chunk_structured_document(
        structured_doc=structured_doc,
        extraction=extraction,
    )

    fixed_metrics = evaluate_chunk_quality(
        fixed_chunks,
        source_char_count=source_chars,
        min_tokens=min_chunk_tokens,
        max_tokens=chunk_size,
        structured_doc=structured_doc,
    )
    struct_metrics = evaluate_chunk_quality(
        struct_chunks,
        source_char_count=source_chars,
        min_tokens=min_chunk_tokens,
        max_tokens=chunk_size,
        structured_doc=structured_doc,
    )

    return {
        "document_id": structured_doc.document_id,
        "filename": structured_doc.filename,
        "fixed_baseline": fixed_metrics,
        "structure_aware": struct_metrics,
    }
