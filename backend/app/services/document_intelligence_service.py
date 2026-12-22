"""Module 1 Document Intelligence orchestration service."""

import logging
import uuid
from collections import Counter
from datetime import datetime, timezone
from typing import List, Optional

from app.core.chunker import estimate_token_count
from app.intelligence.content_classifier import classify_block_content
from app.intelligence.quality_analyzer import analyze_document_quality
from app.intelligence.structure_detector import detect_document_structure
from app.repositories.intelligence_repository import JsonDocumentIntelligenceRepository
from app.schemas.document_intelligence import (
    DocumentIntelligenceSummary,
    EnrichedBlockMetadata,
    StructuredBlock,
    StructuredDocument,
)
from app.schemas.extraction import ExtractionResult

logger = logging.getLogger(__name__)


class DocumentIntelligenceService:
    """Builds and persists StructuredDocument artifacts from extracted documents."""

    def __init__(self, repository: JsonDocumentIntelligenceRepository) -> None:
        self._repository = repository

    def analyze_extraction(self, extraction: ExtractionResult) -> StructuredDocument:
        """Run structure detection, content classification, metadata enrichment, and quality analysis."""
        doc_title, detected = detect_document_structure(extraction)

        structured_blocks: List[StructuredBlock] = []
        chapters_seen: List[str] = []
        sections_seen: List[str] = []
        content_dist: Counter[str] = Counter()
        structure_dist: Counter[str] = Counter()

        for idx, blk in enumerate(detected, start=1):
            content_type, confidence = classify_block_content(
                text=blk.text,
                structure_type=blk.structure_type,
                page_number=blk.page_number,
                chapter=blk.chapter,
                section=blk.section,
                heading=blk.heading,
            )
            if blk.chapter and blk.chapter not in chapters_seen:
                chapters_seen.append(blk.chapter)
            if blk.section and blk.section not in sections_seen:
                sections_seen.append(blk.section)

            content_dist[content_type] += 1
            structure_dist[blk.structure_type] += 1

            meta = EnrichedBlockMetadata(
                document_id=extraction.document_id,
                document_title=doc_title,
                document_type=extraction.file_type,
                page_number=blk.page_number,
                page_numbers=list(blk.page_numbers),
                slide_number=blk.slide_number,
                sheet_name=blk.sheet_name,
                chapter=blk.chapter,
                section=blk.section,
                subsection=blk.subsection,
                heading=blk.heading,
                structure_type=blk.structure_type,
                content_type=content_type,
                classification_confidence=round(confidence, 3),
                extra=dict(blk.extra),
            )
            structured_blocks.append(
                StructuredBlock(
                    block_id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{extraction.document_id}:{idx}")),
                    block_index=idx,
                    source_section_index=blk.source_section_index,
                    text=blk.text,
                    char_count=len(blk.text),
                    token_estimate=estimate_token_count(blk.text),
                    metadata=meta,
                )
            )

        quality_report = analyze_document_quality(extraction, structured_blocks)
        structured_doc = StructuredDocument(
            document_id=extraction.document_id,
            filename=extraction.filename,
            document_type=extraction.file_type,
            document_title=doc_title,
            analyzed_at=datetime.now(timezone.utc),
            total_pages=extraction.total_pages,
            total_chapters=len(chapters_seen),
            total_sections=len(sections_seen),
            total_blocks=len(structured_blocks),
            chapters=chapters_seen,
            sections=sections_seen,
            content_type_distribution=dict(content_dist),
            structure_type_distribution=dict(structure_dist),
            blocks=structured_blocks,
            quality_report=quality_report,
        )
        saved = self._repository.save(structured_doc)
        logger.info(
            "Document intelligence completed: document_id=%s blocks=%d chapters=%d sections=%d warnings=%d errors=%d",
            extraction.document_id,
            saved.total_blocks,
            saved.total_chapters,
            saved.total_sections,
            saved.quality_report.warning_count,
            saved.quality_report.error_count,
        )
        return saved

    def get_structured_document(self, document_id: str) -> Optional[StructuredDocument]:
        """Return persisted StructuredDocument if available."""
        return self._repository.get_by_document_id(document_id)

    def get_summary(self, document_id: str) -> Optional[DocumentIntelligenceSummary]:
        """Return compact DocumentIntelligenceSummary if available."""
        doc = self._repository.get_by_document_id(document_id)
        if doc is None:
            return None
        return DocumentIntelligenceSummary.from_structured(doc)
