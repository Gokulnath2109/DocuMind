"""Comprehensive unit, integration, and regression tests for Module 2: Structure-Aware Chunking."""

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.core.config import Settings, get_settings
from app.core.structure_aware_chunker import (
    StructureAwareChunker,
    validate_and_summarize_chunks,
)
from app.main import create_app
from app.repositories.chunk_repository import JsonChunkRepository
from app.repositories.document_repository import JsonDocumentRepository
from app.repositories.extraction_repository import JsonExtractionRepository
from app.repositories.intelligence_repository import JsonDocumentIntelligenceRepository
from app.repositories.qdrant_repository import QdrantVectorRepository, point_id_for_chunk
from app.schemas.chunk import ChunkingConfig
from app.schemas.document import DocumentMetadata
from app.schemas.document_intelligence import (
    DocumentQualityReport,
    EnrichedBlockMetadata,
    StructuredBlock,
    StructuredDocument,
)
from app.schemas.extraction import ExtractedSection, ExtractionResult, SourceInfo
from app.services.chunk_evaluation import compare_chunking_strategies, evaluate_chunk_quality
from app.services.chunking_service import ChunkingService
from app.services.document_intelligence_service import DocumentIntelligenceService
from qdrant_client.models import PointStruct
from tests.conftest import apply_legacy_auth_and_db


def _make_block(
    doc_id: str,
    idx: int,
    text: str,
    *,
    page: int = 1,
    chapter: str | None = None,
    section: str | None = None,
    subsection: str | None = None,
    heading: str | None = None,
    structure_type: str = "paragraph",
    content_type: str = "explanation",
) -> StructuredBlock:
    return StructuredBlock(
        block_id=f"{doc_id}:b{idx}",
        block_index=idx,
        source_section_index=page,
        text=text,
        char_count=len(text),
        token_estimate=max(1, len(text.split())),
        metadata=EnrichedBlockMetadata(
            document_id=doc_id,
            document_title="Test Book",
            document_type="pdf",
            page_number=page,
            page_numbers=[page],
            chapter=chapter,
            section=section,
            subsection=subsection,
            heading=heading,
            structure_type=structure_type,  # type: ignore[arg-type]
            content_type=content_type,  # type: ignore[arg-type]
            classification_confidence=0.9,
        ),
    )


def _make_structured_doc(doc_id: str, blocks: List[StructuredBlock]) -> StructuredDocument:
    return StructuredDocument(
        document_id=doc_id,
        filename="test.pdf",
        document_type="pdf",
        document_title="Test Book",
        analyzed_at=datetime.now(timezone.utc),
        total_pages=max((b.metadata.page_number or 1 for b in blocks), default=1),
        total_chapters=len({b.metadata.chapter for b in blocks if b.metadata.chapter}),
        total_sections=len({b.metadata.section for b in blocks if b.metadata.section}),
        total_blocks=len(blocks),
        chapters=[c for c in dict.fromkeys(b.metadata.chapter for b in blocks if b.metadata.chapter)],
        sections=[s for s in dict.fromkeys(b.metadata.section for b in blocks if b.metadata.section)],
        blocks=blocks,
        quality_report=DocumentQualityReport(
            total_pages=max((b.metadata.page_number or 1 for b in blocks), default=1),
            total_blocks=len(blocks),
            has_structure=True,
        ),
    )


def test_hierarchy_chapter_section_subsection_and_front_matter_isolation() -> None:
    doc_id = str(uuid.uuid4())
    blocks = [
        _make_block(doc_id, 1, "Preface text for readers.", page=1, heading="Preface", content_type="front_matter"),
        _make_block(doc_id, 2, "1.1 Intro . . . . 1", page=2, content_type="navigation"),
        _make_block(doc_id, 3, "Chapter 1 Basics", page=3, chapter="Chapter 1 Basics", structure_type="chapter", content_type="navigation"),
        _make_block(doc_id, 4, "1.1 Variables", page=3, chapter="Chapter 1 Basics", section="1.1 Variables", structure_type="section", content_type="navigation"),
        _make_block(doc_id, 5, "A variable is a name that refers to a value.", page=3, chapter="Chapter 1 Basics", section="1.1 Variables", content_type="definition"),
        _make_block(doc_id, 6, "1.1.1 Naming Rules", page=4, chapter="Chapter 1 Basics", section="1.1 Variables", subsection="1.1.1 Naming Rules", structure_type="subsection", content_type="navigation"),
        _make_block(doc_id, 7, "Names must start with a letter or underscore.", page=4, chapter="Chapter 1 Basics", section="1.1 Variables", subsection="1.1.1 Naming Rules", content_type="explanation"),
        _make_block(doc_id, 8, "Chapter 2 Functions", page=5, chapter="Chapter 2 Functions", structure_type="chapter", content_type="navigation"),
        _make_block(doc_id, 9, "A function is a named sequence of statements.", page=5, chapter="Chapter 2 Functions", content_type="definition"),
    ]
    sdoc = _make_structured_doc(doc_id, blocks)
    cfg = ChunkingConfig(chunk_size=350, chunk_overlap=40, min_chunk_tokens=10)
    chunks = StructureAwareChunker(cfg).chunk_structured_document(sdoc, owner_id="owner-a")

    # Front matter, TOC, Ch1 Sec 1.1, Ch1 Subsec 1.1.1, and Ch2 must never mix
    assert len(chunks) == 5
    assert chunks[0].source_metadata["content_type"] == "front_matter"
    assert chunks[1].source_metadata["content_type"] == "navigation"
    assert chunks[2].source_metadata["chapter"] == "Chapter 1 Basics"
    assert chunks[2].source_metadata["chapter_number"] == "1"
    assert chunks[2].source_metadata["section"] == "1.1 Variables"
    assert chunks[2].source_metadata["section_number"] == "1.1"
    assert chunks[3].source_metadata["subsection"] == "1.1.1 Naming Rules"
    assert chunks[3].source_metadata["subsection_number"] == "1.1.1"
    assert chunks[3].source_metadata["heading_path"] == "Chapter 1 Basics > 1.1 Variables > 1.1.1 Naming Rules"
    assert chunks[4].source_metadata["chapter"] == "Chapter 2 Functions"
    assert all(c.owner_id == "owner-a" for c in chunks)


def test_semantic_grouping_definition_explanation_code_and_list() -> None:
    doc_id = str(uuid.uuid4())
    blocks = [
        _make_block(doc_id, 1, "2.1 Assignment", page=10, chapter="Chapter 2", section="2.1 Assignment", structure_type="section", content_type="navigation"),
        _make_block(doc_id, 2, "An assignment statement creates a variable.", page=10, chapter="Chapter 2", section="2.1 Assignment", content_type="definition"),
        _make_block(doc_id, 3, "It binds a name on the left to a value on the right.", page=10, chapter="Chapter 2", section="2.1 Assignment", content_type="explanation"),
        _make_block(doc_id, 4, "x = 42\nprint(x)", page=10, chapter="Chapter 2", section="2.1 Assignment", structure_type="code_block", content_type="code_example"),
        _make_block(doc_id, 5, "- Use snake_case\n- Avoid keywords", page=11, chapter="Chapter 2", section="2.1 Assignment", structure_type="list", content_type="explanation"),
    ]
    sdoc = _make_structured_doc(doc_id, blocks)
    cfg = ChunkingConfig(chunk_size=350, chunk_overlap=40, min_chunk_tokens=10)
    chunks = StructureAwareChunker(cfg).chunk_structured_document(sdoc)

    # All related blocks in 2.1 stay coherently grouped with heading context and full content
    assert len(chunks) == 1
    assert "An assignment statement creates a variable." in chunks[0].content
    assert "x = 42\nprint(x)" in chunks[0].content
    assert "- Use snake_case" in chunks[0].content
    assert chunks[0].source_metadata["page_numbers"] == [10, 11]
    assert chunks[0].source_metadata["page_number"] == 10
    assert len(chunks[0].source_metadata["source_block_ids"]) == 5


def test_oversized_section_code_and_table_splitting_with_parent_child_ids() -> None:
    doc_id = str(uuid.uuid4())
    long_prose = " ".join(f"Sentence {i} explains gradient descent updates." for i in range(1, 55))
    long_code = "\n\n".join(
        f"def func_{i}(x):\n    val = x + {i}\n    return val * 2" for i in range(1, 14)
    )
    table_rows = "\n".join(
        ["| Model | Accuracy |", "| --- | --- |"]
        + [f"| Model_{i} | {0.80 + i * 0.005:.3f} |" for i in range(1, 25)]
    )
    blocks = [
        _make_block(doc_id, 1, long_prose, page=20, chapter="Chapter 5", section="5.1 Optimization", content_type="explanation"),
        _make_block(doc_id, 2, long_code, page=21, chapter="Chapter 5", section="5.1 Optimization", structure_type="code_block", content_type="code_example"),
        _make_block(doc_id, 3, table_rows, page=22, chapter="Chapter 5", section="5.1 Optimization", structure_type="table", content_type="table"),
    ]
    sdoc = _make_structured_doc(doc_id, blocks)
    cfg = ChunkingConfig(chunk_size=100, chunk_overlap=20, min_chunk_tokens=20)
    chunks = StructureAwareChunker(cfg).chunk_structured_document(sdoc)

    prose_children = [c for c in chunks if c.source_metadata["structure_type"] == "paragraph"]
    code_children = [c for c in chunks if c.source_metadata["structure_type"] == "code_block"]
    table_children = [c for c in chunks if c.source_metadata["structure_type"] == "table"]

    assert len(prose_children) >= 3
    assert len({c.parent_chunk_id for c in prose_children}) == 1
    assert prose_children[0].parent_chunk_id is not None

    assert len(code_children) >= 2
    assert all("    val = " in c.content or "def func_" in c.content for c in code_children)
    assert len({c.parent_chunk_id for c in code_children}) == 1

    assert len(table_children) >= 2
    assert all("| Model | Accuracy |" in c.content for c in table_children)
    assert all(c.content_type == "table" for c in table_children)


def test_stable_chunk_ids_and_multi_document_isolation() -> None:
    b1 = [_make_block("doc-a", 1, "Shared text paragraph about neural networks.", page=1, chapter="Ch 1", section="1.1")]
    b2 = [_make_block("doc-b", 1, "Shared text paragraph about neural networks.", page=1, chapter="Ch 1", section="1.1")]
    cfg = ChunkingConfig(chunk_size=350, chunk_overlap=40, min_chunk_tokens=10)

    c1_first = StructureAwareChunker(cfg).chunk_structured_document(_make_structured_doc("doc-a", b1))
    c1_second = StructureAwareChunker(cfg).chunk_structured_document(_make_structured_doc("doc-a", b1))
    c2 = StructureAwareChunker(cfg).chunk_structured_document(_make_structured_doc("doc-b", b2))

    assert c1_first[0].chunk_id == c1_second[0].chunk_id
    assert c1_first[0].chunk_id != c2[0].chunk_id


def test_chunking_service_integration_fallback_and_qdrant_payload_compatibility(tmp_path: Path) -> None:
    settings = Settings(
        storage_dir=tmp_path / "storage",
        qdrant_path=tmp_path / "qdrant",
        database_url="sqlite:///:memory:",
        jwt_secret_key="test-secret",
    )
    doc_id = str(uuid.uuid4())
    doc_repo = JsonDocumentRepository(settings.documents_dir / "metadata.json")
    ext_repo = JsonExtractionRepository(settings.extractions_dir)
    chunk_repo = JsonChunkRepository(settings.chunks_dir)
    intel_repo = JsonDocumentIntelligenceRepository(settings.intelligence_dir)

    doc_repo.create(
        DocumentMetadata(
            document_id=doc_id,
            owner_id="user-1",
            original_filename="sample.txt",
            stored_filename=f"{doc_id}.txt",
            file_extension=".txt",
            mime_type="text/plain",
            file_size=256,
            storage_path=str(settings.documents_dir / f"{doc_id}.txt"),
            upload_timestamp=datetime.now(timezone.utc),
            processing_status="extracted",
        )
    )
    ext = ExtractionResult(
        document_id=doc_id,
        filename="sample.txt",
        file_type="txt",
        extracted_at=datetime.now(timezone.utc),
        total_pages=1,
        total_sections=1,
        sections=[
            ExtractedSection(
                section_index=1,
                content="Chapter 1 Intro\n\n1.1 Overview\n\nStructure-aware chunking preserves context.",
                source=SourceInfo(type="txt", line_start=1, line_end=5, encoding="utf-8"),
            )
        ],
    )
    ext_repo.save(ext)

    # 1) Fallback when intelligence artifact is missing
    svc = ChunkingService(settings, doc_repo, ext_repo, chunk_repo, intel_repo)
    res_fallback = svc.chunk_document(doc_id)
    assert res_fallback.config.strategy == "structure_aware"
    assert res_fallback.total_chunks >= 1
    assert res_fallback.chunks[0].owner_id == "user-1"

    # 2) With intelligence artifact present -> uses structure_aware
    intel_svc = DocumentIntelligenceService(intel_repo)
    intel_svc.analyze_extraction(ext)
    res_struct = svc.chunk_document(doc_id)
    assert res_struct.summary is not None
    assert res_struct.summary.chunking_strategy == "structure_aware"
    assert res_struct.chunks[0].chunking_strategy == "structure_aware"

    # 3) Verify isolated Qdrant payload compatibility
    q_client = QdrantClient(path=str(tmp_path / "qdrant"))
    q_repo = QdrantVectorRepository(q_client, "test_documind_chunks", 4, 32)
    points = [
        PointStruct(
            id=point_id_for_chunk(c.chunk_id),
            vector=[0.1, 0.2, 0.3, 0.4],
            payload={
                "document_id": doc_id,
                "owner_id": c.owner_id,
                "chunk_id": c.chunk_id,
                "chunk_index": c.chunk_index,
                "content": c.content,
                "content_type": c.content_type,
                "source_metadata": c.source_metadata,
                "model_name": "test",
                "dimensions": 4,
            },
        )
        for c in res_struct.chunks
    ]
    inserted, _ = q_repo.upsert_document_points(doc_id, points)
    assert inserted == len(res_struct.chunks)
    hits = q_repo.search_points([0.1, 0.2, 0.3, 0.4], top_k=5, owner_id="user-1")
    assert len(hits) == len(res_struct.chunks)
    assert hits[0].source_metadata["chunking_strategy"] == "structure_aware"
    assert q_repo.search_points([0.1, 0.2, 0.3, 0.4], top_k=5, owner_id="other-user") == []
    q_client.close()


def test_chunk_evaluation_baseline_vs_structure_aware_comparison() -> None:
    doc_id = str(uuid.uuid4())
    ext = ExtractionResult(
        document_id=doc_id,
        filename="book.pdf",
        file_type="pdf",
        extracted_at=datetime.now(timezone.utc),
        total_pages=2,
        total_sections=2,
        sections=[
            ExtractedSection(
                section_index=1,
                content="Chapter 1 Foundations\n\n1.1 Definitions\n\nA tensor is a multi-dimensional array.",
                source=SourceInfo(type="pdf", page_number=1),
            ),
            ExtractedSection(
                section_index=2,
                content="Chapter 2 Models\n\n2.1 Linear Regression\n\nLinear regression fits a linear function.",
                source=SourceInfo(type="pdf", page_number=2),
            ),
        ],
    )
    sdoc = _make_structured_doc(
        doc_id,
        [
            _make_block(doc_id, 1, "Chapter 1 Foundations", page=1, chapter="Chapter 1 Foundations", structure_type="chapter", content_type="navigation"),
            _make_block(doc_id, 2, "1.1 Definitions", page=1, chapter="Chapter 1 Foundations", section="1.1 Definitions", structure_type="section", content_type="navigation"),
            _make_block(doc_id, 3, "A tensor is a multi-dimensional array.", page=1, chapter="Chapter 1 Foundations", section="1.1 Definitions", content_type="definition"),
            _make_block(doc_id, 4, "Chapter 2 Models", page=2, chapter="Chapter 2 Models", structure_type="chapter", content_type="navigation"),
            _make_block(doc_id, 5, "2.1 Linear Regression", page=2, chapter="Chapter 2 Models", section="2.1 Linear Regression", structure_type="section", content_type="navigation"),
            _make_block(doc_id, 6, "Linear regression fits a linear function.", page=2, chapter="Chapter 2 Models", section="2.1 Linear Regression", content_type="explanation"),
        ],
    )
    report = compare_chunking_strategies(ext, sdoc, chunk_size=350, chunk_overlap=40, min_chunk_tokens=10)
    assert report["fixed_baseline"]["total_chunks"] == 1  # fixed merges Ch 1 & Ch 2!
    assert report["structure_aware"]["total_chunks"] == 2  # structure-aware separates Ch 1 & Ch 2!
    assert report["structure_aware"]["boundary_violations"] == 0
    assert report["structure_aware"]["heading_preservation_rate"] == 1.0
    assert report["structure_aware"]["duplicate_chunks"] == 0


def test_api_document_details_includes_chunking_summary_and_owner_isolation(tmp_path: Path) -> None:
    app = create_app()
    settings = Settings(
        storage_dir=tmp_path / "storage",
        qdrant_path=tmp_path / "qdrant",
        database_url="sqlite:///:memory:",
        jwt_secret_key="test-secret",
    )
    app.dependency_overrides[get_settings] = lambda: settings
    apply_legacy_auth_and_db(app, tmp_path)

    with TestClient(app) as tc:
        up = tc.post(
            "/api/documents/upload",
            files={"file": ("guide.txt", b"Chapter 1 Intro\n\n1.1 Start\n\nHello world from DocuMind.", "text/plain")},
        )
        assert up.status_code == 201
        doc_id = up.json()["document"]["document_id"]
        ext = tc.post(f"/api/documents/{doc_id}/extract")
        assert ext.status_code == 200
        chk = tc.post(f"/api/documents/{doc_id}/chunk")
        assert chk.status_code == 200
        assert chk.json()["summary"]["chunking_strategy"] == "structure_aware"

        detail = tc.get(f"/api/documents/{doc_id}")
        assert detail.status_code == 200
        assert detail.json()["chunking"] is not None
        assert detail.json()["chunking"]["total_chunks"] >= 1


def test_regression_hard_max_tokens_no_duplicates_and_full_preservation() -> None:
    doc_id = str(uuid.uuid4())
    # Near-limit prose + repeated running headers + alternating front_matter/navigation/unknown blocks
    near_limit = " ".join(f"word{i}" for i in range(1, 342))
    blocks = [
        _make_block(doc_id, 1, "Preface line one.", page=1, content_type="front_matter"),
        _make_block(doc_id, 2, "ii", page=1, content_type="navigation"),
        _make_block(doc_id, 3, "Preface line two.", page=1, content_type="front_matter"),
        _make_block(doc_id, 4, "Chapter 1 Intro", page=2, chapter="Chapter 1 Intro", structure_type="chapter", content_type="navigation"),
        _make_block(doc_id, 5, "1.1 Scope", page=2, chapter="Chapter 1 Intro", section="1.1 Scope", structure_type="section", content_type="navigation"),
        _make_block(doc_id, 6, near_limit, page=2, chapter="Chapter 1 Intro", section="1.1 Scope", content_type="explanation"),
        _make_block(doc_id, 7, "1 Introduction", page=3, chapter="Chapter 1 Intro", section="1.1 Scope", content_type="navigation"),
        _make_block(doc_id, 8, "More content in section 1.1 after page break.", page=3, chapter="Chapter 1 Intro", section="1.1 Scope", content_type="explanation"),
        _make_block(doc_id, 9, "1 Introduction", page=4, chapter="Chapter 1 Intro", section="1.1 Scope", content_type="navigation"),
        _make_block(doc_id, 10, "Final paragraph in section 1.1.", page=4, chapter="Chapter 1 Intro", section="1.1 Scope", content_type="explanation"),
    ]
    sdoc = _make_structured_doc(doc_id, blocks)
    cfg = ChunkingConfig(chunk_size=350, chunk_overlap=40, min_chunk_tokens=20)
    chunks = StructureAwareChunker(cfg).chunk_structured_document(sdoc)

    # Hard max strictly respected, zero duplicates, all meaningful blocks preserved
    assert all(c.token_count <= 350 for c in chunks)
    used_ids = {bid for c in chunks for bid in c.source_metadata.get("source_block_ids", [])}
    assert len(used_ids) == len(blocks)
    metrics = evaluate_chunk_quality(
        chunks,
        source_char_count=sum(len("".join(b.text.split())) for b in blocks),
        min_tokens=20,
        max_tokens=350,
        structured_doc=sdoc,
    )
    assert metrics["oversized_chunks"] == 0
    assert metrics["duplicate_chunks"] == 0
    assert metrics["content_preservation_ratio"] == 1.0
