"""Regression tests for query-aware source previews and citation numbering (Cases 1-4)."""

import asyncio
from datetime import datetime, timezone
import uuid
from typing import List, Optional

from app.core.chunker import DocumentChunker
from app.core.config import Settings
from app.llm.base import LLMGenerationRequest, LLMGenerationResponse, LLMStreamChunk
from app.schemas.chunk import ChunkingConfig
from app.schemas.extraction import ExtractedSection, ExtractionResult, SourceInfo
from app.schemas.generation import GenerationRequest
from app.schemas.retrieval import RetrievalSearchResponse, RetrievedChunk
from app.services.generation_service import (
    GenerationService,
    _build_content_preview,
    _resolve_dominant_pdf_page,
)


class _StaticRetrieval:
    def __init__(self, chunks: List[RetrievedChunk]) -> None:
        self._chunks = chunks

    def search(self, request, owner_id: Optional[str] = None) -> RetrievalSearchResponse:
        return RetrievalSearchResponse(
            query=request.query,
            top_k=request.top_k or 5,
            min_score=request.min_score,
            search_mode=request.search_mode or "hybrid",
            deduplicated=True,
            reranked=True,
            context_selected=True,
            total_results=len(self._chunks),
            results=self._chunks,
        )


class _StubLLM:
    provider_name = "stub"
    model_name = "stub-model"

    def __init__(self, text: str) -> None:
        self._text = text

    async def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        return LLMGenerationResponse(
            text=self._text,
            provider=self.provider_name,
            model=self.model_name,
            finish_reason="STOP",
        )

    async def generate_stream(self, request: LLMGenerationRequest):
        yield LLMStreamChunk(text=self._text)
        yield LLMStreamChunk(text="", finish_reason="STOP")


def test_1_relevant_text_after_first_240_chars() -> None:
    intro = "This introductory paragraph provides general background on software engineering practices and code organization across modules. " * 3
    relevant = "A variable reassignment updates an existing variable name to refer to a new value, such as x = 7."
    full_text = f"{intro}{relevant}"
    preview = _build_content_preview(full_text, max_chars=240, query="What is variable reassignment?")
    assert len(preview) <= 240
    assert "reassignment" in preview.lower()


def test_2_chapter_transition_preceding_relevant_section_heading() -> None:
    page84_like = (
        "62 Chapter 6. Fruitful functions Chapter 7 Iteration "
        "This chapter is about iteration, which is the ability to run a block of statements repeatedly. "
        "We saw a kind of iteration, using recursion, in Section 5.8. "
        "We saw another kind, using a for loop, in Section 4.2. "
        "In this chapter we'll see yet another kind, using a while statement. "
        "But first I want to say a little more about variable assignment. "
        "7.1 Reassignment As you may have discovered, it is legal to make more than one assignment to the same variable. "
        "A new assignment makes an existing variable refer to a new value."
    )
    preview = _build_content_preview(
        page84_like,
        max_chars=240,
        query="What is variable reassignment in Python?",
    )
    assert "7.1 Reassignment" in preview
    assert not preview.startswith("62 Chapter 6.")


def test_3_preview_does_not_modify_original_chunk_content() -> None:
    original = (
        "62 Chapter 6. Fruitful functions. " * 10
        + "7.1 Reassignment makes an existing variable refer to a new value."
    )
    chunk = RetrievedChunk(
        chunk_id=str(uuid.uuid4()),
        document_id=str(uuid.uuid4()),
        chunk_index=128,
        content=original,
        similarity_score=0.803,
        rerank_score=3.41,
        content_type="text",
        source_metadata={"type": "pdf", "page_number": 84},
    )
    gen = GenerationService(
        settings=Settings(),
        retrieval_service=_StaticRetrieval([chunk]),  # type: ignore[arg-type]
        provider_factory=lambda s, p: _StubLLM("Reassignment updates a variable [Source 1]."),
    )
    resp = asyncio.run(
        gen.generate_answer(GenerationRequest(question="What is variable reassignment?"))
    )
    assert chunk.content == original
    assert resp.sources[0].content == original
    assert "Reassignment" in resp.sources[0].content_preview


def test_4_correct_source_numbering_after_reranking() -> None:
    doc_id = str(uuid.uuid4())
    c1 = RetrievedChunk(
        chunk_id="c-page84",
        document_id=doc_id,
        chunk_index=128,
        content="7.1 Reassignment allows a variable to refer to a new value.",
        similarity_score=0.803,
        rerank_score=3.41,
        source_metadata={"type": "pdf", "page_number": 84},
    )
    c2 = RetrievedChunk(
        chunk_id="c-page85",
        document_id=doc_id,
        chunk_index=129,
        content="7.2 Updating variables is a common kind of reassignment.",
        similarity_score=0.817,
        rerank_score=1.37,
        source_metadata={"type": "pdf", "page_number": 85},
    )
    gen = GenerationService(
        settings=Settings(),
        retrieval_service=_StaticRetrieval([c1, c2]),  # type: ignore[arg-type]
        provider_factory=lambda s, p: _StubLLM("Reassignment is explained in [Source 1]."),
    )
    resp = asyncio.run(
        gen.generate_answer(GenerationRequest(question="What is variable reassignment?"))
    )
    assert [s.source_number for s in resp.sources] == [1, 2]
    assert [s.chunk_id for s in resp.sources] == ["c-page84", "c-page85"]
    assert resp.sources[0].source_metadata["page_number"] == 84
    assert resp.sources[1].source_metadata["page_number"] == 85


def test_5_chunker_dominant_page_uneven_and_tie_and_single_page() -> None:
    chunker = DocumentChunker(ChunkingConfig(chunk_size=350, chunk_overlap=0))
    now = datetime.now(timezone.utc)

    # Uneven: 1 short line on page 36, large exercise block on page 37
    extraction_uneven = ExtractionResult(
        document_id=str(uuid.uuid4()),
        filename="test.pdf",
        file_type="pdf",
        extraction_status="completed",
        extracted_at=now,
        total_pages=2,
        total_sections=2,
        sections=[
            ExtractedSection(
                section_index=1,
                content="Short trailing bullet from glossary page.",
                source=SourceInfo(type="pdf", page_number=36),
            ),
            ExtractedSection(
                section_index=2,
                content=" ".join(["Exercise body words on page thirty seven."] * 12),
                source=SourceInfo(type="pdf", page_number=37),
            ),
        ],
    )
    chunks = chunker.chunk_extraction(extraction_uneven)
    assert len(chunks) == 1
    assert chunks[0].source_metadata["page_numbers"] == [36, 37]
    assert chunks[0].source_metadata["page_number"] == 37

    # Equal-contribution tie -> deterministic earlier page
    extraction_tie = ExtractionResult(
        document_id=str(uuid.uuid4()),
        filename="tie.pdf",
        file_type="pdf",
        extraction_status="completed",
        extracted_at=now,
        total_pages=2,
        total_sections=2,
        sections=[
            ExtractedSection(
                section_index=1,
                content="Alpha beta gamma delta epsilon.",
                source=SourceInfo(type="pdf", page_number=10),
            ),
            ExtractedSection(
                section_index=2,
                content="Zeta eta theta iota kappa.",
                source=SourceInfo(type="pdf", page_number=11),
            ),
        ],
    )
    tie_chunks = chunker.chunk_extraction(extraction_tie)
    assert tie_chunks[0].source_metadata["page_numbers"] == [10, 11]
    assert tie_chunks[0].source_metadata["page_number"] == 10

    # Single-page compatibility
    extraction_single = ExtractionResult(
        document_id=str(uuid.uuid4()),
        filename="single.pdf",
        file_type="pdf",
        extraction_status="completed",
        extracted_at=now,
        total_pages=1,
        total_sections=1,
        sections=[
            ExtractedSection(
                section_index=1,
                content="Single page content.",
                source=SourceInfo(type="pdf", page_number=5),
            ),
        ],
    )
    single_chunks = chunker.chunk_extraction(extraction_single)
    assert single_chunks[0].source_metadata["page_numbers"] == [5]
    assert single_chunks[0].source_metadata["page_number"] == 5


def test_6_runtime_dominant_page_resolution_for_existing_indexed_chunks(tmp_path) -> None:
    doc_id = str(uuid.uuid4())
    extractions_dir = tmp_path / "extractions"
    extractions_dir.mkdir(parents=True, exist_ok=True)
    extraction_payload = {
        "document_id": doc_id,
        "sections": [
            {
                "section_index": 35,
                "content": "2.9 Glossary\nvariable: A name.\nWe have seen that n = 42 is legal.",
                "source": {"type": "pdf", "page_number": 36},
            },
            {
                "section_index": 36,
                "content": "2.10 Exercises\nExercise 2.2. Practice using the Python interpreter as a calculator.\nThe volume of a sphere with radius r is 4/3 pi r^3.",
                "source": {"type": "pdf", "page_number": 37},
            },
        ],
    }
    import json
    (extractions_dir / f"{doc_id}.json").write_text(json.dumps(extraction_payload), encoding="utf-8")

    legacy_chunk = RetrievedChunk(
        chunk_id="legacy-c63",
        document_id=doc_id,
        chunk_index=63,
        content=(
            "We have seen that n = 42 is legal.\n"
            "2.10 Exercises\n"
            "Exercise 2.2. Practice using the Python interpreter as a calculator.\n"
            "The volume of a sphere with radius r is 4/3 pi r^3."
        ),
        similarity_score=0.75,
        content_type="text",
        source_metadata={"type": "pdf", "page_number": 36, "page_numbers": [36, 37]},
    )
    resolved = _resolve_dominant_pdf_page(legacy_chunk, extractions_dir=extractions_dir)
    assert resolved["page_number"] == 37
    assert resolved["page_numbers"] == [36, 37]
