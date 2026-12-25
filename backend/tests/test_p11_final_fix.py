"""Regression tests for P1.1 final fix: running-header boundary & missing qualified identifier."""

import asyncio
from datetime import datetime, timezone
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.chunker import ChunkingConfig
from app.core.config import Settings
from app.core.structure_aware_chunker import StructureAwareChunker
from app.schemas.document_intelligence import (
    DocumentQualityReport,
    EnrichedBlockMetadata,
    StructuredBlock,
    StructuredDocument,
)
from app.schemas.generation import GenerationRequest
from app.schemas.retrieval import RetrievalFilters, RetrievalSearchRequest, RetrievedChunk
from app.services.generation_service import GenerationService
from app.services.retrieval_service import RetrievalService


def _blk(
    idx: int,
    text: str,
    page: int,
    section: str,
    structure_type: str = "paragraph",
    content_type: str = "explanation",
) -> StructuredBlock:
    return StructuredBlock(
        block_id=f"b-{idx}",
        block_index=idx,
        source_section_index=page,
        text=text,
        char_count=len(text),
        token_estimate=max(1, len(text.split())),
        metadata=EnrichedBlockMetadata(
            document_id="doc-py-test",
            document_type="pdf",
            structure_type=structure_type,
            content_type=content_type,
            page_number=page,
            page_numbers=[page],
            chapter="Chapter 10. Lists",
            section=section,
        ),
    )


def test_running_header_on_new_page_does_not_contaminate_previous_section_chunk():
    doc = StructuredDocument(
        document_id="doc-py-test",
        filename="py_book.pdf",
        document_type="pdf",
        analyzed_at=datetime.now(timezone.utc),
        quality_report=DocumentQualityReport(),
        blocks=[
            _blk(1, "10.2 Lists are mutable", 112, "10.2 Lists are mutable", structure_type="heading"),
            _blk(2, "Unlike strings, lists are mutable.", 112, "10.2 Lists are mutable"),
            _blk(3, ">>> cheeses = ['Cheddar', 'Edam']\n>>> 'Edam' in cheeses\nTrue", 112, "10.2 Lists are mutable", structure_type="code_block", content_type="code_example"),
            # Running header + page number at top of page 113 before Section 10.3 heading
            # (matches actual DocumentIntelligenceService output: st='subheading', ct='navigation')
            _blk(4, "10.3. Traversing a list", 113, "10.2 Lists are mutable", structure_type="subheading", content_type="navigation"),
            _blk(5, "91", 113, "10.2 Lists are mutable", structure_type="unknown", content_type="unknown"),
            # Actual Section 10.3 heading & body on page 113
            _blk(6, "10.3 Traversing a list", 113, "10.3 Traversing a list", structure_type="heading"),
            _blk(7, "The most common way to traverse the elements of a list is with a for loop.", 113, "10.3 Traversing a list"),
            _blk(8, "for cheese in cheeses:\n    print(cheese)", 113, "10.3 Traversing a list", structure_type="code_block", content_type="code_example"),
        ],
    )
    chunker = StructureAwareChunker(ChunkingConfig(chunk_size=300, chunk_overlap=30))
    chunks = chunker.chunk_structured_document(doc)
    sec_10_2 = [c for c in chunks if c.source_metadata.get("section_number") == "10.2"]
    sec_10_3 = [c for c in chunks if c.source_metadata.get("section_number") == "10.3"]

    assert len(sec_10_2) >= 1
    assert len(sec_10_3) >= 1
    assert "10.3. Traversing a list" not in sec_10_2[-1].content
    assert "Unlike strings, lists are mutable." in sec_10_2[0].content
    assert "10.3 Traversing a list" in sec_10_3[0].content
    assert "for cheese in cheeses:" in sec_10_3[0].content
    assert sec_10_3[0].source_metadata.get("page_number") == 113
    assert [c.chunk_index for c in chunks] == list(range(1, len(chunks) + 1))


def test_missing_method_10_3_in_scoped_py_book_returns_clear_insufficient_context():
    py_doc_id = "c6da3ede-067c-4cf9-88fa-f72dc1486074"
    sec_10_3 = RetrievedChunk(
        chunk_id="c-331",
        document_id=py_doc_id,
        chunk_index=331,
        content="10.3 Traversing a list\nThe most common way to traverse the elements of a list is with a for loop.",
        similarity_score=0.65,
        source_metadata={"section_number": "10.3", "page_number": 113, "page_numbers": [113]},
    )
    fig_10_3 = RetrievedChunk(
        chunk_id="c-341",
        document_id=py_doc_id,
        chunk_index=341,
        content="Figure 10.3: State diagram for list aliasing.",
        similarity_score=0.60,
        source_metadata={"section_number": "10.10", "page_number": 118, "page_numbers": [118]},
    )

    class _StubEmb:
        def embed_query(self, q):
            return SimpleNamespace(vector=[0.1] * 384)

    class _StubQdrant:
        def search_points(self, *a, **kw):
            return [sec_10_3, fig_10_3]

        def scroll_keyword_candidates(self, *a, **kw):
            return [sec_10_3, fig_10_3]

    class _StubReranker:
        def rerank(self, query, chunks, top_n=None):
            out = [c.model_copy(update={"rerank_score": 0.9 if c.chunk_index == 341 else -1.5}) for c in chunks]
            return out[:top_n] if top_n is not None else out

    ret = RetrievalService(
        settings=Settings(),
        embedding_service=_StubEmb(),
        qdrant_repository=_StubQdrant(),
        reranker=_StubReranker(),
    )
    r_method = ret.search(
        RetrievalSearchRequest(
            query="Explain Method 10.3.",
            top_k=5,
            search_mode="hybrid",
            rerank=True,
            filters=RetrievalFilters(document_id=py_doc_id),
        ),
        owner_id="user-1",
    )
    assert r_method.results == []
    assert (r_method.metadata_constraints or {}).get("missing_qualified_identifier") == "Method 10.3"

    r_sec = ret.search(
        RetrievalSearchRequest(
            query="Explain Section 10.3 Traversing a list.",
            top_k=5,
            search_mode="hybrid",
            rerank=True,
            filters=RetrievalFilters(document_id=py_doc_id),
        ),
        owner_id="user-1",
    )
    assert len(r_sec.results) == 1
    assert r_sec.results[0].chunk_id == "c-331"

    class _StubProvider:
        provider_name = "gemini"
        model_name = "gemini-3.5-flash-lite"

    gen = GenerationService(
        settings=Settings(),
        retrieval_service=ret,
        provider_factory=lambda s, p: _StubProvider(),
    )
    gen_resp = asyncio.run(
        gen.generate_answer(
            GenerationRequest(
                question="Explain Method 10.3.",
                search_mode="hybrid",
                rerank=True,
                filters=RetrievalFilters(document_id=py_doc_id),
            ),
            owner_id="user-1",
        )
    )
    assert gen_resp.status == "insufficient_context"
    assert "Method 10.3" in gen_resp.answer
    assert "selected document" in gen_resp.answer

    for q_text, expected_id in (
        ("Explain Algorithm 10.3.", "Algorithm 10.3"),
        ("Explain Equation (99.9).", "Equation (99.9)"),
        ("Explain Figure 99.9.", "Figure 99.9"),
        ("Explain Table 99.9.", "Table 99.9"),
    ):
        r_miss = ret.search(
            RetrievalSearchRequest(
                query=q_text,
                top_k=5,
                search_mode="hybrid",
                rerank=True,
                filters=RetrievalFilters(document_id=py_doc_id),
            ),
            owner_id="user-1",
        )
        assert r_miss.results == []
        assert (r_miss.metadata_constraints or {}).get("missing_qualified_identifier") == expected_id
