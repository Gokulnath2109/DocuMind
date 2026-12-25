"""Regression tests for P1.1: Document disambiguation, Method 10.3 precision, and model warmup."""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import Settings
from app.main import warm_retrieval_models
from app.schemas.document import DocumentMetadata
from app.schemas.generation import GenerationRequest
from app.schemas.retrieval import RetrievalSearchRequest, RetrievedChunk
from app.services.generation_service import GenerationService
from app.services.retrieval_service import RetrievalService


def _doc(doc_id: str, filename: str, owner_id: str = "user-1") -> DocumentMetadata:
    return DocumentMetadata(
        document_id=doc_id,
        owner_id=owner_id,
        original_filename=filename,
        stored_filename=f"{doc_id}.pdf",
        mime_type="application/pdf",
        file_extension=".pdf",
        file_size=1024,
        storage_path=f"storage/documents/{doc_id}.pdf",
        upload_timestamp="2026-01-01T00:00:00Z",
        processing_status="indexed",
    )


def _chunk(
    chunk_id: str,
    idx: int,
    content: str,
    *,
    section: str = "10.2 Cluster Analysis",
    section_number: str = "10.2",
    rerank_score: float = 3.0,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id="67bdee5f-a1b9-4a3b-a0ba-0737b85a4f2c",
        chunk_index=idx,
        content=content,
        similarity_score=0.75,
        rerank_score=rerank_score,
        source_metadata={
            "chapter": "10 Generative Models",
            "chapter_number": "10",
            "section": section,
            "section_number": section_number,
            "page_number": 271,
            "page_numbers": [271],
        },
    )


def test_ambiguous_document_reference_returns_owner_scoped_candidates():
    class _StubDocRepo:
        def list_all(self):
            return [
                _doc("d1", "py_book.pdf", "user-1"),
                _doc("d2", "python-for-beginners.pdf", "user-1"),
            ]

    class _StubEmb:
        def embed_query(self, q):
            return SimpleNamespace(vector=[0.1] * 384)

    class _StubQdrant:
        def search_points(self, *a, **kw):
            return []

        def scroll_keyword_candidates(self, *a, **kw):
            return []

    ret = RetrievalService(
        settings=Settings(),
        embedding_service=_StubEmb(),
        qdrant_repository=_StubQdrant(),
        document_repository=_StubDocRepo(),
    )

    class _StubProvider:
        provider_name = "gemini"
        model_name = "gemini-3.5-flash-lite"

    gen = GenerationService(
        settings=Settings(),
        retrieval_service=ret,
        provider_factory=lambda s, p: _StubProvider(),
    )
    resp = asyncio.run(
        gen.generate_answer(
            GenerationRequest(question="Explain Chapter 2 of the Python book.", search_mode="hybrid"),
            owner_id="user-1",
        )
    )
    assert resp.status == "insufficient_context"
    assert resp.pending_question == "Explain Chapter 2 of the Python book."
    assert [(c.document_id, c.filename) for c in resp.disambiguation_candidates] == [
        ("d1", "py_book.pdf"),
        ("d2", "python-for-beginners.pdf"),
    ]


def test_method_10_3_precision_excludes_unrelated_section_10_1_chunks():
    c582 = _chunk(
        "c582",
        582,
        "Supervised GMM density (10.3) in Section 10.1.",
        section="10.1 GMM",
        section_number="10.1",
        rerank_score=1.94,
    )
    c591 = _chunk(
        "c591",
        591,
        "Another Section 10.1 discussion referencing (10.3).",
        section="10.1 GMM",
        section_number="10.1",
        rerank_score=1.91,
    )
    c603 = _chunk(
        "c603",
        603,
        "Data: Unlabelled data\nResult: GMM\nuntil convergence\nMethod 10.3: Unsupervised learning of the GMM",
        rerank_score=4.66,
    )
    c610 = _chunk(
        "c610",
        610,
        "Putting this together, one iteration corresponds to Method 10.3.",
        rerank_score=5.53,
    )

    filtered = RetrievalService._filter_unrelated_method_sections(
        [c610, c603, c582, c591],
        [("method", "10.3")],
    )
    assert [c.chunk_index for c in filtered] == [610, 603]


def test_warm_retrieval_models_is_safe_and_non_throwing(monkeypatch):
    calls = []

    def _fake_emb(name, dev):
        calls.append(("emb", name, dev))
        return object()

    def _fake_rr(name, dev):
        calls.append(("rr", name, dev))
        raise RuntimeError("offline")

    monkeypatch.setattr("app.main.get_cached_embedding_model", _fake_emb)
    monkeypatch.setattr("app.main.get_cached_reranker_model", _fake_rr)

    warm_retrieval_models(Settings())
    assert calls[0][0] == "emb"
    assert calls[1][0] == "rr"
