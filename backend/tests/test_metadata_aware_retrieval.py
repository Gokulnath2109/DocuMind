"""Comprehensive regression, safety, and integration tests for Module 3: Metadata-Aware Retrieval."""

import uuid
from pathlib import Path
from typing import Any, List

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

from app.core.config import Settings, get_settings
from app.core.metadata_retrieval import apply_metadata_reranking
from app.core.query_understanding import parse_query_intent
from app.main import create_app
from app.repositories.qdrant_repository import QdrantVectorRepository, point_id_for_chunk
from app.schemas.retrieval import RetrievalFilters, RetrievalSearchRequest, RetrievedChunk
from app.services.retrieval_service import RetrievalService
from tests.conftest import apply_legacy_auth_and_db


class _StubEmbeddingService:
    def __init__(self, vec: List[float]) -> None:
        self._vec = vec

    def embed_query(self, query: str) -> Any:
        return type("Emb", (), {"vector": self._vec})()


class _StubReranker:
    def __init__(self, scores: dict[str, float]) -> None:
        self._scores = scores

    def rerank(self, query: str, chunks: Any, top_n: int | None = None) -> List[RetrievedChunk]:
        out = [
            c.model_copy(update={"rerank_score": self._scores.get(c.chunk_id, 0.0)})
            for c in chunks
        ]
        out.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
        return out[:top_n] if top_n is not None else out


def test_query_understanding_explicit_vs_inferred_constraints() -> None:
    intent1 = parse_query_intent("Explain variable assignment in Chapter 2 section 2.1 on page 31")
    assert intent1.explicit_chapter_number == "2"
    assert intent1.explicit_section_number == "2.1"
    assert intent1.explicit_page_number == 31
    assert intent1.constraint_sources["chapter_number"] == "explicit_query"
    assert "explanation" in intent1.inferred_content_types

    intent2 = parse_query_intent("Give a Python code example of a recursive function")
    assert not intent2.has_parsed_hard_constraints
    assert "code_example" in intent2.inferred_content_types
    assert "code_block" in intent2.inferred_structure_types

    intent3 = parse_query_intent("What is the definition of overfitting?")
    assert "definition" in intent3.inferred_content_types

    # Explicit filters override query-parsed constraints
    ef = RetrievalFilters(chapter_number="5", page_number=99)
    intent4 = parse_query_intent("In Chapter 2 on page 10", explicit_filters=ef)
    assert intent4.explicit_chapter_number == "5"
    assert intent4.explicit_page_number == 99
    assert intent4.constraint_sources["chapter_number"] == "explicit_filter"

    # Word-number normalization & "only" phrasing & subsection
    intent5 = parse_query_intent("Summarize Chapter Two only")
    assert intent5.explicit_chapter_number == "2"
    intent6 = parse_query_intent("Explain Section 2.3 only")
    assert intent6.explicit_section_number == "2.3"
    intent7 = parse_query_intent("Explain Subsection 2.3.1")
    assert intent7.explicit_subsection_number == "2.3.1"


def test_metadata_reranking_never_promotes_irrelevant_chunks() -> None:
    intent = parse_query_intent("Explain Chapter 2 definition of variable")
    strong_relevant = RetrievedChunk(
        chunk_id="c-rel",
        document_id="doc-1",
        chunk_index=1,
        content="A variable is a name that refers to a value.",
        similarity_score=0.88,
        rerank_score=4.5,
        source_metadata={"chapter_number": "1", "content_type": "explanation", "page_number": 10},
    )
    weak_meta_match = RetrievedChunk(
        chunk_id="c-weak",
        document_id="doc-1",
        chunk_index=2,
        content="Chapter 2 exercises and unrelated glossary notes.",
        similarity_score=0.30,
        rerank_score=0.2,
        source_metadata={"chapter_number": "2", "content_type": "definition", "page_number": 31},
    )
    ranked = apply_metadata_reranking([strong_relevant, weak_meta_match], "Explain Chapter 2 definition of variable", intent)
    assert ranked[0].chunk_id == "c-rel"
    assert ranked[1].metadata_score is not None and ranked[1].metadata_score > 0.0


def test_isolated_qdrant_metadata_aware_retrieval_fallbacks_and_isolation(tmp_path: Path) -> None:
    qc = QdrantClient(path=str(tmp_path / "qdrant"))
    qrepo = QdrantVectorRepository(qc, "test_m3_chunks", 4, 32)
    doc1 = str(uuid.uuid4())
    doc2 = str(uuid.uuid4())

    points = [
        PointStruct(
            id=point_id_for_chunk("c1"),
            vector=[0.9, 0.1, 0.0, 0.0],
            payload={
                "document_id": doc1,
                "owner_id": "owner-1",
                "chunk_id": "c1",
                "chunk_index": 1,
                "content": "A variable is a name that refers to a value in Python.",
                "content_type": "text",
                "source_metadata": {
                    "type": "pdf",
                    "page_number": 31,
                    "page_numbers": [31],
                    "chapter": "Chapter 2 Variables",
                    "chapter_number": "2",
                    "section": "2.1 Assignment statements",
                    "section_number": "2.1",
                    "heading_path": "Chapter 2 Variables > 2.1 Assignment statements",
                    "content_type": "definition",
                    "structure_type": "paragraph",
                },
                "model_name": "test",
                "dimensions": 4,
            },
        ),
        PointStruct(
            id=point_id_for_chunk("c2"),
            vector=[0.88, 0.12, 0.0, 0.0],
            payload={
                "document_id": doc1,
                "owner_id": "owner-1",
                "chunk_id": "c2",
                "chunk_index": 2,
                "content": "x = 17\nmessage = 'hello'",
                "content_type": "text",
                "source_metadata": {
                    "type": "pdf",
                    "page_number": 32,
                    "page_numbers": [32],
                    "chapter": "Chapter 2 Variables",
                    "chapter_number": "2",
                    "section": "2.1 Assignment statements",
                    "section_number": "2.1",
                    "heading_path": "Chapter 2 Variables > 2.1 Assignment statements",
                    "content_type": "code_example",
                    "structure_type": "code_block",
                },
                "model_name": "test",
                "dimensions": 4,
            },
        ),
        # Legacy chunk with missing hierarchy metadata in doc2 (different owner)
        PointStruct(
            id=point_id_for_chunk("c3"),
            vector=[0.85, 0.15, 0.0, 0.0],
            payload={
                "document_id": doc2,
                "owner_id": "owner-2",
                "chunk_id": "c3",
                "chunk_index": 1,
                "content": "Legacy chunk without chapter or section metadata.",
                "content_type": "text",
                "source_metadata": {"type": "pdf", "page_number": 5},
                "model_name": "test",
                "dimensions": 4,
            },
        ),
        # Legacy chunk for owner-1 without chapter metadata
        PointStruct(
            id=point_id_for_chunk("c4"),
            vector=[0.82, 0.18, 0.0, 0.0],
            payload={
                "document_id": doc1,
                "owner_id": "owner-1",
                "chunk_id": "c4",
                "chunk_index": 3,
                "content": "Legacy paragraph in doc1 without chapter metadata.",
                "content_type": "text",
                "source_metadata": {"type": "pdf", "page_number": 10},
                "model_name": "test",
                "dimensions": 4,
            },
        ),
    ]
    qrepo.upsert_document_points(doc1, [p for p in points if p.payload["document_id"] == doc1])
    qrepo.upsert_document_points(doc2, [p for p in points if p.payload["document_id"] == doc2])

    settings = Settings(
        storage_dir=tmp_path / "storage",
        qdrant_path=tmp_path / "qdrant",
        qdrant_collection_name="test_m3_chunks",
        qdrant_vector_size=4,
        database_url="sqlite:///:memory:",
        jwt_secret_key="test-secret",
        reranker_enabled_default=False,
    )
    svc = RetrievalService(settings, _StubEmbeddingService([0.9, 0.1, 0.0, 0.0]), qrepo)  # type: ignore[arg-type]

    # 1. Explicit chapter + section query hits c1/c2 and sets transparency
    r1 = svc.search(RetrievalSearchRequest(query="What is a variable in Chapter 2 section 2.1?", top_k=3), owner_id="owner-1")
    assert r1.metadata_aware is True
    assert r1.results[0].chunk_id == "c1"
    assert r1.results[0].source_metadata["page_number"] == 31
    assert r1.metadata_constraints is not None
    assert r1.metadata_constraints["explicit"]["chapter_number"] == "2"

    # 2. Invalid/missing chapter reference must NOT silently fall back to unrelated chapters
    r2 = svc.search(RetrievalSearchRequest(query="What is a variable in Chapter 99?", top_k=3), owner_id="owner-1")
    assert r2.total_results == 0
    assert r2.metadata_constraints["parsed_filter_fallback"] is False
    assert r2.metadata_constraints["no_matching_content"] is True

    # 2b. General query without structural constraint still retrieves legacy chunks
    r2_gen = svc.search(RetrievalSearchRequest(query="Legacy paragraph", top_k=3), owner_id="owner-1")
    assert any(c.chunk_id == "c4" for c in r2_gen.results)

    # 2c. Prefix safety: Section 2.3 must NOT return Section 2.1 chunks
    r2_sec = svc.search(RetrievalSearchRequest(query="Explain section 2.3 only", top_k=3), owner_id="owner-1")
    assert r2_sec.total_results == 0

    # 3. Owner isolation enforced
    assert all(c.document_id == doc1 for c in r1.results)
    r_other = svc.search(RetrievalSearchRequest(query="Legacy chunk", top_k=3), owner_id="owner-2")
    assert [c.chunk_id for c in r_other.results] == ["c3"]

    # 4. Code request promotes code_example/code_block when scores are close
    r_code = svc.search(RetrievalSearchRequest(query="Show Python code example for assignment", top_k=3), owner_id="owner-1")
    assert r_code.results[0].chunk_id == "c2"

    # 5. Empty candidate set for non-existent document_id
    r_empty = svc.search(
        RetrievalSearchRequest(query="variable", filters=RetrievalFilters(document_id=str(uuid.uuid4()))),
        owner_id="owner-1",
    )
    assert r_empty.total_results == 0
    qc.close()


def test_reranker_neighbor_expansion_and_generation_insufficient_context(tmp_path: Path) -> None:
    qc = QdrantClient(path=str(tmp_path / "qdrant2"))
    qrepo = QdrantVectorRepository(qc, "test_m3_strict", 4, 32)
    doc1 = str(uuid.uuid4())
    pts = [
        PointStruct(
            id=point_id_for_chunk("p1"),
            vector=[0.9, 0.1, 0.0, 0.0],
            payload={
                "document_id": doc1,
                "owner_id": "owner-1",
                "chunk_id": "p1",
                "chunk_index": 1,
                "content": "In Section 2.3, an expression is a combination of values, variables, and operators.",
                "content_type": "text",
                "source_metadata": {
                    "type": "pdf", "page_number": 33, "page_numbers": [33],
                    "chapter": "Chapter 2 Variables", "chapter_number": "2",
                    "section": "2.3 Expressions and statements", "section_number": "2.3",
                    "content_type": "definition", "structure_type": "paragraph",
                },
                "model_name": "test", "dimensions": 4,
            },
        ),
        PointStruct(
            id=point_id_for_chunk("p2"),
            vector=[0.85, 0.15, 0.0, 0.0],
            payload={
                "document_id": doc1,
                "owner_id": "owner-1",
                "chunk_id": "p2",
                "chunk_index": 2,
                "content": "Chapter 12 example that must never leak into Chapter 2 or Section 2.3.",
                "content_type": "text",
                "source_metadata": {
                    "type": "pdf", "page_number": 150, "page_numbers": [150],
                    "chapter": "Chapter 12 Tuples", "chapter_number": "12",
                    "section": "12.1 Tuples are immutable", "section_number": "12.1",
                    "content_type": "explanation", "structure_type": "paragraph",
                },
                "model_name": "test", "dimensions": 4,
            },
        ),
    ]
    qrepo.upsert_document_points(doc1, pts)
    settings = Settings(
        storage_dir=tmp_path / "storage2",
        qdrant_path=tmp_path / "qdrant2",
        qdrant_collection_name="test_m3_strict",
        qdrant_vector_size=4,
        database_url="sqlite:///:memory:",
        jwt_secret_key="test-secret",
        reranker_enabled_default=True,
    )
    reranker = _StubReranker({"p1": 4.0, "p2": 5.0})
    svc = RetrievalService(settings, _StubEmbeddingService([0.9, 0.1, 0.0, 0.0]), qrepo, reranker=reranker)  # type: ignore[arg-type]

    res = svc.search(
        RetrievalSearchRequest(
            query="Explain expressions using Section 2.3 only",
            top_k=5,
            rerank=True,
            select_context=True,
            preserve_document_order=True,
        ),
        owner_id="owner-1",
    )
    assert [c.chunk_id for c in res.results] == ["p1"]
    assert res.results[0].source_metadata["section_number"] == "2.3"

    # Non-existent Chapter 99 -> GenerationService returns honest constraint insufficient context
    from app.schemas.generation import GenerationRequest
    from app.services.generation_service import GenerationService

    class _DummyProvider:
        provider_name = "gemini"
        model_name = "gemini-3.5-flash-lite"

    class _DummyFactory:
        def get_provider(self, name: str | None = None) -> Any:
            return _DummyProvider()

    import asyncio

    gen_svc = GenerationService(settings, svc, lambda _s, _p: _DummyProvider())  # type: ignore[arg-type]
    gen_res = asyncio.run(
        gen_svc.generate_answer(GenerationRequest(question="Summarize Chapter 99 only"), owner_id="owner-1")
    )
    assert gen_res.insufficient_context is True
    assert "chapter_number=99" in gen_res.answer

    # Meta-structural queries ("Chapter 2 only", "page 33 only") where CrossEncoder returns <= -3.5
    # must preserve constraint-matched candidates with positive semantic/RRF signal, while Chapter 99 stays empty.
    neg_reranker = _StubReranker({"p1": -5.2, "p2": -5.0})
    svc_neg = RetrievalService(settings, _StubEmbeddingService([0.9, 0.1, 0.0, 0.0]), qrepo, reranker=neg_reranker)  # type: ignore[arg-type]

    r_ch2 = svc_neg.search(RetrievalSearchRequest(query="Summarize topics in Chapter 2 only", top_k=5, rerank=True), owner_id="owner-1")
    assert [c.chunk_id for c in r_ch2.results] == ["p1"]
    assert r_ch2.results[0].source_metadata["chapter_number"] == "2"

    r_p33 = svc_neg.search(RetrievalSearchRequest(query="Explain the concepts on page 33 only", top_k=5, rerank=True), owner_id="owner-1")
    assert [c.chunk_id for c in r_p33.results] == ["p1"]
    assert r_p33.results[0].source_metadata["page_number"] == 33

    r_ch99 = svc_neg.search(RetrievalSearchRequest(query="Summarize Chapter 99 only", top_k=5, rerank=True), owner_id="owner-1")
    assert r_ch99.total_results == 0
    qc.close()


def test_document_name_resolution_cross_doc_and_chapter_coverage(tmp_path: Path) -> None:
    from datetime import datetime, timedelta, timezone
    from app.repositories.document_repository import JsonDocumentRepository
    from app.schemas.document import DocumentMetadata

    doc_repo = JsonDocumentRepository(tmp_path / "docs_meta.json")
    py_id = str(uuid.uuid4())
    ml_id = str(uuid.uuid4())
    py_dup_id = str(uuid.uuid4())
    other_owner_py_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc)

    for did, own, fname, size, ts in [
        (py_id, "owner-1", "py_book.pdf", 1000, now - timedelta(hours=2)),
        (py_dup_id, "owner-1", "py_book.pdf", 1000, now - timedelta(hours=1)),
        (ml_id, "owner-1", "ml_book.pdf", 2000, now),
        (other_owner_py_id, "owner-2", "java_book.pdf", 1500, now),
    ]:
        doc_repo.create(
            DocumentMetadata(
                document_id=did,
                owner_id=own,
                original_filename=fname,
                stored_filename=f"{did}.pdf",
                file_extension=".pdf",
                mime_type="application/pdf",
                file_size=size,
                storage_path=str(tmp_path / f"{did}.pdf"),
                upload_timestamp=ts,
                processing_status="indexed",
            )
        )

    qc = QdrantClient(path=str(tmp_path / "qdrant_docres"))
    qrepo = QdrantVectorRepository(qc, "test_docres", 4, 32)
    pts = [
        # Latest duplicate py_book (py_dup_id) has Ch 2 sections 2.1, 2.2, 2.3, 2.4, page 32
        PointStruct(
            id=point_id_for_chunk("py-21"), vector=[0.90, 0.10, 0.0, 0.0],
            payload={"document_id": py_dup_id, "owner_id": "owner-1", "chunk_id": "py-21", "chunk_index": 1,
                     "content": "2.1 Assignment statements create variables.", "content_type": "text",
                     "source_metadata": {"type": "pdf", "page_number": 31, "page_numbers": [31], "chapter_number": "2", "section_number": "2.1"},
                     "model_name": "test", "dimensions": 4},
        ),
        PointStruct(
            id=point_id_for_chunk("py-22"), vector=[0.89, 0.11, 0.0, 0.0],
            payload={"document_id": py_dup_id, "owner_id": "owner-1", "chunk_id": "py-22", "chunk_index": 2,
                     "content": "2.2 Variable names on page 32.", "content_type": "text",
                     "source_metadata": {"type": "pdf", "page_number": 32, "page_numbers": [32], "chapter_number": "2", "section_number": "2.2"},
                     "model_name": "test", "dimensions": 4},
        ),
        PointStruct(
            id=point_id_for_chunk("py-23"), vector=[0.88, 0.12, 0.0, 0.0],
            payload={"document_id": py_dup_id, "owner_id": "owner-1", "chunk_id": "py-23", "chunk_index": 3,
                     "content": "2.3 Expressions and statements.", "content_type": "text",
                     "source_metadata": {"type": "pdf", "page_number": 32, "page_numbers": [32], "chapter_number": "2", "section_number": "2.3"},
                     "model_name": "test", "dimensions": 4},
        ),
        PointStruct(
            id=point_id_for_chunk("py-24"), vector=[0.87, 0.13, 0.0, 0.0],
            payload={"document_id": py_dup_id, "owner_id": "owner-1", "chunk_id": "py-24", "chunk_index": 4,
                     "content": "2.4 Script mode vs interactive mode.", "content_type": "text",
                     "source_metadata": {"type": "pdf", "page_number": 33, "page_numbers": [33], "chapter_number": "2", "section_number": "2.4"},
                     "model_name": "test", "dimensions": 4},
        ),
        # ML book also has page 32!
        PointStruct(
            id=point_id_for_chunk("ml-32"), vector=[0.95, 0.05, 0.0, 0.0],
            payload={"document_id": ml_id, "owner_id": "owner-1", "chunk_id": "ml-32", "chunk_index": 1,
                     "content": "k-NN neighbors on page 32 of ML book.", "content_type": "text",
                     "source_metadata": {"type": "pdf", "page_number": 32, "page_numbers": [32], "chapter_number": "2", "section_number": "2.2"},
                     "model_name": "test", "dimensions": 4},
        ),
        # Other owner's Java book must never be visible to owner-1
        PointStruct(
            id=point_id_for_chunk("java-1"), vector=[0.95, 0.05, 0.0, 0.0],
            payload={"document_id": other_owner_py_id, "owner_id": "owner-2", "chunk_id": "java-1", "chunk_index": 1,
                     "content": "Java classes and objects.", "content_type": "text",
                     "source_metadata": {"type": "pdf", "page_number": 32, "page_numbers": [32], "chapter_number": "2"},
                     "model_name": "test", "dimensions": 4},
        ),
    ]
    for d in {p.payload["document_id"] for p in pts}:
        qrepo.upsert_document_points(d, [p for p in pts if p.payload["document_id"] == d])

    settings = Settings(
        storage_dir=tmp_path / "st", qdrant_path=tmp_path / "qdrant_docres",
        qdrant_collection_name="test_docres", qdrant_vector_size=4,
        database_url="sqlite:///:memory:", jwt_secret_key="test-secret",
        reranker_enabled_default=True,
    )
    # CrossEncoder gives -2.99 to py-22, -3.6 to others (reproducing Chapter 2 truncation bug)
    reranker = _StubReranker({"py-21": -4.0, "py-22": -2.99, "py-23": -3.8, "py-24": -4.2, "ml-32": -2.5})
    svc = RetrievalService(settings, _StubEmbeddingService([0.9, 0.1, 0.0, 0.0]), qrepo, reranker=reranker, document_repository=doc_repo)  # type: ignore[arg-type]

    # 1. Python book + page 32 (no UI document_id) -> only py_dup_id, zero ml_book
    r_py32 = svc.search(
        RetrievalSearchRequest(query="Explain concepts on physical PDF page 32 of the Python book. Use that page only.", top_k=5, rerank=True, select_context=True),
        owner_id="owner-1",
    )
    assert r_py32.total_results == 2
    assert all(c.document_id == py_dup_id for c in r_py32.results)

    # 2. ML book + page 32 -> only ml_id
    r_ml32 = svc.search(
        RetrievalSearchRequest(query="Explain concepts on page 32 of the ML book only.", top_k=5, rerank=True, select_context=True),
        owner_id="owner-1",
    )
    assert [c.chunk_id for c in r_ml32.results] == ["ml-32"]

    # 3. Python book + Chapter 2 only -> returns all 4 diverse sections despite <-3.5 CrossEncoder scores
    r_ch2 = svc.search(
        RetrievalSearchRequest(query="Summarize the main topics in Chapter 2 of the Python book. Use Chapter 2 only.", top_k=5, rerank=True, select_context=True),
        owner_id="owner-1",
    )
    assert r_ch2.total_results == 4
    assert {c.source_metadata["section_number"] for c in r_ch2.results} == {"2.1", "2.2", "2.3", "2.4"}

    # 4. Generic "What is machine learning?" must NOT trigger document resolution
    r_gen = svc.search(RetrievalSearchRequest(query="What is machine learning?", top_k=5, rerank=True), owner_id="owner-1")
    assert r_gen.metadata_constraints.get("document_resolution") is None

    # 5. Explicit UI document_id takes precedence over natural-language resolution
    r_ui = svc.search(
        RetrievalSearchRequest(query="Explain page 32 of the Python book", top_k=5, rerank=True, filters=RetrievalFilters(document_id=ml_id)),
        owner_id="owner-1",
    )
    assert all(c.document_id == ml_id for c in r_ui.results)

    # 6. Unmatched explicit document reference ("Java book" is owned by owner-2, not owner-1!) -> 0 results
    r_unmatched = svc.search(RetrievalSearchRequest(query="Summarize Chapter 2 of the Java book only", top_k=5, rerank=True), owner_id="owner-1")
    assert r_unmatched.total_results == 0
    assert r_unmatched.metadata_constraints["document_resolution"]["status"] == "unmatched"

    # 7. Ambiguous distinct files matching "notes document" -> 0 results
    doc_repo.create(DocumentMetadata(document_id="amb-1", owner_id="owner-1", original_filename="notes_v1.pdf", stored_filename="amb-1.pdf", file_extension=".pdf", mime_type="application/pdf", file_size=100, storage_path="x", upload_timestamp=now, processing_status="indexed"))
    doc_repo.create(DocumentMetadata(document_id="amb-2", owner_id="owner-1", original_filename="notes_v2.pdf", stored_filename="amb-2.pdf", file_extension=".pdf", mime_type="application/pdf", file_size=200, storage_path="y", upload_timestamp=now, processing_status="indexed"))
    r_amb = svc.search(RetrievalSearchRequest(query="Explain the notes document", top_k=5, rerank=True), owner_id="owner-1")
    assert r_amb.total_results == 0
    assert r_amb.metadata_constraints["document_resolution"]["status"] == "ambiguous"

    # 8. Unconstrained irrelevant query (all CrossEncoder <= -3.5) still returns 0 results
    svc_irr = RetrievalService(
        settings,
        _StubEmbeddingService([0.9, 0.1, 0.0, 0.0]),
        qrepo,
        reranker=_StubReranker({"py-21": -5.0, "py-22": -5.0, "py-23": -5.0, "py-24": -5.0, "ml-32": -5.0}),
        document_repository=doc_repo,
    )  # type: ignore[arg-type]
    r_irr = svc_irr.search(RetrievalSearchRequest(query="quantum baking recipes", top_k=5, rerank=True), owner_id="owner-1")
    assert r_irr.total_results == 0
    qc.close()


def test_followup_resolver_preserves_document_and_structural_constraints() -> None:
    import asyncio
    from datetime import datetime, timezone
    from app.schemas.conversation import ChatMessage
    from app.services.followup_query_resolver import FollowupQueryResolver

    settings = Settings(database_url="sqlite:///:memory:", jwt_secret_key="test-secret")
    history = [ChatMessage(message_id="m1", conversation_id="c1", role="user", content="Hi", created_at=datetime.now(timezone.utc))]

    class _RewriteProvider:
        async def generate(self, req: Any) -> Any:
            # Simulate an LLM rewrite that accidentally dropped "Python book", "page 32", and "only"
            return type("R", (), {"text": "Explain the concepts discussed"})()

    resolver = FollowupQueryResolver(settings, provider_factory=lambda _s, _p: _RewriteProvider())  # type: ignore[arg-type]

    # Self-contained structural query with "that page" must NOT be rewritten at all
    q1 = "Explain the concepts discussed on physical PDF page 32 of the Python book. Use that page only."
    assert resolver.needs_resolution(q1, history) is False

    # Query with unresolved pronoun "its" + structural constraints -> rewritten AND constraints preserved
    q2 = "Explain its examples in Section 2.3 of the Python book only"
    res2 = asyncio.run(resolver.resolve(q2, history))
    assert "section 2.3" in res2.resolved_query.lower()
    assert "python book" in res2.resolved_query.lower()
    assert "only" in res2.resolved_query.lower()


def test_extract_document_reference_instruction_phrases() -> None:
    from app.core.query_understanding import extract_document_reference

    assert (extract_document_reference("Explain Section 2.3 in more detail. Use the Python book only.") or "").lower() == "python"
    assert (extract_document_reference("Refer to the Python book") or "").lower() == "python"
    assert (extract_document_reference("Search in the Machine Learning book") or "").lower() == "machine learning"
    assert (extract_document_reference("Explain Section 2.3 using the Python book") or "").lower() == "python"
    assert extract_document_reference("What is machine learning?") is None


def test_exact_physical_page_slicing_and_missing_extraction_fallback(tmp_path: Path) -> None:
    from datetime import datetime, timezone
    from app.repositories.extraction_repository import JsonExtractionRepository
    from app.schemas.extraction import ExtractedSection, ExtractionResult, SourceInfo

    doc_id = str(uuid.uuid4())
    qc = QdrantClient(path=str(tmp_path / "qdrant_pg"))
    qrepo = QdrantVectorRepository(qc, "test_pg_slice", 4, 32)
    qrepo.upsert_document_points(
        doc_id,
        [
            PointStruct(
                id=point_id_for_chunk("c-multi"),
                vector=[0.9, 0.1, 0.0, 0.0],
                payload={
                    "document_id": doc_id,
                    "owner_id": "owner-1",
                    "chunk_id": "c-multi",
                    "chunk_index": 1,
                    "content": "[Chapter 2 > 2.2 Variable names]\n2.2 Variable names\n\nThis paragraph belongs to page 31 only.\n\nVariable names on page 32 can be as long as you like.",
                    "content_type": "text",
                    "source_metadata": {
                        "type": "pdf",
                        "page_number": 32,
                        "page_numbers": [31, 32],
                        "chapter_number": "2",
                        "section_number": "2.2",
                    },
                    "model_name": "test",
                    "dimensions": 4,
                },
            )
        ],
    )
    ext_repo = JsonExtractionRepository(tmp_path / "extractions")
    ext_repo.save(
        ExtractionResult(
            document_id=doc_id,
            filename="py_book.pdf",
            file_type="pdf",
            extracted_at=datetime.now(timezone.utc),
            total_pages=32,
            total_sections=2,
            sections=[
                ExtractedSection(section_index=1, content="2.2 Variable names\nThis paragraph belongs to page 31 only.", source=SourceInfo(type="pdf", page_number=31)),
                ExtractedSection(section_index=2, content="Variable names on page 32 can be as long as you like.", source=SourceInfo(type="pdf", page_number=32)),
            ],
        )
    )
    settings = Settings(
        storage_dir=tmp_path / "st", qdrant_path=tmp_path / "qdrant_pg",
        qdrant_collection_name="test_pg_slice", qdrant_vector_size=4,
        database_url="sqlite:///:memory:", jwt_secret_key="test-secret",
        reranker_enabled_default=False,
    )
    svc = RetrievalService(settings, _StubEmbeddingService([0.9, 0.1, 0.0, 0.0]), qrepo, extraction_repository=ext_repo)  # type: ignore[arg-type]
    res = svc.search(RetrievalSearchRequest(query="Explain concepts on page 32 only", top_k=5), owner_id="owner-1")
    assert len(res.results) == 1
    hit = res.results[0]
    assert hit.chunk_id == "c-multi"
    assert hit.source_metadata["page_number"] == 32
    assert hit.source_metadata["page_numbers"] == [31, 32]
    assert "page 32 can be as long as you like" in hit.content
    assert "page 31 only" not in hit.content
    assert hit.matched_metadata["page_sliced_to"] == 32

    # Missing extraction data excludes unsliced multi-page chunk under explicit page constraint
    svc_no_ext = RetrievalService(settings, _StubEmbeddingService([0.9, 0.1, 0.0, 0.0]), qrepo, extraction_repository=JsonExtractionRepository(tmp_path / "empty_ext"))  # type: ignore[arg-type]
    res_no_ext = svc_no_ext.search(RetrievalSearchRequest(query="Explain concepts on page 32 only", top_k=5), owner_id="owner-1")
    assert res_no_ext.total_results == 0

    # No page constraint retains existing multi-page behaviour
    res_no_pg = svc_no_ext.search(RetrievalSearchRequest(query="Variable names", top_k=5), owner_id="owner-1")
    assert len(res_no_pg.results) == 1
    assert "page 31 only" in res_no_pg.results[0].content

    # Single-page chunks remain usable even without extraction data, and _to_source_citation uses sliced_to_page
    qrepo.upsert_document_points(
        doc_id,
        [
            PointStruct(
                id=point_id_for_chunk("c-single"),
                vector=[0.85, 0.15, 0.0, 0.0],
                payload={
                    "document_id": doc_id,
                    "owner_id": "owner-1",
                    "chunk_id": "c-single",
                    "chunk_index": 2,
                    "content": "Single page 32 definition: A variable is a name that refers to a value.",
                    "content_type": "text",
                    "source_metadata": {"type": "pdf", "page_number": 32, "page_numbers": [32]},
                    "model_name": "test",
                    "dimensions": 4,
                },
            )
        ],
    )
    res_single = svc_no_ext.search(RetrievalSearchRequest(query="Explain concepts on page 32 only", top_k=5), owner_id="owner-1")
    assert [c.chunk_id for c in res_single.results] == ["c-single"]

    from app.services.generation_service import _to_source_citation

    cite_ml = _to_source_citation(
        1,
        hit.model_copy(
            update={
                "source_metadata": {"type": "pdf", "page_number": 33, "page_numbers": [32, 33]},
                "matched_metadata": {"page_sliced_to": 32},
            }
        ),
    )
    assert cite_ml.source_metadata["sliced_to_page"] == 32
    assert cite_ml.source_metadata["page_number"] == 32
    assert cite_ml.source_metadata["page_numbers"] == [32, 33]

    # ML "training data." stub is excluded while legitimate short code is preserved
    from app.core.metadata_retrieval import slice_chunk_to_exact_page

    stub_chunk = hit.model_copy(
        update={
            "content": "[2 Supervised Learning > 2.2 k-NN]\n22\n© Author 2026.\n\ntraining data.\n\nFigure caption on page 33.",
            "source_metadata": {"type": "pdf", "page_number": 33, "page_numbers": [32, 33], "chapter": "2 Supervised Learning", "section": "2.2 k-NN"},
        }
    )
    assert slice_chunk_to_exact_page(stub_chunk, 32, "22\n© Author 2026.\ntraining data.") is None

    short_code_chunk = hit.model_copy(
        update={
            "content": ">>> x = 17\n\nPage 31 prose.",
            "source_metadata": {"type": "pdf", "page_number": 32, "page_numbers": [31, 32]},
        }
    )
    kept_short = slice_chunk_to_exact_page(short_code_chunk, 32, ">>> x = 17")
    assert kept_short is not None and ">>> x = 17" in kept_short.content
    qc.close()
