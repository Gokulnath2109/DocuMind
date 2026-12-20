"""Unit and integration tests for Module 8 Topic 1: Hybrid Search (Keyword + Semantic)."""

import uuid
from pathlib import Path
from typing import Any, Iterator, List

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

from app.api.routes.retrieval import get_retrieval_service
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError
from app.core.keyword_search import reciprocal_rank_fusion, score_bm25, tokenize_keywords
from app.main import create_app
from tests.conftest import apply_legacy_auth_and_db
from app.repositories.chunk_repository import JsonChunkRepository
from app.repositories.document_repository import JsonDocumentRepository
from app.repositories.embedding_repository import JsonEmbeddingRepository
from app.repositories.qdrant_repository import (
    QdrantVectorRepository,
    close_cached_qdrant_clients,
    point_id_for_chunk,
)
from app.schemas.retrieval import RetrievalFilters, RetrievalSearchRequest, RetrievedChunk
from app.services.embedding_service import EmbeddingService
from app.services.retrieval_service import RetrievalService


def _vec(x: float, y: float = 0.0) -> List[float]:
    return [x, y] + [0.0] * 382


class _FakeSemanticModel:
    def encode(self, texts: List[str], **kwargs: Any) -> List[List[float]]:
        out: List[List[float]] = []
        for t in texts:
            if "neural" in t.lower() or "deep" in t.lower() or "conceptsearch" in t.lower():
                out.append(_vec(1.0, 0.0))
            else:
                out.append(_vec(0.0, 1.0))
        return out


def _build_hybrid_setup(
    tmp_path: Path,
) -> tuple[RetrievalService, QdrantVectorRepository, str, str, dict[str, str]]:
    settings = Settings(storage_dir=tmp_path / "storage", rrf_k=60)
    emb_service = EmbeddingService(
        settings=settings,
        document_repository=JsonDocumentRepository(settings.metadata_file),
        chunk_repository=JsonChunkRepository(settings.chunks_dir),
        embedding_repository=JsonEmbeddingRepository(settings.embeddings_dir),
        model_loader=lambda n, d: _FakeSemanticModel(),
    )
    client = QdrantClient(":memory:")
    q_repo = QdrantVectorRepository(
        client=client,
        collection_name=settings.qdrant_collection_name,
        vector_size=384,
    )
    q_repo.ensure_collection()

    doc_a = str(uuid.uuid4())
    doc_b = str(uuid.uuid4())
    c_both = str(uuid.uuid4())
    c_sem_only = str(uuid.uuid4())
    c_kw_only = str(uuid.uuid4())
    c_other_doc = str(uuid.uuid4())

    q_repo.upsert_document_points(
        doc_a,
        [
            # High semantic AND contains exact keyword "X99-Alpha"
            PointStruct(
                id=point_id_for_chunk(c_both),
                vector=_vec(0.95, 0.31),
                payload={
                    "document_id": doc_a,
                    "chunk_id": c_both,
                    "chunk_index": 1,
                    "content": "Neural architecture X99-Alpha improves retrieval accuracy.",
                    "content_type": "text",
                    "source_metadata": {"type": "pdf", "page_number": 2},
                    "model_name": "BAAI/bge-small-en-v1.5",
                    "dimensions": 384,
                },
            ),
            # High semantic, no exact keyword "X99-Alpha"
            PointStruct(
                id=point_id_for_chunk(c_sem_only),
                vector=_vec(0.99, 0.14),
                payload={
                    "document_id": doc_a,
                    "chunk_id": c_sem_only,
                    "chunk_index": 2,
                    "content": "Deep learning models represent concepts in vector space.",
                    "content_type": "text",
                    "source_metadata": {"type": "pdf", "page_number": 5},
                    "model_name": "BAAI/bge-small-en-v1.5",
                    "dimensions": 384,
                },
            ),
            # Low semantic, exact keyword "X99-Alpha" in table on slide 3
            PointStruct(
                id=point_id_for_chunk(c_kw_only),
                vector=_vec(0.05, 0.99),
                payload={
                    "document_id": doc_a,
                    "chunk_id": c_kw_only,
                    "chunk_index": 3,
                    "content": "| Code | Status |\n| --- | --- |\n| X99-Alpha | Active |",
                    "content_type": "table",
                    "source_metadata": {"type": "pptx", "slide_number": 3},
                    "model_name": "BAAI/bge-small-en-v1.5",
                    "dimensions": 384,
                },
            ),
        ],
    )
    q_repo.upsert_document_points(
        doc_b,
        [
            PointStruct(
                id=point_id_for_chunk(c_other_doc),
                vector=_vec(0.10, 0.99),
                payload={
                    "document_id": doc_b,
                    "chunk_id": c_other_doc,
                    "chunk_index": 1,
                    "content": "Spreadsheet summary for X99-Alpha budget.",
                    "content_type": "table",
                    "source_metadata": {"type": "excel", "sheet_name": "Budget"},
                    "model_name": "BAAI/bge-small-en-v1.5",
                    "dimensions": 384,
                },
            ),
        ],
    )

    service = RetrievalService(settings=settings, embedding_service=emb_service, qdrant_repository=q_repo)
    ids = {"both": c_both, "sem_only": c_sem_only, "kw_only": c_kw_only, "other_doc": c_other_doc}
    return service, q_repo, doc_a, doc_b, ids


def test_bm25_and_rrf_math_and_deduplication() -> None:
    tokens = tokenize_keywords("The neural X99-Alpha model")
    assert tokens == ["neural", "x99", "alpha", "model"]

    scores = score_bm25(tokens, [("c1", "neural x99 alpha"), ("c2", "unrelated cooking")])
    assert "c1" in scores and "c2" not in scores

    c1_sem = RetrievedChunk(
        chunk_id="c1", document_id="d1", chunk_index=1, content="A", similarity_score=0.9
    )
    c2_sem = RetrievedChunk(
        chunk_id="c2", document_id="d1", chunk_index=2, content="B", similarity_score=0.8
    )
    c1_kw = RetrievedChunk(
        chunk_id="c1", document_id="d1", chunk_index=1, content="A", similarity_score=0.0, keyword_score=3.5
    )
    c3_kw = RetrievedChunk(
        chunk_id="c3", document_id="d1", chunk_index=3, content="C", similarity_score=0.0, keyword_score=4.2
    )

    fused = reciprocal_rank_fusion([c1_sem, c2_sem], [c3_kw, c1_kw], top_k=5, rrf_k=60)
    # Deduplicated: 3 unique chunk_ids
    assert [r.chunk_id for r in fused] == ["c1", "c3", "c2"]
    # Exact RRF math for c1: rank 1 semantic + rank 2 keyword = 1/61 + 1/62
    assert fused[0].rrf_score == pytest.approx(1 / 61 + 1 / 62, rel=1e-6)
    assert fused[0].similarity_score == 0.9
    assert fused[0].keyword_score == 3.5
    assert fused[0].retrieval_sources == ["semantic", "keyword"]


def test_keyword_only_and_semantic_only_modes(tmp_path: Path) -> None:
    svc, _, _, _, ids = _build_hybrid_setup(tmp_path)

    kw_resp = svc.search(RetrievalSearchRequest(query="X99-Alpha", search_mode="keyword", top_k=5))
    assert kw_resp.search_mode == "keyword"
    kw_ids = {r.chunk_id for r in kw_resp.results}
    assert ids["both"] in kw_ids
    assert ids["kw_only"] in kw_ids
    assert ids["sem_only"] not in kw_ids
    assert all(r.retrieval_sources == ["keyword"] for r in kw_resp.results)

    # Backward compatibility: default search_mode is "semantic"
    sem_resp = svc.search(RetrievalSearchRequest(query="neural networks", top_k=2))
    assert sem_resp.search_mode == "semantic"
    assert sem_resp.results[0].chunk_id == ids["sem_only"]
    assert sem_resp.results[0].rrf_score is None


def test_hybrid_combines_both_sources_and_handles_empty_legs(tmp_path: Path) -> None:
    svc, _, doc_a, _, ids = _build_hybrid_setup(tmp_path)

    # Query has both semantic term ("neural") and exact keyword ("X99-Alpha")
    hyb = svc.search(
        RetrievalSearchRequest(
            query="neural X99-Alpha",
            search_mode="hybrid",
            top_k=5,
            filters=RetrievalFilters(document_id=doc_a),
        )
    )
    assert hyb.search_mode == "hybrid"
    assert len({r.chunk_id for r in hyb.results}) == hyb.total_results  # no duplicates
    # Chunk found by both semantic & keyword ranks #1
    assert hyb.results[0].chunk_id == ids["both"]
    assert hyb.results[0].retrieval_sources == ["semantic", "keyword"]

    # Empty keyword results -> hybrid still returns semantic results
    hyb_no_kw = svc.search(
        RetrievalSearchRequest(query="conceptsearch", search_mode="hybrid", top_k=2)
    )
    assert hyb_no_kw.total_results == 2
    assert all(r.retrieval_sources == ["semantic"] for r in hyb_no_kw.results)

    # Empty semantic results (min_score=0.9999) -> hybrid still returns keyword results
    hyb_no_sem = svc.search(
        RetrievalSearchRequest(
            query="X99-Alpha",
            search_mode="hybrid",
            min_score=0.9999,
            top_k=5,
        )
    )
    assert hyb_no_sem.total_results == 3
    assert all(r.retrieval_sources == ["keyword"] for r in hyb_no_sem.results)


def test_hybrid_and_keyword_respect_all_metadata_filters(tmp_path: Path) -> None:
    svc, _, doc_a, doc_b, ids = _build_hybrid_setup(tmp_path)

    assert [
        r.chunk_id
        for r in svc.search(
            RetrievalSearchRequest(
                query="X99-Alpha",
                search_mode="keyword",
                filters=RetrievalFilters(document_id=doc_a, page_number=2),
            )
        ).results
    ] == [ids["both"]]

    assert [
        r.chunk_id
        for r in svc.search(
            RetrievalSearchRequest(
                query="X99-Alpha",
                search_mode="hybrid",
                filters=RetrievalFilters(content_type="table", slide_number=3),
            )
        ).results
    ] == [ids["kw_only"]]

    assert [
        r.chunk_id
        for r in svc.search(
            RetrievalSearchRequest(
                query="X99-Alpha",
                search_mode="keyword",
                filters=RetrievalFilters(document_id=doc_b, sheet_name="Budget"),
            )
        ).results
    ] == [ids["other_doc"]]


def test_invalid_search_mode_returns_400(tmp_path: Path) -> None:
    svc, _, _, _, _ = _build_hybrid_setup(tmp_path)
    with pytest.raises(AppError) as exc_info:
        svc.search(RetrievalSearchRequest(query="test", search_mode="invalid_mode"))
    assert exc_info.value.code == "INVALID_SEARCH_MODE"
    assert exc_info.value.status_code == 400


def test_hybrid_search_api_endpoint_and_backward_compatibility(tmp_path: Path) -> None:
    settings = Settings(storage_dir=tmp_path / "storage")
    emb_service = EmbeddingService(
        settings=settings,
        document_repository=JsonDocumentRepository(settings.metadata_file),
        chunk_repository=JsonChunkRepository(settings.chunks_dir),
        embedding_repository=JsonEmbeddingRepository(settings.embeddings_dir),
        model_loader=lambda n, d: _FakeSemanticModel(),
    )
    client_q = QdrantClient(":memory:")
    q_repo = QdrantVectorRepository(client=client_q, collection_name=settings.qdrant_collection_name, vector_size=384)
    q_repo.ensure_collection()
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    apply_legacy_auth_and_db(app, tmp_path)
    from app.api.dependencies import get_current_user
    owner_id = app.dependency_overrides[get_current_user]().id

    doc_id = str(uuid.uuid4())
    cid = str(uuid.uuid4())
    q_repo.upsert_document_points(
        doc_id,
        [
            PointStruct(
                id=point_id_for_chunk(cid),
                vector=_vec(1.0, 0.0),
                payload={
                    "owner_id": owner_id,
                    "document_id": doc_id,
                    "chunk_id": cid,
                    "chunk_index": 1,
                    "content": "Neural networks and X99-Alpha.",
                    "content_type": "text",
                    "source_metadata": {"type": "txt", "line_start": 1, "line_end": 1},
                    "model_name": "BAAI/bge-small-en-v1.5",
                    "dimensions": 384,
                },
            )
        ],
    )

    app.dependency_overrides[get_retrieval_service] = lambda: RetrievalService(
        settings=settings, embedding_service=emb_service, qdrant_repository=q_repo
    )

    with TestClient(app) as tc:
        # Backward compatible Module 7 call
        r_sem = tc.post("/api/retrieval/search", json={"query": "neural"})
        assert r_sem.status_code == 200
        assert r_sem.json()["search_mode"] == "semantic"

        # Hybrid mode call
        r_hyb = tc.post("/api/retrieval/search", json={"query": "neural X99-Alpha", "search_mode": "hybrid"})
        assert r_hyb.status_code == 200
        assert r_hyb.json()["search_mode"] == "hybrid"
        assert r_hyb.json()["results"][0]["retrieval_sources"] == ["semantic", "keyword"]

        # Invalid mode -> 400
        r_bad = tc.post("/api/retrieval/search", json={"query": "neural", "search_mode": "unknown"})
        assert r_bad.status_code == 400
        assert r_bad.json()["error"]["code"] == "INVALID_SEARCH_MODE"

    close_cached_qdrant_clients(settings.resolved_qdrant_path)


def test_camelcase_identifiers_matched_in_keyword_and_hybrid_modes(tmp_path: Path) -> None:
    settings = Settings(storage_dir=tmp_path / "storage")
    emb_service = EmbeddingService(
        settings=settings,
        document_repository=JsonDocumentRepository(settings.metadata_file),
        chunk_repository=JsonChunkRepository(settings.chunks_dir),
        embedding_repository=JsonEmbeddingRepository(settings.embeddings_dir),
        model_loader=lambda n, d: _FakeSemanticModel(),
    )
    client_q = QdrantClient(":memory:")
    q_repo = QdrantVectorRepository(
        client=client_q, collection_name=settings.qdrant_collection_name, vector_size=384
    )
    q_repo.ensure_collection()
    doc_id = str(uuid.uuid4())

    identifiers = ["FastAPI", "DocuMind", "myCamelCaseVar", "MongoDB"]
    chunk_ids: dict[str, str] = {}
    points = []
    for idx, ident in enumerate(identifiers, start=1):
        cid = str(uuid.uuid4())
        chunk_ids[ident] = cid
        points.append(
            PointStruct(
                id=point_id_for_chunk(cid),
                vector=_vec(0.1, 0.99),
                payload={
                    "document_id": doc_id,
                    "chunk_id": cid,
                    "chunk_index": idx,
                    "content": f"Architecture note referencing {ident} directly.",
                    "content_type": "text",
                    "source_metadata": {"type": "txt", "line_start": idx, "line_end": idx},
                    "model_name": "BAAI/bge-small-en-v1.5",
                    "dimensions": 384,
                },
            )
        )
    q_repo.upsert_document_points(doc_id, points)

    svc = RetrievalService(settings=settings, embedding_service=emb_service, qdrant_repository=q_repo)
    for ident in identifiers:
        kw_res = svc.search(RetrievalSearchRequest(query=ident, search_mode="keyword", top_k=5))
        assert [r.chunk_id for r in kw_res.results] == [chunk_ids[ident]]

        hyb_res = svc.search(RetrievalSearchRequest(query=ident, search_mode="hybrid", top_k=5))
        assert hyb_res.results[0].chunk_id == chunk_ids[ident]
        assert "keyword" in (hyb_res.results[0].retrieval_sources or [])
