"""Unit tests for Module 7 RetrievalService and Qdrant search filtering."""

import uuid
from pathlib import Path
from typing import Any, List

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

from app.core.config import Settings
from app.core.exceptions import AppError
from app.repositories.chunk_repository import JsonChunkRepository
from app.repositories.document_repository import JsonDocumentRepository
from app.repositories.embedding_repository import JsonEmbeddingRepository
from app.repositories.qdrant_repository import QdrantVectorRepository, point_id_for_chunk
from app.schemas.retrieval import RetrievalFilters, RetrievalSearchRequest
from app.services.embedding_service import EmbeddingService
from app.services.retrieval_service import RetrievalService


def _unit_vec(first: float, second: float = 0.0) -> List[float]:
    return [first, second] + [0.0] * 382


class _DirectionalFakeModel:
    """Returns deterministic 384-D vectors based on query keywords."""

    def __init__(self) -> None:
        self.calls: List[List[str]] = []

    def encode(self, texts: List[str], **kwargs: Any) -> List[List[float]]:
        self.calls.append(list(texts))
        out: List[List[float]] = []
        for t in texts:
            if "machine learning" in t.lower():
                out.append(_unit_vec(1.0, 0.0))
            else:
                out.append(_unit_vec(0.0, 1.0))
        return out


def _setup_service(
    tmp_path: Path,
    default_min_score: float | None = None,
    seed_points: bool = True,
) -> tuple[RetrievalService, QdrantVectorRepository, _DirectionalFakeModel, str, str]:
    settings = Settings(
        storage_dir=tmp_path / "storage",
        default_top_k=5,
        max_top_k=20,
        default_min_score=default_min_score,
    )
    fake_model = _DirectionalFakeModel()
    emb_service = EmbeddingService(
        settings=settings,
        document_repository=JsonDocumentRepository(settings.metadata_file),
        chunk_repository=JsonChunkRepository(settings.chunks_dir),
        embedding_repository=JsonEmbeddingRepository(settings.embeddings_dir),
        model_loader=lambda n, d: fake_model,
    )
    client = QdrantClient(":memory:")
    q_repo = QdrantVectorRepository(
        client=client,
        collection_name=settings.qdrant_collection_name,
        vector_size=384,
    )

    doc_a = str(uuid.uuid4())
    doc_b = str(uuid.uuid4())

    if seed_points:
        q_repo.ensure_collection()
        c1, c2, c3, c4 = (str(uuid.uuid4()) for _ in range(4))
        q_repo.upsert_document_points(
            doc_a,
            [
                PointStruct(
                    id=point_id_for_chunk(c1),
                    vector=_unit_vec(0.95, 0.31),
                    payload={
                        "document_id": doc_a,
                        "chunk_id": c1,
                        "chunk_index": 1,
                        "content": "Machine learning basics on page 1.",
                        "content_type": "text",
                        "source_metadata": {"type": "pdf", "page_number": 1},
                        "model_name": "BAAI/bge-small-en-v1.5",
                        "dimensions": 384,
                    },
                ),
                PointStruct(
                    id=point_id_for_chunk(c2),
                    vector=_unit_vec(0.60, 0.80),
                    payload={
                        "document_id": doc_a,
                        "chunk_id": c2,
                        "chunk_index": 2,
                        "content": "Multi-page summary spanning pages 2 and 3.",
                        "content_type": "table",
                        "source_metadata": {"type": "pdf", "page_numbers": [2, 3]},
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
                    id=point_id_for_chunk(c3),
                    vector=_unit_vec(0.99, 0.14),
                    payload={
                        "document_id": doc_b,
                        "chunk_id": c3,
                        "chunk_index": 1,
                        "content": "Machine learning slide 4.",
                        "content_type": "text",
                        "source_metadata": {"type": "pptx", "slide_number": 4},
                        "model_name": "BAAI/bge-small-en-v1.5",
                        "dimensions": 384,
                    },
                ),
                PointStruct(
                    id=point_id_for_chunk(c4),
                    vector=_unit_vec(0.10, 0.99),
                    payload={
                        "document_id": doc_b,
                        "chunk_id": c4,
                        "chunk_index": 2,
                        "content": "Excel sales sheet.",
                        "content_type": "table",
                        "source_metadata": {"type": "excel", "sheet_name": "Sales"},
                        "model_name": "BAAI/bge-small-en-v1.5",
                        "dimensions": 384,
                    },
                ),
            ],
        )

    service = RetrievalService(
        settings=settings,
        embedding_service=emb_service,
        qdrant_repository=q_repo,
    )
    return service, q_repo, fake_model, doc_a, doc_b


def test_search_orders_by_similarity_and_reuses_bge_prefix(tmp_path: Path) -> None:
    svc, _, fake_model, doc_a, doc_b = _setup_service(tmp_path)
    resp = svc.search(RetrievalSearchRequest(query="Explain machine learning", top_k=3))

    assert resp.status == "completed"
    assert resp.top_k == 3
    assert resp.min_score is None
    assert resp.total_results == 3
    scores = [r.similarity_score for r in resp.results]
    assert scores == sorted(scores, reverse=True)
    assert resp.results[0].document_id == doc_b
    assert resp.results[1].document_id == doc_a
    assert fake_model.calls == [
        ["Represent this sentence for searching relevant passages: Explain machine learning"]
    ]


def test_similarity_threshold_and_default_min_score(tmp_path: Path) -> None:
    svc, _, _, _, _ = _setup_service(tmp_path, default_min_score=0.70)

    resp = svc.search(RetrievalSearchRequest(query="machine learning"))
    assert resp.min_score == 0.70
    assert all(r.similarity_score >= 0.70 for r in resp.results)
    assert resp.total_results == 2

    empty_resp = svc.search(RetrievalSearchRequest(query="machine learning", min_score=0.9999))
    assert empty_resp.total_results == 0
    assert empty_resp.results == []


def test_metadata_filters_single_nested_and_combined_and(tmp_path: Path) -> None:
    svc, _, _, doc_a, doc_b = _setup_service(tmp_path)

    r_doc_a = svc.search(
        RetrievalSearchRequest(
            query="machine learning",
            filters=RetrievalFilters(document_id=doc_a),
        )
    )
    assert r_doc_a.total_results == 2
    assert all(r.document_id == doc_a for r in r_doc_a.results)

    r_page3 = svc.search(
        RetrievalSearchRequest(
            query="machine learning",
            filters=RetrievalFilters(page_number=3),
        )
    )
    assert r_page3.total_results == 1
    assert r_page3.results[0].source_metadata["page_numbers"] == [2, 3]

    r_combined = svc.search(
        RetrievalSearchRequest(
            query="machine learning",
            filters=RetrievalFilters(document_id=doc_a, content_type="text"),
        )
    )
    assert r_combined.total_results == 1
    assert r_combined.results[0].chunk_index == 1

    assert svc.search(
        RetrievalSearchRequest(query="machine learning", filters=RetrievalFilters(slide_number=4))
    ).total_results == 1
    assert svc.search(
        RetrievalSearchRequest(query="machine learning", filters=RetrievalFilters(sheet_name="Sales"))
    ).total_results == 1

    assert svc.search(
        RetrievalSearchRequest(
            query="machine learning",
            filters=RetrievalFilters(document_id=doc_b, page_number=1),
        )
    ).total_results == 0


def test_missing_collection_vs_empty_collection(tmp_path: Path) -> None:
    svc_missing, q_repo, _, _, _ = _setup_service(tmp_path, seed_points=False)
    with pytest.raises(AppError) as exc_info:
        svc_missing.search(RetrievalSearchRequest(query="machine learning"))
    assert exc_info.value.code == "COLLECTION_NOT_FOUND"
    assert exc_info.value.status_code == 404

    q_repo.ensure_collection()
    empty_res = svc_missing.search(RetrievalSearchRequest(query="machine learning"))
    assert empty_res.status == "completed"
    assert empty_res.total_results == 0
    assert empty_res.results == []


def test_invalid_inputs_and_qdrant_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    svc, q_repo, _, _, _ = _setup_service(tmp_path)

    for bad_req, expected_code in [
        (RetrievalSearchRequest(query="   "), "INVALID_QUERY"),
        (RetrievalSearchRequest(query="ok", top_k=0), "INVALID_TOP_K"),
        (RetrievalSearchRequest(query="ok", top_k=999), "INVALID_TOP_K"),
        (RetrievalSearchRequest(query="ok", min_score=1.5), "INVALID_MIN_SCORE"),
        (RetrievalSearchRequest(query="ok", min_score=-1.5), "INVALID_MIN_SCORE"),
        (
            RetrievalSearchRequest(query="ok", filters=RetrievalFilters(document_id="bad-uuid")),
            "INVALID_DOCUMENT_ID",
        ),
        (
            RetrievalSearchRequest(query="ok", filters=RetrievalFilters(content_type="audio")),
            "INVALID_FILTER",
        ),
        (
            RetrievalSearchRequest(query="ok", filters=RetrievalFilters(page_number=0)),
            "INVALID_FILTER",
        ),
        (
            RetrievalSearchRequest(query="ok", filters=RetrievalFilters(sheet_name="   ")),
            "INVALID_FILTER",
        ),
    ]:
        with pytest.raises(AppError) as exc_info:
            svc.search(bad_req)
        assert exc_info.value.code == expected_code

    def boom(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("Qdrant crashed")

    monkeypatch.setattr(q_repo._client, "query_points", boom)
    with pytest.raises(AppError) as search_err:
        svc.search(RetrievalSearchRequest(query="machine learning"))
    assert search_err.value.code == "QDRANT_SEARCH_ERROR"
