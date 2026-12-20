"""API integration tests for Module 7 semantic retrieval endpoint."""

from pathlib import Path
from typing import Iterator, List

import pytest
from fastapi.testclient import TestClient

from app.api.routes.documents import (
    get_document_embedding_service,
    get_document_service,
    get_vector_index_service,
)
from app.api.routes.retrieval import get_retrieval_service
from app.core.config import Settings, get_settings
from app.main import create_app
from tests.conftest import apply_legacy_auth_and_db
from app.repositories.chunk_repository import JsonChunkRepository
from app.repositories.document_repository import JsonDocumentRepository
from app.repositories.embedding_repository import JsonEmbeddingRepository
from app.repositories.extraction_repository import JsonExtractionRepository
from app.repositories.qdrant_repository import (
    QdrantVectorRepository,
    close_cached_qdrant_clients,
    get_cached_qdrant_client,
)
from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingService
from app.services.retrieval_service import RetrievalService
from app.services.storage_service import LocalStorageService
from app.services.vector_index_service import VectorIndexService


class _TopicFakeModel:
    """Produces distinct normalized-like vectors for ML vs cooking topics."""

    def encode(
        self,
        texts: List[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> List[List[float]]:
        out: List[List[float]] = []
        for t in texts:
            low = t.lower()
            if "machine learning" in low or "neural" in low:
                out.append([1.0, 0.0] + [0.0] * 382)
            else:
                out.append([0.0, 1.0] + [0.0] * 382)
        return out


@pytest.fixture()
def isolated_client(tmp_path: Path) -> Iterator[tuple[TestClient, Settings]]:
    test_settings = Settings(storage_dir=tmp_path / "storage")
    app = create_app()
    apply_legacy_auth_and_db(app, tmp_path)

    def _qdrant_repo() -> QdrantVectorRepository:
        return QdrantVectorRepository(
            client=get_cached_qdrant_client(test_settings.resolved_qdrant_path),
            collection_name=test_settings.qdrant_collection_name,
            vector_size=test_settings.qdrant_vector_size,
            upsert_batch_size=test_settings.qdrant_upsert_batch_size,
        )

    from fastapi import Depends
    from sqlalchemy.orm import Session
    from app.api.dependencies import get_current_user
    from app.db.models import UserModel
    from app.db.session import get_db_session
    from app.repositories.document_repository import SqlAlchemyDocumentRepository

    def _emb_service(
        db: Session = Depends(get_db_session),
        current_user: UserModel = Depends(get_current_user),
    ) -> EmbeddingService:
        return EmbeddingService(
            settings=test_settings,
            document_repository=SqlAlchemyDocumentRepository(db, owner_id=current_user.id),
            chunk_repository=JsonChunkRepository(test_settings.chunks_dir),
            embedding_repository=JsonEmbeddingRepository(test_settings.embeddings_dir),
            model_loader=lambda n, d: _TopicFakeModel(),
        )

    def _idx_service(
        db: Session = Depends(get_db_session),
        current_user: UserModel = Depends(get_current_user),
    ) -> VectorIndexService:
        return VectorIndexService(
            settings=test_settings,
            document_repository=SqlAlchemyDocumentRepository(db, owner_id=current_user.id),
            chunk_repository=JsonChunkRepository(test_settings.chunks_dir),
            embedding_repository=JsonEmbeddingRepository(test_settings.embeddings_dir),
            qdrant_repository=_qdrant_repo(),
        )

    def _doc_service(
        db: Session = Depends(get_db_session),
        current_user: UserModel = Depends(get_current_user),
    ) -> DocumentService:
        return DocumentService(
            storage_service=LocalStorageService(test_settings),
            repository=SqlAlchemyDocumentRepository(db, owner_id=current_user.id),
            extraction_repository=JsonExtractionRepository(test_settings.extractions_dir),
            chunk_repository=JsonChunkRepository(test_settings.chunks_dir),
            embedding_repository=JsonEmbeddingRepository(test_settings.embeddings_dir),
            qdrant_repository=_qdrant_repo(),
        )

    def _ret_service(
        emb_service: EmbeddingService = Depends(_emb_service),
    ) -> RetrievalService:
        return RetrievalService(
            settings=test_settings,
            embedding_service=emb_service,
            qdrant_repository=_qdrant_repo(),
        )

    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_document_embedding_service] = _emb_service
    app.dependency_overrides[get_vector_index_service] = _idx_service
    app.dependency_overrides[get_document_service] = _doc_service
    app.dependency_overrides[get_retrieval_service] = _ret_service

    with TestClient(app) as client:
        yield client, test_settings

    close_cached_qdrant_clients(test_settings.resolved_qdrant_path)


def _ingest_txt(client: TestClient, filename: str, text: str) -> str:
    up = client.post(
        "/api/documents/upload",
        files={"file": (filename, text.encode("utf-8"), "text/plain")},
    )
    assert up.status_code == 201
    doc_id = up.json()["document"]["document_id"]
    assert client.post(f"/api/documents/{doc_id}/extract").status_code == 200
    assert client.post(f"/api/documents/{doc_id}/chunk").status_code == 200
    assert client.post(f"/api/documents/{doc_id}/embed").status_code == 200
    assert client.post(f"/api/documents/{doc_id}/index").status_code == 200
    return doc_id


def test_retrieval_search_api_end_to_end_and_readonly(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, _ = isolated_client

    missing = client.post("/api/retrieval/search", json={"query": "machine learning"})
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "COLLECTION_NOT_FOUND"

    doc_ml = _ingest_txt(client, "ml.txt", "Machine learning uses neural networks.")
    doc_cook = _ingest_txt(client, "cook.txt", "Pasta boiling instructions.")

    resp = client.post(
        "/api/retrieval/search",
        json={
            "query": "Explain machine learning",
            "top_k": 5,
            "min_score": 0.5,
            "filters": {"document_id": doc_ml},
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "completed"
    assert data["top_k"] == 5
    assert data["min_score"] == 0.5
    assert data["total_results"] == 1
    assert data["results"][0]["document_id"] == doc_ml
    assert data["results"][0]["similarity_score"] >= 0.5
    assert "vector" not in data["results"][0]

    # Verify read-only: processing_status remains "indexed" and Qdrant point count unchanged
    assert client.get(f"/api/documents/{doc_ml}").json()["processing_status"] == "indexed"
    assert client.get(f"/api/documents/{doc_cook}").json()["processing_status"] == "indexed"
    assert client.get(f"/api/documents/{doc_ml}/index").json()["point_count"] == 1
    assert client.get(f"/api/documents/{doc_cook}/index").json()["point_count"] == 1


def test_retrieval_api_validation_errors(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, _ = isolated_client
    assert client.post("/api/retrieval/search", json={"query": "   "}).status_code == 400
    assert client.post("/api/retrieval/search", json={"query": "ok", "top_k": 0}).status_code == 400
    assert client.post("/api/retrieval/search", json={"query": "ok", "min_score": 2.0}).status_code == 400
    assert (
        client.post(
            "/api/retrieval/search",
            json={"query": "ok", "filters": {"document_id": "invalid-uuid"}},
        ).status_code
        == 400
    )
