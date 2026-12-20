"""Integration tests for Module 6 Qdrant vector indexing API endpoints."""

import uuid
from pathlib import Path
from typing import Iterator, List

import pytest
from fastapi.testclient import TestClient

from app.api.routes.documents import (
    get_document_embedding_service,
    get_document_service,
    get_vector_index_service,
)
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
from app.services.storage_service import LocalStorageService
from app.services.vector_index_service import VectorIndexService


class _FakeModel:
    def encode(
        self,
        texts: List[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> List[List[float]]:
        return [[0.05] * 384 for _ in texts]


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

    def _emb_override(
        db: Session = Depends(get_db_session),
        current_user: UserModel = Depends(get_current_user),
    ) -> EmbeddingService:
        return EmbeddingService(
            settings=test_settings,
            document_repository=SqlAlchemyDocumentRepository(db, owner_id=current_user.id),
            chunk_repository=JsonChunkRepository(test_settings.chunks_dir),
            embedding_repository=JsonEmbeddingRepository(test_settings.embeddings_dir),
            model_loader=lambda n, d: _FakeModel(),
        )

    def _idx_override(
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

    def _doc_override(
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

    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_document_embedding_service] = _emb_override
    app.dependency_overrides[get_vector_index_service] = _idx_override
    app.dependency_overrides[get_document_service] = _doc_override

    with TestClient(app) as client:
        yield client, test_settings

    close_cached_qdrant_clients(test_settings.resolved_qdrant_path)


def _prepare_embedded_doc(client: TestClient, filename: str, text: str) -> str:
    up = client.post(
        "/api/documents/upload",
        files={"file": (filename, text.encode("utf-8"), "text/plain")},
    )
    assert up.status_code == 201
    doc_id = up.json()["document"]["document_id"]
    assert client.post(f"/api/documents/{doc_id}/extract").status_code == 200
    assert client.post(f"/api/documents/{doc_id}/chunk").status_code == 200
    assert client.post(f"/api/documents/{doc_id}/embed").status_code == 200
    return doc_id


def test_index_get_status_reindex_and_delete_index(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, _ = isolated_client
    doc_id = _prepare_embedded_doc(client, "alpha.txt", "First chunk.\n\nSecond chunk.")

    idx_resp = client.post(f"/api/documents/{doc_id}/index")
    assert idx_resp.status_code == 200
    data = idx_resp.json()
    assert data["document_id"] == doc_id
    assert data["vector_size"] == 384
    assert data["distance"] == "Cosine"
    assert data["indexed_points"] >= 1
    assert data["index_status"] == "completed"

    assert client.get(f"/api/documents/{doc_id}").json()["processing_status"] == "indexed"

    status_resp = client.get(f"/api/documents/{doc_id}/index")
    assert status_resp.status_code == 200
    assert status_resp.json()["is_indexed"] is True
    assert status_resp.json()["point_count"] == data["indexed_points"]

    # Idempotent re-index
    reindex_resp = client.post(f"/api/documents/{doc_id}/index")
    assert reindex_resp.status_code == 200
    assert reindex_resp.json()["stale_points_removed"] == 0

    # Delete index reverts status to "embedded"
    del_idx = client.delete(f"/api/documents/{doc_id}/index")
    assert del_idx.status_code == 200
    assert del_idx.json()["deleted_points"] == data["indexed_points"]
    assert client.get(f"/api/documents/{doc_id}").json()["processing_status"] == "embedded"


def test_document_delete_aborts_if_qdrant_cleanup_fails(
    isolated_client: tuple[TestClient, Settings],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = isolated_client
    doc_id = _prepare_embedded_doc(client, "safe.txt", "Keep me safe on Qdrant failure.")
    assert client.post(f"/api/documents/{doc_id}/index").status_code == 200

    def fail_qdrant_delete(self, document_id: str) -> int:
        from app.core.exceptions import AppError

        raise AppError("QDRANT_DELETE_ERROR", "Simulated Qdrant failure", 500)

    monkeypatch.setattr(QdrantVectorRepository, "delete_document_points", fail_qdrant_delete)

    del_resp = client.delete(f"/api/documents/{doc_id}")
    assert del_resp.status_code == 500
    assert del_resp.json()["error"]["code"] == "QDRANT_DELETE_ERROR"
    # Local metadata must remain intact so the user can retry deletion
    assert client.get(f"/api/documents/{doc_id}").status_code == 200


def test_index_error_cases(isolated_client: tuple[TestClient, Settings]) -> None:
    client, _ = isolated_client

    assert client.post(f"/api/documents/{uuid.uuid4()}/index").status_code == 404
    assert client.post("/api/documents/not-a-uuid/index").status_code == 400
    assert client.get(f"/api/documents/{uuid.uuid4()}/index").status_code == 404

    # Uploaded only -> missing chunks/embeddings
    up = client.post(
        "/api/documents/upload",
        files={"file": ("raw.txt", b"Just uploaded", "text/plain")},
    )
    raw_id = up.json()["document"]["document_id"]
    assert client.post(f"/api/documents/{raw_id}/index").status_code == 404
