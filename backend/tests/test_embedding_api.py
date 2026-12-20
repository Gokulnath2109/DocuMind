"""Integration tests for Module 5 embedding API endpoints (mocked model)."""

import uuid
from pathlib import Path
from typing import Iterator, List

import pytest
from fastapi.testclient import TestClient

from app.api.routes.documents import get_document_embedding_service
from app.api.routes.embeddings import get_embedding_service
from app.core.config import Settings, get_settings
from app.main import create_app
from tests.conftest import apply_legacy_auth_and_db
from app.repositories.chunk_repository import JsonChunkRepository
from app.repositories.document_repository import JsonDocumentRepository
from app.repositories.embedding_repository import JsonEmbeddingRepository
from app.services.embedding_service import EmbeddingService


class _ApiFakeModel:
    def encode(
        self,
        texts: List[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> List[List[float]]:
        return [[0.02] * 384 for _ in texts]


@pytest.fixture()
def isolated_client(tmp_path: Path) -> Iterator[tuple[TestClient, Settings]]:
    test_settings = Settings(storage_dir=tmp_path / "storage")
    app = create_app()
    apply_legacy_auth_and_db(app, tmp_path)

    from fastapi import Depends
    from sqlalchemy.orm import Session
    from app.api.dependencies import get_current_user
    from app.db.models import UserModel
    from app.db.session import get_db_session
    from app.repositories.document_repository import SqlAlchemyDocumentRepository

    def _service_override(
        db: Session = Depends(get_db_session),
        current_user: UserModel = Depends(get_current_user),
    ) -> EmbeddingService:
        return EmbeddingService(
            settings=test_settings,
            document_repository=SqlAlchemyDocumentRepository(db, owner_id=current_user.id),
            chunk_repository=JsonChunkRepository(test_settings.chunks_dir),
            embedding_repository=JsonEmbeddingRepository(test_settings.embeddings_dir),
            model_loader=lambda n, d: _ApiFakeModel(),
        )

    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_document_embedding_service] = _service_override
    app.dependency_overrides[get_embedding_service] = _service_override
    with TestClient(app) as client:
        yield client, test_settings


def _prepare_chunked_document(client: TestClient) -> tuple[str, str]:
    up = client.post(
        "/api/documents/upload",
        files={"file": ("doc.txt", b"Alpha paragraph.\n\nBeta paragraph.", "text/plain")},
    )
    assert up.status_code == 201
    doc_id = up.json()["document"]["document_id"]
    assert client.post(f"/api/documents/{doc_id}/extract").status_code == 200
    chunk_resp = client.post(f"/api/documents/{doc_id}/chunk")
    assert chunk_resp.status_code == 200
    chunk_id = chunk_resp.json()["chunks"][0]["chunk_id"]
    return doc_id, chunk_id


def test_embed_document_retrieve_and_delete_cleanup(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, settings = isolated_client
    doc_id, chunk_id = _prepare_chunked_document(client)

    embed_resp = client.post(f"/api/documents/{doc_id}/embed")
    assert embed_resp.status_code == 200
    body = embed_resp.json()
    assert body["document_id"] == doc_id
    assert body["model_name"] == "BAAI/bge-small-en-v1.5"
    assert body["dimensions"] == 384
    assert body["embedding_status"] == "completed"
    assert body["total_chunks"] >= 1

    # Metadata-only by default (no vectors exposed)
    meta_resp = client.get(f"/api/documents/{doc_id}/embeddings")
    assert meta_resp.status_code == 200
    assert meta_resp.json()["include_vectors"] is False
    assert "vector" not in meta_resp.json()["embeddings"][0]

    # Full vectors when requested
    vec_resp = client.get(f"/api/documents/{doc_id}/embeddings?include_vectors=true")
    assert vec_resp.status_code == 200
    assert len(vec_resp.json()["embeddings"][0]["vector"]) == 384

    # Single chunk embedding lookup
    single_resp = client.get(f"/api/embeddings/{chunk_id}")
    assert single_resp.status_code == 200
    assert single_resp.json()["chunk_id"] == chunk_id
    assert len(single_resp.json()["vector"]) == 384

    # Document status updated to "embedded"
    assert client.get(f"/api/documents/{doc_id}").json()["processing_status"] == "embedded"

    # Delete document cleans up embedding file too
    assert client.delete(f"/api/documents/{doc_id}").status_code == 200
    assert not (settings.embeddings_dir / f"{doc_id}.json").exists()


def test_query_embedding_and_error_cases(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, _ = isolated_client

    q_resp = client.post("/api/embeddings/query", json={"query": "How does RAG work?"})
    assert q_resp.status_code == 200
    assert q_resp.json()["dimensions"] == 384
    assert len(q_resp.json()["vector"]) == 384

    # Empty query
    assert client.post("/api/embeddings/query", json={"query": "   "}).status_code == 400

    # Missing document / missing chunks / invalid IDs
    assert client.post(f"/api/documents/{uuid.uuid4()}/embed").status_code == 404
    assert client.post("/api/documents/not-a-uuid/embed").status_code == 400
    assert client.get(f"/api/embeddings/{uuid.uuid4()}").status_code == 404
    assert client.get("/api/embeddings/bad-id").status_code == 400

    # Uploaded but not chunked
    up = client.post(
        "/api/documents/upload",
        files={"file": ("raw.txt", b"Only uploaded", "text/plain")},
    )
    raw_id = up.json()["document"]["document_id"]
    no_chunks = client.post(f"/api/documents/{raw_id}/embed")
    assert no_chunks.status_code == 404
    assert no_chunks.json()["error"]["code"] == "CHUNKS_NOT_FOUND"
