"""End-to-end Module 13 integration tests (Auth -> Upload -> Lifecycle -> Chat SSE -> Persistence -> Isolation -> Cleanup)."""

import json
from pathlib import Path
from typing import AsyncIterator, Iterator, List

import fitz
from fastapi import Depends
from fastapi.testclient import TestClient
import pytest
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.api.routes.documents import get_document_embedding_service
from app.api.routes.generation import get_generation_service
from app.api.routes.retrieval import get_retrieval_service
from app.core.config import Settings, get_settings
from app.db.base import Base
from app.db.models import UserModel
from app.db.session import close_cached_engines, get_db_session, get_engine, get_session_factory
from app.main import create_app
from app.repositories.chunk_repository import JsonChunkRepository
from app.repositories.document_repository import SqlAlchemyDocumentRepository
from app.repositories.embedding_repository import JsonEmbeddingRepository
from app.repositories.qdrant_repository import (
    QdrantVectorRepository,
    close_cached_qdrant_clients,
    get_cached_qdrant_client,
)
from app.llm.base import (
    BaseLLMProvider,
    LLMGenerationRequest,
    LLMGenerationResponse,
    LLMStreamChunk,
)
from app.services.embedding_service import EmbeddingService
from app.services.generation_service import GenerationService
from app.services.retrieval_service import RetrievalService


class _DeterministicEmbeddingModel:
    def encode(
        self,
        texts: List[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> List[List[float]]:
        return [[0.9, 0.1] + [0.0] * 382 for _ in texts]


class _FakeLLMProvider(BaseLLMProvider):
    provider_name = "gemini"

    def __init__(self, model_name: str = "gemini-3.5-flash-lite") -> None:
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    def validate_config(self) -> None:
        return None

    async def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        return LLMGenerationResponse(
            text="Supervised learning uses labeled data [Source 1].",
            provider=self.provider_name,
            model=self.model_name,
            usage={"promptTokenCount": 10, "candidatesTokenCount": 8, "totalTokenCount": 18},
        )

    async def generate_stream(self, request: LLMGenerationRequest) -> AsyncIterator[LLMStreamChunk]:
        yield LLMStreamChunk(text="Supervised learning ", done=False)
        yield LLMStreamChunk(text="uses labeled data [Source 1].", done=False)
        yield LLMStreamChunk(
            text="",
            done=True,
            finish_reason="STOP",
            usage={"totalTokenCount": 18},
        )


def _make_pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    return doc.tobytes()


def _parse_sse_events(body: str) -> List[tuple[str, dict]]:
    events: List[tuple[str, dict]] = []
    for frame in body.strip().split("\n\n"):
        if not frame.strip():
            continue
        event_name = "message"
        data_raw = None
        for line in frame.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_raw = line[5:].strip()
        if data_raw is not None:
            events.append((event_name, json.loads(data_raw)))
    return events


@pytest.fixture()
def integration_env(tmp_path: Path) -> Iterator[tuple[TestClient, TestClient, Settings]]:
    db_file = tmp_path / "m13_integration.db"
    db_url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    engine = get_engine(db_url)
    Base.metadata.create_all(bind=engine)
    get_session_factory(db_url)

    test_settings = Settings(
        storage_dir=tmp_path / "storage",
        database_url=db_url,
        jwt_secret_key="m13-secret-" + ("x" * 64),
        auth_cookie_secure=False,
        followup_rewriting_enabled_default=False,
    )

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: test_settings
    det_model = _DeterministicEmbeddingModel()

    def _override_doc_embedding(
        current_user: UserModel = Depends(get_current_user),
        session: Session = Depends(get_db_session),
    ) -> EmbeddingService:
        return EmbeddingService(
            settings=test_settings,
            document_repository=SqlAlchemyDocumentRepository(session, owner_id=current_user.id),
            chunk_repository=JsonChunkRepository(test_settings.chunks_dir),
            embedding_repository=JsonEmbeddingRepository(test_settings.embeddings_dir),
            model_loader=lambda _n, _d: det_model,
        )

    def _override_retrieval(
        current_user: UserModel = Depends(get_current_user),
        embedding_service: EmbeddingService = Depends(_override_doc_embedding),
    ) -> RetrievalService:
        qdrant_repo = QdrantVectorRepository(
            client=get_cached_qdrant_client(test_settings.resolved_qdrant_path),
            collection_name=test_settings.qdrant_collection_name,
            vector_size=test_settings.qdrant_vector_size,
            upsert_batch_size=test_settings.qdrant_upsert_batch_size,
        )
        return RetrievalService(
            settings=test_settings,
            embedding_service=embedding_service,
            qdrant_repository=qdrant_repo,
        )

    def _override_generation(
        retrieval_service: RetrievalService = Depends(_override_retrieval),
    ) -> GenerationService:
        return GenerationService(
            settings=test_settings,
            retrieval_service=retrieval_service,
            provider_factory=lambda _s, _p: _FakeLLMProvider(),
        )

    app.dependency_overrides[get_document_embedding_service] = _override_doc_embedding
    app.dependency_overrides[get_retrieval_service] = _override_retrieval
    app.dependency_overrides[get_generation_service] = _override_generation

    try:
        with TestClient(app) as client_a, TestClient(app) as client_b:
            yield client_a, client_b, test_settings
    finally:
        app.dependency_overrides.clear()
        close_cached_qdrant_clients()
        close_cached_engines()


def test_full_module13_e2e_lifecycle_and_isolation(
    integration_env: tuple[TestClient, TestClient, Settings],
) -> None:
    client_a, client_b, test_settings = integration_env

    # Unauthenticated access is blocked
    assert client_a.get("/api/auth/me").status_code == 401
    assert client_a.get("/api/documents").status_code == 401

    # Register and log in User A
    reg_a = client_a.post(
        "/api/auth/register",
        json={"name": "Alice", "email": "alice@example.com", "password": "Password1"},
    )
    assert reg_a.status_code == 201
    login_a = client_a.post(
        "/api/auth/login",
        json={"email": "alice@example.com", "password": "Password1"},
    )
    assert login_a.status_code == 200
    csrf_a = client_a.cookies.get(test_settings.auth_csrf_cookie_name)
    assert csrf_a
    headers_a = {"X-CSRF-Token": csrf_a}

    # CSRF protection blocks mutating request without X-CSRF-Token
    csrf_fail = client_a.post("/api/conversations", json={"title": "No CSRF"})
    assert csrf_fail.status_code == 403

    # Register and log in User B
    assert (
        client_b.post(
            "/api/auth/register",
            json={"name": "Bob", "email": "bob@example.com", "password": "Password2"},
        ).status_code
        == 201
    )
    assert (
        client_b.post(
            "/api/auth/login",
            json={"email": "bob@example.com", "password": "Password2"},
        ).status_code
        == 200
    )
    headers_b = {"X-CSRF-Token": client_b.cookies.get(test_settings.auth_csrf_cookie_name)}

    # User A uploads & auto-processes a PDF
    pdf_bytes = _make_pdf_bytes(
        "Supervised learning trains models using labeled input-output pairs."
    )
    upload_resp = client_a.post(
        "/api/documents/upload?auto_process=true",
        files={"file": ("ml_notes.pdf", pdf_bytes, "application/pdf")},
        headers=headers_a,
    )
    assert upload_resp.status_code == 201
    doc = upload_resp.json()["document"]
    doc_id = doc["document_id"]
    assert doc["processing_status"] == "indexed"

    # Document appears in User A's list and details, and file streams inline
    list_a = client_a.get("/api/documents")
    assert list_a.status_code == 200
    assert [d["document_id"] for d in list_a.json()["documents"]] == [doc_id]
    assert client_a.get(f"/api/documents/{doc_id}/file").status_code == 200

    # User A creates conversation and streams grounded answer with citations
    convo_resp = client_a.post(
        "/api/conversations",
        json={"title": "ML Study"},
        headers=headers_a,
    )
    assert convo_resp.status_code == 201
    convo_id = convo_resp.json()["conversation_id"]

    stream_resp = client_a.post(
        f"/api/conversations/{convo_id}/messages/stream",
        json={"question": "What is supervised learning?"},
        headers=headers_a,
    )
    assert stream_resp.status_code == 200
    events = _parse_sse_events(stream_resp.text)
    event_names = [name for name, _ in events]
    assert event_names[0] == "status", events
    assert "start" in event_names, events
    assert "chunk" in event_names
    assert event_names[-1] == "complete"
    complete_payload = events[-1][1]
    assert len(complete_payload["assistant_message"]["sources"]) >= 1

    # Simulated browser refresh: session & conversation history persist
    assert client_a.get("/api/auth/me").status_code == 200
    convo_detail = client_a.get(f"/api/conversations/{convo_id}")
    assert convo_detail.status_code == 200
    assert len(convo_detail.json()["messages"]) == 2

    # User B cannot access User A's document or conversation
    assert client_b.get("/api/documents").json()["documents"] == []
    assert client_b.get(f"/api/documents/{doc_id}").status_code == 404
    assert client_b.get(f"/api/documents/{doc_id}/file").status_code == 404
    assert client_b.delete(f"/api/documents/{doc_id}", headers=headers_b).status_code == 404
    assert client_b.get(f"/api/conversations/{convo_id}").status_code == 404
    assert (
        client_b.delete(f"/api/conversations/{convo_id}", headers=headers_b).status_code
        == 404
    )

    # User A deletes conversation (204) and document (200), verifying cleanup
    assert (
        client_a.delete(f"/api/conversations/{convo_id}", headers=headers_a).status_code
        == 204
    )
    assert client_a.get(f"/api/conversations/{convo_id}").status_code == 404

    del_doc = client_a.delete(f"/api/documents/{doc_id}", headers=headers_a)
    assert del_doc.status_code == 200
    assert client_a.get(f"/api/documents/{doc_id}").status_code == 404

    # Logout clears session cookies
    assert client_a.post("/api/auth/logout", headers=headers_a).status_code == 200
    assert client_a.get("/api/auth/me").status_code == 401
