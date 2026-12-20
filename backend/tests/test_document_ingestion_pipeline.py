"""Tests for automatic post-upload ingestion pipeline, retry recovery, locking, and isolation."""

from pathlib import Path
import threading
import time
from typing import Iterator, List

import fitz
from fastapi import Depends
from fastapi.testclient import TestClient
import pytest
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.api.routes.documents import (
    get_chunking_service,
    get_document_embedding_service,
    get_document_ingestion_service,
    get_extraction_service,
    get_vector_index_service,
)
from app.api.routes.retrieval import get_retrieval_service
from app.core.config import Settings, get_settings
from app.db.base import Base
from app.db.models import UserModel
from app.db.session import close_cached_engines, get_db_session, get_engine, get_session_factory
from app.main import create_app
from app.repositories.chunk_repository import JsonChunkRepository
from app.repositories.document_repository import SqlAlchemyDocumentRepository
from app.repositories.embedding_repository import JsonEmbeddingRepository
from app.repositories.extraction_repository import JsonExtractionRepository
from app.repositories.qdrant_repository import (
    QdrantVectorRepository,
    close_cached_qdrant_clients,
    get_cached_qdrant_client,
)
from app.services.chunking_service import ChunkingService
from app.services.document_ingestion_service import DocumentIngestionService
from app.services.embedding_service import EmbeddingService
from app.services.extraction_service import ExtractionService
from app.services.retrieval_service import RetrievalService
from app.services.vector_index_service import VectorIndexService


class _DeterministicModel:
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
            if "supervised" in low or "unsupervised" in low:
                out.append([0.95, 0.31] + [0.0] * 382)
            else:
                out.append([0.1, 0.99] + [0.0] * 382)
        return out


class _FlakyModel:
    def __init__(self) -> None:
        self.calls = 0

    def encode(self, texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("Simulated embedding model failure")
        return _DeterministicModel().encode(texts)


def _make_pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    return doc.tobytes()


@pytest.fixture()
def pipeline_env(tmp_path: Path) -> Iterator[tuple[TestClient, Settings, dict]]:
    db_file = tmp_path / "pipeline.db"
    db_url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    engine = get_engine(db_url)
    Base.metadata.create_all(bind=engine)
    factory = get_session_factory(db_url)

    test_settings = Settings(
        storage_dir=tmp_path / "storage",
        database_url=db_url,
        jwt_secret_key="x" * 64,
        auth_cookie_secure=False,
    )

    state = {"model": _DeterministicModel()}
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: test_settings

    def _override_db():
        sess = factory()
        try:
            yield sess
        finally:
            sess.close()

    def _qdrant_repo() -> QdrantVectorRepository:
        return QdrantVectorRepository(
            client=get_cached_qdrant_client(test_settings.resolved_qdrant_path),
            collection_name=test_settings.qdrant_collection_name,
            vector_size=test_settings.qdrant_vector_size,
            upsert_batch_size=test_settings.qdrant_upsert_batch_size,
        )

    def _ext_svc(
        db: Session = Depends(get_db_session),
        user: UserModel = Depends(get_current_user),
    ) -> ExtractionService:
        return ExtractionService(
            settings=test_settings,
            document_repository=SqlAlchemyDocumentRepository(db, owner_id=user.id),
            extraction_repository=JsonExtractionRepository(test_settings.extractions_dir),
        )

    def _chk_svc(
        db: Session = Depends(get_db_session),
        user: UserModel = Depends(get_current_user),
    ) -> ChunkingService:
        return ChunkingService(
            settings=test_settings,
            document_repository=SqlAlchemyDocumentRepository(db, owner_id=user.id),
            extraction_repository=JsonExtractionRepository(test_settings.extractions_dir),
            chunk_repository=JsonChunkRepository(test_settings.chunks_dir),
        )

    def _emb_svc(
        db: Session = Depends(get_db_session),
        user: UserModel = Depends(get_current_user),
    ) -> EmbeddingService:
        return EmbeddingService(
            settings=test_settings,
            document_repository=SqlAlchemyDocumentRepository(db, owner_id=user.id),
            chunk_repository=JsonChunkRepository(test_settings.chunks_dir),
            embedding_repository=JsonEmbeddingRepository(test_settings.embeddings_dir),
            model_loader=lambda n, d: state["model"],
        )

    def _idx_svc(
        db: Session = Depends(get_db_session),
        user: UserModel = Depends(get_current_user),
    ) -> VectorIndexService:
        return VectorIndexService(
            settings=test_settings,
            document_repository=SqlAlchemyDocumentRepository(db, owner_id=user.id),
            chunk_repository=JsonChunkRepository(test_settings.chunks_dir),
            embedding_repository=JsonEmbeddingRepository(test_settings.embeddings_dir),
            qdrant_repository=_qdrant_repo(),
        )

    def _ing_svc(
        db: Session = Depends(get_db_session),
        user: UserModel = Depends(get_current_user),
        ext: ExtractionService = Depends(_ext_svc),
        chk: ChunkingService = Depends(_chk_svc),
        emb: EmbeddingService = Depends(_emb_svc),
        idx: VectorIndexService = Depends(_idx_svc),
    ) -> DocumentIngestionService:
        return DocumentIngestionService(
            document_repository=SqlAlchemyDocumentRepository(db, owner_id=user.id),
            extraction_service=ext,
            chunking_service=chk,
            embedding_service=emb,
            vector_index_service=idx,
        )

    def _ret_svc(emb: EmbeddingService = Depends(_emb_svc)) -> RetrievalService:
        return RetrievalService(
            settings=test_settings,
            embedding_service=emb,
            qdrant_repository=_qdrant_repo(),
        )

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_extraction_service] = _ext_svc
    app.dependency_overrides[get_chunking_service] = _chk_svc
    app.dependency_overrides[get_document_embedding_service] = _emb_svc
    app.dependency_overrides[get_vector_index_service] = _idx_svc
    app.dependency_overrides[get_document_ingestion_service] = _ing_svc
    app.dependency_overrides[get_retrieval_service] = _ret_svc

    with TestClient(app) as client:
        yield client, test_settings, state

    close_cached_qdrant_clients(test_settings.resolved_qdrant_path)
    close_cached_engines()


def _register_and_login(client: TestClient, settings: Settings, email: str) -> str:
    reg = client.post(
        "/api/auth/register",
        json={"name": "Tester", "email": email, "password": "StrongPassword1"},
    )
    assert reg.status_code == 201
    login = client.post(
        "/api/auth/login",
        json={"email": email, "password": "StrongPassword1"},
    )
    assert login.status_code == 200
    csrf = client.cookies.get(settings.auth_csrf_cookie_name)
    assert csrf
    return csrf


def test_auto_process_pdf_indexes_and_enables_immediate_retrieval(
    pipeline_env: tuple[TestClient, Settings, dict],
) -> None:
    client, settings, _ = pipeline_env
    csrf = _register_and_login(client, settings, "user_a@example.com")
    pdf_bytes = _make_pdf_bytes(
        "Supervised learning uses labeled data, whereas unsupervised learning discovers patterns in unlabeled data."
    )

    up = client.post(
        "/api/documents/upload?auto_process=true",
        headers={"X-CSRF-Token": csrf},
        files={"file": ("ml_notes.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 201, up.text
    body = up.json()
    assert body["processing_error"] is None
    doc_id = body["document"]["document_id"]
    assert body["document"]["processing_status"] == "indexed"

    # Duplicate process attempt on already-indexed doc -> 409 Conflict
    dup = client.post(f"/api/documents/{doc_id}/process", headers={"X-CSRF-Token": csrf})
    assert dup.status_code == 409
    assert dup.json()["error"]["code"] == "DOCUMENT_ALREADY_INDEXED"

    # Immediate retrieval succeeds for owner
    ret = client.post(
        "/api/retrieval/search",
        headers={"X-CSRF-Token": csrf},
        json={"query": "What is the difference between supervised and unsupervised learning?"},
    )
    assert ret.status_code == 200
    assert ret.json()["total_results"] >= 1
    assert ret.json()["results"][0]["document_id"] == doc_id

    # Unsupported file rejected before processing
    bad = client.post(
        "/api/documents/upload?auto_process=true",
        headers={"X-CSRF-Token": csrf},
        files={"file": ("bad.xyz", b"hello", "application/octet-stream")},
    )
    assert bad.status_code == 400


def test_failure_status_persists_and_retry_resumes_from_failed_stage(
    pipeline_env: tuple[TestClient, Settings, dict],
) -> None:
    client, settings, state = pipeline_env
    csrf = _register_and_login(client, settings, "retry@example.com")
    state["model"] = _FlakyModel()

    pdf_bytes = _make_pdf_bytes("Supervised learning vs unsupervised learning overview.")
    up = client.post(
        "/api/documents/upload?auto_process=true",
        headers={"X-CSRF-Token": csrf},
        files={"file": ("retry.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 201
    up_body = up.json()
    doc_id = up_body["document"]["document_id"]
    assert up_body["document"]["processing_status"] == "embedding_failed"
    assert up_body["processing_error"] is not None

    # Extraction and chunk artifacts already exist from before failure
    assert (settings.extractions_dir / f"{doc_id}.json").exists()
    assert (settings.chunks_dir / f"{doc_id}.json").exists()

    # Retry via /process resumes from embed -> index (skips extract & chunk)
    retry = client.post(f"/api/documents/{doc_id}/process", headers={"X-CSRF-Token": csrf})
    assert retry.status_code == 200, retry.text
    retry_body = retry.json()
    assert retry_body["document"]["processing_status"] == "indexed"
    assert retry_body["stages_executed"] == ["embed", "index"]


def test_two_user_isolation_and_concurrent_processing_guard(
    pipeline_env: tuple[TestClient, Settings, dict],
) -> None:
    client, settings, _ = pipeline_env
    csrf_a = _register_and_login(client, settings, "owner_a@example.com")
    pdf_bytes = _make_pdf_bytes("Private supervised learning notes for user A.")

    up_a = client.post(
        "/api/documents/upload?auto_process=true",
        headers={"X-CSRF-Token": csrf_a},
        files={"file": ("private_a.pdf", pdf_bytes, "application/pdf")},
    )
    assert up_a.status_code == 201
    doc_a = up_a.json()["document"]["document_id"]

    # Switch session to User B
    client.post("/api/auth/logout", headers={"X-CSRF-Token": csrf_a})
    csrf_b = _register_and_login(client, settings, "user_b@example.com")

    # User B cannot process User A's document or retrieve its vectors
    proc_b = client.post(f"/api/documents/{doc_a}/process", headers={"X-CSRF-Token": csrf_b})
    assert proc_b.status_code == 404
    ret_b = client.post(
        "/api/retrieval/search",
        headers={"X-CSRF-Token": csrf_b},
        json={"query": "supervised learning"},
    )
    assert ret_b.status_code == 200
    assert ret_b.json()["total_results"] == 0

    # Concurrent lock check on DocumentIngestionService
    from app.services.document_ingestion_service import _get_document_lock

    lock = _get_document_lock(doc_a)
    assert lock.acquire(blocking=False)
    try:
        # While locked, another process request for doc_a returns 409 DOCUMENT_ALREADY_PROCESSING
        client.post("/api/auth/logout", headers={"X-CSRF-Token": csrf_b})
        login_a = client.post(
            "/api/auth/login",
            json={"email": "owner_a@example.com", "password": "StrongPassword1"},
        )
        csrf_a2 = client.cookies.get(settings.auth_csrf_cookie_name)
        race = client.post(f"/api/documents/{doc_a}/process", headers={"X-CSRF-Token": csrf_a2})
        assert race.status_code == 409
        assert race.json()["error"]["code"] == "DOCUMENT_ALREADY_PROCESSING"
    finally:
        lock.release()
