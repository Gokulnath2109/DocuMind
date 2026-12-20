"""Regression tests for end-to-end backend upload cancellation, cleanup, and isolation."""

from pathlib import Path
import threading
from typing import Iterator, List

import fitz
from fastapi import Depends
from fastapi.testclient import TestClient
import pytest
from qdrant_client.models import FieldCondition, Filter, MatchValue
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.api.routes.documents import get_document_embedding_service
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
from app.services.embedding_service import EmbeddingService
from app.services.upload_cancellation import bind_document, register_upload, request_cancel


class _DeterministicModel:
    def encode(
        self,
        texts: List[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> List[List[float]]:
        return [[0.8, 0.2] + [0.0] * 382 for _ in texts]


def _make_pdf_bytes(text: str, pages: int = 1) -> bytes:
    doc = fitz.open()
    for i in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"{text} Page {i + 1}.")
    return doc.tobytes()


def _qdrant_count_for_doc(settings: Settings, document_id: str) -> int:
    client = get_cached_qdrant_client(settings.resolved_qdrant_path)
    if not client.collection_exists(settings.qdrant_collection_name):
        return 0
    res = client.count(
        collection_name=settings.qdrant_collection_name,
        count_filter=Filter(
            must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
        ),
        exact=True,
    )
    return int(res.count)


@pytest.fixture()
def cancel_env(tmp_path: Path) -> Iterator[tuple[TestClient, TestClient, Settings, dict]]:
    db_file = tmp_path / "cancel_test.db"
    db_url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    engine = get_engine(db_url)
    Base.metadata.create_all(bind=engine)
    get_session_factory(db_url)

    test_settings = Settings(
        storage_dir=tmp_path / "storage",
        database_url=db_url,
        jwt_secret_key="cancel-secret-" + ("x" * 64),
        auth_cookie_secure=False,
        embedding_batch_size=1,
    )

    state = {"model": _DeterministicModel()}
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: test_settings

    def _override_emb(
        current_user: UserModel = Depends(get_current_user),
        session: Session = Depends(get_db_session),
    ) -> EmbeddingService:
        return EmbeddingService(
            settings=test_settings,
            document_repository=SqlAlchemyDocumentRepository(session, owner_id=current_user.id),
            chunk_repository=JsonChunkRepository(test_settings.chunks_dir),
            embedding_repository=JsonEmbeddingRepository(test_settings.embeddings_dir),
            model_loader=lambda _n, _d: state["model"],
        )

    app.dependency_overrides[get_document_embedding_service] = _override_emb

    try:
        with TestClient(app) as client_a, TestClient(app) as client_b:
            for client, name, email in [
                (client_a, "Alice", "alice@example.com"),
                (client_b, "Bob", "bob@example.com"),
            ]:
                assert (
                    client.post(
                        "/api/auth/register",
                        json={"name": name, "email": email, "password": "Password1"},
                    ).status_code
                    == 201
                )
                assert (
                    client.post(
                        "/api/auth/login",
                        json={"email": email, "password": "Password1"},
                    ).status_code
                    == 200
                )
            yield client_a, client_b, test_settings, state
    finally:
        app.dependency_overrides.clear()
        close_cached_qdrant_clients()
        close_cached_engines()


def test_cancel_before_persistence_and_after_indexing_and_isolation(
    cancel_env: tuple[TestClient, TestClient, Settings, dict],
) -> None:
    client_a, client_b, settings, _ = cancel_env
    headers_a = {"X-CSRF-Token": client_a.cookies.get(settings.auth_csrf_cookie_name)}
    headers_b = {"X-CSRF-Token": client_b.cookies.get(settings.auth_csrf_cookie_name)}

    # 1. Existing indexed document for User A must remain untouched by later cancellations
    existing_resp = client_a.post(
        "/api/documents/upload?auto_process=true&client_upload_id=existing-1",
        files={"file": ("existing.pdf", _make_pdf_bytes("Existing document content."), "application/pdf")},
        headers=headers_a,
    )
    assert existing_resp.status_code == 201
    existing_id = existing_resp.json()["document"]["document_id"]
    assert existing_resp.json()["document"]["processing_status"] == "indexed"
    assert _qdrant_count_for_doc(settings, existing_id) >= 1

    # 2. Cancelling after indexing completes reports already_indexed and preserves document
    late_cancel = client_a.post(
        "/api/documents/upload/existing-1/cancel",
        headers=headers_a,
    )
    assert late_cancel.status_code == 200
    assert late_cancel.json()["status"] == "already_indexed"
    assert late_cancel.json()["cancelled"] is False
    assert client_a.get(f"/api/documents/{existing_id}").status_code == 200

    # 3. Cancellation arriving before /upload is processed prevents persistence
    pre_cancel = client_a.post(
        "/api/documents/upload/pre-cancelled-id/cancel",
        headers=headers_a,
    )
    assert pre_cancel.status_code == 200
    assert pre_cancel.json()["status"] == "cancelled_before_persistence"
    assert pre_cancel.json()["cancelled"] is True

    aborted_upload = client_a.post(
        "/api/documents/upload?auto_process=true&client_upload_id=pre-cancelled-id",
        files={"file": ("aborted.pdf", _make_pdf_bytes("Should not persist."), "application/pdf")},
        headers=headers_a,
    )
    assert aborted_upload.status_code == 409
    assert aborted_upload.json()["error"]["code"] == "UPLOAD_CANCELLED"
    assert [d["document_id"] for d in client_a.get("/api/documents").json()["documents"]] == [
        existing_id
    ]

    # 4. User B cannot cancel User A's active upload_id
    user_a_id = client_a.get("/api/auth/me").json()["id"]
    register_upload(user_a_id, "user-a-only")
    b_cancel = client_b.post(
        "/api/documents/upload/user-a-only/cancel",
        headers=headers_b,
    )
    assert b_cancel.status_code == 200
    # User A's token is still uncancelled
    upload_a = client_a.post(
        "/api/documents/upload?auto_process=true&client_upload_id=user-a-only",
        files={"file": ("a_only.pdf", _make_pdf_bytes("User A valid PDF."), "application/pdf")},
        headers=headers_a,
    )
    assert upload_a.status_code == 201
    assert upload_a.json()["document"]["processing_status"] == "indexed"


def test_cancel_during_embedding_stops_batches_and_cleans_up(
    cancel_env: tuple[TestClient, TestClient, Settings, dict],
) -> None:
    client_a, _, settings, state = cancel_env
    headers_a = {"X-CSRF-Token": client_a.cookies.get(settings.auth_csrf_cookie_name)}

    entered_first_batch = threading.Event()
    allow_first_batch_return = threading.Event()

    class _CancellingOnFirstBatchModel:
        def encode(self, texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False):
            entered_first_batch.set()
            allow_first_batch_return.wait(timeout=5.0)
            return [[0.5, 0.5] + [0.0] * 382 for _ in texts]

    state["model"] = _CancellingOnFirstBatchModel()
    upload_result_holder = {}

    def _run_upload() -> None:
        resp = client_a.post(
            "/api/documents/upload?auto_process=true&client_upload_id=mid-embed-id",
            files={
                "file": (
                    "multi_page.pdf",
                    _make_pdf_bytes("Long multi-page document content.", pages=4),
                    "application/pdf",
                )
            },
            headers=headers_a,
        )
        upload_result_holder["status"] = resp.status_code
        upload_result_holder["body"] = resp.json()

    worker = threading.Thread(target=_run_upload)
    worker.start()

    assert entered_first_batch.wait(timeout=5.0)
    # Trigger cancellation while embedding is active, then let the first batch finish
    cancel_holder = {}

    def _run_cancel() -> None:
        resp = client_a.post(
            "/api/documents/upload/mid-embed-id/cancel",
            headers=headers_a,
        )
        cancel_holder["status"] = resp.status_code
        cancel_holder["body"] = resp.json()

    canceller = threading.Thread(target=_run_cancel)
    canceller.start()
    allow_first_batch_return.set()

    worker.join(timeout=10.0)
    canceller.join(timeout=10.0)

    assert upload_result_holder["status"] == 409
    assert upload_result_holder["body"]["error"]["code"] == "UPLOAD_CANCELLED"
    assert cancel_holder["status"] == 200
    assert cancel_holder["body"]["cancelled"] is True
    cancelled_doc_id = cancel_holder["body"]["document_id"]
    assert cancelled_doc_id

    # No incomplete document, file, embedding, or Qdrant vectors remain
    assert client_a.get("/api/documents").json()["documents"] == []
    assert client_a.get(f"/api/documents/{cancelled_doc_id}").status_code == 404
    assert _qdrant_count_for_doc(settings, cancelled_doc_id) == 0
    assert not (settings.embeddings_dir / f"{cancelled_doc_id}.json").exists()

    # Subsequent upload with normal model succeeds cleanly
    state["model"] = _DeterministicModel()
    next_upload = client_a.post(
        "/api/documents/upload?auto_process=true&client_upload_id=after-cancel",
        files={"file": ("clean.pdf", _make_pdf_bytes("Clean follow-up upload."), "application/pdf")},
        headers=headers_a,
    )
    assert next_upload.status_code == 201
    assert next_upload.json()["document"]["processing_status"] == "indexed"


def test_cancel_during_qdrant_insertion_rolls_back_vectors_and_record(
    cancel_env: tuple[TestClient, TestClient, Settings, dict],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client_a, _, settings, _ = cancel_env
    headers_a = {"X-CSRF-Token": client_a.cookies.get(settings.auth_csrf_cookie_name)}
    user_a_id = client_a.get("/api/auth/me").json()["id"]

    orig_upsert = QdrantVectorRepository.upsert_document_points
    captured_doc_id = {}

    def _upsert_then_cancel(self, document_id, points):
        res = orig_upsert(self, document_id, points)
        captured_doc_id["id"] = document_id
        # Simulate cancel arriving right after Qdrant upsert, before status becomes indexed
        request_cancel(user_a_id, "qdrant-race-id", wait_seconds=0)
        return res

    monkeypatch.setattr(QdrantVectorRepository, "upsert_document_points", _upsert_then_cancel)

    resp = client_a.post(
        "/api/documents/upload?auto_process=true&client_upload_id=qdrant-race-id",
        files={"file": ("race.pdf", _make_pdf_bytes("Qdrant race test."), "application/pdf")},
        headers=headers_a,
    )
    assert resp.status_code == 409
    assert resp.json()["error"]["code"] == "UPLOAD_CANCELLED"
    doc_id = captured_doc_id["id"]
    assert _qdrant_count_for_doc(settings, doc_id) == 0
    assert client_a.get(f"/api/documents/{doc_id}").status_code == 404
    assert client_a.get("/api/documents").json()["documents"] == []
