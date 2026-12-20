"""Tests for serialized CPU embedding inference, serialized Qdrant Local ops, and retry safety."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import time
from typing import Iterator, List

import fitz
from fastapi import Depends
from fastapi.testclient import TestClient
import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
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
from app.repositories.document_repository import JsonDocumentRepository, SqlAlchemyDocumentRepository
from app.repositories.embedding_repository import JsonEmbeddingRepository
from app.repositories.extraction_repository import JsonExtractionRepository
from app.repositories.qdrant_repository import (
    QdrantVectorRepository,
    close_cached_qdrant_clients,
    get_cached_qdrant_client,
    point_id_for_chunk,
)
from app.schemas.chunk import ChunkRecord, ChunkingResult
from app.schemas.document import DocumentMetadata
from app.schemas.retrieval import RetrievalSearchRequest
from app.services.chunking_service import ChunkingService
from app.services.document_ingestion_service import DocumentIngestionService
from app.services.embedding_service import EmbeddingService
from app.services.extraction_service import ExtractionService
from app.services.retrieval_service import RetrievalService
from app.services.vector_index_service import VectorIndexService


class _ConcurrencyTrackingModel:
    def __init__(self, delay_s: float = 0.05, fail_on_text: str | None = None) -> None:
        self._delay_s = delay_s
        self._fail_on_text = fail_on_text
        self._counter_lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def encode(
        self,
        texts: List[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> List[List[float]]:
        with self._counter_lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(self._delay_s)
            if self._fail_on_text and any(self._fail_on_text in t for t in texts):
                raise RuntimeError("Simulated encode failure")
            return [[0.5] + [0.0] * 383 for _ in texts]
        finally:
            with self._counter_lock:
                self.active -= 1


def _seed_doc_and_chunks(
    settings: Settings,
    doc_repo: JsonDocumentRepository,
    chunk_repo: JsonChunkRepository,
    doc_id: str,
    text: str,
) -> None:
    from datetime import datetime, timezone

    from app.schemas.chunk import ChunkingConfig

    now = datetime.now(timezone.utc)
    doc_repo.create(
        DocumentMetadata(
            document_id=doc_id,
            owner_id="user-1",
            original_filename=f"{doc_id}.pdf",
            stored_filename=f"{doc_id}.pdf",
            file_extension=".pdf",
            mime_type="application/pdf",
            file_size=100,
            storage_path=str(settings.documents_dir / f"{doc_id}.pdf"),
            upload_timestamp=now,
            processing_status="chunked",
        )
    )
    chunk_repo.save(
        ChunkingResult(
            document_id=doc_id,
            filename=f"{doc_id}.pdf",
            file_type="pdf",
            chunked_at=now,
            config=ChunkingConfig(chunk_size=350, chunk_overlap=50),
            total_chunks=2,
            chunks=[
                ChunkRecord(
                    chunk_id=f"{doc_id}-c1",
                    document_id=doc_id,
                    chunk_index=1,
                    content=f"{text} chunk one",
                    token_count=4,
                    content_type="text",
                    source_metadata={"type": "pdf", "page_number": 1},
                    created_at=now,
                ),
                ChunkRecord(
                    chunk_id=f"{doc_id}-c2",
                    document_id=doc_id,
                    chunk_index=2,
                    content=f"{text} chunk two",
                    token_count=4,
                    content_type="text",
                    source_metadata={"type": "pdf", "page_number": 2},
                    created_at=now,
                ),
            ],
        )
    )


def test_concurrent_embedding_inference_is_serialized_and_lock_released_on_failure(
    tmp_path: Path,
) -> None:
    settings = Settings(storage_dir=tmp_path / "storage", embedding_batch_size=1)
    doc_repo = JsonDocumentRepository(settings.metadata_file)
    chunk_repo = JsonChunkRepository(settings.chunks_dir)
    emb_repo = JsonEmbeddingRepository(settings.embeddings_dir)

    d1 = "11111111-1111-4111-8111-111111111111"
    d2 = "22222222-2222-4222-8222-222222222222"
    _seed_doc_and_chunks(settings, doc_repo, chunk_repo, d1, "alpha")
    _seed_doc_and_chunks(settings, doc_repo, chunk_repo, d2, "FAIL_ME")

    tracker = _ConcurrencyTrackingModel(delay_s=0.05, fail_on_text="FAIL_ME")
    svc = EmbeddingService(
        settings=settings,
        document_repository=doc_repo,
        chunk_repository=chunk_repo,
        embedding_repository=emb_repo,
        model_loader=lambda n, d: tracker,
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(svc.embed_document, d1)
        f2 = pool.submit(svc.embed_document, d2)
        res1 = f1.result()
        with pytest.raises(Exception):
            f2.result()

    assert res1.total_chunks == 2
    assert tracker.max_active == 1

    # Lock must have been released after d2 failed so subsequent query embedding succeeds
    q = svc.embed_query("alpha")
    assert q.dimensions == 384


def test_concurrent_qdrant_writes_and_simultaneous_retrieval_are_serialized(
    tmp_path: Path,
) -> None:
    settings = Settings(storage_dir=tmp_path / "storage", qdrant_upsert_batch_size=1)
    client = get_cached_qdrant_client(settings.resolved_qdrant_path)
    repo = QdrantVectorRepository(
        client=client,
        collection_name=settings.qdrant_collection_name,
        vector_size=384,
        upsert_batch_size=1,
    )
    repo.ensure_collection()

    # Spy on client.upsert concurrency
    orig_upsert = client.upsert
    lock_check = threading.Lock()
    state = {"active": 0, "max_active": 0}

    def _wrapped_upsert(*args, **kwargs):
        with lock_check:
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
        try:
            time.sleep(0.02)
            return orig_upsert(*args, **kwargs)
        finally:
            with lock_check:
                state["active"] -= 1

    client.upsert = _wrapped_upsert  # type: ignore[method-assign]

    d1 = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    d2 = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    pts1 = [
        PointStruct(
            id=point_id_for_chunk(f"{d1}-{i}"),
            vector=[0.9, 0.1] + [0.0] * 382,
            payload={
                "owner_id": "owner-a",
                "document_id": d1,
                "chunk_id": f"{d1}-{i}",
                "chunk_index": i,
                "content": f"Supervised learning {i}",
                "content_type": "text",
                "source_metadata": {"type": "pdf", "page_number": i},
            },
        )
        for i in range(1, 5)
    ]
    pts2 = [
        PointStruct(
            id=point_id_for_chunk(f"{d2}-{i}"),
            vector=[0.8, 0.2] + [0.0] * 382,
            payload={
                "owner_id": "owner-b",
                "document_id": d2,
                "chunk_id": f"{d2}-{i}",
                "chunk_index": i,
                "content": f"Python decorators {i}",
                "content_type": "text",
                "source_metadata": {"type": "pdf", "page_number": i},
            },
        )
        for i in range(1, 5)
    ]

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            fw1 = pool.submit(repo.upsert_document_points, d1, pts1)
            fw2 = pool.submit(repo.upsert_document_points, d2, pts2)
            fr1 = pool.submit(
                repo.search_points, [0.9, 0.1] + [0.0] * 382, 5, None, None, "owner-a"
            )
            fr2 = pool.submit(
                repo.scroll_keyword_candidates, ["Supervised"], 5, None, "owner-a"
            )
            c1, _ = fw1.result()
            c2, _ = fw2.result()
            sr = fr1.result()
            kr = fr2.result()

        assert c1 == 4 and c2 == 4
        assert state["max_active"] == 1
        assert len(repo.get_document_points(d1)) == 4
        assert len(repo.get_document_points(d2)) == 4
        assert all(r.document_id == d1 for r in sr)
        assert all(r.document_id == d1 for r in kr)
    finally:
        close_cached_qdrant_clients(settings.resolved_qdrant_path)


def test_retry_after_qdrant_failure_preserves_status_and_prevents_duplicates(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "retry_qdrant.db"
    db_url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    engine = get_engine(db_url)
    Base.metadata.create_all(bind=engine)
    factory = get_session_factory(db_url)

    settings = Settings(
        storage_dir=tmp_path / "storage",
        database_url=db_url,
        jwt_secret_key="z" * 64,
        auth_cookie_secure=False,
    )
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings

    fail_once = {"flag": True}

    def _override_db():
        sess = factory()
        try:
            yield sess
        finally:
            sess.close()

    def _qdrant_repo() -> QdrantVectorRepository:
        client = get_cached_qdrant_client(settings.resolved_qdrant_path)
        repo = QdrantVectorRepository(
            client=client,
            collection_name=settings.qdrant_collection_name,
            vector_size=384,
        )
        orig = repo._upsert_document_points_locked

        def _flaky_upsert(doc_id, points):
            if fail_once["flag"]:
                fail_once["flag"] = False
                raise RuntimeError("Simulated Qdrant write error")
            return orig(doc_id, points)

        repo._upsert_document_points_locked = _flaky_upsert  # type: ignore[method-assign]
        return repo

    def _ext(db: Session = Depends(get_db_session), u: UserModel = Depends(get_current_user)):
        return ExtractionService(
            settings=settings,
            document_repository=SqlAlchemyDocumentRepository(db, owner_id=u.id),
            extraction_repository=JsonExtractionRepository(settings.extractions_dir),
        )

    def _chk(db: Session = Depends(get_db_session), u: UserModel = Depends(get_current_user)):
        return ChunkingService(
            settings=settings,
            document_repository=SqlAlchemyDocumentRepository(db, owner_id=u.id),
            extraction_repository=JsonExtractionRepository(settings.extractions_dir),
            chunk_repository=JsonChunkRepository(settings.chunks_dir),
        )

    def _emb(db: Session = Depends(get_db_session), u: UserModel = Depends(get_current_user)):
        return EmbeddingService(
            settings=settings,
            document_repository=SqlAlchemyDocumentRepository(db, owner_id=u.id),
            chunk_repository=JsonChunkRepository(settings.chunks_dir),
            embedding_repository=JsonEmbeddingRepository(settings.embeddings_dir),
            model_loader=lambda n, d: _ConcurrencyTrackingModel(delay_s=0.01),
        )

    def _idx(db: Session = Depends(get_db_session), u: UserModel = Depends(get_current_user)):
        return VectorIndexService(
            settings=settings,
            document_repository=SqlAlchemyDocumentRepository(db, owner_id=u.id),
            chunk_repository=JsonChunkRepository(settings.chunks_dir),
            embedding_repository=JsonEmbeddingRepository(settings.embeddings_dir),
            qdrant_repository=_qdrant_repo(),
        )

    def _ing(
        db: Session = Depends(get_db_session),
        u: UserModel = Depends(get_current_user),
        ext: ExtractionService = Depends(_ext),
        chk: ChunkingService = Depends(_chk),
        emb: EmbeddingService = Depends(_emb),
        idx: VectorIndexService = Depends(_idx),
    ):
        return DocumentIngestionService(
            document_repository=SqlAlchemyDocumentRepository(db, owner_id=u.id),
            extraction_service=ext,
            chunking_service=chk,
            embedding_service=emb,
            vector_index_service=idx,
        )

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_extraction_service] = _ext
    app.dependency_overrides[get_chunking_service] = _chk
    app.dependency_overrides[get_document_embedding_service] = _emb
    app.dependency_overrides[get_vector_index_service] = _idx
    app.dependency_overrides[get_document_ingestion_service] = _ing

    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "Retry indexing test content.")
    pdf_bytes = doc.tobytes()

    try:
        with TestClient(app) as tc:
            tc.post(
                "/api/auth/register",
                json={"name": "Retry", "email": "retry_q@example.com", "password": "StrongPassword1"},
            )
            tc.post(
                "/api/auth/login",
                json={"email": "retry_q@example.com", "password": "StrongPassword1"},
            )
            csrf = tc.cookies.get(settings.auth_csrf_cookie_name)

            up = tc.post(
                "/api/documents/upload?auto_process=true",
                headers={"X-CSRF-Token": csrf},
                files={"file": ("retry_q.pdf", pdf_bytes, "application/pdf")},
            )
            assert up.status_code == 201
            doc_id = up.json()["document"]["document_id"]
            assert up.json()["document"]["processing_status"] == "indexing_failed"

            retry = tc.post(f"/api/documents/{doc_id}/process", headers={"X-CSRF-Token": csrf})
            assert retry.status_code == 200
            assert retry.json()["document"]["processing_status"] == "indexed"
            assert retry.json()["stages_executed"] == ["index"]

            # Second retry blocked with 409 -> no duplicate Qdrant points
            dup = tc.post(f"/api/documents/{doc_id}/process", headers={"X-CSRF-Token": csrf})
            assert dup.status_code == 409
            idx_status = tc.get(f"/api/documents/{doc_id}/index")
            assert idx_status.status_code == 200
            assert idx_status.json()["point_count"] == 1
    finally:
        close_cached_qdrant_clients(settings.resolved_qdrant_path)
        close_cached_engines()
