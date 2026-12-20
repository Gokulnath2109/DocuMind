"""Module 14 reproducible performance benchmark tests (mocked infrastructure)."""

import asyncio
from pathlib import Path
import time
from typing import AsyncIterator, List

import fitz
from fastapi import Depends
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.api.routes.documents import get_document_embedding_service
from app.api.routes.generation import get_generation_service
from app.api.routes.retrieval import get_retrieval_service
from app.core.config import Settings, get_settings
from app.db.base import Base
from app.db.models import UserModel
from app.db.session import close_cached_engines, get_db_session, get_engine, get_session_factory
from app.evaluation.performance_benchmark import (
    build_benchmark_report,
    measure_async_operation,
    measure_sync_operation,
    summarize_latencies,
)
from app.llm.base import BaseLLMProvider, LLMGenerationRequest, LLMGenerationResponse, LLMStreamChunk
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
from app.services.generation_service import GenerationService
from app.services.retrieval_service import RetrievalService


class _FastDeterministicModel:
    def encode(self, texts: List[str], batch_size: int = 32, normalize_embeddings: bool = True, show_progress_bar: bool = False):
        return [[0.9, 0.1] + [0.0] * 382 for _ in texts]


class _FastMockLLM(BaseLLMProvider):
    provider_name = "gemini"

    @property
    def model_name(self) -> str:
        return "mock-perf-llm"

    def validate_config(self) -> None:
        return None

    async def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        return LLMGenerationResponse(text="Grounded answer [Source 1].", provider="gemini", model="mock-perf-llm")

    async def generate_stream(self, request: LLMGenerationRequest) -> AsyncIterator[LLMStreamChunk]:
        yield LLMStreamChunk(text="First ", done=False)
        yield LLMStreamChunk(text="token [Source 1].", done=False)
        yield LLMStreamChunk(text="", done=True, finish_reason="STOP")


def _pdf_bytes() -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Supervised learning uses labeled data for prediction tasks.")
    return doc.tobytes()


def test_latency_percentile_and_failure_tracking() -> None:
    summary = summarize_latencies("sample_op", [10.0, 20.0, 30.0, 40.0, 100.0], failures=1, timeouts=1)
    assert summary.count == 5
    assert summary.median_ms == 30.0
    assert summary.p95_ms >= 88.0
    assert summary.failures == 1
    assert summary.timeouts == 1

    async def _timeout_coro() -> None:
        await asyncio.sleep(0.05)

    timeout_res = asyncio.run(
        measure_async_operation("timeout_op", _timeout_coro, iterations=1, timeout_seconds=0.005)
    )
    assert timeout_res.timeouts == 1
    assert timeout_res.failures == 1


def test_end_to_end_pipeline_performance_benchmarks(tmp_path: Path) -> None:
    db_file = tmp_path / "perf.db"
    db_url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    engine = get_engine(db_url)
    Base.metadata.create_all(bind=engine)
    get_session_factory(db_url)

    test_settings = Settings(
        storage_dir=tmp_path / "storage",
        database_url=db_url,
        jwt_secret_key="perf-secret-" + ("x" * 64),
        auth_cookie_secure=False,
        followup_rewriting_enabled_default=False,
    )
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: test_settings
    det_model = _FastDeterministicModel()

    def _emb_svc(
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

    def _ret_svc(embedding_service: EmbeddingService = Depends(_emb_svc)) -> RetrievalService:
        return RetrievalService(
            settings=test_settings,
            embedding_service=embedding_service,
            qdrant_repository=QdrantVectorRepository(
                client=get_cached_qdrant_client(test_settings.resolved_qdrant_path),
                collection_name=test_settings.qdrant_collection_name,
                vector_size=test_settings.qdrant_vector_size,
                upsert_batch_size=test_settings.qdrant_upsert_batch_size,
            ),
        )

    def _gen_svc(retrieval_service: RetrievalService = Depends(_ret_svc)) -> GenerationService:
        return GenerationService(
            settings=test_settings,
            retrieval_service=retrieval_service,
            provider_factory=lambda _s, _p: _FastMockLLM(),
        )

    app.dependency_overrides[get_document_embedding_service] = _emb_svc
    app.dependency_overrides[get_retrieval_service] = _ret_svc
    app.dependency_overrides[get_generation_service] = _gen_svc

    try:
        with TestClient(app) as client:
            client.post("/api/auth/register", json={"name": "Perf", "email": "perf@example.com", "password": "Password1"})
            client.post("/api/auth/login", json={"email": "perf@example.com", "password": "Password1"})
            headers = {"X-CSRF-Token": client.cookies.get(test_settings.auth_csrf_cookie_name)}
            pdf = _pdf_bytes()

            upload_only = measure_sync_operation(
                "document_upload_only",
                lambda: client.post(
                    "/api/documents/upload?auto_process=false",
                    files={"file": ("u.pdf", pdf, "application/pdf")},
                    headers=headers,
                ),
                iterations=3,
            )
            ingest_full = measure_sync_operation(
                "document_ingestion_and_indexing",
                lambda: client.post(
                    "/api/documents/upload?auto_process=true",
                    files={"file": ("full.pdf", pdf, "application/pdf")},
                    headers=headers,
                ),
                iterations=3,
            )
            retrieval_m = measure_sync_operation(
                "retrieval_search",
                lambda: client.post(
                    "/api/retrieval/search",
                    json={"query": "What is supervised learning?", "top_k": 5},
                    headers=headers,
                ),
                iterations=5,
            )

            convo_id = client.post("/api/conversations", json={"title": "Perf"}, headers=headers).json()["conversation_id"]
            chat_m = measure_sync_operation(
                "chat_response",
                lambda: client.post(
                    f"/api/conversations/{convo_id}/messages",
                    json={"question": "What is supervised learning?"},
                    headers=headers,
                ),
                iterations=3,
            )

            ttft_samples: List[float] = []
            stream_total_samples: List[float] = []
            for _ in range(3):
                t0 = time.perf_counter()
                ttft = None
                with client.stream(
                    "POST",
                    f"/api/conversations/{convo_id}/messages/stream",
                    json={"question": "What is supervised learning?"},
                    headers=headers,
                ) as resp:
                    for line in resp.iter_lines():
                        if line.startswith("event: chunk") and ttft is None:
                            ttft = (time.perf_counter() - t0) * 1000.0
                stream_total_samples.append((time.perf_counter() - t0) * 1000.0)
                if ttft is not None:
                    ttft_samples.append(ttft)

            ttft_m = summarize_latencies("stream_ttft", ttft_samples)
            stream_total_m = summarize_latencies("stream_total_generation", stream_total_samples)
            report = build_benchmark_report(
                [upload_only, ingest_full, retrieval_m, chat_m, ttft_m, stream_total_m],
                execution_mode="mocked",
            )
            assert len(report.metrics) == 6
            assert all(m.failures == 0 and m.count >= 3 and m.p95_ms >= 0.0 for m in report.metrics)
    finally:
        app.dependency_overrides.clear()
        close_cached_qdrant_clients()
        close_cached_engines()
