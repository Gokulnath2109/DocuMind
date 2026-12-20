"""Tests for Module 8 Topics 2-5: Deduplication, Reranking, Context Selection, Evaluation."""

import math
import sys
import types
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, List

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

from app.api.routes.retrieval import get_retrieval_service
from app.core.config import Settings, get_settings
from app.core.context_selector import select_context_chunks
from app.core.deduplicator import deduplicate_chunks
from app.core.exceptions import AppError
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
from app.schemas.retrieval import RetrievedChunk
from app.services.embedding_service import EmbeddingService
from app.services.evaluation_service import (
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.services.reranker_service import CrossEncoderReranker, get_cached_reranker_model
from app.services.retrieval_service import RetrievalService


def _chunk(
    cid: str,
    doc_id: str,
    idx: int,
    content: str,
    sim: float = 0.8,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        document_id=doc_id,
        chunk_index=idx,
        content=content,
        similarity_score=sim,
        source_metadata={"type": "txt", "line_start": idx, "line_end": idx},
    )


# ---------------------------------------------------------------------------
# Topic 4: Duplicate Chunk Handling
# ---------------------------------------------------------------------------


def test_deduplicate_exact_near_and_cross_document() -> None:
    c1 = _chunk("1", "docA", 1, "Retrieval augmented generation improves factual accuracy.")
    c2_exact = _chunk("2", "docA", 2, "  retrieval   augmented generation improves factual accuracy. ")
    c3_near = _chunk("3", "docA", 3, "Retrieval augmented generation improves factual accuracy significantly.")
    c4_diff_doc = _chunk("4", "docB", 1, "Retrieval augmented generation improves factual accuracy.")
    c5_distinct = _chunk("5", "docA", 4, "Completely distinct section about database indexing.")

    kept, removed = deduplicate_chunks(
        [c1, c2_exact, c3_near, c4_diff_doc, c5_distinct],
        near_duplicate_threshold=0.80,
        preserve_cross_document=True,
    )
    assert removed == 2
    assert [c.chunk_id for c in kept] == ["1", "4", "5"]


# ---------------------------------------------------------------------------
# Topic 2: Reranking
# ---------------------------------------------------------------------------


def test_cross_encoder_reranker_reorders_and_preserves_scores(tmp_path: Path) -> None:
    settings = Settings(storage_dir=tmp_path / "storage", reranker_max_candidates=10)

    class _FakeCrossEncoder:
        def predict(self, pairs: List[tuple[str, str]]) -> List[float]:
            return [0.25 if "first" in text.lower() else 0.95 for _, text in pairs]

    reranker = CrossEncoderReranker(settings, model_loader=lambda n, d: _FakeCrossEncoder())
    c1 = _chunk("c1", "d1", 1, "First candidate", sim=0.90)
    c2 = _chunk("c2", "d1", 2, "Second stronger answer", sim=0.70)

    out = reranker.rerank("stronger answer", [c1, c2])
    assert [c.chunk_id for c in out] == ["c2", "c1"]
    assert out[0].rerank_score == 0.95
    assert out[0].similarity_score == 0.70  # original semantic score preserved


def test_reranker_handles_load_failure_nan_and_thread_safe_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(storage_dir=tmp_path / "storage")

    class _NanCrossEncoder:
        def predict(self, pairs: List[tuple[str, str]]) -> List[float]:
            return [math.nan for _ in pairs]

    bad_reranker = CrossEncoderReranker(settings, model_loader=lambda n, d: _NanCrossEncoder())
    with pytest.raises(AppError) as exc_info:
        bad_reranker.rerank("q", [_chunk("c1", "d1", 1, "hello")])
    assert exc_info.value.code == "RERANKER_ERROR"

    load_count = 0

    class _CountingCrossEncoder:
        def __init__(self, name: str, device: str) -> None:
            nonlocal load_count
            load_count += 1

    import app.services.reranker_service as rs_mod

    rs_mod._RERANKER_CACHE.pop(("test-reranker", "cpu"), None)
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        types.SimpleNamespace(CrossEncoder=_CountingCrossEncoder),
    )
    with ThreadPoolExecutor(max_workers=6) as pool:
        models = list(pool.map(lambda _: get_cached_reranker_model("test-reranker", "cpu"), range(6)))
    assert load_count == 1
    assert all(m is models[0] for m in models)


# ---------------------------------------------------------------------------
# Topic 3: Context Selection
# ---------------------------------------------------------------------------


def test_context_selection_respects_budgets_and_document_order() -> None:
    c1 = _chunk("c1", "doc1", 3, "Alpha beta gamma delta.")  # ~5 tokens
    c2 = _chunk("c2", "doc1", 1, "One two three four.")      # ~5 tokens
    c3 = _chunk("c3", "doc1", 2, " ".join(["word"] * 40))    # exceeds token budget

    selected, total_tokens = select_context_chunks(
        [c1, c3, c2],
        max_chunks=5,
        max_tokens=15,
        max_chars=500,
        preserve_document_order=True,
    )
    assert [c.chunk_id for c in selected] == ["c2", "c1"]  # ordered by chunk_index (1, 3)
    assert total_tokens <= 15


# ---------------------------------------------------------------------------
# Topic 5: Retrieval Evaluation Metrics & Pipeline API Integration
# ---------------------------------------------------------------------------


def test_ir_metrics_mathematical_correctness() -> None:
    retrieved = ["c1", "c2", "c3", "c4"]
    relevant = {"c2", "c4", "c5"}

    assert precision_at_k(retrieved, relevant, k=4) == pytest.approx(0.5)
    assert recall_at_k(retrieved, relevant, k=4) == pytest.approx(2 / 3)
    assert reciprocal_rank(retrieved, relevant) == pytest.approx(0.5)  # first hit at rank 2

    grades = {"c1": 0.0, "c2": 3.0, "c3": 1.0, "c4": 2.0}
    # DCG = 3/log2(3) + 1/log2(4) + 2/log2(5)
    expected_dcg = 3.0 / math.log2(3) + 1.0 / math.log2(4) + 2.0 / math.log2(5)
    # IDCG = 3/log2(2) + 2/log2(3) + 1/log2(4)
    expected_idcg = 3.0 / math.log2(2) + 2.0 / math.log2(3) + 1.0 / math.log2(4)
    assert ndcg_at_k(retrieved, grades, k=4) == pytest.approx(expected_dcg / expected_idcg)


def test_full_pipeline_and_evaluate_api_endpoint(tmp_path: Path) -> None:
    settings = Settings(storage_dir=tmp_path / "storage")

    class _FakeEmb:
        def encode(self, texts: List[str], **kwargs: Any) -> List[List[float]]:
            return [[1.0, 0.0] + [0.0] * 382 for _ in texts]

    class _FakeRerank:
        def rerank(self, query: str, chunks: List[RetrievedChunk], top_n: int | None = None) -> List[RetrievedChunk]:
            scored = [
                c.model_copy(update={"rerank_score": 0.99 if "target" in c.content.lower() else 0.1})
                for c in chunks
            ]
            scored.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
            return scored[:top_n] if top_n is not None else scored

    emb_svc = EmbeddingService(
        settings=settings,
        document_repository=JsonDocumentRepository(settings.metadata_file),
        chunk_repository=JsonChunkRepository(settings.chunks_dir),
        embedding_repository=JsonEmbeddingRepository(settings.embeddings_dir),
        model_loader=lambda n, d: _FakeEmb(),
    )
    q_client = QdrantClient(":memory:")
    q_repo = QdrantVectorRepository(client=q_client, collection_name=settings.qdrant_collection_name, vector_size=384)
    q_repo.ensure_collection()

    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    apply_legacy_auth_and_db(app, tmp_path)
    from app.api.dependencies import get_current_user
    owner_id = app.dependency_overrides[get_current_user]().id

    doc_id = str(uuid.uuid4())
    c_target = str(uuid.uuid4())
    c_dup1 = str(uuid.uuid4())
    c_dup2 = str(uuid.uuid4())

    q_repo.upsert_document_points(
        doc_id,
        [
            PointStruct(
                id=point_id_for_chunk(c_dup1),
                vector=[0.99, 0.01] + [0.0] * 382,
                payload={
                    "owner_id": owner_id,
                    "document_id": doc_id,
                    "chunk_id": c_dup1,
                    "chunk_index": 1,
                    "content": "Repeated boilerplate text.",
                    "content_type": "text",
                    "source_metadata": {"type": "txt"},
                    "model_name": "BAAI/bge-small-en-v1.5",
                    "dimensions": 384,
                },
            ),
            PointStruct(
                id=point_id_for_chunk(c_dup2),
                vector=[0.98, 0.02] + [0.0] * 382,
                payload={
                    "owner_id": owner_id,
                    "document_id": doc_id,
                    "chunk_id": c_dup2,
                    "chunk_index": 2,
                    "content": "Repeated boilerplate text.",
                    "content_type": "text",
                    "source_metadata": {"type": "txt"},
                    "model_name": "BAAI/bge-small-en-v1.5",
                    "dimensions": 384,
                },
            ),
            PointStruct(
                id=point_id_for_chunk(c_target),
                vector=[0.85, 0.52] + [0.0] * 382,
                payload={
                    "owner_id": owner_id,
                    "document_id": doc_id,
                    "chunk_id": c_target,
                    "chunk_index": 3,
                    "content": "Target answer with exact details.",
                    "content_type": "text",
                    "source_metadata": {"type": "txt"},
                    "model_name": "BAAI/bge-small-en-v1.5",
                    "dimensions": 384,
                },
            ),
        ],
    )

    app.dependency_overrides[get_retrieval_service] = lambda: RetrievalService(
        settings=settings,
        embedding_service=emb_svc,
        qdrant_repository=q_repo,
        reranker=_FakeRerank(),
    )

    with TestClient(app) as tc:
        search_resp = tc.post(
            "/api/retrieval/search",
            json={
                "query": "target details",
                "top_k": 5,
                "search_mode": "hybrid",
                "deduplicate": True,
                "rerank": True,
                "select_context": True,
                "max_context_tokens": 200,
            },
        )
        assert search_resp.status_code == 200
        s_data = search_resp.json()
        assert s_data["deduplicated"] is True
        assert s_data["reranked"] is True
        assert s_data["context_selected"] is True
        assert s_data["duplicates_removed"] == 1
        assert s_data["results"][0]["chunk_id"] == c_target

        eval_resp = tc.post(
            "/api/retrieval/evaluate",
            json={
                "k": 3,
                "search_mode": "hybrid",
                "deduplicate": True,
                "rerank": True,
                "cases": [{"query": "target details", "relevant_chunk_ids": [c_target]}],
            },
        )
        assert eval_resp.status_code == 200
        e_data = eval_resp.json()
        assert e_data["mrr"] == 1.0
        assert e_data["mean_recall_at_k"] == 1.0
        assert e_data["mean_ndcg_at_k"] == 1.0

        # Invalid context budget & empty evaluation cases -> 400
        assert (
            tc.post(
                "/api/retrieval/search",
                json={"query": "x", "select_context": True, "max_context_tokens": 0},
            ).status_code
            == 400
        )
        assert tc.post("/api/retrieval/evaluate", json={"k": 3, "cases": []}).status_code == 400

    close_cached_qdrant_clients(settings.resolved_qdrant_path)
