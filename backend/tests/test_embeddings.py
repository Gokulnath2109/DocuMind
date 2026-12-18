"""Unit and repository tests for Module 5 embedding generation (mocked model)."""

import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List

import pytest

from app.core.config import Settings
from app.core.exceptions import AppError
from app.repositories.chunk_repository import JsonChunkRepository
from app.repositories.document_repository import JsonDocumentRepository
from app.repositories.embedding_repository import JsonEmbeddingRepository
from app.schemas.chunk import ChunkingConfig, ChunkingResult, ChunkRecord
from app.schemas.document import DocumentMetadata
from app.schemas.embedding import DocumentEmbeddingSet, EmbeddingRecord
from app.services.embedding_service import EmbeddingService, get_cached_embedding_model


class FakeBgeModel:
    """Deterministic fake SentenceTransformer returning 384-D unit-like vectors."""

    def __init__(self, dim: int = 384, fail_on_call: int | None = None) -> None:
        self.dim = dim
        self.fail_on_call = fail_on_call
        self.calls: List[List[str]] = []

    def encode(
        self,
        texts: List[str],
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> List[List[float]]:
        self.calls.append(list(texts))
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            raise RuntimeError("Simulated batch encoding failure")
        return [[0.01 * ((idx % 10) + 1)] * self.dim for idx, _ in enumerate(texts)]


def _seed_doc_and_chunks(
    settings: Settings,
    doc_id: str = "550e8400-e29b-41d4-a716-446655440000",
    contents: List[str] | None = None,
) -> tuple[JsonDocumentRepository, JsonChunkRepository, List[str]]:
    doc_repo = JsonDocumentRepository(settings.metadata_file)
    chunk_repo = JsonChunkRepository(settings.chunks_dir)
    now = datetime.now(timezone.utc)

    doc_repo.create(
        DocumentMetadata(
            document_id=doc_id,
            original_filename="sample.txt",
            stored_filename=f"{doc_id}.txt",
            file_extension=".txt",
            mime_type="text/plain",
            file_size=120,
            storage_path=str(settings.documents_dir / f"{doc_id}.txt"),
            upload_timestamp=now,
            processing_status="chunked",
        )
    )

    chunk_texts = contents if contents is not None else ["Chunk one text.", "Chunk two text."]
    chunk_ids = [f"660e8400-e29b-41d4-a716-44665544000{i}" for i in range(len(chunk_texts))]
    chunk_records = [
        ChunkRecord(
            chunk_id=cid,
            document_id=doc_id,
            chunk_index=i + 1,
            content=txt,
            token_count=4,
            content_type="text",
            source_metadata={"type": "txt", "line_start": i + 1, "line_end": i + 1},
            created_at=now,
        )
        for i, (cid, txt) in enumerate(zip(chunk_ids, chunk_texts))
    ]
    chunk_repo.save(
        ChunkingResult(
            document_id=doc_id,
            filename="sample.txt",
            file_type="txt",
            chunked_at=now,
            config=ChunkingConfig(chunk_size=350, chunk_overlap=50),
            total_chunks=len(chunk_records),
            chunks=chunk_records,
        )
    )
    return doc_repo, chunk_repo, chunk_ids


# ---------------------------------------------------------------------------
# Service & validation tests
# ---------------------------------------------------------------------------


def test_embed_document_batches_and_preserves_order(tmp_path: Path) -> None:
    settings = Settings(storage_dir=tmp_path / "storage", embedding_batch_size=2)
    doc_repo, chunk_repo, chunk_ids = _seed_doc_and_chunks(
        settings, contents=["First", "Second", "Third", "Fourth", "Fifth"]
    )
    emb_repo = JsonEmbeddingRepository(settings.embeddings_dir)
    fake_model = FakeBgeModel(dim=384)

    service = EmbeddingService(
        settings=settings,
        document_repository=doc_repo,
        chunk_repository=chunk_repo,
        embedding_repository=emb_repo,
        model_loader=lambda name, device: fake_model,
    )

    resp = service.embed_document("550e8400-e29b-41d4-a716-446655440000")
    assert resp.total_chunks == 5
    assert resp.dimensions == 384
    assert resp.model_name == "BAAI/bge-small-en-v1.5"
    # 5 chunks with batch_size=2 -> 3 batch calls, without query prefix
    assert len(fake_model.calls) == 3
    assert fake_model.calls[0] == ["First", "Second"]
    assert not fake_model.calls[0][0].startswith(settings.bge_query_instruction)

    stored = emb_repo.get_by_document_id("550e8400-e29b-41d4-a716-446655440000")
    assert stored is not None
    assert [r.chunk_id for r in stored.embeddings] == chunk_ids
    assert [r.chunk_index for r in stored.embeddings] == [1, 2, 3, 4, 5]
    assert doc_repo.get_by_id("550e8400-e29b-41d4-a716-446655440000").processing_status == "embedded"


def test_embed_query_applies_bge_instruction_prefix(tmp_path: Path) -> None:
    settings = Settings(storage_dir=tmp_path / "storage")
    fake_model = FakeBgeModel(dim=384)
    service = EmbeddingService(
        settings=settings,
        document_repository=JsonDocumentRepository(settings.metadata_file),
        chunk_repository=JsonChunkRepository(settings.chunks_dir),
        embedding_repository=JsonEmbeddingRepository(settings.embeddings_dir),
        model_loader=lambda name, device: fake_model,
    )

    res = service.embed_query("  What is RAG?  ")
    assert res.query == "What is RAG?"
    assert res.dimensions == 384
    assert len(res.vector) == 384
    assert fake_model.calls == [["Represent this sentence for searching relevant passages: What is RAG?"]]


def test_rejects_wrong_dimensions_nan_and_infinity(tmp_path: Path) -> None:
    settings = Settings(storage_dir=tmp_path / "storage")

    class BadDimModel:
        def encode(self, texts: List[str], **kwargs: Any) -> List[List[float]]:
            return [[0.1] * 128 for _ in texts]

    class NanModel:
        def encode(self, texts: List[str], **kwargs: Any) -> List[List[float]]:
            return [[math.nan] + [0.1] * 383 for _ in texts]

    class InfModel:
        def encode(self, texts: List[str], **kwargs: Any) -> List[List[float]]:
            return [[math.inf] + [0.1] * 383 for _ in texts]

    for bad_model, expected_code in [
        (BadDimModel(), "INVALID_EMBEDDING_DIMENSIONS"),
        (NanModel(), "NON_FINITE_EMBEDDING"),
        (InfModel(), "NON_FINITE_EMBEDDING"),
    ]:
        svc = EmbeddingService(
            settings=settings,
            document_repository=JsonDocumentRepository(settings.metadata_file),
            chunk_repository=JsonChunkRepository(settings.chunks_dir),
            embedding_repository=JsonEmbeddingRepository(settings.embeddings_dir),
            model_loader=lambda n, d, m=bad_model: m,
        )
        with pytest.raises(AppError) as exc_info:
            svc.embed_query("hello")
        assert exc_info.value.code == expected_code


def test_interrupted_batch_does_not_persist_partial_embeddings(tmp_path: Path) -> None:
    settings = Settings(storage_dir=tmp_path / "storage", embedding_batch_size=2)
    doc_id = "550e8400-e29b-41d4-a716-446655440000"
    doc_repo, chunk_repo, _ = _seed_doc_and_chunks(
        settings, doc_id=doc_id, contents=["One", "Two", "Three", "Four"]
    )
    emb_repo = JsonEmbeddingRepository(settings.embeddings_dir)
    failing_model = FakeBgeModel(dim=384, fail_on_call=2)

    svc = EmbeddingService(
        settings=settings,
        document_repository=doc_repo,
        chunk_repository=chunk_repo,
        embedding_repository=emb_repo,
        model_loader=lambda n, d: failing_model,
    )
    with pytest.raises(AppError) as exc_info:
        svc.embed_document(doc_id)
    assert exc_info.value.code == "EMBEDDING_GENERATION_ERROR"
    assert emb_repo.get_by_document_id(doc_id) is None
    assert doc_repo.get_by_id(doc_id).processing_status == "chunked"


def test_model_load_failure_raises_controlled_error(tmp_path: Path) -> None:
    settings = Settings(storage_dir=tmp_path / "storage")

    def broken_loader(name: str, device: str) -> Any:
        raise AppError("MODEL_LOAD_ERROR", "Failed to load model.", 500)

    svc = EmbeddingService(
        settings=settings,
        document_repository=JsonDocumentRepository(settings.metadata_file),
        chunk_repository=JsonChunkRepository(settings.chunks_dir),
        embedding_repository=JsonEmbeddingRepository(settings.embeddings_dir),
        model_loader=broken_loader,
    )
    with pytest.raises(AppError) as exc_info:
        svc.embed_query("test")
    assert exc_info.value.code == "MODEL_LOAD_ERROR"


def test_empty_chunks_and_empty_query_rejected(tmp_path: Path) -> None:
    settings = Settings(storage_dir=tmp_path / "storage")
    doc_id = "550e8400-e29b-41d4-a716-446655440000"
    doc_repo, chunk_repo, _ = _seed_doc_and_chunks(settings, doc_id=doc_id, contents=["   "])
    svc = EmbeddingService(
        settings=settings,
        document_repository=doc_repo,
        chunk_repository=chunk_repo,
        embedding_repository=JsonEmbeddingRepository(settings.embeddings_dir),
        model_loader=lambda n, d: FakeBgeModel(),
    )
    with pytest.raises(AppError) as e1:
        svc.embed_document(doc_id)
    assert e1.value.code == "EMPTY_CHUNKS"

    with pytest.raises(AppError) as e2:
        svc.embed_query("   ")
    assert e2.value.code == "INVALID_QUERY"


def test_thread_safe_model_cache_loads_once_under_concurrency(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.services.embedding_service as es_mod

    load_count = 0

    class CountingModel:
        def __init__(self, name: str, device: str) -> None:
            nonlocal load_count
            load_count += 1

    monkeypatch.setitem(es_mod._MODEL_CACHE, ("test-concurrent-model", "cpu"), None)
    es_mod._MODEL_CACHE.pop(("test-concurrent-model", "cpu"), None)

    import sys
    import types

    fake_st_mod = types.SimpleNamespace(SentenceTransformer=CountingModel)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st_mod)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(lambda _: get_cached_embedding_model("test-concurrent-model", "cpu"), range(8))
        )

    assert load_count == 1
    assert all(r is results[0] for r in results)


# ---------------------------------------------------------------------------
# Repository tests
# ---------------------------------------------------------------------------


def test_embedding_repository_save_retrieve_reprocess_and_restart(tmp_path: Path) -> None:
    emb_dir = tmp_path / "embeddings"
    repo1 = JsonEmbeddingRepository(emb_dir)
    now = datetime.now(timezone.utc)
    doc_id = "550e8400-e29b-41d4-a716-446655440000"
    chunk_id = "660e8400-e29b-41d4-a716-446655440001"

    emb_set = DocumentEmbeddingSet(
        document_id=doc_id,
        model_name="BAAI/bge-small-en-v1.5",
        dimensions=384,
        embedded_at=now,
        total_chunks=1,
        embeddings=[
            EmbeddingRecord(
                chunk_id=chunk_id,
                document_id=doc_id,
                chunk_index=1,
                model_name="BAAI/bge-small-en-v1.5",
                dimensions=384,
                vector=[0.1] * 384,
                created_at=now,
            )
        ],
    )
    repo1.save(emb_set)

    # Reprocess (overwrite without duplicates)
    repo1.save(emb_set)

    # Simulate backend restart with fresh repository instance
    repo2 = JsonEmbeddingRepository(emb_dir)
    loaded = repo2.get_by_document_id(doc_id)
    assert loaded is not None
    assert loaded.total_chunks == 1
    by_chunk = repo2.get_by_chunk_id(chunk_id)
    assert by_chunk is not None
    assert by_chunk.chunk_id == chunk_id
