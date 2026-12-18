"""Tests for QdrantVectorRepository using Qdrant in-memory engine and failure mocks."""

import uuid
from pathlib import Path
from typing import List

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.core.exceptions import AppError
from app.repositories.qdrant_repository import (
    QdrantVectorRepository,
    close_cached_qdrant_clients,
    get_cached_qdrant_client,
    point_id_for_chunk,
)


def _make_point(doc_id: str, chunk_id: str, chunk_index: int, content: str) -> PointStruct:
    return PointStruct(
        id=point_id_for_chunk(chunk_id),
        vector=[0.01 * chunk_index] * 384,
        payload={
            "document_id": doc_id,
            "chunk_id": chunk_id,
            "chunk_index": chunk_index,
            "content": content,
            "content_type": "text",
            "source_metadata": {"type": "pdf", "page_number": chunk_index},
            "model_name": "BAAI/bge-small-en-v1.5",
            "dimensions": 384,
        },
    )


def test_collection_creation_reuse_and_dimension_mismatch() -> None:
    client = QdrantClient(":memory:")
    repo = QdrantVectorRepository(client=client, collection_name="test_col", vector_size=384)
    repo.ensure_collection()
    assert client.collection_exists("test_col")

    # Reuse compatible collection without error
    repo.ensure_collection()

    # Incompatible dimension must raise QDRANT_COLLECTION_MISMATCH
    bad_repo = QdrantVectorRepository(client=client, collection_name="test_col", vector_size=768)
    with pytest.raises(AppError) as exc_info:
        bad_repo.ensure_collection()
    assert exc_info.value.code == "QDRANT_COLLECTION_MISMATCH"

    # Incompatible distance metric must also raise QDRANT_COLLECTION_MISMATCH
    client.create_collection(
        collection_name="euclid_col",
        vectors_config=VectorParams(size=384, distance=Distance.EUCLID),
    )
    euclid_repo = QdrantVectorRepository(client=client, collection_name="euclid_col", vector_size=384)
    with pytest.raises(AppError) as exc_info2:
        euclid_repo.ensure_collection()
    assert exc_info2.value.code == "QDRANT_COLLECTION_MISMATCH"
    client.close()


def test_upsert_filtering_reindexing_stale_removal_and_delete() -> None:
    client = QdrantClient(":memory:")
    repo = QdrantVectorRepository(client=client, collection_name="documind_chunks", vector_size=384)

    doc_a = str(uuid.uuid4())
    doc_b = str(uuid.uuid4())
    a1, a2, a3 = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())
    b1 = str(uuid.uuid4())

    count_a, stale_a = repo.upsert_document_points(
        doc_a,
        [
            _make_point(doc_a, a1, 1, "A chunk 1"),
            _make_point(doc_a, a2, 2, "A chunk 2"),
            _make_point(doc_a, a3, 3, "A chunk 3"),
        ],
    )
    assert (count_a, stale_a) == (3, 0)

    count_b, _ = repo.upsert_document_points(doc_b, [_make_point(doc_b, b1, 1, "B chunk 1")])
    assert count_b == 1

    # Document-level filtering isolates doc_a from doc_b
    pts_a = repo.get_document_points(doc_a)
    assert [p.chunk_id for p in pts_a] == [a1, a2, a3]
    assert pts_a[0].source_metadata == {"type": "pdf", "page_number": 1}

    pts_b = repo.get_document_points(doc_b)
    assert [p.chunk_id for p in pts_b] == [b1]

    # Idempotent re-index with fewer chunks removes stale point a3
    count_a2, stale_a2 = repo.upsert_document_points(
        doc_a,
        [
            _make_point(doc_a, a1, 1, "A chunk 1 updated"),
            _make_point(doc_a, a2, 2, "A chunk 2 updated"),
        ],
    )
    assert (count_a2, stale_a2) == (2, 1)
    pts_a_after = repo.get_document_points(doc_a)
    assert len(pts_a_after) == 2
    assert pts_a_after[0].content == "A chunk 1 updated"

    # Deleting doc_a leaves doc_b untouched
    deleted = repo.delete_document_points(doc_a)
    assert deleted == 2
    assert repo.get_document_points(doc_a) == []
    assert len(repo.get_document_points(doc_b)) == 1
    # Deleting again is idempotent
    assert repo.delete_document_points(doc_a) == 0
    client.close()


def test_partial_upsert_failure_rolls_back_new_points(monkeypatch: pytest.MonkeyPatch) -> None:
    client = QdrantClient(":memory:")
    repo = QdrantVectorRepository(
        client=client,
        collection_name="partial_col",
        vector_size=384,
        upsert_batch_size=1,
    )
    doc_id = str(uuid.uuid4())
    c1, c2 = str(uuid.uuid4()), str(uuid.uuid4())

    real_upsert = client.upsert
    call_count = 0

    def flaky_upsert(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("Simulated mid-batch Qdrant failure")
        return real_upsert(*args, **kwargs)

    monkeypatch.setattr(client, "upsert", flaky_upsert)

    with pytest.raises(AppError) as exc_info:
        repo.upsert_document_points(
            doc_id,
            [_make_point(doc_id, c1, 1, "Chunk 1"), _make_point(doc_id, c2, 2, "Chunk 2")],
        )
    assert exc_info.value.code == "QDRANT_UPSERT_ERROR"
    # Rolled back batch 1 so no partial points remain
    assert repo.get_document_points(doc_id) == []
    client.close()


def test_local_persistent_qdrant_survives_restart(tmp_path: Path) -> None:
    qdrant_dir = tmp_path / "qdrant"
    doc_id = str(uuid.uuid4())
    c1 = str(uuid.uuid4())

    client1 = get_cached_qdrant_client(qdrant_dir)
    repo1 = QdrantVectorRepository(client=client1, collection_name="persist_col", vector_size=384)
    repo1.upsert_document_points(doc_id, [_make_point(doc_id, c1, 1, "Persisted vector")])
    close_cached_qdrant_clients(qdrant_dir)

    # Reopen fresh client against the same path
    client2 = get_cached_qdrant_client(qdrant_dir)
    repo2 = QdrantVectorRepository(client=client2, collection_name="persist_col", vector_size=384)
    pts = repo2.get_document_points(doc_id)
    assert len(pts) == 1
    assert pts[0].content == "Persisted vector"
    close_cached_qdrant_clients(qdrant_dir)
