"""Stage 2 tests: Qdrant Server support, factory caching, thread safety, and validation."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from pydantic import ValidationError
import pytest
from qdrant_client import QdrantClient

from app.core.config import Settings
from app.core.exceptions import AppError
from app.repositories.qdrant_repository import (
    QdrantVectorRepository,
    close_cached_qdrant_clients,
    get_cached_qdrant_client,
    get_qdrant_client_for_settings,
)
from app.schemas.chunk import ChunkRecord
from app.schemas.embedding import EmbeddingRecord


def test_qdrant_settings_validation_local_and_production(tmp_path: Path) -> None:
    # Development without QDRANT_URL preserves local mode
    dev = Settings(
        _env_file=None,
        environment="development",
        storage_dir=tmp_path / "storage",
    )
    assert dev.qdrant_url is None
    assert dev.qdrant_api_key is None

    # Ambiguous: API key without URL must be rejected
    with pytest.raises(ValidationError, match="QDRANT_API_KEY cannot be configured without QDRANT_URL"):
        Settings(
            _env_file=None,
            environment="development",
            qdrant_api_key="secret-qdrant-key",
            storage_dir=tmp_path / "storage",
        )

    # Invalid URL scheme rejected
    with pytest.raises(ValidationError, match="http://"):
        Settings(
            _env_file=None,
            environment="development",
            qdrant_url="ftp://qdrant.local:6333",
            storage_dir=tmp_path / "storage",
        )

    # Production requires QDRANT_URL
    with pytest.raises(ValidationError, match="QDRANT_URL must be configured"):
        Settings(
            _env_file=None,
            environment="production",
            debug=False,
            auth_cookie_secure=True,
            jwt_secret_key="prod-secret-" + ("x" * 40),
            cors_origins=["https://app.example.com"],
            storage_dir=tmp_path / "storage",
        )


def test_qdrant_client_factory_local_vs_remote_and_api_key(tmp_path: Path) -> None:
    close_cached_qdrant_clients()
    try:
        # 1. Local selection
        dev = Settings(_env_file=None, environment="development", storage_dir=tmp_path / "storage")
        local_client = get_qdrant_client_for_settings(dev)
        assert isinstance(local_client, QdrantClient)
        assert get_qdrant_client_for_settings(dev) is local_client

        # 2. Remote selection without API key
        mock_remote_no_key = MagicMock(spec=QdrantClient)
        with patch("app.repositories.qdrant_repository.QdrantClient", return_value=mock_remote_no_key) as mock_cls:
            prod_no_key = Settings(
                _env_file=None,
                environment="production",
                debug=False,
                auth_cookie_secure=True,
                jwt_secret_key="prod-secret-" + ("x" * 40),
                cors_origins=["https://app.example.com"],
                qdrant_url="https://qdrant.example.com:6333/",
                storage_dir=tmp_path / "storage",
            )
            c1 = get_qdrant_client_for_settings(prod_no_key)
            c2 = get_qdrant_client_for_settings(prod_no_key)
            assert c1 is mock_remote_no_key
            assert c2 is mock_remote_no_key
            mock_cls.assert_called_once_with(url="https://qdrant.example.com:6333")

        # 3. Remote selection with API key propagation
        mock_remote_key = MagicMock(spec=QdrantClient)
        with patch("app.repositories.qdrant_repository.QdrantClient", return_value=mock_remote_key) as mock_cls:
            prod_key = Settings(
                _env_file=None,
                environment="production",
                debug=False,
                auth_cookie_secure=True,
                jwt_secret_key="prod-secret-" + ("x" * 40),
                cors_origins=["https://app.example.com"],
                qdrant_url="https://qdrant.example.com:6333",
                qdrant_api_key="test-qdrant-api-key",
                storage_dir=tmp_path / "storage",
            )
            c_key = get_qdrant_client_for_settings(prod_key)
            assert c_key is mock_remote_key
            mock_cls.assert_called_once_with(
                url="https://qdrant.example.com:6333",
                api_key="test-qdrant-api-key",
            )

        # 4. Unreachable remote server raises clean 503 without leaking API key
        with patch("app.repositories.qdrant_repository.QdrantClient", side_effect=RuntimeError("connection refused")):
            with pytest.raises(AppError) as exc_info:
                get_cached_qdrant_client(
                    url="https://unreachable.example.com:6333",
                    api_key="super-secret-key-999",
                )
            assert exc_info.value.status_code == 503
            assert "super-secret-key-999" not in exc_info.value.message
    finally:
        close_cached_qdrant_clients()


def test_remote_qdrant_client_caching_thread_safety() -> None:
    close_cached_qdrant_clients()
    try:
        fake_client = MagicMock(spec=QdrantClient)
        with patch("app.repositories.qdrant_repository.QdrantClient", return_value=fake_client) as mock_cls:
            with ThreadPoolExecutor(max_workers=6) as pool:
                clients = list(
                    pool.map(
                        lambda _: get_cached_qdrant_client(
                            url="https://thread-qdrant.example.com:6333",
                            api_key="thread-key",
                        ),
                        range(12),
                    )
                )
            assert all(c is fake_client for c in clients)
            mock_cls.assert_called_once()

        close_cached_qdrant_clients(url="https://thread-qdrant.example.com:6333", api_key="thread-key")
        fake_client.close.assert_called_once()
    finally:
        close_cached_qdrant_clients()


def test_qdrant_repository_owner_isolation_and_crud_preserved() -> None:
    from qdrant_client.models import PointStruct
    from app.repositories.qdrant_repository import point_id_for_chunk

    client = QdrantClient(":memory:")
    repo = QdrantVectorRepository(
        client=client,
        collection_name="stage2_test_chunks",
        vector_size=4,
    )
    repo.ensure_collection()

    pts_a = [
        PointStruct(
            id=point_id_for_chunk("c-a1"),
            vector=[1.0, 0.0, 0.0, 0.0],
            payload={
                "chunk_id": "c-a1",
                "document_id": "doc-a",
                "chunk_index": 0,
                "content": "Python assignment statements bind names.",
                "content_type": "text",
                "owner_id": "owner-a",
                "source_metadata": {"page_number": 31},
            },
        )
    ]
    pts_b = [
        PointStruct(
            id=point_id_for_chunk("c-b1"),
            vector=[1.0, 0.0, 0.0, 0.0],
            payload={
                "chunk_id": "c-b1",
                "document_id": "doc-b",
                "chunk_index": 0,
                "content": "Python assignment statements for owner B.",
                "content_type": "text",
                "owner_id": "owner-b",
                "source_metadata": {"page_number": 31},
            },
        )
    ]

    repo.upsert_document_points("doc-a", pts_a)
    repo.upsert_document_points("doc-b", pts_b)

    res_a = repo.search_points(query_vector=[1.0, 0.0, 0.0, 0.0], top_k=5, owner_id="owner-a")
    assert [r.chunk_id for r in res_a] == ["c-a1"]

    res_b = repo.search_points(query_vector=[1.0, 0.0, 0.0, 0.0], top_k=5, owner_id="owner-b")
    assert [r.chunk_id for r in res_b] == ["c-b1"]

    deleted = repo.delete_document_points("doc-a")
    assert deleted == 1
    assert repo.search_points(query_vector=[1.0, 0.0, 0.0, 0.0], top_k=5, owner_id="owner-a") == []
    assert [r.chunk_id for r in repo.search_points(query_vector=[1.0, 0.0, 0.0, 0.0], top_k=5, owner_id="owner-b")] == ["c-b1"]
