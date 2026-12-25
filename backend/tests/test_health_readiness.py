"""Unit and API tests for /api/health and /api/health/ready."""

import time
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.main import create_app


def _make_client(settings: Settings) -> TestClient:
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: settings
    return TestClient(application)


def test_readiness_all_healthy_returns_200(tmp_path: Path) -> None:
    settings = Settings(
        database_url="sqlite:///:memory:",
        qdrant_path=tmp_path / "qdrant",
        jwt_secret_key="test-secret-key",
    )
    mock_qdrant = MagicMock()
    mock_qdrant.get_collections.return_value = MagicMock(collections=[])

    with patch("app.services.health_service.get_qdrant_client_for_settings", return_value=mock_qdrant):
        with _make_client(settings) as client:
            resp = client.get("/api/health/ready")

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ready"
    assert data["checks"]["database"]["status"] == "ok"
    assert data["checks"]["database"]["mode"] == "sqlite"
    assert data["checks"]["qdrant"]["status"] == "ok"
    assert data["checks"]["qdrant"]["mode"] == "local"
    mock_qdrant.get_collections.assert_called_once()


def test_readiness_database_unavailable_returns_503_without_secrets(tmp_path: Path) -> None:
    secret_db_url = "postgresql+psycopg://supersecretuser:supersecretpass@db.internal:5432/prod_db"
    settings = Settings(
        database_url=secret_db_url,
        qdrant_url="https://qdrant.internal:6333",
        qdrant_api_key="my-secret-qdrant-api-key",
        jwt_secret_key="test-secret-key",
    )
    mock_engine = MagicMock()
    mock_engine.connect.side_effect = RuntimeError(f"Connection failed to {secret_db_url}")
    mock_qdrant = MagicMock()
    mock_qdrant.get_collections.return_value = MagicMock(collections=[])

    with (
        patch("app.services.health_service.get_engine", return_value=mock_engine),
        patch("app.services.health_service.get_qdrant_client_for_settings", return_value=mock_qdrant),
    ):
        with _make_client(settings) as client:
            resp = client.get("/api/health/ready")
            liveness = client.get("/api/health")

    assert resp.status_code == 503
    body_text = resp.text
    assert "supersecretuser" not in body_text
    assert "supersecretpass" not in body_text
    assert "my-secret-qdrant-api-key" not in body_text
    assert "db.internal" not in body_text
    data = resp.json()
    assert data["status"] == "not_ready"
    assert data["checks"]["database"]["status"] == "unavailable"
    assert data["checks"]["database"]["mode"] == "postgresql"
    assert data["checks"]["qdrant"]["status"] == "ok"
    assert data["checks"]["qdrant"]["mode"] == "remote"

    # Existing /api/health remains 200 ok
    assert liveness.status_code == 200
    assert liveness.json()["status"] == "ok"


def test_readiness_qdrant_unavailable_returns_503_without_secrets(tmp_path: Path) -> None:
    settings = Settings(
        database_url="sqlite:///:memory:",
        qdrant_url="https://qdrant.secret-host.local:6333",
        qdrant_api_key="top-secret-qdrant-token",
        jwt_secret_key="test-secret-key",
    )
    with patch(
        "app.services.health_service.get_qdrant_client_for_settings",
        side_effect=RuntimeError("Failed https://qdrant.secret-host.local with top-secret-qdrant-token"),
    ):
        with _make_client(settings) as client:
            resp = client.get("/api/health/ready")

    assert resp.status_code == 503
    assert "top-secret-qdrant-token" not in resp.text
    assert "qdrant.secret-host.local" not in resp.text
    data = resp.json()
    assert data["status"] == "not_ready"
    assert data["checks"]["database"]["status"] == "ok"
    assert data["checks"]["qdrant"]["status"] == "unavailable"
    assert data["checks"]["qdrant"]["mode"] == "remote"


def test_readiness_both_unavailable_returns_503(tmp_path: Path) -> None:
    settings = Settings(
        database_url="postgresql+psycopg://u:p@localhost:5432/db",
        qdrant_path=tmp_path / "qdrant",
        jwt_secret_key="test-secret-key",
    )
    with (
        patch("app.services.health_service.get_engine", side_effect=RuntimeError("db down")),
        patch("app.services.health_service.get_qdrant_client_for_settings", side_effect=RuntimeError("qdrant down")),
    ):
        with _make_client(settings) as client:
            resp = client.get("/api/health/ready")

    assert resp.status_code == 503
    data = resp.json()
    assert data["status"] == "not_ready"
    assert data["checks"]["database"]["status"] == "unavailable"
    assert data["checks"]["qdrant"]["status"] == "unavailable"


def test_readiness_timeout_returns_503(tmp_path: Path) -> None:
    import asyncio
    from app.services.health_service import get_readiness_status

    settings = Settings(
        database_url="sqlite:///:memory:",
        qdrant_path=tmp_path / "qdrant",
        jwt_secret_key="test-secret-key",
    )

    def _slow_qdrant(_settings: Settings):
        time.sleep(0.3)
        return MagicMock()

    with patch("app.services.health_service.get_qdrant_client_for_settings", side_effect=_slow_qdrant):
        res, is_ready = asyncio.run(get_readiness_status(settings, timeout_seconds=0.05))

    assert is_ready is False
    assert res.status == "not_ready"
    assert res.checks["qdrant"].status == "unavailable"
    assert "timed out" in (res.checks["qdrant"].detail or "").lower()
