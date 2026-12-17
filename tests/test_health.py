"""Tests for the health-check endpoint and error handling."""

from datetime import datetime
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_check_returns_ok() -> None:
    """GET /api/health returns 200 and structured health metadata."""
    response = client.get("/api/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert isinstance(payload["app_name"], str) and len(payload["app_name"]) > 0
    assert isinstance(payload["version"], str) and len(payload["version"]) > 0
    assert isinstance(payload["environment"], str) and len(payload["environment"]) > 0
    # Verify ISO-8601 timestamp parses cleanly
    parsed_ts = datetime.fromisoformat(payload["timestamp"])
    assert parsed_ts.tzinfo is not None


def test_unknown_route_returns_structured_404() -> None:
    """Unknown routes return 404 with the global error JSON structure."""
    response = client.get("/api/does-not-exist")

    assert response.status_code == 404
    payload = response.json()
    assert payload["error"]["code"] == "HTTP_404"
    assert isinstance(payload["error"]["message"], str)
