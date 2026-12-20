"""Tests for conversation deletion edge cases, cascade cleanup, and ownership isolation."""

from pathlib import Path
from typing import Iterator

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings, get_settings
from app.db.base import Base
from app.db.session import close_cached_engines, get_db_session, get_engine, get_session_factory
from app.main import create_app


@pytest.fixture()
def convo_client(tmp_path: Path) -> Iterator[tuple[TestClient, Settings]]:
    db_file = tmp_path / "convo_del.db"
    db_url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    engine = get_engine(db_url)
    Base.metadata.create_all(bind=engine)
    factory = get_session_factory(db_url)

    settings = Settings(
        storage_dir=tmp_path / "storage",
        database_url=db_url,
        jwt_secret_key="d" * 64,
        auth_cookie_secure=False,
    )
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings

    def _override_db():
        sess = factory()
        try:
            yield sess
        finally:
            sess.close()

    app.dependency_overrides[get_db_session] = _override_db

    with TestClient(app) as client:
        yield client, settings

    close_cached_engines()


def _auth(client: TestClient, settings: Settings, email: str) -> str:
    assert (
        client.post(
            "/api/auth/register",
            json={"name": "User", "email": email, "password": "StrongPassword1"},
        ).status_code
        == 201
    )
    assert (
        client.post(
            "/api/auth/login",
            json={"email": email, "password": "StrongPassword1"},
        ).status_code
        == 200
    )
    csrf = client.cookies.get(settings.auth_csrf_cookie_name)
    assert csrf
    return csrf


def test_conversation_deletion_scenarios_and_isolation(
    convo_client: tuple[TestClient, Settings],
) -> None:
    client, settings = convo_client
    csrf_a = _auth(client, settings, "del_a@example.com")

    c1 = client.post("/api/conversations", headers={"X-CSRF-Token": csrf_a}, json={"title": "C1"}).json()["conversation_id"]
    c2 = client.post("/api/conversations", headers={"X-CSRF-Token": csrf_a}, json={"title": "C2"}).json()["conversation_id"]

    # Delete C1 -> 204 with empty body, C2 remains
    del_c1 = client.delete(f"/api/conversations/{c1}", headers={"X-CSRF-Token": csrf_a})
    assert del_c1.status_code == 204
    assert del_c1.content == b""
    # Duplicate delete -> 404 CONVERSATION_NOT_FOUND
    dup = client.delete(f"/api/conversations/{c1}", headers={"X-CSRF-Token": csrf_a})
    assert dup.status_code == 404
    assert dup.json()["error"]["code"] == "CONVERSATION_NOT_FOUND"

    remaining = client.get("/api/conversations").json()
    assert remaining["total"] == 1
    assert remaining["conversations"][0]["conversation_id"] == c2

    # User B cannot delete User A's C2
    client.post("/api/auth/logout", headers={"X-CSRF-Token": csrf_a})
    csrf_b = _auth(client, settings, "del_b@example.com")
    assert client.delete(f"/api/conversations/{c2}", headers={"X-CSRF-Token": csrf_b}).status_code == 404

    # User A deletes last remaining conversation C2 -> 204, total=0
    client.post("/api/auth/logout", headers={"X-CSRF-Token": csrf_b})
    client.post("/api/auth/login", json={"email": "del_a@example.com", "password": "StrongPassword1"})
    csrf_a2 = client.cookies.get(settings.auth_csrf_cookie_name)
    assert client.delete(f"/api/conversations/{c2}", headers={"X-CSRF-Token": csrf_a2}).status_code == 204
    assert client.get("/api/conversations").json()["total"] == 0
