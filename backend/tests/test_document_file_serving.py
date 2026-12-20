"""Tests for authenticated, owner-scoped PDF file serving (GET /api/documents/{id}/file)."""

from pathlib import Path
from typing import Iterator

import fitz
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import select

from app.core.config import Settings, get_settings
from app.db.base import Base
from app.db.models import DocumentModel
from app.db.session import close_cached_engines, get_db_session, get_engine, get_session_factory
from app.main import create_app


@pytest.fixture()
def file_client(tmp_path: Path) -> Iterator[tuple[TestClient, Settings, object]]:
    db_file = tmp_path / "file_serving.db"
    db_url = f"sqlite+pysqlite:///{db_file.as_posix()}"
    engine = get_engine(db_url)
    Base.metadata.create_all(bind=engine)
    factory = get_session_factory(db_url)

    settings = Settings(
        storage_dir=tmp_path / "storage",
        database_url=db_url,
        jwt_secret_key="f" * 64,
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
        yield client, settings, factory

    close_cached_engines()


def _register_and_login(client: TestClient, settings: Settings, email: str) -> str:
    assert (
        client.post(
            "/api/auth/register",
            json={"name": "File Tester", "email": email, "password": "StrongPassword1"},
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


def test_authenticated_owner_can_stream_pdf_and_non_owner_is_blocked(
    file_client: tuple[TestClient, Settings, object],
) -> None:
    client, settings, _ = file_client
    csrf_a = _register_and_login(client, settings, "owner_file@example.com")

    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "Page 1 content.")
    doc.new_page().insert_text((72, 72), "Page 2 content.")
    pdf_bytes = doc.tobytes()

    up = client.post(
        "/api/documents/upload",
        headers={"X-CSRF-Token": csrf_a},
        files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()["document"]["document_id"]

    # Owner streams PDF inline
    resp = client.get(f"/api/documents/{doc_id}/file")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/pdf")
    assert "inline" in resp.headers.get("content-disposition", "")
    assert resp.content.startswith(b"%PDF-")

    # Unauthenticated client rejected
    with TestClient(client.app) as anon:
        unauth = anon.get(f"/api/documents/{doc_id}/file")
        assert unauth.status_code == 401

    # Different authenticated user cannot access Owner A's PDF
    client.post("/api/auth/logout", headers={"X-CSRF-Token": csrf_a})
    _register_and_login(client, settings, "other_file@example.com")
    forbidden = client.get(f"/api/documents/{doc_id}/file")
    assert forbidden.status_code == 404


def test_file_endpoint_blocks_path_traversal_and_missing_files(
    file_client: tuple[TestClient, Settings, object],
    tmp_path: Path,
) -> None:
    client, settings, factory = file_client
    csrf = _register_and_login(client, settings, "sec_file@example.com")

    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "Safe content.")
    up = client.post(
        "/api/documents/upload",
        headers={"X-CSRF-Token": csrf},
        files={"file": ("safe.pdf", doc.tobytes(), "application/pdf")},
    )
    doc_id = up.json()["document"]["document_id"]

    # Malformed UUID -> 400
    assert client.get("/api/documents/not-a-uuid/file").status_code == 400

    # Tampered storage_path outside documents_dir -> 400 INVALID_FILE_PATH
    outside = tmp_path / "secret.txt"
    outside.write_text("do not leak", encoding="utf-8")
    with factory() as sess:
        row = sess.execute(select(DocumentModel).where(DocumentModel.id == doc_id)).scalar_one()
        orig_path = row.storage_path
        row.storage_path = str(outside)
        sess.commit()

    bad_path = client.get(f"/api/documents/{doc_id}/file")
    assert bad_path.status_code == 400
    assert bad_path.json()["error"]["code"] == "INVALID_FILE_PATH"

    # Restore valid path, delete physical file -> 404 FILE_NOT_FOUND
    with factory() as sess:
        row = sess.execute(select(DocumentModel).where(DocumentModel.id == doc_id)).scalar_one()
        row.storage_path = orig_path
        sess.commit()
    Path(orig_path).unlink()

    missing = client.get(f"/api/documents/{doc_id}/file")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "FILE_NOT_FOUND"
