"""Comprehensive tests for Module 2 document upload and management."""

import io
import uuid
import zipfile
from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.main import create_app
from tests.conftest import apply_legacy_auth_and_db
from app.repositories.document_repository import JsonDocumentRepository


def _build_valid_pdf() -> bytes:
    return b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"


def _build_valid_docx() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "<Types></Types>")
        zf.writestr("word/document.xml", "<w:document></w:document>")
    return buf.getvalue()


def _build_plain_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("readme.txt", "not a docx")
    return buf.getvalue()


@pytest.fixture()
def isolated_client(tmp_path: Path) -> Iterator[tuple[TestClient, Settings]]:
    """Provide a FastAPI TestClient wired to an isolated temporary storage directory."""
    test_settings = Settings(
        storage_dir=tmp_path / "storage",
        max_upload_size_bytes=2048,
        upload_chunk_size_bytes=256,
    )
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: test_settings
    apply_legacy_auth_and_db(app, tmp_path)
    with TestClient(app) as client:
        yield client, test_settings


# ---------------------------------------------------------------------------
# Successful cases
# ---------------------------------------------------------------------------


def test_upload_valid_pdf(isolated_client: tuple[TestClient, Settings]) -> None:
    client, settings = isolated_client
    resp = client.post(
        "/api/documents/upload",
        files={"file": ("report.pdf", _build_valid_pdf(), "application/pdf")},
    )
    assert resp.status_code == 201
    data = resp.json()
    doc = data["document"]
    assert doc["original_filename"] == "report.pdf"
    assert doc["file_extension"] == ".pdf"
    assert doc["processing_status"] == "uploaded"
    assert "storage_path" not in doc
    assert (settings.documents_dir / doc["stored_filename"]).exists()


def test_upload_valid_docx(isolated_client: tuple[TestClient, Settings]) -> None:
    client, _ = isolated_client
    mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    resp = client.post(
        "/api/documents/upload",
        files={"file": ("notes.docx", _build_valid_docx(), mime)},
    )
    assert resp.status_code == 201
    assert resp.json()["document"]["file_extension"] == ".docx"


def test_upload_valid_txt(isolated_client: tuple[TestClient, Settings]) -> None:
    client, _ = isolated_client
    resp = client.post(
        "/api/documents/upload",
        files={"file": ("summary.txt", b"Hello RAG system.", "text/plain")},
    )
    assert resp.status_code == 201
    assert resp.json()["document"]["file_extension"] == ".txt"


def test_upload_valid_csv(isolated_client: tuple[TestClient, Settings]) -> None:
    client, _ = isolated_client
    resp = client.post(
        "/api/documents/upload",
        files={"file": ("data.csv", b"id,name\n1,alpha\n", "text/csv")},
    )
    assert resp.status_code == 201
    assert resp.json()["document"]["file_extension"] == ".csv"


def test_list_and_get_document_details(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, _ = isolated_client
    upload_resp = client.post(
        "/api/documents/upload",
        files={"file": ("doc1.txt", b"Sample content", "text/plain")},
    )
    doc_id = upload_resp.json()["document"]["document_id"]

    list_resp = client.get("/api/documents")
    assert list_resp.status_code == 200
    list_data = list_resp.json()
    assert list_data["total"] == 1
    assert list_data["documents"][0]["document_id"] == doc_id
    assert "storage_path" not in list_data["documents"][0]

    detail_resp = client.get(f"/api/documents/{doc_id}")
    assert detail_resp.status_code == 200
    detail_data = detail_resp.json()
    assert detail_data["document_id"] == doc_id
    assert "storage_path" not in detail_data


def test_delete_document_removes_file_and_metadata(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, settings = isolated_client
    upload_resp = client.post(
        "/api/documents/upload",
        files={"file": ("delete_me.txt", b"Temporary text", "text/plain")},
    )
    doc = upload_resp.json()["document"]
    stored_file = settings.documents_dir / doc["stored_filename"]
    assert stored_file.exists()

    del_resp = client.delete(f"/api/documents/{doc['document_id']}")
    assert del_resp.status_code == 200
    assert del_resp.json()["document_id"] == doc["document_id"]
    assert not stored_file.exists()

    assert client.get(f"/api/documents/{doc['document_id']}").status_code == 404
    assert client.get("/api/documents").json()["total"] == 0


def test_metadata_survives_restart(tmp_path: Path) -> None:
    storage_dir = tmp_path / "storage"
    settings = Settings(storage_dir=storage_dir)

    app1 = create_app()
    app1.dependency_overrides[get_settings] = lambda: settings
    apply_legacy_auth_and_db(app1, tmp_path)
    with TestClient(app1) as client1:
        resp = client1.post(
            "/api/documents/upload",
            files={"file": ("persist.txt", b"Persistent content", "text/plain")},
        )
        assert resp.status_code == 201
        doc_id = resp.json()["document"]["document_id"]

    # Simulate fresh app instance + fresh repository reading the same metadata file
    app2 = create_app()
    app2.dependency_overrides[get_settings] = lambda: settings
    apply_legacy_auth_and_db(app2, tmp_path)
    with TestClient(app2) as client2:
        list_resp = client2.get("/api/documents")
        assert list_resp.status_code == 200
        assert list_resp.json()["total"] == 1
        assert list_resp.json()["documents"][0]["document_id"] == doc_id


def test_duplicate_original_filenames_allowed_with_unique_storage(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, settings = isolated_client
    r1 = client.post(
        "/api/documents/upload",
        files={"file": ("same.txt", b"First version", "text/plain")},
    )
    r2 = client.post(
        "/api/documents/upload",
        files={"file": ("same.txt", b"Second version", "text/plain")},
    )
    assert r1.status_code == 201
    assert r2.status_code == 201
    d1 = r1.json()["document"]
    d2 = r2.json()["document"]
    assert d1["document_id"] != d2["document_id"]
    assert d1["stored_filename"] != d2["stored_filename"]
    assert (settings.documents_dir / d1["stored_filename"]).exists()
    assert (settings.documents_dir / d2["stored_filename"]).exists()


# ---------------------------------------------------------------------------
# Failure & security cases
# ---------------------------------------------------------------------------


def test_reject_unsupported_extension(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, settings = isolated_client
    resp = client.post(
        "/api/documents/upload",
        files={"file": ("script.exe", b"MZ...", "application/octet-stream")},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "UNSUPPORTED_FILE_TYPE"
    assert not settings.documents_dir.exists() or list(settings.documents_dir.iterdir()) == []


def test_reject_invalid_mime_type(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, _ = isolated_client
    resp = client.post(
        "/api/documents/upload",
        files={"file": ("fake.pdf", _build_valid_pdf(), "text/plain")},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "INVALID_MIME_TYPE"


def test_reject_invalid_pdf_signature_and_no_partial_files(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, settings = isolated_client
    resp = client.post(
        "/api/documents/upload",
        files={"file": ("not_pdf.pdf", b"NOT A PDF", "application/pdf")},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "INVALID_FILE_SIGNATURE"
    assert list(settings.documents_dir.iterdir()) == []
    assert client.get("/api/documents").json()["total"] == 0


def test_reject_plain_zip_disguised_as_docx(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, settings = isolated_client
    mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    resp = client.post(
        "/api/documents/upload",
        files={"file": ("fake.docx", _build_plain_zip(), mime)},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "INVALID_FILE_SIGNATURE"
    assert list(settings.documents_dir.iterdir()) == []


def test_reject_empty_file(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, settings = isolated_client
    resp = client.post(
        "/api/documents/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "EMPTY_FILE"
    assert list(settings.documents_dir.iterdir()) == []


def test_reject_oversized_file_and_cleanup_partial_file(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, settings = isolated_client
    oversized = b"A" * (settings.max_upload_size_bytes + 500)
    resp = client.post(
        "/api/documents/upload",
        files={"file": ("huge.txt", oversized, "text/plain")},
    )
    assert resp.status_code == 413
    assert resp.json()["error"]["code"] == "FILE_TOO_LARGE"
    assert list(settings.documents_dir.iterdir()) == []
    assert client.get("/api/documents").json()["total"] == 0


def test_path_traversal_filename_cannot_escape_storage(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, settings = isolated_client
    resp = client.post(
        "/api/documents/upload",
        files={"file": ("../../etc/passwd.txt", b"harmless text", "text/plain")},
    )
    assert resp.status_code == 201
    doc = resp.json()["document"]
    assert doc["original_filename"] == "passwd.txt"
    stored_path = settings.documents_dir / doc["stored_filename"]
    assert stored_path.exists()
    assert stored_path.parent.resolve() == settings.documents_dir.resolve()


def test_missing_and_invalid_document_id(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, _ = isolated_client
    assert client.get("/api/documents/not-a-uuid").status_code == 400
    assert client.delete("/api/documents/not-a-uuid").status_code == 400

    missing_id = str(uuid.uuid4())
    assert client.get(f"/api/documents/{missing_id}").status_code == 404
    assert client.delete(f"/api/documents/{missing_id}").status_code == 404


def test_delete_when_physical_file_already_missing(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, settings = isolated_client
    resp = client.post(
        "/api/documents/upload",
        files={"file": ("vanished.txt", b"Will disappear", "text/plain")},
    )
    doc = resp.json()["document"]
    (settings.documents_dir / doc["stored_filename"]).unlink()

    del_resp = client.delete(f"/api/documents/{doc['document_id']}")
    assert del_resp.status_code == 200
    assert client.get("/api/documents").json()["total"] == 0


def test_storage_write_failure_rolls_back_cleanly(
    isolated_client: tuple[TestClient, Settings],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, settings = isolated_client

    def fail_replace(src: Path, dst: Path) -> None:
        raise OSError("Simulated disk failure")

    monkeypatch.setattr("app.services.storage_service.os.replace", fail_replace)

    resp = client.post(
        "/api/documents/upload",
        files={"file": ("fail.txt", b"Should not persist", "text/plain")},
    )
    assert resp.status_code == 500
    assert resp.json()["error"]["code"] == "STORAGE_ERROR"
    assert list(settings.documents_dir.iterdir()) == []
    assert client.get("/api/documents").json()["total"] == 0


def test_corrupted_metadata_storage_returns_safe_error(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    from app.api.routes.documents import get_document_service
    from app.services.document_service import DocumentService
    from app.services.storage_service import LocalStorageService

    client, settings = isolated_client
    settings.metadata_file.parent.mkdir(parents=True, exist_ok=True)
    settings.metadata_file.write_text("{corrupted json", encoding="utf-8")

    client.app.dependency_overrides[get_document_service] = lambda: DocumentService(
        storage_service=LocalStorageService(settings),
        repository=JsonDocumentRepository(settings.metadata_file),
    )
    resp = client.get("/api/documents")
    assert resp.status_code == 500
    payload = resp.json()
    assert payload["error"]["code"] == "METADATA_STORAGE_ERROR"
    assert "Traceback" not in payload["error"]["message"]


def test_repository_rejects_corrupted_json(tmp_path: Path) -> None:
    meta_file = tmp_path / "documents_metadata.json"
    meta_file.write_text("not-json", encoding="utf-8")
    repo = JsonDocumentRepository(meta_file)
    with pytest.raises(Exception):
        repo.list_all()
