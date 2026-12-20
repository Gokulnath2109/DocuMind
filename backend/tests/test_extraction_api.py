"""Integration tests for Module 3 extraction API endpoints and persistence."""

import io
import uuid
from pathlib import Path
from typing import Iterator

import fitz
import openpyxl
import pytest
from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from pptx import Presentation

from app.core.config import Settings, get_settings
from app.main import create_app
from tests.conftest import apply_legacy_auth_and_db


def _pdf_bytes(text: str = "Page 1 content") -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    if text:
        page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _docx_bytes() -> bytes:
    buf = io.BytesIO()
    doc = DocxDocument()
    doc.add_paragraph("DOCX paragraph text")
    doc.save(buf)
    return buf.getvalue()


def _pptx_bytes() -> bytes:
    buf = io.BytesIO()
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Slide 1"
    slide.placeholders[1].text = "Slide body"
    prs.save(buf)
    return buf.getvalue()


def _xlsx_bytes() -> bytes:
    buf = io.BytesIO()
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Data"
    ws.append(["Key", "Value"])
    ws.append(["Alpha", "100"])
    wb.save(buf)
    wb.close()
    return buf.getvalue()


@pytest.fixture()
def isolated_client(tmp_path: Path) -> Iterator[tuple[TestClient, Settings]]:
    test_settings = Settings(storage_dir=tmp_path / "storage")
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: test_settings
    apply_legacy_auth_and_db(app, tmp_path)
    with TestClient(app) as client:
        yield client, test_settings


@pytest.mark.parametrize(
    ("filename", "content", "mime", "expected_type"),
    [
        ("doc.pdf", _pdf_bytes(), "application/pdf", "pdf"),
        (
            "doc.docx",
            _docx_bytes(),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "docx",
        ),
        (
            "deck.pptx",
            _pptx_bytes(),
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            "pptx",
        ),
        ("notes.txt", b"Line 1\nLine 2", "text/plain", "txt"),
        ("table.csv", b"col1,col2\na,b\n", "text/csv", "csv"),
        (
            "sheet.xlsx",
            _xlsx_bytes(),
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "xlsx",
        ),
    ],
    ids=["pdf", "docx", "pptx", "txt", "csv", "xlsx"],
)
def test_upload_and_extract_all_supported_formats(
    isolated_client: tuple[TestClient, Settings],
    filename: str,
    content: bytes,
    mime: str,
    expected_type: str,
) -> None:
    client, settings = isolated_client
    up = client.post(
        "/api/documents/upload",
        files={"file": (filename, content, mime)},
    )
    assert up.status_code == 201
    doc_id = up.json()["document"]["document_id"]

    ext = client.post(f"/api/documents/{doc_id}/extract")
    assert ext.status_code == 200
    payload = ext.json()
    assert payload["document_id"] == doc_id
    assert payload["file_type"] == expected_type
    assert payload["extraction_status"] == "completed"
    assert payload["total_sections"] >= 1
    assert str(settings.resolved_storage_dir) not in ext.text

    # Verify processing_status updated in document metadata
    detail = client.get(f"/api/documents/{doc_id}")
    assert detail.status_code == 200
    assert detail.json()["processing_status"] == "extracted"


def test_extraction_persists_across_restart_and_cleans_up_on_delete(
    tmp_path: Path,
) -> None:
    settings = Settings(storage_dir=tmp_path / "storage")

    app1 = create_app()
    app1.dependency_overrides[get_settings] = lambda: settings
    apply_legacy_auth_and_db(app1, tmp_path)
    with TestClient(app1) as c1:
        up = c1.post(
            "/api/documents/upload",
            files={"file": ("persist.txt", b"Persisted text", "text/plain")},
        )
        doc_id = up.json()["document"]["document_id"]
        assert c1.post(f"/api/documents/{doc_id}/extract").status_code == 200

    # Simulate backend restart
    app2 = create_app()
    app2.dependency_overrides[get_settings] = lambda: settings
    apply_legacy_auth_and_db(app2, tmp_path)
    with TestClient(app2) as c2:
        get_ext = c2.get(f"/api/documents/{doc_id}/extraction")
        assert get_ext.status_code == 200
        assert get_ext.json()["sections"][0]["content"] == "Persisted text"

        # Delete document and verify extraction file is also removed
        assert c2.delete(f"/api/documents/{doc_id}").status_code == 200
        assert not (settings.extractions_dir / f"{doc_id}.json").exists()


def test_extract_missing_invalid_and_missing_physical_file(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, settings = isolated_client

    assert client.post("/api/documents/not-a-uuid/extract").status_code == 400
    assert client.post(f"/api/documents/{uuid.uuid4()}/extract").status_code == 404
    assert client.get(f"/api/documents/{uuid.uuid4()}/extraction").status_code == 404

    up = client.post(
        "/api/documents/upload",
        files={"file": ("gone.txt", b"Will be deleted", "text/plain")},
    )
    doc = up.json()["document"]
    (settings.documents_dir / doc["stored_filename"]).unlink()

    resp = client.post(f"/api/documents/{doc['document_id']}/extract")
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "DOCUMENT_FILE_MISSING"


def test_extract_image_only_pdf_returns_422(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, _ = isolated_client
    up = client.post(
        "/api/documents/upload",
        files={"file": ("scanned.pdf", _pdf_bytes(""), "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()["document"]["document_id"]

    resp = client.post(f"/api/documents/{doc_id}/extract")
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "NO_EXTRACTABLE_TEXT"


def test_extraction_persistence_failure_returns_500(
    isolated_client: tuple[TestClient, Settings],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = isolated_client
    up = client.post(
        "/api/documents/upload",
        files={"file": ("note.txt", b"Sample text", "text/plain")},
    )
    doc_id = up.json()["document"]["document_id"]

    def fail_save(self, result):  # type: ignore[no-untyped-def]
        from app.core.exceptions import AppError

        raise AppError("EXTRACTION_STORAGE_ERROR", "Simulated disk error", 500)

    monkeypatch.setattr(
        "app.repositories.extraction_repository.JsonExtractionRepository.save",
        fail_save,
    )
    resp = client.post(f"/api/documents/{doc_id}/extract")
    assert resp.status_code == 500
    assert resp.json()["error"]["code"] == "EXTRACTION_STORAGE_ERROR"
