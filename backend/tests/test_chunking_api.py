"""Integration tests for Module 4 chunking API endpoints and persistence."""

import uuid
from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.main import create_app
from tests.conftest import apply_legacy_auth_and_db


@pytest.fixture()
def isolated_client(tmp_path: Path) -> Iterator[tuple[TestClient, Settings]]:
    test_settings = Settings(storage_dir=tmp_path / "storage")
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: test_settings
    apply_legacy_auth_and_db(app, tmp_path)
    with TestClient(app) as client:
        yield client, test_settings


def _upload_and_extract_txt(client: TestClient, text: str) -> str:
    up = client.post(
        "/api/documents/upload",
        files={"file": ("sample.txt", text.encode("utf-8"), "text/plain")},
    )
    assert up.status_code == 201
    doc_id = up.json()["document"]["document_id"]
    ext = client.post(f"/api/documents/{doc_id}/extract")
    assert ext.status_code == 200
    return doc_id


def test_chunk_generate_retrieve_and_inspect_single_chunk(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, settings = isolated_client
    doc_id = _upload_and_extract_txt(
        client,
        "First paragraph about RAG.\n\nSecond paragraph about chunking.",
    )
    ext_before = client.get(f"/api/documents/{doc_id}/extraction").json()

    chunk_resp = client.post(f"/api/documents/{doc_id}/chunk")
    assert chunk_resp.status_code == 200
    payload = chunk_resp.json()
    assert payload["document_id"] == doc_id
    assert payload["chunking_status"] == "completed"
    assert payload["total_chunks"] >= 1
    chunk_id = payload["chunks"][0]["chunk_id"]

    # Retrieve all chunks
    list_resp = client.get(f"/api/documents/{doc_id}/chunks")
    assert list_resp.status_code == 200
    assert list_resp.json()["total_chunks"] == payload["total_chunks"]

    # Inspect single chunk
    single_resp = client.get(f"/api/documents/{doc_id}/chunks/{chunk_id}")
    assert single_resp.status_code == 200
    assert single_resp.json()["chunk_id"] == chunk_id

    # Verify processing_status updated and extraction data untouched
    assert client.get(f"/api/documents/{doc_id}").json()["processing_status"] == "chunked"
    assert client.get(f"/api/documents/{doc_id}/extraction").json() == ext_before
    assert (settings.chunks_dir / f"{doc_id}.json").exists()


def test_reprocess_chunks_with_custom_config(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, _ = isolated_client
    long_text = " ".join(f"Sentence {i} provides context." for i in range(1, 60))
    doc_id = _upload_and_extract_txt(client, long_text)

    r1 = client.post(
        f"/api/documents/{doc_id}/chunk",
        json={"chunk_size": 200, "chunk_overlap": 20},
    )
    assert r1.status_code == 200
    count_large = r1.json()["total_chunks"]

    r2 = client.post(
        f"/api/documents/{doc_id}/chunk",
        json={"chunk_size": 60, "chunk_overlap": 10},
    )
    assert r2.status_code == 200
    count_small = r2.json()["total_chunks"]
    assert count_small > count_large
    assert r2.json()["config"]["chunk_size"] == 60
    assert r2.json()["config"]["chunk_overlap"] == 10

    # Ensure GET returns only the latest reprocessed chunks (no duplication)
    get_resp = client.get(f"/api/documents/{doc_id}/chunks")
    assert get_resp.json()["total_chunks"] == count_small


def test_chunks_persist_across_restart_and_cleanup_on_delete(tmp_path: Path) -> None:
    settings = Settings(storage_dir=tmp_path / "storage")

    app1 = create_app()
    app1.dependency_overrides[get_settings] = lambda: settings
    apply_legacy_auth_and_db(app1, tmp_path)
    with TestClient(app1) as c1:
        doc_id = _upload_and_extract_txt(c1, "Persistent chunk content.")
        assert c1.post(f"/api/documents/{doc_id}/chunk").status_code == 200

    app2 = create_app()
    app2.dependency_overrides[get_settings] = lambda: settings
    apply_legacy_auth_and_db(app2, tmp_path)
    with TestClient(app2) as c2:
        resp = c2.get(f"/api/documents/{doc_id}/chunks")
        assert resp.status_code == 200
        assert resp.json()["chunks"][0]["content"] == "Persistent chunk content."

        assert c2.delete(f"/api/documents/{doc_id}").status_code == 200
        assert not (settings.chunks_dir / f"{doc_id}.json").exists()


def test_chunk_error_cases(isolated_client: tuple[TestClient, Settings]) -> None:
    client, _ = isolated_client

    # Missing extraction result (uploaded but not extracted)
    up = client.post(
        "/api/documents/upload",
        files={"file": ("no_ext.txt", b"Hello", "text/plain")},
    )
    doc_id = up.json()["document"]["document_id"]
    resp = client.post(f"/api/documents/{doc_id}/chunk")
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "EXTRACTION_NOT_FOUND"

    # Invalid configuration (overlap >= chunk_size and below min_chunk_size)
    bad_cfg = client.post(
        f"/api/documents/{doc_id}/chunk",
        json={"chunk_size": 100, "chunk_overlap": 100},
    )
    assert bad_cfg.status_code == 400
    assert bad_cfg.json()["error"]["code"] == "INVALID_CHUNKING_CONFIG"

    too_small = client.post(
        f"/api/documents/{doc_id}/chunk",
        json={"chunk_size": 10, "chunk_overlap": 0},
    )
    assert too_small.status_code == 400

    # Missing document / missing chunks / invalid UUID
    assert client.post("/api/documents/not-a-uuid/chunk").status_code == 400
    assert client.get(f"/api/documents/{uuid.uuid4()}/chunks").status_code == 404
    assert client.get(f"/api/documents/{doc_id}/chunks").status_code == 404
    assert client.get(f"/api/documents/{doc_id}/chunks/bad-id").status_code == 400
