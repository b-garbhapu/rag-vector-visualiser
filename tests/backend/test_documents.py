"""
Tests for /api/documents upload, listing, chunk inspection, validation, and deletion.
"""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.documents import get_document_service  # noqa: E402
from app.main import app  # noqa: E402
from app.services.document_service import DocumentService  # noqa: E402


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    """Provide a TestClient backed by an isolated temporary storage directory."""
    docs_dir = tmp_path / "documents"
    meta_dir = tmp_path / "metadata"
    service = DocumentService(documents_dir=docs_dir, metadata_dir=meta_dir)
    app.dependency_overrides[get_document_service] = lambda: service
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_upload_list_inspect_and_delete_markdown(client: TestClient) -> None:
    md_content = b"# Guide\n\nFirst section text.\n\n## Details\n\nSecond section text."
    upload_res = client.post(
        "/api/documents/upload",
        files={"file": ("guide.md", md_content, "text/markdown")},
        data={"strategy": "markdown_aware"},
    )
    assert upload_res.status_code == 201
    payload = upload_res.json()
    doc = payload["document"]
    assert doc["filename"] == "guide.md"
    assert doc["chunking_strategy"] == "markdown_aware"
    assert doc["chunk_count"] == len(payload["chunks"]) >= 1

    doc_id = doc["document_id"]

    # List documents
    list_res = client.get("/api/documents")
    assert list_res.status_code == 200
    assert list_res.json()["total"] == 1
    assert list_res.json()["documents"][0]["document_id"] == doc_id

    # Get single document metadata & chunks
    meta_res = client.get(f"/api/documents/{doc_id}")
    assert meta_res.status_code == 200
    assert meta_res.json()["filename"] == "guide.md"

    chunks_res = client.get(f"/api/documents/{doc_id}/chunks")
    assert chunks_res.status_code == 200
    assert chunks_res.json()["chunks"][0]["document_id"] == doc_id

    # Delete document and verify 404 afterwards
    del_res = client.delete(f"/api/documents/{doc_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True

    assert client.get(f"/api/documents/{doc_id}").status_code == 404


def test_upload_rejects_unsupported_extension(client: TestClient) -> None:
    res = client.post(
        "/api/documents/upload",
        files={"file": ("notes.exe", b"hello world", "application/octet-stream")},
    )
    assert res.status_code == 400
    assert "Unsupported file type" in res.json()["detail"]


def test_upload_rejects_invalid_utf8(client: TestClient) -> None:
    res = client.post(
        "/api/documents/upload",
        files={"file": ("bad.md", b"\xff\xfe\x00\x01", "text/markdown")},
    )
    assert res.status_code == 400
    assert "UTF-8" in res.json()["detail"]


def test_upload_rejects_oversized_file(client: TestClient) -> None:
    oversized = b"a" * (2 * 1024 * 1024 + 1)
    res = client.post(
        "/api/documents/upload",
        files={"file": ("huge.md", oversized, "text/markdown")},
    )
    assert res.status_code == 413
