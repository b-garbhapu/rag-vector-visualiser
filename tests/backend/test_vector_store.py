"""
Tests for LocalNumpyVectorStore, embedding compatibility, cosine similarity,
and /api/embeddings/generate + /api/embeddings/collections endpoints.
"""

import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.documents import get_document_service  # noqa: E402
from app.api.embeddings import get_ollama_service, get_vector_store  # noqa: E402
from app.main import app  # noqa: E402
from app.services.document_service import DocumentService  # noqa: E402
from app.vector_store.base import (  # noqa: E402
    IncompatibleEmbeddingSpaceError,
    StoredVectorRecord,
)
from app.vector_store.local_store import LocalNumpyVectorStore  # noqa: E402


def _make_record(chunk_id: str, doc_id: str, vector: list[float], model: str = "nomic-embed-text") -> StoredVectorRecord:
    return StoredVectorRecord(
        chunk_id=chunk_id,
        document_id=doc_id,
        filename=f"{doc_id}.md",
        chunk_index=0,
        heading="Section",
        start_line=1,
        end_line=3,
        embedding_model=model,
        chunking_strategy="markdown_recursive",
        text=f"Content for {chunk_id}",
        vector=vector,
    )


def test_local_vector_store_upsert_and_cosine_query(tmp_path: Path) -> None:
    store = LocalNumpyVectorStore(vectors_dir=tmp_path / "vectors")
    records = [
        _make_record("c1", "doc-1", [1.0, 0.0, 0.0]),
        _make_record("c2", "doc-2", [0.0, 1.0, 0.0]),
        _make_record("c3", "doc-1", [0.8, 0.6, 0.0]),
    ]

    meta = store.upsert_vectors("test_col", "nomic-embed-text", records)
    assert meta.vector_count == 3
    assert meta.dimensions == 3
    assert meta.document_ids == ["doc-1", "doc-2"]

    hits = store.query_vectors("test_col", [1.0, 0.0, 0.0], top_k=2)
    assert [h.record.chunk_id for h in hits] == ["c1", "c3"]
    assert hits[0].similarity_score == pytest.approx(1.0, abs=1e-5)
    assert hits[1].similarity_score == pytest.approx(0.8, abs=1e-5)

    # Filter by document_id
    filtered = store.query_vectors("test_col", [1.0, 0.0, 0.0], top_k=5, document_ids=["doc-2"])
    assert len(filtered) == 1
    assert filtered[0].record.chunk_id == "c2"


def test_vector_store_prevents_mixing_incompatible_models(tmp_path: Path) -> None:
    store = LocalNumpyVectorStore(vectors_dir=tmp_path / "vectors")
    store.upsert_vectors("col_a", "nomic-embed-text", [_make_record("c1", "doc-1", [1.0, 0.0])])

    with pytest.raises(IncompatibleEmbeddingSpaceError, match="cannot mix"):
        store.upsert_vectors(
            "col_a",
            "embeddinggemma",
            [_make_record("c2", "doc-2", [0.0, 1.0], model="embeddinggemma")],
        )


def test_generate_embeddings_api_flow_and_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.config import settings

    monkeypatch.setattr(settings, "CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(settings, "QDRANT_DIR", str(tmp_path / "qdrant"))
    doc_service = DocumentService(
        documents_dir=tmp_path / "documents",
        metadata_dir=tmp_path / "metadata",
    )
    vector_store = LocalNumpyVectorStore(vectors_dir=tmp_path / "vectors")

    fake_ollama = AsyncMock()
    fake_ollama.embed_texts = AsyncMock(
        side_effect=lambda model, texts: [[float(i + 1), 0.5, 0.25] for i, _ in enumerate(texts)]
    )

    app.dependency_overrides[get_document_service] = lambda: doc_service
    app.dependency_overrides[get_vector_store] = lambda: vector_store
    app.dependency_overrides[get_ollama_service] = lambda: fake_ollama

    try:
        client = TestClient(app)
        upload_res = client.post(
            "/api/documents/upload",
            files={"file": ("hp.md", b"# Book 1\n\nHarry goes to Hogwarts.", "text/markdown")},
        )
        assert upload_res.status_code == 201
        doc_id = upload_res.json()["document"]["document_id"]

        gen_res = client.post(
            "/api/embeddings/generate",
            json={"model": "nomic-embed-text", "document_ids": [doc_id], "collection_name": "hp_col"},
        )
        assert gen_res.status_code == 200
        body = gen_res.json()
        assert body["embedded_chunks"] == 1
        assert body["collection"]["embedding_model"] == "nomic-embed-text"
        assert body["collection"]["dimensions"] == 3

        cols_res = client.get("/api/embeddings/collections")
        assert cols_res.status_code == 200
        assert cols_res.json()["total"] == 1

        # Trying to embed into the same collection with a different model returns 409 Conflict
        conflict_res = client.post(
            "/api/embeddings/generate",
            json={"model": "embeddinggemma", "document_ids": [doc_id], "collection_name": "hp_col"},
        )
        assert conflict_res.status_code == 409
    finally:
        app.dependency_overrides.clear()


def test_create_new_collection_and_delete_single_document(tmp_path: Path) -> None:
    doc_service = DocumentService(
        documents_dir=tmp_path / "documents",
        metadata_dir=tmp_path / "metadata",
    )
    vector_store = LocalNumpyVectorStore(vectors_dir=tmp_path / "vectors")

    fake_ollama = AsyncMock()
    fake_ollama.embed_texts = AsyncMock(
        side_effect=lambda model, texts: [[1.0, 0.25, 0.1] for _ in texts]
    )

    app.dependency_overrides[get_document_service] = lambda: doc_service
    app.dependency_overrides[get_vector_store] = lambda: vector_store
    app.dependency_overrides[get_ollama_service] = lambda: fake_ollama

    try:
        client = TestClient(app)
        up1 = client.post(
            "/api/documents/upload",
            files={"file": ("doc1.md", b"# One\n\nFirst document.", "text/markdown")},
        )
        up2 = client.post(
            "/api/documents/upload",
            files={"file": ("doc2.md", b"# Two\n\nSecond document.", "text/markdown")},
        )
        doc1_id = up1.json()["document"]["document_id"]
        doc2_id = up2.json()["document"]["document_id"]

        # Append both documents to shared model collection
        res1 = client.post(
            "/api/embeddings/generate",
            json={"model": "nomic-embed-text", "document_ids": [doc1_id]},
        )
        res2 = client.post(
            "/api/embeddings/generate",
            json={"model": "nomic-embed-text", "document_ids": [doc2_id]},
        )
        assert res1.json()["collection"]["collection_name"] == "col_nomic-embed-text"
        assert res2.json()["collection"]["collection_name"] == "col_nomic-embed-text"
        assert res2.json()["collection"]["document_ids"] == sorted([doc1_id, doc2_id])

        # With create_new_collection=True, creates a separate numbered collection
        res3 = client.post(
            "/api/embeddings/generate",
            json={
                "model": "nomic-embed-text",
                "document_ids": [doc1_id],
                "create_new_collection": True,
            },
        )
        assert res3.status_code == 200
        assert res3.json()["collection"]["collection_name"] == "col_nomic-embed-text_2"

        # Remove just doc1 from col_nomic-embed-text, keeping doc2 intact
        del_doc1 = client.delete(
            f"/api/embeddings/collections/col_nomic-embed-text/documents/{doc1_id}"
        )
        assert del_doc1.status_code == 200
        del_body = del_doc1.json()
        assert del_body["collection_deleted"] is False
        assert del_body["collection"]["document_ids"] == [doc2_id]

        # Removing last document deletes the collection cleanly
        del_doc2 = client.delete(
            f"/api/embeddings/collections/col_nomic-embed-text/documents/{doc2_id}"
        )
        assert del_doc2.status_code == 200
        assert del_doc2.json()["collection_deleted"] is True

        # Deleting a non-existent document from remaining collection returns 404
        missing_doc = client.delete(
            f"/api/embeddings/collections/col_nomic-embed-text_2/documents/{doc2_id}"
        )
        assert missing_doc.status_code == 404
    finally:
        app.dependency_overrides.clear()
