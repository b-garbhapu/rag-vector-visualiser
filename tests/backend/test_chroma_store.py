"""
Unit tests for ChromaVectorStore covering the full VectorStore contract:
upsert, compatibility checks, cosine similarity ranking, document filtering,
metadata preservation, and collection/document deletion.
"""

import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.vector_store.base import (  # noqa: E402
    CollectionNotFoundError,
    DocumentNotInCollectionError,
    IncompatibleEmbeddingSpaceError,
    StoredVectorRecord,
)
from app.vector_store.chroma_store import ChromaVectorStore  # noqa: E402


def _make_record(
    chunk_id: str,
    doc_id: str,
    vector: list[float],
    model: str = "nomic-embed-text:latest",
    text: str = "sample chunk",
) -> StoredVectorRecord:
    return StoredVectorRecord(
        chunk_id=chunk_id,
        document_id=doc_id,
        filename=f"{doc_id}.md",
        chunk_index=0,
        heading="Intro",
        start_line=1,
        end_line=5,
        embedding_model=model,
        chunking_strategy="markdown_recursive",
        text=text,
        vector=vector,
    )


def test_chroma_upsert_query_and_metadata_preservation(tmp_path: Path) -> None:
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma")
    records = [
        _make_record("c1", "doc-a", [1.0, 0.0, 0.0], text="alpha content"),
        _make_record("c2", "doc-a", [0.8, 0.2, 0.0], text="near alpha"),
        _make_record("c3", "doc-b", [0.0, 1.0, 0.0], text="beta content"),
    ]

    meta = store.upsert_vectors("test_col", "nomic-embed-text:latest", records)
    assert meta.collection_name == "test_col"
    assert meta.dimensions == 3
    assert meta.vector_count == 3
    assert meta.document_ids == ["doc-a", "doc-b"]

    hits = store.query_vectors("test_col", [1.0, 0.0, 0.0], top_k=2)
    assert len(hits) == 2
    assert hits[0].record.chunk_id == "c1"
    assert hits[0].similarity_score == pytest.approx(1.0, abs=1e-5)
    assert hits[0].record.text == "alpha content"
    assert hits[0].record.heading == "Intro"
    assert hits[1].record.chunk_id == "c2"

    # Document filter
    filtered = store.query_vectors(
        "test_col", [1.0, 0.0, 0.0], top_k=5, document_ids=["doc-b"]
    )
    assert len(filtered) == 1
    assert filtered[0].record.chunk_id == "c3"

    # List & get
    listed = store.list_collections()
    assert len(listed) == 1
    assert listed[0].collection_name == "test_col"
    fetched = store.get_collection("test_col")
    assert fetched.vector_count == 3
    all_vecs = store.get_collection_vectors("test_col")
    assert len(all_vecs) == 3


def test_chroma_blocks_incompatible_models_and_dimensions(tmp_path: Path) -> None:
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma")
    store.upsert_vectors(
        "compat_col",
        "model-a",
        [_make_record("c1", "doc-1", [1.0, 0.0, 0.0], model="model-a")],
    )

    with pytest.raises(IncompatibleEmbeddingSpaceError, match="cannot mix"):
        store.upsert_vectors(
            "compat_col",
            "model-b",
            [_make_record("c2", "doc-2", [0.0, 1.0, 0.0], model="model-b")],
        )

    with pytest.raises(IncompatibleEmbeddingSpaceError, match="dimensions"):
        store.upsert_vectors(
            "compat_col",
            "model-a",
            [_make_record("c2", "doc-2", [0.0, 1.0], model="model-a")],
        )

    with pytest.raises(IncompatibleEmbeddingSpaceError, match="expects 3"):
        store.query_vectors("compat_col", [1.0, 0.0])


def test_chroma_delete_document_and_collection(tmp_path: Path) -> None:
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma")
    store.upsert_vectors(
        "del_col",
        "model-a",
        [
            _make_record("c1", "doc-a", [1.0, 0.0], model="model-a"),
            _make_record("c2", "doc-b", [0.0, 1.0], model="model-a"),
        ],
    )

    with pytest.raises(DocumentNotInCollectionError):
        store.delete_document_vectors("del_col", "missing-doc")

    updated = store.delete_document_vectors("del_col", "doc-a")
    assert updated is not None
    assert updated.vector_count == 1
    assert updated.document_ids == ["doc-b"]

    # Removing the last document deletes the collection
    result = store.delete_document_vectors("del_col", "doc-b")
    assert result is None
    with pytest.raises(CollectionNotFoundError):
        store.get_collection("del_col")


def test_chroma_applies_configured_hnsw_parameters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.config import settings

    monkeypatch.setattr(settings, "CHROMA_HNSW_SEARCH_EF", 250)
    monkeypatch.setattr(settings, "CHROMA_HNSW_CONSTRUCTION_EF", 200)
    monkeypatch.setattr(settings, "CHROMA_HNSW_M", 32)

    store = ChromaVectorStore(persist_dir=tmp_path / "chroma")
    store.upsert_vectors(
        "hnsw_col",
        "model-a",
        [_make_record("c1", "doc-a", [1.0, 0.0], model="model-a")],
    )

    raw_col = store._client.get_collection(name="hnsw_col")
    assert raw_col.metadata["hnsw:space"] == "cosine"
    assert raw_col.metadata["hnsw:search_ef"] == 250
    assert raw_col.metadata["hnsw:construction_ef"] == 200
    assert raw_col.metadata["hnsw:M"] == 32
