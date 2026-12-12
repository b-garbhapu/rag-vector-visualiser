"""
Tests for PCA/UMAP dimensionality reduction, projection stability,
query coordinate transform, and /api/vectors endpoints.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.embeddings import get_vector_store  # noqa: E402
from app.api.vectors import get_vector_projector  # noqa: E402
from app.main import app  # noqa: E402
from app.vector_store.base import StoredVectorRecord  # noqa: E402
from app.vector_store.local_store import LocalNumpyVectorStore  # noqa: E402
from app.visualisation.projector import VectorProjector  # noqa: E402


def _sample_records(count: int = 8, dims: int = 16) -> list[StoredVectorRecord]:
    rng = np.random.default_rng(42)
    records = []
    for idx in range(count):
        vec = rng.normal(size=dims).tolist()
        records.append(
            StoredVectorRecord(
                chunk_id=f"doc-1-chunk-{idx:04d}",
                document_id="doc-1",
                filename="harry-potter.md",
                chunk_index=idx,
                heading=f"Book {idx + 1}",
                start_line=idx * 5 + 1,
                end_line=idx * 5 + 5,
                embedding_model="nomic-embed-text",
                chunking_strategy="markdown_recursive",
                text=f"Summary text for Book {idx + 1}.",
                vector=vec,
            )
        )
    return records


def test_pca_projection_is_cached_and_supports_2d_and_3d(tmp_path: Path) -> None:
    projector = VectorProjector(cache_dir=tmp_path / "projections")
    records = _sample_records(6, 12)

    pts_2d_first = projector.project_collection("col_a", records, algorithm="pca", dimensions=2)
    pts_2d_second = projector.project_collection("col_a", records, algorithm="pca", dimensions=2)

    assert len(pts_2d_first) == 6
    assert pts_2d_first[0].z is None
    assert [(p.x, p.y) for p in pts_2d_first] == [(p.x, p.y) for p in pts_2d_second]

    pts_3d = projector.project_collection("col_a", records, algorithm="pca", dimensions=3)
    assert all(p.z is not None for p in pts_3d)


def test_umap_projection_and_query_transform(tmp_path: Path) -> None:
    projector = VectorProjector(cache_dir=tmp_path / "projections")
    records = _sample_records(8, 12)

    pts = projector.project_collection("col_umap", records, algorithm="umap", dimensions=2)
    assert len(pts) == 8

    qx, qy, qz = projector.transform_query(
        collection_name="col_umap",
        query_vector=records[0].vector,
        records=records,
        algorithm="umap",
        dimensions=2,
    )
    assert isinstance(qx, float)
    assert isinstance(qy, float)
    assert qz is None


def test_single_vector_collection_projects_safely(tmp_path: Path) -> None:
    projector = VectorProjector(cache_dir=tmp_path / "projections")
    records = _sample_records(1, 8)
    pts = projector.project_collection("col_one", records, algorithm="umap", dimensions=3)
    assert len(pts) == 1
    assert (pts[0].x, pts[0].y, pts[0].z) == (0.0, 0.0, 0.0)


def test_vectors_api_projection_and_chunk_detail(tmp_path: Path) -> None:
    store = LocalNumpyVectorStore(vectors_dir=tmp_path / "vectors")
    projector = VectorProjector(cache_dir=tmp_path / "projections")
    records = _sample_records(6, 10)
    store.upsert_vectors("hp_col", "nomic-embed-text", records)

    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_vector_projector] = lambda: projector

    try:
        client = TestClient(app)
        proj_res = client.get(
            "/api/vectors/projection",
            params={"collection_name": "hp_col", "algorithm": "pca", "dimensions": 2},
        )
        assert proj_res.status_code == 200
        body = proj_res.json()
        assert body["point_count"] == 6
        assert body["original_dimensions"] == 10
        assert all("cluster_id" in pt for pt in body["points"])
        assert len({pt["cluster_id"] for pt in body["points"]}) >= 2

        chunk_id = body["points"][0]["chunk_id"]
        detail_res = client.get(
            f"/api/vectors/{chunk_id}",
            params={"collection_name": "hp_col"},
        )
        assert detail_res.status_code == 200
        detail_body = detail_res.json()
        assert detail_body["text"] == "Summary text for Book 1."
        assert len(detail_body["neighbors"]) == 5
        assert all(n["chunk_id"] != chunk_id for n in detail_body["neighbors"])
        scores = [n["similarity_score"] for n in detail_body["neighbors"]]
        assert scores == sorted(scores, reverse=True)

        missing_res = client.get(
            "/api/vectors/missing-id",
            params={"collection_name": "hp_col"},
        )
        assert missing_res.status_code == 404
    finally:
        app.dependency_overrides.clear()
