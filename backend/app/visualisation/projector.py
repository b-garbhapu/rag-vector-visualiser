"""
Dimensionality reduction (PCA and UMAP) with projection caching for stable visualisations.
Never used for similarity calculations — only for 2D/3D plotting.
"""

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
import umap

from app.config import settings
from app.models.vector import ProjectedPoint, ProjectionAlgorithm
from app.vector_store.base import StoredVectorRecord

logger = logging.getLogger(__name__)


class VectorProjector:
    """Computes, caches, and transforms 2D/3D projections of high-dimensional vectors."""

    def __init__(self, cache_dir: Path | None = None):
        base_vectors = Path(settings.vectors_dir).resolve()
        self.cache_dir = Path(cache_dir or (base_vectors / "projections")).resolve()

    def _cache_path(
        self, collection_name: str, algorithm: ProjectionAlgorithm, dimensions: int
    ) -> Path:
        return self.cache_dir / f"{collection_name}_{algorithm}_{dimensions}d.joblib"

    def invalidate_collection(self, collection_name: str) -> None:
        """Remove cached 2D/3D projections for a modified or deleted collection."""
        if not self.cache_dir.exists():
            return
        for path in self.cache_dir.glob(f"{collection_name}_*.joblib"):
            path.unlink()

    def project_collection(
        self,
        collection_name: str,
        records: list[StoredVectorRecord],
        algorithm: ProjectionAlgorithm = "pca",
        dimensions: int = 2,
        force_recompute: bool = False,
    ) -> list[ProjectedPoint]:
        """Project stored vectors to 2D or 3D coordinates, reusing cached fit when unchanged."""
        if not records:
            return []

        cache_path = self._cache_path(collection_name, algorithm, dimensions)
        chunk_ids = [r.chunk_id for r in records]

        if not force_recompute and cache_path.exists():
            cached = joblib.load(cache_path)
            if cached.get("chunk_ids") == chunk_ids and "cluster_ids" in cached:
                coords = cached["coords"]
                cluster_ids = cached["cluster_ids"]
                return self._build_points(records, coords, dimensions, cluster_ids)

        matrix = np.array([r.vector for r in records], dtype=np.float32)
        reducer, coords = self._fit_transform(matrix, algorithm=algorithm, dimensions=dimensions)
        cluster_ids = self._compute_clusters(matrix)

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "chunk_ids": chunk_ids,
                "algorithm": algorithm,
                "dimensions": dimensions,
                "reducer": reducer,
                "coords": coords,
                "cluster_ids": cluster_ids,
            },
            cache_path,
        )
        logger.info(
            "Computed %s %dD projection for '%s' (%d points)",
            algorithm.upper(),
            dimensions,
            collection_name,
            len(records),
        )
        return self._build_points(records, coords, dimensions, cluster_ids)

    def transform_query(
        self,
        collection_name: str,
        query_vector: list[float],
        records: list[StoredVectorRecord],
        algorithm: ProjectionAlgorithm = "pca",
        dimensions: int = 2,
    ) -> tuple[float, float, float | None]:
        """Project a new query vector into an existing collection's coordinate space."""
        cache_path = self._cache_path(collection_name, algorithm, dimensions)
        if not cache_path.exists():
            self.project_collection(
                collection_name=collection_name,
                records=records,
                algorithm=algorithm,
                dimensions=dimensions,
            )

        cached = joblib.load(cache_path)
        reducer = cached["reducer"]
        if reducer is None:
            return (0.0, 0.0, 0.0 if dimensions == 3 else None)

        q = np.array([query_vector], dtype=np.float32)
        transformed = reducer.transform(q)[0]
        x = float(transformed[0]) if len(transformed) > 0 else 0.0
        y = float(transformed[1]) if len(transformed) > 1 else 0.0
        z = (float(transformed[2]) if len(transformed) > 2 else 0.0) if dimensions == 3 else None
        return (x, y, z)

    def _fit_transform(
        self,
        matrix: np.ndarray,
        algorithm: ProjectionAlgorithm,
        dimensions: int,
    ) -> tuple[Any, np.ndarray]:
        n_samples, n_features = matrix.shape
        if n_samples == 1:
            return None, np.zeros((1, dimensions), dtype=np.float32)

        effective_algorithm = algorithm
        if algorithm == "umap" and n_samples < 4:
            logger.info("Collection has %d samples (< 4); falling back to PCA for stability", n_samples)
            effective_algorithm = "pca"

        if effective_algorithm == "umap":
            n_neighbors = min(15, max(2, n_samples - 1))
            reducer = umap.UMAP(
                n_components=dimensions,
                n_neighbors=n_neighbors,
                min_dist=0.1,
                metric="cosine",
                random_state=42,
            )
            coords = reducer.fit_transform(matrix)
            return reducer, self._pad_coords(coords, dimensions)

        fit_dims = min(dimensions, n_samples, n_features)
        reducer = PCA(n_components=fit_dims, random_state=42)
        coords = reducer.fit_transform(matrix)
        return reducer, self._pad_coords(coords, dimensions)

    @staticmethod
    def _pad_coords(coords: np.ndarray, target_dims: int) -> np.ndarray:
        if coords.shape[1] >= target_dims:
            return coords[:, :target_dims]
        pad = np.zeros((coords.shape[0], target_dims - coords.shape[1]), dtype=np.float32)
        return np.hstack([coords, pad])

    @staticmethod
    def _compute_clusters(matrix: np.ndarray) -> list[int]:
        """Compute semantic clusters on the original normalized high-D embeddings."""
        n_samples = matrix.shape[0]
        if n_samples < 3:
            return [0] * n_samples
        n_clusters = min(6, max(2, n_samples // 3))
        if n_clusters >= n_samples:
            n_clusters = max(1, n_samples - 1)
        normed = normalize(matrix, norm="l2")
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
        labels = kmeans.fit_predict(normed)
        return [int(label) for label in labels]

    @staticmethod
    def _build_points(
        records: list[StoredVectorRecord],
        coords: np.ndarray,
        dimensions: int,
        cluster_ids: list[int] | None = None,
    ) -> list[ProjectedPoint]:
        points: list[ProjectedPoint] = []
        for idx, rec in enumerate(records):
            row = coords[idx]
            preview = rec.text[:160].replace("\n", " ") + ("..." if len(rec.text) > 160 else "")
            cluster_id = cluster_ids[idx] if cluster_ids is not None else 0
            points.append(
                ProjectedPoint(
                    chunk_id=rec.chunk_id,
                    document_id=rec.document_id,
                    filename=rec.filename,
                    chunk_index=rec.chunk_index,
                    heading=rec.heading,
                    start_line=rec.start_line,
                    end_line=rec.end_line,
                    embedding_model=rec.embedding_model,
                    chunking_strategy=rec.chunking_strategy,
                    text_preview=preview,
                    x=float(row[0]),
                    y=float(row[1]),
                    z=float(row[2]) if dimensions == 3 else None,
                    cluster_id=cluster_id,
                )
            )
        return points
